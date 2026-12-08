"""Kompakter, moderner Decoder-Only GPT-Transformer für REMI+ v1/v2 MIDI-Tokens.

Bewusst sauber, übersichtlich und gut kommentiert in purem PyTorch geschrieben,
damit man die Architektur jederzeit lesen und verstehen kann:
  - RMSNorm (stabil & schnell, wie bei Llama / Qwen)
  - RoPE (Rotary Positional Embeddings — erfasst relative Takt-/Beat-Abstände super)
  - PyTorch SDPA (nutzt auf der RTX 5090 automatisch FlashAttention / cuDNN)
  - SwiGLU Feed-Forward-Blöcke
  - Weight Tying zwischen Token-Embedding und Output-Head
  - Optionales Gradient Checkpointing für Large (~114M) & XL (~254M) bei 4096 Kontext
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint


@dataclass
class ModelConfig:
    vocab_size: int = 546
    context_len: int = 1024
    n_layer: int = 6
    n_head: int = 4
    d_model: int = 256
    dropout: float = 0.1
    pad_token_id: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        return cls(
            vocab_size=int(data.get("vocab_size", 546)),
            context_len=int(data.get("context_len", 1024)),
            n_layer=int(data.get("n_layer", 6)),
            n_head=int(data.get("n_head", 4)),
            d_model=int(data.get("d_model", 256)),
            dropout=float(data.get("dropout", 0.1)),
            pad_token_id=int(data.get("pad_token_id", 0)),
        )


MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "mini": {
        "label": "Mini (~5M Parameter)",
        "description": "Blitzschnell zum Testen & für kleine Datensätze (ca. 30–200 Songs).",
        "n_layer": 6,
        "n_head": 4,
        "d_model": 256,
        "dropout": 0.15,
    },
    "small": {
        "label": "Small (~15M Parameter)",
        "description": "Gute Balance für mittlere Datensätze (ca. 200–5.000 Songs).",
        "n_layer": 8,
        "n_head": 6,
        "d_model": 384,
        "dropout": 0.12,
    },
    "medium": {
        "label": "Medium (~39M Parameter)",
        "description": "Schnelles Basis-Modell für 5.000–30.000 MIDIs (gut für erste volle Epochen).",
        "n_layer": 12,
        "n_head": 8,
        "d_model": 512,
        "dropout": 0.10,
    },
    "large": {
        "label": "Large (~114M Parameter)",
        "description": "Empfohlen für SymphonyNet + Library (60k+ MIDIs) auf RTX 5090 — starke Langzeit-Struktur!",
        "n_layer": 16,
        "n_head": 12,
        "d_model": 768,
        "dropout": 0.08,
    },
    "xl": {
        "label": "XL (~254M Parameter)",
        "description": "Maximale Orchester-Kapazität für mehrtägige Runs auf RTX 5090 (mit Auto-Checkpointing).",
        "n_layer": 20,
        "n_head": 16,
        "d_model": 1024,
        "dropout": 0.05,
    },
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True)
        x_norm = x * torch.rsqrt(norm + self.eps).type_as(x)
        return x_norm * self.weight


def _build_rope_cache(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    positions = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(positions, inv_freq)  # (seq_len, head_dim // 2)
    cos = freqs.cos()[None, None, :, :]       # (1, 1, seq_len, head_dim // 2)
    sin = freqs.sin()[None, None, :, :]
    return cos, sin


def _apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos_offset: int = 0,
) -> torch.Tensor:
    # x: (B, n_head, T, head_dim)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    t = x.size(2)
    cos_t = cos[:, :, pos_offset : pos_offset + t, :].type_as(x)
    sin_t = sin[:, :, pos_offset : pos_offset + t, :].type_as(x)
    out_even = x_even * cos_t - x_odd * sin_t
    out_odd = x_even * sin_t + x_odd * cos_t
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0, "d_model muss durch n_head teilbar sein."
        self.n_head = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.dropout = cfg.dropout

        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, d_model = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(d_model, dim=-1)

        q = q.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin, pos_offset=pos_offset)
        k = _apply_rope(k, cos, sin, pos_offset=pos_offset)

        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)
            is_causal = seq_len > 1
        else:
            is_causal = True

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.resid_drop(self.proj(attn_out)), (k, v)


class SwiGLUFeedForward(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hidden = int(round((8 * cfg.d_model) / 3))
        hidden = ((hidden + 63) // 64) * 64  # GPU-freundliches Vielfaches von 64
        self.w_gate_up = nn.Linear(cfg.d_model, 2 * hidden, bias=False)
        self.w_down = nn.Linear(hidden, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.drop(self.w_down(F.silu(gate) * up))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLUFeedForward(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attn_y, new_kv = self.attn(self.norm1(x), cos, sin, kv_cache=kv_cache, pos_offset=pos_offset)
        x = x + attn_y
        x = x + self.mlp(self.norm2(x))
        return x, new_kv


class MidiTransformer(nn.Module):
    """Autoregressiver Musik-Transformer (sagt jeweils das nächste musikalische Token vorher)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.gradient_checkpointing: bool = False
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_token_id)
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.norm_out = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # Weight Tying: Eingangs- und Ausgangs-Embeddings teilen sich die Gewichte
        self.lm_head.weight = self.tok_emb.weight

        self._rope_cos: torch.Tensor | None = None
        self._rope_sin: torch.Tensor | None = None
        self._rope_seq_len: int = 0

        self.apply(self._init_weights)
        # Residual-Projektionen leicht herunterskalieren für ruhigen Trainingsstart
        scale = 1.0 / math.sqrt(2.0 * cfg.n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.proj.weight, mean=0.0, std=0.02 * scale)
            nn.init.normal_(block.mlp.w_down.weight, mean=0.0, std=0.02 * scale)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.gradient_checkpointing = bool(enabled)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._rope_cos is None
            or self._rope_sin is None
            or self._rope_seq_len < seq_len
            or self._rope_cos.device != device
        ):
            target_len = max(seq_len, self.cfg.context_len)
            self._rope_cos, self._rope_sin = _build_rope_cache(
                target_len,
                self.cfg.d_model // self.cfg.n_head,
                device,
            )
            self._rope_seq_len = target_len
        return self._rope_cos, self._rope_sin

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @staticmethod
    def _run_block_only_x(
        block: TransformerBlock,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        out, _ = block(x, cos, sin)
        return out

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len = input_ids.shape
        x = self.emb_drop(self.tok_emb(input_ids))
        cos, sin = self._get_rope(seq_len, input_ids.device)
        if self.gradient_checkpointing and self.training:
            for block in self.blocks:
                x = torch_checkpoint(
                    self._run_block_only_x,
                    block,
                    x,
                    cos,
                    sin,
                    use_reentrant=False,
                )
        else:
            for block in self.blocks:
                x, _ = block(x, cos, sin)
        x = self.norm_out(x)
        logits = self.lm_head(x)

        loss: torch.Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=self.cfg.pad_token_id,
            )
        return logits, loss

    def forward_cached(
        self,
        input_ids: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Schneller Inferenz-Durchlauf mit KV-Cache (für blitzschnelles Generieren)."""
        pos_offset = kv_caches[0][0].size(2) if kv_caches else 0
        seq_len = input_ids.size(1)
        x = self.tok_emb(input_ids)
        cos, sin = self._get_rope(pos_offset + seq_len, input_ids.device)
        next_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, block in enumerate(self.blocks):
            past = kv_caches[idx] if kv_caches is not None else None
            x, new_kv = block(x, cos, sin, kv_cache=past, pos_offset=pos_offset)
            next_caches.append(new_kv)
        logits = self.lm_head(self.norm_out(x))
        return logits, next_caches
