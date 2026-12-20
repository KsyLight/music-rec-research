import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class SeqDataset(Dataset):
    """Sliding-window sequence dataset for next-item sequential training."""

    def __init__(self, sequences: Sequence[np.ndarray], max_len: int = 100, window_step: int = 50) -> None:
        self.samples: List[np.ndarray] = []
        for seq in sequences:
            if len(seq) < 2:
                continue
            if len(seq) <= max_len + 1:
                self.samples.append(seq)
            else:
                for start in range(0, len(seq) - max_len, window_step):
                    self.samples.append(seq[start : start + max_len + 1])
                self.samples.append(seq[-(max_len + 1) :])
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        seq = self.samples[idx]
        inp = seq[:-1][-self.max_len :]
        tgt = seq[1:][-self.max_len :]
        pad_len = self.max_len - len(inp)
        x = np.zeros(self.max_len, dtype=np.int64)
        y = np.zeros(self.max_len, dtype=np.int64)
        x[pad_len:] = inp
        y[pad_len:] = tgt
        return torch.from_numpy(x), torch.from_numpy(y)


class SASRec(nn.Module):
    """Self-Attentive Sequential Recommendation (Transformer encoder with causal mask)."""

    def __init__(
        self,
        n_items: int,
        max_len: int = 100,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.n_items = n_items
        self.max_len = max_len
        self.item_emb = nn.Embedding(n_items + 1, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.emb_drop = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.item_emb.weight, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = x.shape
        pos = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(bsz, seq_len)
        h = self.emb_drop(self.item_emb(x) + self.pos_emb(pos))
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        pad_mask = x == 0
        h = self.encoder(h, mask=causal_mask, src_key_padding_mask=pad_mask)
        return self.final_norm(h)


def build_chronological_sequences(df: pd.DataFrame, max_events_per_user: int = 1500) -> Dict[str, np.ndarray]:
    """Build per-user chronological track_idx arrays collapsing immediate consecutive repeats."""
    ordered = df.sort_values(["user_id", "timestamp_utc"])
    seqs: Dict[str, np.ndarray] = {}
    for uid, grp in ordered.groupby("user_id", sort=False):
        arr = grp["track_idx"].to_numpy(dtype=np.int64)
        if len(arr) > 1:
            keep = np.concatenate([[True], arr[1:] != arr[:-1]])
            arr = arr[keep]
        seqs[uid] = arr[-max_events_per_user:]
    return seqs


def train_sasrec(
    seqs_dict: Dict[str, np.ndarray],
    n_items: int,
    device: str = "cuda",
    max_len: int = 100,
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 2,
    epochs: int = 18,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    dropout: float = 0.3,
    weight_decay: float = 1e-3,
    label_smoothing: float = 0.05,
    chunk_size: int = 2048,
) -> Tuple[SASRec, List[float], float]:
    """Train SASRec with exact full-catalog Cross-Entropy (chunked for low VRAM usage)."""
    ds = SeqDataset(list(seqs_dict.values()), max_len=max_len, window_step=50)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=2 if device == "cuda" else 0,
        pin_memory=(device == "cuda"),
    )

    model = SASRec(
        n_items=n_items,
        max_len=max_len,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    losses: List[float] = []
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            mask = y > 0

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                h = model.encode(x)
                h_valid = h[mask]
                pos_ids = y[mask] - 1  # 0-based index into item_emb.weight[1:]
                item_w = model.item_emb.weight[1:]

                # Chunked full-catalog softmax avoids OOM while giving exact full-softmax gradients
                n_tok = h_valid.size(0)
                total_loss = h_valid.new_zeros(())
                for start in range(0, n_tok, chunk_size):
                    h_c = h_valid[start : start + chunk_size]
                    t_c = pos_ids[start : start + chunk_size]
                    logits_c = torch.matmul(h_c, item_w.t())
                    total_loss = total_loss + F.cross_entropy(
                        logits_c, t_c, reduction="sum", label_smoothing=label_smoothing
                    )
                loss = total_loss / max(n_tok, 1)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        losses.append(ep_loss / max(n_batches, 1))

    return model, losses, time.perf_counter() - t0


@torch.no_grad()
def sasrec_score_users(
    model: SASRec,
    user_seqs: Dict[str, np.ndarray],
    seen_map: Dict[str, set],
    device: str = "cuda",
    pools_map: Optional[Dict[str, List[int]]] = None,
    top_k: int = 30,
    max_len: int = 100,
) -> Tuple[Dict[str, List[int]], Dict[str, List[int]], Dict[str, Dict[int, float]], List[float]]:
    model.eval()
    item_weights = model.item_emb.weight[1:].detach()
    full_recs: Dict[str, List[int]] = {}
    pool_recs: Dict[str, List[int]] = {}
    pool_scores: Dict[str, Dict[int, float]] = {}
    latencies_ms: List[float] = []

    for uid, seq in user_seqs.items():
        ts = time.perf_counter()
        inp = np.zeros(max_len, dtype=np.int64)
        tail = seq[-max_len:]
        if len(tail) > 0:
            inp[-len(tail) :] = tail
        x = torch.from_numpy(inp).unsqueeze(0).to(device)
        h = model.encode(x)[0, -1]
        scores = torch.matmul(item_weights, h).float().cpu().numpy()

        seen = seen_map.get(uid, set())
        if seen:
            seen_idx = np.asarray(list(seen), dtype=np.int32) - 1
            scores[seen_idx] = -np.inf

        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        full_recs[uid] = [int(i + 1) for i in top_idx]

        if pools_map is not None and uid in pools_map:
            pool = pools_map[uid]
            p_scores = {int(t): float(scores[int(t) - 1]) for t in pool}
            pool_scores[uid] = p_scores
            pool_recs[uid] = sorted(pool, key=lambda t: -p_scores[int(t)])

        latencies_ms.append((time.perf_counter() - ts) * 1000.0)

    return full_recs, pool_recs, pool_scores, latencies_ms
