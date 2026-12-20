"""Random pilot classifiers. No checkpoint I/O, fitting or test access."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from training.temporal_features import WIDTH
from tools.p5_metadata import PILOT

KINDS = ("center", "pooled", "gru", "lstm", "tcn")
PLAN = dict(seeds=(42, 17, 73), batch_size=32, workers=0, precision="fp32",
            optimizer="AdamW", lr=.001, weight_decay=.0001, clip_norm=1.,
            epochs=40, patience=7, selection="val_macro_f1", loss="cross_entropy")


def shuffle_rows(x, padding, generator):
    """Shuffle complete observations including presence bits, preserving padding."""
    result = x.clone()
    for out, row, pad in zip(result, x, padding):
        valid = row[~pad]
        out[~pad] = valid[torch.randperm(len(valid), generator=generator)]
    return result


class PilotModel(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        self.project = nn.Sequential(nn.Linear(WIDTH, 64), nn.ReLU())
        if kind in ("gru", "lstm"):
            self.rnn = (nn.GRU if kind == "gru" else nn.LSTM)(64, 64, batch_first=True)
        if kind == "tcn":
            self.blocks = nn.ModuleList(nn.Conv1d(64, 64, 3, padding=d, dilation=d)
                                        for d in (1, 2, 4, 8, 16, 32))
        self.head = nn.Sequential(nn.Dropout(.2), nn.Linear(64, len(PILOT)))

    def forward(self, x, padding):
        """Return logits and mandatory rejection mask. True means abstain."""
        if padding.dtype != torch.bool or padding.shape != x.shape[:2] or x.ndim != 3:
            raise ValueError("Expected B,T,F and boolean B,T")
        lengths = (~padding).sum(1)
        if (lengths == 0).any() or (padding[:, :-1] & ~padding[:, 1:]).any():
            raise ValueError("Expected nonempty right-padded sequences")
        hands = x[..., 148:150].bool().any(-1) & ~padding
        reject = ~hands.any(1)
        if self.kind == "center":
            idx = torch.arange(len(x), device=x.device), lengths // 2
            return self.head(self.project(x[idx])), ~hands[idx]
        h = self.project(x.masked_fill(padding[..., None], 0)).masked_fill(padding[..., None], 0)
        if self.kind in ("gru", "lstm"):
            _, state = self.rnn(pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False))
            out = (state[0] if self.kind == "lstm" else state)[-1]
        else:
            if self.kind == "tcn":
                for conv in self.blocks:
                    h = (h + conv(h.transpose(1, 2)).transpose(1, 2).relu()).masked_fill(padding[..., None], 0)
            out = h.sum(1) / lengths[:, None]
        return self.head(out), reject


def validation_metrics(target, predicted):
    """Class IDs in PILOT order. -1 denotes a rejection including QC."""
    n = len(PILOT)
    matrix = torch.zeros(n, n + 1, dtype=torch.long)
    for y, p in zip(target, predicted, strict=True):
        if not (0 <= y < n and -1 <= p < n):
            raise ValueError("Invalid class")
        matrix[y, p] += 1
    support = matrix.sum(1)
    if not support.all():
        raise ValueError("Missing validation class")
    tp = matrix.diagonal()
    return dict(confusion=matrix.tolist(), recall=(tp/support).tolist(),
                coverage=float(matrix[:, :-1].sum()/support.sum()),
                macro_f1=float((2*tp/(support+matrix[:, :-1].sum(0))).mean()))
