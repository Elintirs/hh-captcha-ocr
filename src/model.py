"""Крошечная CRNN для капчи hh: CNN -> BiLSTM -> CTC.

Один файл без зависимостей от train-кода, чтобы его же импортировал экспорт.
"""

from __future__ import annotations

import torch
from torch import nn

CHARSET = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя "
BLANK = len(CHARSET)  # 34
NUM_CLASSES = len(CHARSET) + 1
IMG_H, IMG_W = 64, 256


class CRNN(nn.Module):
    def __init__(self, hidden: int = 192, layers: int = 2, dropout: float = 0.1):
        super().__init__()

        def block(cin, cout, pool):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(pool),
            )

        self.cnn = nn.Sequential(
            block(1, 32, (2, 2)),  # 64x256 -> 32x128
            block(32, 64, (2, 2)),  # -> 16x64
            block(64, 128, (2, 1)),  # -> 8x64
            block(128, 256, (2, 1)),  # -> 4x64
        )
        self.rnn = nn.LSTM(
            256 * 4,
            hidden,
            num_layers=layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden * 2, NUM_CLASSES)

    def forward(self, x):
        # x: (B, 1, H, W) float32, нормализовано
        f = self.cnn(x)  # (B, 256, 4, 64)
        b, c, h, w = f.shape
        f = f.permute(0, 3, 1, 2).reshape(b, w, c * h)  # (B, 64, 1024)
        f, _ = self.rnn(f)
        return self.head(f)  # (B, 64, NUM_CLASSES)


def ctc_greedy(logits: torch.Tensor) -> list[str]:
    idx = logits.argmax(-1)
    out = []
    for row in idx:
        prev, chars = None, []
        for i in row.tolist():
            if i != prev and i != BLANK:
                chars.append(CHARSET[i])
            prev = i
        out.append("".join(chars))
    return out


def load_image(path_or_bytes, resize=(IMG_W, IMG_H)) -> torch.Tensor:
    import io

    from PIL import Image

    im = Image.open(
        io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, bytes) else path_or_bytes
    ).convert("L")
    import numpy as np

    a = np.asarray(im.resize(resize, Image.BILINEAR), dtype=np.float32) / 255.0
    a = (a - 0.5) / 0.5
    return torch.from_numpy(a)[None, None]
