from __future__ import annotations

import io
import os

import numpy as np
from PIL import Image


def slanted_long_object(image: bytes | str | os.PathLike[str]) -> bool:
    try:
        source = io.BytesIO(image) if isinstance(image, (bytes, bytearray, memoryview)) else image
        with Image.open(source) as opened:
            rgb = np.asarray(opened.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR))
        border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
        mask = ((rgb.astype(np.float64) - np.median(border, axis=0)) ** 2).sum(axis=2) > 1600.0
        ys, xs = np.nonzero(mask)
        n = int(xs.size)
        if n < 300:
            return False
        x, y = xs.astype(np.int64), (511 - ys).astype(np.int64)
        sx, sy = int(x.sum()), int(y.sum())
        a = n * int((x * x).sum()) - sx * sx
        c = n * int((y * y).sum()) - sy * sy
        b = n * int((x * y).sum()) - sx * sy
        d2 = (a - c) ** 2 + 4 * b * b
        return bool(25 * d2 >= 9 * (a + c) ** 2 and 100000 * (a - c) ** 2 <= 58682 * d2)
    except Exception:
        return False
