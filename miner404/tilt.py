from __future__ import annotations

import io
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from PIL import Image, ImageFilter
from witness_client import ExchangePending, RenderOptions, RenderRejected, RenderUnavailable, WitnessError

from .photo import slanted_long_object

WORK = 256
BAND = 12
FRAME = 128
FIT_SIDE = 120
PHOTO_FIT = True
FIXED_PITCH = 15
ELEVATIONS = (0, 10, 20, 30, 40)
PITCH = {10: 8, 20: 15, 30: 22, 40: 22}
MIN_ELEVATION = 10
FIT_MIN = Fraction(1, 2)
GAIN_MIN = Fraction(3, 100)
LOW = Fraction(65, 100)
LOW_STRICT = False
AREA_CAP = Fraction(6, 5)
MASK_MIN_AREA = Fraction(2, 100)
MASK_MAX_BORDER = Fraction(5, 100)
MASK_MIN_CONTRAST = Fraction(9, 10)
OBJECT_LEVEL = 250
MAX_PHOTO_PIXELS = 4096 * 4096
SECOND_CHANCE = True
SC_SHARE = Fraction(18, 100)
SC_STEP_BITS = 16
SC_MIN_PIXELS = 30
SC_MIN_ELEVATION = 10
SC_FIT_MIN = Fraction(1, 2)
SC_GAIN_MIN = Fraction(3, 100)
SC_THIN = Fraction(1, 4)
SC_MIN_BELOW = Fraction(3, 5)
LOOSE_FIT = True
LOOSE_GAIN_MIN = Fraction(1, 100)
LOOSE_AREA_CAP = Fraction(5, 4)
LOOSE_THIN = Fraction(1, 4)
UNPITCHED_AFTER_FIT = ("kept: rule does not fire", "kept: long thin (photo slant)", "kept: not low",
                       "kept: long thin (width:depth)", "kept: empty front view", "kept: area cap", "kept: edge-on")
LEVEL_LONG = None
LEVEL_TALLER = None
FALLBACK = True
FB_LOW = Fraction(13, 20)
FB_SIDE = 512
FB_MIN_SIDE = 64
FB_BAND = 12
FB_ROUNDS = 4
FB_KEEP_FLOOR = 4.0
FB_KEEP_TIMES = 3.0
FB_NEAR_FLOOR = 5.0
FB_NEAR_TIMES = 5.0
FB_SHADE_FLOOR = 0.35
FB_SHADE_TINT = 8.0
FB_BLUR = 0.8
FB_EDGE_FLOOR = 3.0
FB_EDGE_TIMES = 4.0
FB_WALL = 2.5
FB_PART = 25
FB_RIM = 6
FB_MAX_RIM = 0.15
FB_MIN_PIXELS = 400
FB_SHARE = 0.18
FB_FRAME_MIN = 30
FB_DARK = 0.5
FB_DIGITS = 4
FB_FIT_MIN = 0.5
FB_GAIN_MIN = 0.03
FB_PROBE = RenderOptions(thetas=(0.0,), phis=(0.0,), img_size=WORK, gap=0, bg_color="ffffff", lighting="neutral")
FB_SKIP = ("kept: no bake line", "kept: level photo")

FIT_WHITE = RenderOptions(thetas=(0.0,) * len(ELEVATIONS), phis=tuple(-float(e) for e in ELEVATIONS), img_size=WORK,
                          gap=0, bg_color="ffffff", lighting="neutral")
FIT_BLACK = RenderOptions(thetas=(0.0,) * len(ELEVATIONS), phis=tuple(-float(e) for e in ELEVATIONS), img_size=WORK,
                          gap=0, bg_color="000000", lighting="neutral")
SIZE_WHITE = RenderOptions(thetas=(0.0, 90.0), phis=(0.0, 0.0), img_size=WORK, cam_radius=80.0, cam_fov_deg=0.93, gap=0,
                           bg_color="ffffff", lighting="neutral")
SIZE_BLACK = RenderOptions(thetas=(0.0, 90.0), phis=(0.0, 0.0), img_size=WORK, cam_radius=80.0, cam_fov_deg=0.93, gap=0,
                           bg_color="000000", lighting="neutral")
ANCHOR = "  __bake404(THREE, root);\n"
GENERATE = "\nexport default function generate(THREE) {\n"
PASS_THROUGH = (RenderUnavailable, WitnessError, ExchangePending)


def pitch_statement(degrees: int) -> str:
    return f"  root.rotation.set({degrees} * Math.PI / 180, 0, 0);\n"


def pitched_source(source: str, degrees: int) -> str | None:
    head = source.rfind(GENERATE)
    if head < 0:
        return None
    tail = source[head:]
    if tail.count(ANCHOR) != 1:
        return None
    at = head + tail.index(ANCHOR)
    return source[:at] + pitch_statement(degrees) + source[at:]


def _median2(values: np.ndarray) -> int:
    v = np.sort(values.astype(np.int64), kind="stable")
    n = int(v.size)
    return int(v[(n - 1) // 2]) + int(v[n // 2])


def _dilate(m: np.ndarray) -> np.ndarray:
    d = m.copy()
    d[1:, :] |= m[:-1, :]
    d[:-1, :] |= m[1:, :]
    d[:, 1:] |= m[:, :-1]
    d[:, :-1] |= m[:, 1:]
    return d


def _erode(m: np.ndarray) -> np.ndarray:
    e = m.copy()
    e[1:, :] &= m[:-1, :]
    e[:-1, :] &= m[1:, :]
    e[:, 1:] &= m[:, :-1]
    e[:, :-1] &= m[:, 1:]
    e[0, :] = e[-1, :] = False
    e[:, 0] = e[:, -1] = False
    return e


def _ring(shape: tuple[int, int]) -> np.ndarray:
    r = np.zeros(shape, bool)
    r[0, :] = r[-1, :] = True
    r[:, 0] = r[:, -1] = True
    return r


def _from_border(passable: np.ndarray) -> np.ndarray:
    reach = passable & _ring(passable.shape)
    for _ in range(passable.size + 1):
        grown = _dilate(reach) & passable
        if np.array_equal(grown, reach):
            return reach
        reach = grown
    raise RuntimeError("flood fill did not settle")


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    return mask | ~_from_border(~mask)


def _component_sizes(mask: np.ndarray) -> tuple[np.ndarray, list[int]]:
    h, w = mask.shape
    flat = mask.ravel().tolist()
    labels = [0] * (h * w)
    sizes = [0]
    for start in range(h * w):
        if not flat[start] or labels[start]:
            continue
        current = len(sizes)
        labels[start] = current
        stack = [start]
        count = 0
        while stack:
            at = stack.pop()
            count += 1
            y, x = divmod(at, w)
            for nb, ok in ((at - w, y > 0), (at + w, y < h - 1), (at - 1, x > 0), (at + 1, x < w - 1)):
                if ok and flat[nb] and not labels[nb]:
                    labels[nb] = current
                    stack.append(nb)
        sizes.append(count)
    return np.asarray(labels, np.int64).reshape(h, w), sizes


def _area_axis(values: np.ndarray, out: int, axis: int) -> np.ndarray:
    v = np.moveaxis(values.astype(np.int64), axis, 0)
    size = v.shape[0]
    if size % out == 0:
        res = v.reshape(out, size // out, *v.shape[1:]).sum(axis=1) * out
    else:
        csum = np.concatenate([np.zeros((1, *v.shape[1:]), np.int64), np.cumsum(v, axis=0)], axis=0)
        padded = np.concatenate([v, np.zeros((1, *v.shape[1:]), np.int64)], axis=0)
        edges = np.arange(out + 1, dtype=np.int64) * size
        whole, part = edges // out, edges % out
        prefix = csum[whole] * out + part.reshape(-1, *([1] * (v.ndim - 1))) * padded[whole]
        res = prefix[1:] - prefix[:-1]
    return np.moveaxis(res, 0, axis)


def _resize_rgb(rgb: np.ndarray, side: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    out = np.empty((side, side, 3), np.int64)
    for c in range(3):
        summed = _area_axis(_area_axis(rgb[..., c], side, 0), side, 1)
        out[..., c] = (2 * summed + h * w) // (2 * h * w)
    return out


def _resize_mask(mask: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    h, w = mask.shape
    covered = _area_axis(_area_axis(mask.astype(np.int64), out_h, 0), out_w, 1)
    return 2 * covered >= h * w


def _lum1000(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.int64)
    return 299 * rgb[..., 0] + 587 * rgb[..., 1] + 114 * rgb[..., 2]


@dataclass
class PhotoMask:
    ok: bool
    reason: str
    mask: np.ndarray | None = None
    lum: np.ndarray | None = None
    diag: dict = field(default_factory=dict)


def _design(ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    u = 2 * xs.astype(np.int64) - (WORK - 1)
    v = 2 * ys.astype(np.int64) - (WORK - 1)
    return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], axis=1)


def _solve(normal: list[list[int]], rights: list[list[int]]) -> list[list[Fraction]] | None:
    n = len(normal)
    rows = [[Fraction(x) for x in normal[i]] + [Fraction(r[i]) for r in rights] for i in range(n)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if rows[r][col] != 0), None)
        if pivot is None:
            return None
        rows[col], rows[pivot] = rows[pivot], rows[col]
        p = rows[col][col]
        for r in range(n):
            if r != col and rows[r][col] != 0:
                f = rows[r][col] / p
                rows[r] = [a - f * b for a, b in zip(rows[r], rows[col], strict=True)]
    return [[rows[i][n + k] / rows[i][i] for i in range(n)] for k in range(len(rights))]


FP = 32
DESIGN_MAX = (1, WORK - 1, WORK - 1, (WORK - 1) ** 2, (WORK - 1) ** 2, (WORK - 1) ** 2)


def _background(design: np.ndarray, values: np.ndarray) -> list[np.ndarray] | None:
    normal = [[int(x) for x in row] for row in (design.T @ design)]
    rights = [[int(x) for x in design.T @ values[:, c]] for c in range(values.shape[1])]
    solved = _solve(normal, rights)
    if solved is None:
        return None
    out = []
    for coefs in solved:
        fixed = [math.floor(c * (1 << FP) + Fraction(1, 2)) for c in coefs]
        if any(abs(f) * m > (1 << 59) for f, m in zip(fixed, DESIGN_MAX, strict=True)):
            return None
        out.append(np.asarray(fixed, np.int64))
    return out


def _residual16(design: np.ndarray, values: np.ndarray, coefs: list[np.ndarray]) -> np.ndarray:
    worst = None
    for c, coef in enumerate(coefs):
        diff = np.abs((values[:, c].astype(np.int64) << FP) - design @ coef) >> (FP - 16)
        worst = diff if worst is None else np.maximum(worst, diff)
    return worst


def photo_mask(image: bytes) -> PhotoMask:
    with Image.open(io.BytesIO(image)) as opened:
        if opened.width * opened.height > MAX_PHOTO_PIXELS or min(opened.size) < WORK // 4:
            return PhotoMask(False, "photo size")
        full = np.asarray(opened.convert("RGB"))
    rgb = _resize_rgb(full, WORK)
    h, w = rgb.shape[:2]
    band = np.zeros((h, w), bool)
    band[:BAND, :] = band[-BAND:, :] = True
    band[:, :BAND] = band[:, -BAND:] = True
    ys, xs = np.nonzero(band)
    design = _design(ys, xs)
    values = rgb[ys, xs, :]
    keep = np.ones(len(ys), bool)
    coefs = None
    for _ in range(4):
        coefs = _background(design[keep], values[keep])
        if coefs is None:
            return PhotoMask(False, "background fit failed")
        res = _residual16(design, values, coefs)
        med2 = _median2(res[keep])
        new_keep = 10000 * res <= max(22239 * med2, 60000 << 16)
        if 10 * int(new_keep.sum()) < 3 * len(keep) or np.array_equal(new_keep, keep):
            break
        keep = new_keep
    yy, xx = np.mgrid[0:h, 0:w]
    full_design = _design(yy.ravel(), xx.ravel())
    resid = _residual16(full_design, rgb.reshape(-1, 3), coefs).reshape(h, w)
    lum = _lum1000(rgb)
    p = np.pad(lum, 1, mode="edge")
    box = sum(p[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3))
    q = np.pad(box, 1, mode="edge")
    gx = (q[0:h, 2:] + 2 * q[1:h + 1, 2:] + q[2:, 2:]) - (q[0:h, :w] + 2 * q[1:h + 1, :w] + q[2:, :w])
    gy = (q[2:, 0:w] + 2 * q[2:, 1:w + 1] + q[2:, 2:]) - (q[:h, 0:w] + 2 * q[:h, 1:w + 1] + q[:h, 2:])
    g2 = gx * gx + gy * gy
    band_resid = resid[band][keep]
    tr2 = min(max(4 * _median2(band_resid) + (16 << 16), 28 << 16), 100 << 16)
    root = np.asarray([math.isqrt(int(v)) for v in g2[band].tolist()], np.int64)
    tg2 = min(max(5 * _median2(root) + 20 * 72000, 32 * 72000), 120 * 72000)
    passable = (2 * resid < tr2) & (4 * g2 < tg2 * tg2)
    foreground = ~_from_border(passable)
    foreground = _dilate(_erode(foreground))
    labels, sizes = _component_sizes(foreground)
    diag = {"t_resid": Fraction(tr2, 2 << 16), "t_grad": Fraction(tg2, 2 * 72000), "band_inliers": Fraction(int(keep.sum()), len(keep))}
    if len(sizes) <= 1:
        return PhotoMask(False, "empty mask", diag=diag)
    big = max(sizes[1:])
    kept = [i for i in range(1, len(sizes)) if 5 * sizes[i] >= big]
    mask = _fill_holes(np.isin(labels, kept))
    count = int(mask.sum())
    ring = _ring(mask.shape)
    on_border = int(mask[ring].sum())
    strong = int((mask & (8 * resid >= tr2)).sum())
    area = Fraction(count, mask.size)
    border = Fraction(on_border, int(ring.sum()))
    contrast = Fraction(strong, count) if count else Fraction(0)
    diag.update(area=area, border=border, contrast=contrast, parts=len(kept))
    if border > Fraction(15, 100):
        return PhotoMask(False, "mask touches the border", mask, lum, diag)
    if area < Fraction(5, 1000) or area > Fraction(95, 100):
        return PhotoMask(False, "mask size", mask, lum, diag)
    if area < MASK_MIN_AREA:
        return PhotoMask(False, "gate: small mask", mask, lum, diag)
    if border > MASK_MAX_BORDER:
        return PhotoMask(False, "gate: border contact", mask, lum, diag)
    if contrast < MASK_MIN_CONTRAST:
        return PhotoMask(False, "gate: low contrast", mask, lum, diag)
    return PhotoMask(True, "ok", mask, lum, diag)


def tiles(png: bytes, count: int, size: int, gap: int) -> list[np.ndarray]:
    with Image.open(io.BytesIO(png)) as opened:
        sheet = np.asarray(opened.convert("RGB"))
    cols = math.isqrt(count - 1) + 1 if count > 1 else 1
    rows = -(-count // cols)
    if sheet.shape[:2] != (rows * size + (rows - 1) * gap, cols * size + (cols - 1) * gap):
        raise ValueError("unexpected grid size")
    return [sheet[(i // cols) * (size + gap):(i // cols) * (size + gap) + size,
                  (i % cols) * (size + gap):(i % cols) * (size + gap) + size] for i in range(count)]


def coverage(white: np.ndarray, black: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    wv, bv = white.astype(np.int64), black.astype(np.int64)
    a765 = np.clip(765 - (wv - bv).sum(axis=2), 0, 765)
    mask = _fill_holes(2 * a765 >= 765)
    safe = np.maximum(a765, 1)
    colour = np.minimum((bv * (765 << 8)) // safe[..., None], 255 << 8)
    lum = np.where(a765 > 0, _lum1000(colour), 0)
    return mask, lum


def normalise(mask: np.ndarray, lum: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    crop = mask[y0:y1, x0:x1]
    med2 = _median2(lum[mask])
    dark = crop & (2 * lum[y0:y1, x0:x1] < med2)
    hh, ww = crop.shape
    long = max(hh, ww)
    nh = max(1, (2 * hh * FIT_SIDE + long) // (2 * long))
    nw = max(1, (2 * ww * FIT_SIDE + long) // (2 * long))
    sil_small = _resize_mask(crop, nh, nw)
    dark_small = _resize_mask(dark, nh, nw) & sil_small
    sil = np.zeros((FRAME, FRAME), bool)
    drk = np.zeros((FRAME, FRAME), bool)
    oy, ox = (FRAME - nh) // 2, (FRAME - nw) // 2
    sil[oy:oy + nh, ox:ox + nw] = sil_small
    drk[oy:oy + nh, ox:ox + nw] = dark_small
    return sil, drk


def _iou(a: np.ndarray, b: np.ndarray) -> Fraction:
    union = int(np.logical_or(a, b).sum())
    return Fraction(int(np.logical_and(a, b).sum()), union) if union else Fraction(0)


def score(photo: tuple[np.ndarray, np.ndarray], view: tuple[np.ndarray, np.ndarray]) -> Fraction:
    return _iou(photo[0], view[0]) + _iou(photo[1], view[1]) / 2


def best_elevation(scores: dict[int, Fraction]) -> tuple[int, Fraction, Fraction, bool]:
    best = max(scores, key=lambda e: (scores[e], -e))
    fit, gain = scores[best], scores[best] - scores[0]
    fires = (best >= MIN_ELEVATION and best in PITCH and (FIT_MIN is None or fit >= FIT_MIN)
             and (GAIN_MIN is None or gain >= GAIN_MIN))
    return best, fit, gain, bool(fires)


def size_ratio(front: np.ndarray, side: np.ndarray) -> Fraction | None:
    extents = []
    for m in (front, side):
        ys, xs = np.nonzero(m)
        if ys.size == 0:
            return None
        extents.append((int(ys.max() - ys.min()) + 1, int(xs.max() - xs.min()) + 1))
    height = max(extents[0][0], extents[1][0])
    return Fraction(height, max(extents[0][1], extents[1][1]))


def front_areas(png: bytes, count: int, size: int, gap: int) -> list[int]:
    return [int((view < OBJECT_LEVEL).any(axis=2).sum()) for view in tiles(png, count, size, gap)]


def centred(mask: np.ndarray, lum: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    ys, xs = np.nonzero(mask)
    n = int(ys.size)
    if n < SC_MIN_PIXELS:
        return None
    step = math.isqrt((n * SC_SHARE.denominator << (2 * SC_STEP_BITS)) // (SC_SHARE.numerator * FRAME * FRAME))
    unit = n << (SC_STEP_BITS + 1)

    def nearest(total: int, size: int) -> tuple[np.ndarray, np.ndarray]:
        at = np.asarray([((total << (SC_STEP_BITS + 1)) + (n << SC_STEP_BITS) + n * (2 * k + 1 - FRAME) * step) // unit
                         for k in range(FRAME)], np.int64)
        return np.clip(at, 0, size - 1), (at >= 0) & (at < size)

    rows, rows_in = nearest(int(ys.astype(np.int64).sum()), mask.shape[0])
    cols, cols_in = nearest(int(xs.astype(np.int64).sum()), mask.shape[1])
    dark = mask & (2 * lum < _median2(lum[mask]))
    sil = mask[np.ix_(rows, cols)] & rows_in[:, None] & cols_in[None, :]
    return sil, dark[np.ix_(rows, cols)] & sil


def second_chance(target: tuple[np.ndarray, np.ndarray],
                  views: dict[int, tuple[np.ndarray, np.ndarray]]) -> tuple[int, Fraction, Fraction, bool, dict, dict]:
    scores = {e: score(target, view) for e, view in views.items()}
    fits = {e: _iou(target[0], view[0]) for e, view in views.items()}
    best = max(scores, key=lambda e: (scores[e], -e))
    fit, gain = fits[best], scores[best] - scores[0]
    fires = best >= SC_MIN_ELEVATION and best in PITCH and fit >= SC_FIT_MIN and gain >= SC_GAIN_MIN
    return best, fit, gain, bool(fires), scores, fits


def thin_ratio(front: np.ndarray, side: np.ndarray) -> Fraction | None:
    widths = []
    for m in (front, side):
        xs = np.nonzero(m.any(axis=0))[0]
        if xs.size == 0:
            return None
        widths.append(int(xs.max() - xs.min()) + 1)
    return Fraction(min(widths), max(widths))


Render = Callable[[str, RenderOptions], bytes]


def pitch(render: Render, image: bytes, source: str, front: bytes, front_options: RenderOptions,
          info: dict | None = None) -> str:
    info = {} if info is None else info
    try:
        return _with_fallback(render, image, source, front, front_options, info)
    except PASS_THROUGH:
        raise
    except RenderRejected as rejection:
        info["outcome"] = "kept: render rejected"
        info["rejection"] = str(rejection)[:300]
        return source
    except Exception as error:
        info["outcome"] = f"kept: {type(error).__name__}"
        info["error"] = str(error)[:300]
        return source


def _second(photo: PhotoMask, covered: dict[int, tuple[np.ndarray, np.ndarray]], info: dict) -> int | None:
    target = centred(photo.mask, photo.lum)
    frames = {}
    for elevation, (mask, lum) in covered.items():
        frame = centred(mask, lum)
        if frame is not None:
            frames[elevation] = frame
    if target is None or 0 not in frames:
        info["second"] = {"fires": False, "frames": sorted(frames), "photo_frame": target is not None}
        return None
    best, fit, gain, fires, scores, fits = second_chance(target, frames)
    info["second"] = {"best": best, "fit": fit, "gain": gain, "fires": fires, "scores": scores, "fits": fits}
    return best if fires else None


def _pitch(render: Render, image: bytes, source: str, front: bytes, front_options: RenderOptions, info: dict) -> str:
    info["renders"] = 0
    if pitched_source(source, 8) is None:
        info["outcome"] = "kept: no bake line"
        return source
    second = False
    if PHOTO_FIT:
        photo = photo_mask(image)
        info["photo"] = {"ok": photo.ok, "reason": photo.reason, **photo.diag}
        if not photo.ok:
            info["outcome"] = "kept: photo mask " + photo.reason
            return source
        target = normalise(photo.mask, photo.lum)
        white = render(source, FIT_WHITE)
        black = render(source, FIT_BLACK)
        info["renders"] = 2
        views = zip(tiles(white, len(ELEVATIONS), WORK, 0), tiles(black, len(ELEVATIONS), WORK, 0), strict=True)
        scores = {}
        covered = {}
        for elevation, (w, b) in zip(ELEVATIONS, views, strict=True):
            covered[elevation] = coverage(w, b)
            frame = normalise(*covered[elevation])
            if frame is not None:
                scores[elevation] = score(target, frame)
        info["scores"] = scores
        if 0 not in scores:
            info["outcome"] = "kept: no module mask at elevation 0"
            return source
        best, fit, gain, fires = best_elevation(scores)
        info.update(best=best, fit=fit, gain=gain, fires=fires)
        if not fires and SECOND_CHANCE:
            chance = _second(photo, covered, info)
            if chance is not None:
                info["via"] = "second chance"
                if slanted_long_object(image):
                    info["outcome"] = "kept: long thin (photo slant)"
                    return source
                best, fires, second = chance, True, True
        if not fires:
            info["outcome"] = "kept: rule does not fire"
            return source
        degrees = PITCH[best]
    else:
        degrees = FIXED_PITCH
    info["pitch"] = degrees
    if LOW is not None or second:
        size_white = render(source, SIZE_WHITE)
        size_black = render(source, SIZE_BLACK)
        info["renders"] += 2
        masks = [coverage(w, b)[0] for w, b in zip(tiles(size_white, 2, WORK, 0), tiles(size_black, 2, WORK, 0), strict=True)]
        if LOW is not None:
            ratio = size_ratio(*masks)
            info["height_ratio"] = ratio
            if ratio is None or (ratio >= LOW if LOW_STRICT else ratio > LOW):
                info["outcome"] = "kept: not low"
                return source
        if second:
            thin = thin_ratio(*masks)
            info["thin"] = thin
            if thin is None or thin < SC_THIN:
                info["outcome"] = "kept: long thin (width:depth)"
                return source
    turned = pitched_source(source, degrees)
    count = len(front_options.thetas)
    before = front_areas(front, count, front_options.img_size, front_options.gap)
    after_png = render(turned, front_options)
    info["renders"] += 1
    after = front_areas(after_png, count, front_options.img_size, front_options.gap)
    if min(before) == 0:
        info["outcome"] = "kept: empty front view"
        return source
    area = sum((Fraction(a, b) for a, b in zip(after, before, strict=True)), Fraction(0)) / count
    info["area_ratio"] = area
    if AREA_CAP is not None and area > AREA_CAP:
        info["outcome"] = "kept: area cap"
        return source
    if second:
        below = [i for i in range(count) if front_options.phis[i] > 0]
        info["below_ratio"] = [Fraction(after[i], before[i]) for i in below]
        if any(after[i] < SC_MIN_BELOW * before[i] for i in below):
            info["outcome"] = "kept: edge-on"
            return source
    info["outcome"] = "pitched"
    return turned


def _stacked(render: Render, image: bytes, source: str, front: bytes, front_options: RenderOptions, info: dict) -> str:
    made: dict[tuple[str, RenderOptions], bytes] = {}

    def once(text: str, options: RenderOptions) -> bytes:
        if (text, options) not in made:
            made[text, options] = render(text, options)
        return made[text, options]

    shipped = _pitch(once, image, source, front, front_options, info)
    if shipped != source:
        if info.get("via") == "second chance" and _level(once, image, source, info):
            info["outcome"] = "kept: level photo"
            return source
        return shipped
    if not (LOOSE_FIT and PHOTO_FIT) or info.get("outcome") not in UNPITCHED_AFTER_FIT:
        return shipped
    looser = info["looser"] = {}
    shipped = _looser(once, source, front, front_options, info["scores"], looser)
    info["renders"] = len(made)
    if shipped != source:
        if _level(once, image, source, info):
            looser["outcome"] = "kept: level photo"
            return source
        info.update(outcome="pitched", pitch=looser["pitch"], via="looser fit")
    return shipped


def level_photo(photo: np.ndarray, flat: np.ndarray) -> tuple[bool | None, list[tuple[int, int]]]:
    boxes = []
    for m in (photo, flat):
        ys, xs = np.nonzero(m)
        if ys.size == 0:
            return None, boxes
        boxes.append((int(ys.max() - ys.min()) + 1, int(xs.max() - xs.min()) + 1))
    (hp, wp), (h0, w0) = boxes
    long_low = h0 * LEVEL_LONG.denominator < LEVEL_LONG.numerator * w0
    not_taller = hp * w0 * LEVEL_TALLER.denominator < LEVEL_TALLER.numerator * h0 * wp
    return long_low and not_taller, boxes


def _level(render: Render, image: bytes, source: str, info: dict) -> bool:
    if LEVEL_LONG is None or LEVEL_TALLER is None:
        return False
    photo = photo_mask(image)
    white, black = render(source, FIT_WHITE), render(source, FIT_BLACK)
    flat = coverage(tiles(white, len(ELEVATIONS), WORK, 0)[ELEVATIONS.index(0)],
                    tiles(black, len(ELEVATIONS), WORK, 0)[ELEVATIONS.index(0)])[0]
    level, boxes = level_photo(photo.mask, flat) if photo.mask is not None else (None, [])
    info["level"] = {"level": level, "boxes": boxes}
    return bool(level)


def _size_masks(render: Render, source: str) -> list[np.ndarray]:
    size_white = render(source, SIZE_WHITE)
    size_black = render(source, SIZE_BLACK)
    return [coverage(w, b)[0] for w, b in zip(tiles(size_white, 2, WORK, 0), tiles(size_black, 2, WORK, 0), strict=True)]


def _looser(render: Render, source: str, front: bytes, front_options: RenderOptions, scores: dict[int, Fraction],
            info: dict) -> str:
    best, fit, gain, _ = best_elevation(scores)
    fires = (best >= MIN_ELEVATION and best in PITCH and (FIT_MIN is None or fit >= FIT_MIN)
             and (LOOSE_GAIN_MIN is None or gain >= LOOSE_GAIN_MIN))
    info.update(best=best, fit=fit, gain=gain, fires=fires)
    if not fires:
        info["outcome"] = "kept: rule does not fire"
        return source
    degrees = PITCH[best]
    info["pitch"] = degrees
    masks = None
    if LOW is not None:
        masks = _size_masks(render, source)
        ratio = size_ratio(*masks)
        info["height_ratio"] = ratio
        if ratio is None or (ratio >= LOW if LOW_STRICT else ratio > LOW):
            info["outcome"] = "kept: not low"
            return source
    turned = pitched_source(source, degrees)
    count = len(front_options.thetas)
    before = front_areas(front, count, front_options.img_size, front_options.gap)
    after = front_areas(render(turned, front_options), count, front_options.img_size, front_options.gap)
    if min(before) == 0:
        info["outcome"] = "kept: empty front view"
        return source
    area = sum((Fraction(a, b) for a, b in zip(after, before, strict=True)), Fraction(0)) / count
    info["area_ratio"] = area
    if LOOSE_AREA_CAP is not None and area > LOOSE_AREA_CAP:
        info["outcome"] = "kept: area cap"
        return source
    added = [gate for gate, outside in (("gain", GAIN_MIN is not None and gain < GAIN_MIN),
                                        ("area", AREA_CAP is not None and area > AREA_CAP)) if outside]
    if added and LOOSE_THIN is not None:
        if masks is None:
            masks = _size_masks(render, source)
        thin = thin_ratio(*masks)
        info.update(added=added, thin=thin)
        if thin is None or thin < LOOSE_THIN:
            info["outcome"] = "kept: long thin"
            return source
    info["outcome"] = "pitched"
    return turned


def _with_fallback(render: Render, image: bytes, source: str, front: bytes, front_options: RenderOptions,
                   info: dict) -> str:
    made: dict[tuple[str, RenderOptions], bytes] = {}

    def once(text: str, options: RenderOptions) -> bytes:
        if (text, options) not in made:
            made[text, options] = render(text, options)
        return made[text, options]

    shipped = _stacked(once, image, source, front, front_options, info)
    if (shipped != source or not (FALLBACK and PHOTO_FIT) or info.get("outcome") in FB_SKIP
            or (info.get("looser") or {}).get("outcome") == "kept: level photo"):
        return shipped
    fallback = info["fallback"] = {}
    before = len(made)
    try:
        turned = _fallback(once, image, source, fallback)
    except PASS_THROUGH:
        raise
    except RenderRejected as rejection:
        fallback["outcome"] = "kept: render rejected"
        fallback["rejection"] = str(rejection)[:300]
        turned = source
    except Exception as error:
        fallback["outcome"] = f"kept: {type(error).__name__}"
        fallback["error"] = str(error)[:300]
        turned = source
    fallback["renders"] = len(made) - before
    if turned != source:
        info.update(outcome="pitched", pitch=fallback["pitch"], via="photo-fit fallback")
    return turned


def _fb_ring(h: int, w: int, width: int) -> np.ndarray:
    ring = np.zeros((h, w), bool)
    ring[:width, :] = ring[h - width:, :] = True
    ring[:, :width] = ring[:, w - width:] = True
    return ring


def _fb_rank(mask: np.ndarray, grow: bool) -> np.ndarray:
    picture = Image.fromarray(np.where(mask, 255, 0).astype(np.uint8))
    return np.asarray(picture.filter(ImageFilter.MaxFilter(3) if grow else ImageFilter.MinFilter(3))) > 127


def _fb_parts(mask: np.ndarray) -> tuple[np.ndarray, list[int]]:
    h, w = mask.shape
    parent: list[int] = []
    run_row: list[int] = []
    run_from: list[int] = []
    run_to: list[int] = []

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    above: list[int] = []
    for y in range(h):
        line = mask[y]
        if not line.any():
            above = []
            continue
        cuts = np.flatnonzero(np.diff(np.concatenate(([0], line.astype(np.int8), [0]))))
        here: list[int] = []
        first = 0
        for start, end in zip(cuts[0::2].tolist(), cuts[1::2].tolist(), strict=True):
            run = len(parent)
            parent.append(run)
            run_row.append(y)
            run_from.append(start)
            run_to.append(end)
            while first < len(above) and run_to[above[first]] <= start:
                first += 1
            k = first
            while k < len(above) and run_from[above[k]] < end:
                a, b = root(run), root(above[k])
                if a != b:
                    parent[max(a, b)] = min(a, b)
                k += 1
            here.append(run)
        above = here
    labels = np.zeros((h, w), np.int64)
    sizes = [0]
    number: dict[int, int] = {}
    for run in range(len(parent)):
        top = root(run)
        if top not in number:
            number[top] = len(sizes)
            sizes.append(0)
        part = number[top]
        labels[run_row[run], run_from[run]:run_to[run]] = part
        sizes[part] += run_to[run] - run_from[run]
    return labels, sizes


def _fb_background(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.int64)
    u, v = 2 * xx - w, 2 * yy - h
    terms = (np.ones_like(u), u, v, u * u, v * v, u * v)
    band = _fb_ring(h, w, FB_BAND)
    columns = [term[band] for term in terms]
    values = rgb[band].astype(np.int64)
    keep = np.ones(len(values), bool)
    err = np.zeros(len(values))
    plane = np.zeros(rgb.shape, float)
    for _ in range(FB_ROUNDS):
        kept = [column[keep] for column in columns]
        normal = [[int((p * q).sum()) for q in kept] for p in kept]
        solved = _solve(normal, [[int((p * values[keep, c]).sum()) for p in kept] for c in range(3)])
        for c in range(3):
            weights = [0.0] * len(terms) if solved is None else [float(x) for x in solved[c]]
            surface = np.zeros((h, w))
            for weight, term in zip(weights, terms, strict=True):
                surface = surface + weight * term
            plane[..., c] = surface
        err = np.abs(plane[band] - values).max(axis=1)
        keep = err <= max(FB_KEEP_FLOOR, FB_KEEP_TIMES * float(np.median(err[keep])))
    return plane, float(np.median(err[keep]))


def fallback_mask(image: bytes) -> tuple[np.ndarray | None, np.ndarray | None, dict]:
    with Image.open(io.BytesIO(image)) as opened:
        if opened.width * opened.height > MAX_PHOTO_PIXELS:
            return None, None, {"reason": "photo size"}
        photo = opened.convert("RGB")
    scale = FB_SIDE / max(photo.size)
    size = (max(FB_MIN_SIDE, round(photo.width * scale)), max(FB_MIN_SIDE, round(photo.height * scale)))
    rgb = np.asarray(photo.resize(size, Image.Resampling.BOX)).astype(np.int64)
    h, w = rgb.shape[:2]
    plane, noise = _fb_background(rgb)
    diff = np.abs(rgb - plane).max(axis=-1)
    light = rgb.sum(axis=-1) / 3
    base = plane.sum(axis=-1) / 3
    tint = np.abs((rgb - light[..., None]) - (plane - base[..., None])).max(axis=-1)
    soft = np.asarray(Image.fromarray(rgb.astype(np.uint8)).filter(ImageFilter.GaussianBlur(FB_BLUR))).astype(np.int32)
    across = np.zeros((h, w), np.int32)
    down = np.zeros((h, w), np.int32)
    across[:, 1:-1] = np.abs(soft[:, 2:] - soft[:, :-2]).max(axis=-1)
    down[1:-1, :] = np.abs(soft[2:, :] - soft[:-2, :]).max(axis=-1)
    change = np.maximum(across, down) / 2
    edge = max(FB_EDGE_FLOOR, FB_EDGE_TIMES * max(noise, 1.0))
    near = diff <= max(FB_NEAR_FLOOR, FB_NEAR_TIMES * noise)
    shade = (light < base) & (light > FB_SHADE_FLOOR * base) & (tint <= FB_SHADE_TINT)
    groundlike = near | shade
    walls = _fb_rank(change >= FB_WALL * edge, True)
    labels, _ = _fb_parts((change < edge) & groundlike & ~walls)
    touching = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    ground = np.isin(labels, touching[touching > 0])
    ground = (_fb_rank(ground, True) & groundlike & (change < FB_WALL * edge)) | ground
    labels, sizes = _fb_parts(_fb_rank(_fb_rank(~ground, True), False))
    diag = {"size": [w, h], "noise": round(noise, 4), "edge": round(edge, 4)}
    if len(sizes) <= 1:
        diag["reason"] = "no object part"
        return None, rgb, diag
    big = max(sizes[1:])
    kept = [i for i in range(1, len(sizes)) if FB_PART * sizes[i] >= big]
    mask = np.isin(labels, kept)
    rim = float(mask[_fb_ring(h, w, FB_RIM)].mean())
    count = int(mask.sum())
    diag.update(parts=len(kept), area=round(count / mask.size, 5), rim=round(rim, 5))
    if count < FB_MIN_PIXELS or rim > FB_MAX_RIM:
        diag["reason"] = "small mask" if count < FB_MIN_PIXELS else "mask on the rim"
        return None, rgb, diag
    diag["reason"] = "ok"
    return mask, rgb, diag


def fallback_frame(rgb: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    n = int(mask.sum())
    if n < FB_FRAME_MIN:
        return None
    ys, xs = np.nonzero(mask)
    cx, cy = int(xs.sum()) / n, int(ys.sum()) / n
    step = float(np.sqrt(n / (FB_SHARE * FRAME * FRAME)))
    offsets = (np.arange(FRAME) + 0.5 - FRAME / 2) * step
    cols = np.floor(cx + 0.5 + offsets).astype(int)
    rows = np.floor(cy + 0.5 + offsets).astype(int)
    inside = ((cols >= 0) & (cols < mask.shape[1]))[None, :] & ((rows >= 0) & (rows < mask.shape[0]))[:, None]
    at_row = np.clip(rows, 0, mask.shape[0] - 1)[:, None]
    at_col = np.clip(cols, 0, mask.shape[1] - 1)[None, :]
    sil = mask[at_row, at_col] & inside
    sums = rgb[at_row, at_col].sum(axis=-1)
    dark = sil & (sums < np.median(sums[sil])) if sil.any() else sil
    return sil, dark


def _fb_iou(a: np.ndarray, b: np.ndarray) -> float:
    either = int((a | b).sum())
    return int((a & b).sum()) / either if either else 0.0


def fallback_fit(goal: tuple[np.ndarray, np.ndarray], white: bytes) -> dict:
    scores, fits = {}, {}
    for elevation, view in zip(ELEVATIONS, tiles(white, len(ELEVATIONS), WORK, 0), strict=True):
        view = view.astype(np.int64)
        framed = fallback_frame(view, (view < OBJECT_LEVEL).any(axis=-1))
        fit = _fb_iou(framed[0], goal[0]) if framed is not None else 0.0
        inner = _fb_iou(framed[1], goal[1]) if framed is not None else 0.0
        scores[elevation] = round(fit + FB_DARK * inner, FB_DIGITS)
        fits[elevation] = fit
    best = max(ELEVATIONS, key=lambda e: (scores[e], -e))
    gain = round(scores[best] - scores[0], FB_DIGITS)
    fires = best >= MIN_ELEVATION and best in PITCH and fits[best] >= FB_FIT_MIN and gain >= FB_GAIN_MIN
    return {"scores": scores, "fits": fits, "best": best, "fit": fits[best], "gain": gain, "fires": bool(fires)}


def _probe_block() -> str:
    return ("  {\n"
            "    const measured = new THREE.Box3().setFromObject(root, true);\n"
            "    const span = measured.getSize(new THREE.Vector3());\n"
            f"    const low = span.y <= {FB_LOW.numerator} / {FB_LOW.denominator} * Math.max(span.x, span.z);\n"
            "    root.clear();\n"
            "    root.add(new THREE.Mesh(new THREE.BoxGeometry(1, low ? 1 : 1 / 4, 1),\n"
            "      new THREE.MeshBasicMaterial({ color: 0x000000 })));\n"
            "  }\n")


def low_probe_source(source: str) -> str | None:
    head = source.rfind(GENERATE)
    if head < 0:
        return None
    tail = source[head:]
    if tail.count(ANCHOR) != 1:
        return None
    at = head + tail.index(ANCHOR)
    return source[:at] + _probe_block() + source[at:]


def probe_low(png: bytes) -> bool | None:
    ys, xs = np.nonzero((tiles(png, 1, WORK, 0)[0] < OBJECT_LEVEL).any(axis=2))
    if ys.size == 0:
        return None
    return 2 * (int(ys.max() - ys.min()) + 1) > int(xs.max() - xs.min()) + 1


def _fallback(render: Render, image: bytes, source: str, info: dict) -> str:
    mask, rgb, diag = fallback_mask(image)
    info["photo"] = diag
    if mask is None:
        info["outcome"] = "kept: no photo mask (" + diag["reason"] + ")"
        return source
    goal = fallback_frame(rgb, mask)
    if goal is None:
        info["outcome"] = "kept: no photo frame"
        return source
    white = render(source, FIT_WHITE)
    fit = fallback_fit(goal, white)
    info.update(fit)
    if not fit["fires"]:
        info["outcome"] = "kept: rule does not fire"
        return source
    degrees = PITCH[fit["best"]]
    info["pitch"] = degrees
    if LEVEL_LONG is not None and LEVEL_TALLER is not None:
        ours = photo_mask(image)
        if ours.mask is not None:
            black = render(source, FIT_BLACK)
            flat = coverage(tiles(white, len(ELEVATIONS), WORK, 0)[ELEVATIONS.index(0)],
                            tiles(black, len(ELEVATIONS), WORK, 0)[ELEVATIONS.index(0)])[0]
            level, boxes = level_photo(ours.mask, flat)
            info["level"] = {"level": level, "boxes": boxes}
            if level:
                info["outcome"] = "kept: level photo"
                return source
    probe = low_probe_source(source)
    if probe is None:
        info["outcome"] = "kept: no bake line"
        return source
    low = info["probe_low"] = probe_low(render(probe, FB_PROBE))
    if low is None:
        info["outcome"] = "kept: probe shows nothing"
        return source
    if not low:
        info["outcome"] = "kept: not low (precise box)"
        return source
    info["outcome"] = "pitched"
    return pitched_source(source, degrees)
