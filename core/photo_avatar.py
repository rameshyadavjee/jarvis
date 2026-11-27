"""
Photo avatar for the HUD: the user's own portrait, animated.

`tools/face_from_photo.py` saves a square portrait (`config/avatar_photo.png`)
and the 478 MediaPipe points found in it (`config/avatar_photo.json`). Those
points are the same 468 landmarks the wireframe head is built from, plus the two
irises, so this class can reuse *all* of HoloAvatar's animation — lip-sync from
the audio schedule, blinks, brows, gaze, the idle sway — and only replaces how a
frame is drawn.

How a frame is drawn
--------------------
HoloAvatar poses its 3D head every frame (jaw, lips, brows, head rotation). The
difference between the posed and the resting face points, scaled into photo
pixels, says where each landmark of the photo should move. Blinks pull the upper
lids onto the lower ones and the irises follow the gaze. Rings of anchor points
around the face let the hair and shoulders follow the head a little and keep
the picture's edges still.

Those point offsets are spread over the picture through a fixed triangulation
(barycentric weights precomputed once), giving a smooth displacement field that
`cv2.remap` applies to the portrait. An open mouth gets its dark interior
painted in. Everything is numpy + OpenCV + QPainter: no GPU, no new dependency,
and only a few milliseconds a frame.

If anything here fails, the HUD keeps the wireframe head (see `make_avatar`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QBrush, QColor, QImage, QPainter, QRadialGradient

from core.avatar import HoloAvatar, _c

_ROOT = Path(__file__).resolve().parent.parent
PHOTO_PATH = _ROOT / "config" / "avatar_photo.png"
PHOTO_META = _ROOT / "config" / "avatar_photo.json"

N_FACE = 468

# A photo cannot turn as far as a wireframe before the warp shows, so the head
# motion and expressions borrowed from HoloAvatar are scaled for it.
_YAW_K = 0.40
_PITCH_K = 0.55
_BROW_K = 0.55
_MOUTH_K = 1.35

_FIELD_DIV = 4          # displacement field is computed at 1/4 resolution (it is smooth)
_FEATHER = 0.035        # soft edge of the round portrait, as a fraction of its size
_RENDER = 448           # working size of the portrait, in pixels


def photo_available() -> bool:
    return PHOTO_PATH.exists() and PHOTO_META.exists()


def make_avatar():
    """The photo avatar when one has been made and it loads, else the wireframe."""
    if photo_available():
        try:
            return PhotoAvatar()
        except Exception as e:
            print(f"[Avatar] Photo avatar not used ({e}); using the wireframe head")
    return HoloAvatar()


def _load_rgb(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise RuntimeError(f"cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _triangulate(pts: np.ndarray, size: int) -> np.ndarray:
    """Delaunay triangles over `pts`, as index triples."""
    sub = cv2.Subdiv2D((-2, -2, size + 4, size + 4))
    for x, y in pts:
        sub.insert((float(x), float(y)))
    tris = sub.getTriangleList().reshape(-1, 3, 2)
    inside = ((tris >= -2) & (tris <= size + 2)).all(axis=(1, 2))
    tris = tris[inside]
    # Map each corner back to its point index (Subdiv2D returns coordinates).
    d = np.linalg.norm(tris[:, :, None, :] - pts[None, None, :, :], axis=3)
    return d.argmin(axis=2).astype(np.int32)


def _rasterize(pts: np.ndarray, tris: np.ndarray, size: int):
    """For every pixel of a size×size grid: the 3 vertex indices of the triangle
    it lies in and its barycentric weights. Computed once."""
    idx = np.zeros((size * size, 3), dtype=np.int32)
    w = np.zeros((size * size, 3), dtype=np.float32)
    done = np.zeros(size * size, dtype=bool)
    for t in tris:
        a, b, c = pts[t]
        x0, y0 = np.floor(np.minimum(np.minimum(a, b), c)).astype(int)
        x1, y1 = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, size - 1), min(y1, size - 1)
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        gx, gy = gx.ravel().astype(np.float64), gy.ravel().astype(np.float64)
        det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(det) < 1e-9:
            continue
        l1 = ((b[1] - c[1]) * (gx - c[0]) + (c[0] - b[0]) * (gy - c[1])) / det
        l2 = ((c[1] - a[1]) * (gx - c[0]) + (a[0] - c[0]) * (gy - c[1])) / det
        l3 = 1.0 - l1 - l2
        ins = (l1 >= -1e-4) & (l2 >= -1e-4) & (l3 >= -1e-4)
        flat = (gy[ins] * size + gx[ins]).astype(np.int64)
        new = ~done[flat]
        flat = flat[new]
        idx[flat] = t
        w[flat] = np.stack([l1[ins][new], l2[ins][new], l3[ins][new]], axis=1)
        done[flat] = True
    # Any pixel no triangle covered (only possible at the very edge) stays put.
    w[~done] = 0.0
    return idx, w


class PhotoAvatar(HoloAvatar):
    """HoloAvatar's animation, drawn as a warped photograph."""

    def __init__(self) -> None:
        super().__init__()
        meta = json.loads(PHOTO_META.read_text(encoding="utf-8"))
        pts = np.asarray(meta["points"], dtype=np.float64)[:, :2]
        if pts.shape[0] < N_FACE + 10:
            raise ValueError("the photo has no iris points; remake it with tools/face_from_photo.py")
        img = _load_rgb(PHOTO_PATH)
        if img.shape[0] != img.shape[1]:
            raise ValueError("the portrait is not square")
        size = _RENDER
        pts = pts * (size / img.shape[0])
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        self._size = size
        self._p0 = pts[:N_FACE]
        self._iris = pts[N_FACE:N_FACE + 10]

        # Photo pixels per head-local unit, from the resting face points.
        v = self._v0[:N_FACE, :2]
        self._k = math.sqrt(((self._p0 - self._p0.mean(0)) ** 2).sum()
                            / ((v - v.mean(0)) ** 2).sum())

        # ── eyes ────────────────────────────────────────────────────────────
        # Each MediaPipe eye ring runs: outer corner, 7 lower-lid points, inner
        # corner, 7 upper-lid points. A blink sends every upper-lid point to the
        # lower-lid point nearest it in x.
        self._eyes = []
        for ring_name in ("eye_l", "eye_r"):
            ring = self._lm[ring_name]
            lower, upper = ring[1:8], ring[9:]
            match = lower[np.abs(self._p0[upper, None, 0] - self._p0[None, lower, 0]).argmin(1)]
            centre = self._p0[ring].mean(0)
            iris = np.flatnonzero(np.linalg.norm(self._iris - centre, axis=1)
                                  < np.ptp(self._p0[ring, 0]))
            # The lid edge, corner to corner, and where each point lands when shut.
            corners = np.array([ring[0], ring[8]])
            lid = np.concatenate([corners[:1], upper, corners[1:]])
            lid = lid[np.argsort(self._p0[lid, 0])]
            shut_to = np.array([lid[0]] + [match[list(upper).index(i)] if i in upper else i
                                           for i in lid[1:-1]] + [lid[-1]])
            self._eyes.append({
                "ring": ring, "upper": upper, "match": match, "iris": iris,
                "lid": lid, "shut_to": shut_to,
                "w": float(np.ptp(self._p0[ring, 0])), "h": float(np.ptp(self._p0[ring, 1])),
            })

        # ── anchors around the face ─────────────────────────────────────────
        # Two rings outside the face follow it partly (hair, ears, neck move
        # with the head), and points on the picture's edge never move.
        hull = cv2.convexHull(self._p0.astype(np.float32)).reshape(-1, 2).astype(np.float64)
        self._hull_idx = np.array([np.linalg.norm(self._p0 - h, axis=1).argmin() for h in hull])
        fc = self._p0.mean(0)
        rings, self._ring_w, ring_src = [], [], []
        for scale, weight in ((1.30, 0.60), (1.75, 0.22)):
            r = fc + (hull - fc) * scale
            keep = ((r > 4) & (r < size - 4)).all(1)
            rings.append(r[keep])
            self._ring_w.append(np.full(keep.sum(), weight))
            ring_src.append(self._hull_idx[keep])
        edge = np.linspace(0, size - 1, 9)
        frame = np.array([(x, y) for x in edge for y in (0, size - 1)]
                         + [(x, y) for y in edge[1:-1] for x in (0, size - 1)], dtype=np.float64)
        self._ring_src = np.concatenate(ring_src)
        self._ring_wt = np.concatenate(self._ring_w)
        n_ring = len(self._ring_src)
        self._all0 = np.vstack([self._p0, self._iris, *rings, frame])
        self._n_ring_start = N_FACE + 10
        self._n_frame_start = self._n_ring_start + n_ring

        # ── displacement field ──────────────────────────────────────────────
        fs = size // _FIELD_DIV
        self._fs = fs
        self._fidx, self._fw = self._weights(fs)
        self._fw = self._fw.astype(np.float32)
        self._field = np.zeros((fs, fs, 2), dtype=np.float32)
        self._sgx, self._sgy = np.meshgrid(np.arange(fs, dtype=np.float32),
                                           np.arange(fs, dtype=np.float32))
        self._smx = np.empty((fs, fs), dtype=np.float32)
        self._smy = np.empty((fs, fs), dtype=np.float32)
        gx, gy = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32))
        self._gx, self._gy = gx, gy
        self._mx = np.empty((size, size), dtype=np.float32)
        self._my = np.empty((size, size), dtype=np.float32)

        # The photo is warped opaque, and only then cut to a perfect circle with
        # a short soft edge. Cutting after the warp keeps the outline exact
        # while the face moves; a mask baked into the photo would be bent by
        # the warp and wobble. The result is premultiplied BGRA, the byte layout
        # of Qt's ARGB32_Premultiplied, so a frame needs no conversion to draw.
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / (size - 1) * 2 - 1
        d = np.hypot(xx, yy)
        alpha = np.clip((1.0 - d) / _FEATHER, 0, 1)
        alpha = alpha * alpha * (3 - 2 * alpha)                 # smoothstep edge
        self._alpha = cv2.merge([alpha] * 4).astype(np.float32)
        bgra = np.empty((size, size, 4), dtype=np.uint8)
        bgra[:, :, :3] = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        bgra[:, :, 3] = 255
        self._img = bgra

        # ── mouth ───────────────────────────────────────────────────────────
        # The inner lip ring runs: corner, 9 lower-lip points, corner, 9 upper.
        # Colours for the inside of the mouth come from this photo, so an open
        # mouth matches her lighting and lipstick instead of being a black hole.
        self._lips_in = self._lm["lips_in"]
        li = self._lips_in
        self._lip_lo = li[0:11]
        self._lip_up = np.concatenate([li[10:], li[:1]])
        # The lower face outline, ear to ear under the chin: the jaw that drops.
        self._jaw_i = np.array([132, 58, 172, 136, 150, 149, 176, 148, 152,
                                377, 400, 378, 379, 365, 397, 288, 361])
        lo_out = self._p0[self._lm["lips_out"]]
        self._lip_th = float(max(3.0, self._p0[li, 1].mean() - lo_out[:, 1].min()))
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        ring = np.zeros((size, size), dtype=np.uint8)
        cv2.fillPoly(ring, [self._p0[self._lm["lips_out"]].astype(np.int32)], 255)
        cv2.fillPoly(ring, [self._p0[li].astype(np.int32)], 0)
        lip = (np.median(bgr[ring > 0], axis=0) if (ring > 0).sum() > 20
               else np.array([90, 90, 170], dtype=np.float64))
        skin_pts = self._p0[[1, 4, 5, 195, 205, 425]].astype(int).clip(0, size - 1)
        skin = bgr[skin_pts[:, 1], skin_pts[:, 0]].astype(np.float64).mean(0)
        light = float(np.clip(skin.mean() / 175.0, 0.55, 1.05))
        self._m_cavity = (lip * 0.36 + np.array([10, 10, 18])).astype(np.float32)
        self._m_tongue = (lip * 0.62 + skin * 0.08).astype(np.float32)
        self._m_teeth = (np.array([200, 214, 226]) * light * 0.86
                         + lip * 0.06).astype(np.float32)
        self._frame = None
        self._qimg = None
        self._broken = False

    def _weights(self, fs: int):
        """Triangle weights for the field grid. Building them takes about a
        second, so they are cached beside the photo and rebuilt only when the
        photo's points change."""
        cache = PHOTO_META.with_suffix(".cache.npz")
        key = np.frombuffer(self._all0.astype(np.float32).tobytes(), dtype=np.uint8)
        try:
            z = np.load(cache)
            if z["fs"] == fs and np.array_equal(z["key"], key):
                return z["idx"], z["w"]
        except Exception:
            pass
        tris = _triangulate(self._all0, self._size)
        idx, w = _rasterize(self._all0 / _FIELD_DIV, tris, fs)
        try:
            np.savez_compressed(cache, fs=fs, key=key, idx=idx, w=w)
        except OSError as e:
            print(f"[Avatar] Could not cache photo weights ({e})")
        return idx, w

    # ── posing the photo ─────────────────────────────────────────────────────
    def _offsets(self) -> np.ndarray:
        """Where every control point moves this frame, in photo pixels.

        The face is posed twice: as it is, and with the mouth shut. The field
        warp gets the shut one, because a smooth warp cannot part two lips that
        touch, it only stretches them. The difference (self._d_jaw) is how far
        each lip and jaw point should move, and _open_mouth tears the mouth
        open by exactly that much afterwards."""
        saved = (self._yaw, self._pitch, self._brow, self._mouth)
        self._yaw *= _YAW_K
        self._pitch *= _PITCH_K
        self._brow *= _BROW_K
        mouth = min(1.0, self._mouth * _MOUTH_K)
        try:
            self._mouth = mouth
            opened = self._pose()[0][:N_FACE, :2].copy()
            self._mouth = 0.0
            shut = self._pose()[0][:N_FACE, :2].copy()
        finally:
            self._yaw, self._pitch, self._brow, self._mouth = saved

        self._d_jaw = (opened - shut) * np.array([self._k, -self._k])
        dn = shut - self._v0[:N_FACE, :2]
        d = np.empty((len(self._all0), 2), dtype=np.float64)
        d[:N_FACE, 0] = dn[:, 0] * self._k
        d[:N_FACE, 1] = -dn[:, 1] * self._k

        # Irises ride with the eye and look where the gaze points. Blinks are
        # not done here: an eye is only a few cells of the displacement grid
        # tall, so closing it by warping tears the iris. Lids are painted
        # instead (see _paint_lids).
        for eye in self._eyes:
            iris = N_FACE + eye["iris"]
            base = d[eye["ring"]].mean(0)
            d[iris, 0] = base[0] + self._gaze[0] * eye["w"] * 0.16
            d[iris, 1] = base[1] - self._gaze[1] * eye["h"] * 0.22

        s, f = self._n_ring_start, self._n_frame_start
        d[s:f] = d[self._ring_src] * self._ring_wt[:, None]
        d[f:] = 0.0
        return d

    def _warp(self, d: np.ndarray) -> np.ndarray:
        fs, div = self._fs, float(_FIELD_DIV)
        dx = d[:, 0].astype(np.float32)
        dy = d[:, 1].astype(np.float32)
        f = self._field
        f[:, :, 0] = (dx[self._fidx] * self._fw).sum(1).reshape(fs, fs)
        f[:, :, 1] = (dy[self._fidx] * self._fw).sum(1).reshape(fs, fs)
        # The field says where each *source* point goes. Drawing needs the
        # reverse — where each output pixel comes from — so solve
        # src = dst - F(src) by fixed-point iteration, on the small grid where
        # it is cheap. One step is fine for lips; a closing eyelid travels the
        # whole eye height and needs the rest.
        g = f
        for _ in range(3):
            np.subtract(self._sgx, g[:, :, 0] / div, out=self._smx)
            np.subtract(self._sgy, g[:, :, 1] / div, out=self._smy)
            g = cv2.remap(f, self._smx, self._smy, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
        full = cv2.resize(g, (self._size, self._size), interpolation=cv2.INTER_LINEAR)
        np.subtract(self._gx, full[:, :, 0], out=self._mx)
        np.subtract(self._gy, full[:, :, 1], out=self._my)
        out = cv2.remap(self._img, self._mx, self._my, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)

        if self._mouth > 0.02:
            self._open_mouth(out, d)
        self._paint_lids(out, d)
        return cv2.multiply(out, self._alpha, dtype=cv2.CV_8U)

    def _open_mouth(self, out: np.ndarray, d: np.ndarray) -> None:
        """Open the mouth by tearing the photo along the lip seam, column by
        column (the same idea as the eyelids). The upper lip lifts a little,
        the lower lip and chin drop together without stretching, the skin
        under the jaw takes up the difference, and the gap between the lips is
        painted as the inside of a mouth in this photo's own colours."""
        dj = self._d_jaw
        p = self._p0 + d[:N_FACE]                     # the shut face, as drawn
        up_i, lo_i = self._lip_up, self._lip_lo
        ux, lx = p[up_i, 0], p[lo_i, 0]
        ou, ol = np.argsort(ux), np.argsort(lx)
        jaw = self._jaw_i
        jx = p[jaw, 0]
        oj = np.argsort(jx)
        n = out.shape[0]
        x0 = max(0, int(np.floor(jx.min())))
        x1 = min(n, int(np.ceil(jx.max())) + 1)
        if x1 - x0 < 6:
            return
        xs = np.arange(x0, x1, dtype=np.float32)
        c0, c1 = float(min(ux.min(), lx.min())), float(max(ux.max(), lx.max()))
        inside = (xs > c0) & (xs < c1)

        seam = 0.5 * (np.interp(xs, ux[ou], p[up_i, 1][ou])
                      + np.interp(xs, lx[ol], p[lo_i, 1][ol]))
        # How far the lips part. The head model's own corners are uneven (one
        # can drop with the jaw while the other stays), so the opening takes
        # its size from the middle of the lips and its shape from a lens that
        # closes at both corners, as a real mouth does.
        u_m = np.clip(np.abs(xs - 0.5 * (c0 + c1)) / max(1.0, 0.5 * (c1 - c0)), 0, 1)
        lens = np.where(inside, (1 - u_m * u_m) ** 0.6, 0.0)
        g_max = max(0.0, float(np.median(dj[lo_i[2:-2], 1])))
        l_max = max(0.0, -float(np.median(dj[up_i[2:-2], 1]))) * 0.6
        gap = g_max * lens
        lift = l_max * lens
        # The chin drops as far as the lower lip, falling off towards the
        # ears along the jaw's own profile, smoothed so no column jumps.
        prof = np.interp(xs, jx[oj], np.maximum(dj[jaw, 1][oj], 0.0))
        prof = prof / max(1e-6, float(prof.max()))
        edge = np.clip(np.minimum(xs - x0, x1 - 1 - xs) / (0.22 * (x1 - x0)), 0, 1)
        edge = edge * edge * (3 - 2 * edge)
        drop = np.maximum(g_max * prof * edge, gap)
        drop = cv2.GaussianBlur(drop.reshape(1, -1).astype(np.float32), (0, 0), 3.0).ravel()
        drop = np.maximum(drop, gap)
        chin = np.maximum(np.interp(xs, jx[oj], p[jaw, 1][oj]), seam + 4.0)
        if gap.max() < 0.5 and drop.max() < 0.5:
            return
        reach = self._lip_th * 2.2                    # skin above the lip that gives
        below = (chin - seam) * 0.55                  # neck skin that absorbs the drop
        y0 = max(0, int(np.floor((seam - reach).min())))
        y1 = min(n, int(np.ceil((chin + below).max())) + 1)
        if y1 - y0 < 4:
            return
        ys = np.arange(y0, y1, dtype=np.float32)[:, None]
        S, L, G, D, C, B = (a[None, :].astype(np.float32)
                            for a in (seam, lift, gap, drop, chin, below))
        top = S - reach                               # nothing above here moves
        lo_edge = S + G                               # lower lip's new top edge
        src = np.repeat(ys, len(xs), 1)
        # Above the seam: the upper lip slides up by `lift`; the skin between
        # it and `top` is squeezed to make room.
        k = (S - top) / np.maximum(S - L - top, 1e-3)
        src = np.where((ys >= top) & (ys < S - L), top + (ys - top) * k, src)
        # Below the gap: lips and chin move down as one piece...
        src = np.where((ys >= lo_edge) & (ys < C + D),
                       S + (ys - lo_edge) * (C - S) / np.maximum(C + D - lo_edge, 1e-3), src)
        # ...and the skin under the jaw is squeezed back to where it was.
        src = np.where((ys >= C + D) & (ys < C + B),
                       C + (ys - C - D) * B / np.maximum(B - D, 1e-3), src)
        src = np.where((ys >= S - L) & (ys < lo_edge), S, src)
        roi = out[y0:y1, x0:x1].copy()
        mx = np.ascontiguousarray(np.broadcast_to(xs - x0, src.shape), dtype=np.float32)
        out[y0:y1, x0:x1] = cv2.remap(roi, mx, (src - y0).astype(np.float32),
                                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        # The inside of the mouth, in the gap, with sub-pixel soft edges top
        # and bottom so the lips meet it cleanly.
        opening = L + G
        open_px = float(opening.max())
        if open_px < 0.6:
            return

        def smooth(e0, e1, t):
            t = np.clip((t - e0) / (e1 - e0), 0, 1)
            return t * t * (3 - 2 * t)

        a = (np.clip(ys - (S - L) + 0.5, 0, 1) * np.clip(lo_edge - ys + 0.5, 0, 1)
             * np.clip(opening, 0, 1))
        v = np.clip((ys - (S - L)) / np.maximum(opening, 1e-3), 0, 1)
        mid, half = 0.5 * (c0 + c1), max(1.0, 0.5 * (c1 - c0))
        u = np.clip(np.abs(xs - mid) / half, 0, 1)[None, :]       # 0 centre, 1 corner
        hh, ww = a.shape
        col = np.broadcast_to(self._m_cavity, (hh, ww, 3)).copy()
        # Tongue: low in the mouth, once it is open enough to see.
        t_a = (smooth(0.55, 0.95, v) * smooth(5.0, 11.0, open_px)
               * (1 - smooth(0.45, 0.9, u)) * 0.7)
        col += (self._m_tongue - col) * t_a[:, :, None]
        # Upper teeth just under the top lip: soft lower edge, fading before
        # the corners, showing more as the mouth opens.
        depth = 0.40 + 0.10 * smooth(4.0, 14.0, open_px)
        t_b = ((1 - smooth(depth - 0.16, depth + 0.08, v))
               * (1 - smooth(0.45, 0.80, u)) * smooth(2.5, 8.0, open_px) * 0.85)
        teeth = self._m_teeth * (0.86 + 0.14 * smooth(0.0, 0.30, v))[:, :, None]
        col += (teeth - col) * t_b[:, :, None]
        col *= (1 - 0.40 * u * u)[:, :, None]                       # deeper at corners
        roi = out[y0:y1, x0:x1, :3].astype(np.float32)
        out[y0:y1, x0:x1, :3] = (roi + (col - roi) * a[:, :, None]).astype(np.uint8)

    def _paint_lids(self, out: np.ndarray, d: np.ndarray) -> None:
        """Close the eyelids. The strip of real lid skin above each eye — lashes
        at its bottom edge — is stretched down until its edge reaches the lower
        lid, column by column. That is what a blink is: the lid and its lashes
        sliding over the eye, so it reads as her eyelid rather than a patch."""
        shut = max(self._blink, (1.0 - self._lids) * 0.9)
        if shut < 0.03:
            return
        p = self._p0 + d[:N_FACE]
        n = out.shape[0]
        for eye in self._eyes:
            top = p[eye["lid"]]
            low = p[eye["shut_to"]]
            band = eye["h"] * 1.0                       # lid skin above the lid edge
            lash = band * 0.32                          # its lowest part: the lashes
            x0 = int(np.floor(top[:, 0].min())) - 1
            x1 = int(np.ceil(top[:, 0].max())) + 2
            y0 = int(np.floor(top[:, 1].min() - band)) - 1
            y1 = int(np.ceil(low[:, 1].max())) + 2
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(n, x1), min(n, y1)
            if x1 - x0 < 3 or y1 - y0 < 3:
                continue
            xs = np.arange(x0, x1, dtype=np.float32)
            t_y = np.interp(xs, top[:, 0], top[:, 1]).astype(np.float32)
            l_y = np.interp(xs, low[:, 0], low[:, 1]).astype(np.float32)
            edge = t_y + shut * 1.04 * np.maximum(l_y - t_y, 0.0)
            crease = t_y - band
            ys = np.arange(y0, y1, dtype=np.float32)[:, None]
            # Above the crease nothing moves. The lashes — the strip just above
            # the lid edge — slide down unstretched with the edge; only the
            # smooth skin between the crease and the lashes stretches to fill.
            # Stretching the lashes too turns them into streaks.
            c_, t_, e_ = crease[None, :], t_y[None, :], edge[None, :]
            k = (t_ - lash - c_) / np.maximum(e_ - lash - c_, 1e-3)
            skin = c_ + (ys - c_) * k
            lashes = ys - (e_ - t_)
            src_y = np.where(ys < c_, ys,
                             np.where(ys < e_ - lash, skin, np.where(ys <= e_, lashes, ys)))
            # Taper the effect to nothing at the eye corners' outer columns.
            fade = np.clip(np.minimum(xs - top[0, 0], top[-1, 0] - xs) / 2.0, 0, 1)[None, :]
            src_y = ys + (src_y - ys) * fade
            roi = out[y0:y1, x0:x1].copy()
            mx = np.broadcast_to(xs - x0, src_y.shape).astype(np.float32)
            my = (src_y - y0).astype(np.float32)
            out[y0:y1, x0:x1] = cv2.remap(roi, mx, my, cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_REPLICATE)

    # ── drawing ──────────────────────────────────────────────────────────────
    def paint(self, p: QPainter, cx: float, cy: float, r: float,
              primary: QColor, accent: QColor, bg: QColor | None = None) -> None:
        if self._broken:
            return super().paint(p, cx, cy, r, primary, accent, bg)
        try:
            frame = self._warp(self._offsets())
        except Exception as e:      # never take the HUD down over the avatar
            print(f"[Avatar] Photo avatar failed ({e}); switching to the wireframe head")
            self._broken = True
            return super().paint(p, cx, cy, r, primary, accent, bg)

        n = self._size
        self._frame = frame          # the QImage below borrows this buffer
        self._qimg = QImage(frame.data, n, n, n * 4, QImage.Format.Format_ARGB32_Premultiplied)

        side = self.SPAN * r
        top = cy - r
        rect = QRectF(cx - side / 2, top, side, side)
        amp = self._glow

        # Aura behind the portrait, breathing with the voice.
        ar = side * 0.72
        acx, acy = rect.center().x(), rect.center().y()
        grad = QRadialGradient(acx, acy, ar)
        grad.setColorAt(0.55, _c(primary, 30 + 70 * amp))
        grad.setColorAt(1.00, _c(primary, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(grad))
        p.drawEllipse(QRectF(acx - ar, acy - ar, ar * 2, ar * 2))

        p.save()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.drawImage(rect, self._qimg)
        p.restore()
