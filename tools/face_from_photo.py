"""tools/face_from_photo.py — give the HUD avatar the face from a photo.

The avatar's head is built around MediaPipe's 468-point canonical face
(`core/face_model.obj`). MediaPipe's face landmarker reads the same 468 points,
in the same order, from any photo of a face — so a photo turns straight into a
new face that every part of the avatar rig (blinks, brows, lips, jaw) already
understands. Nothing else in the app changes.

The shape is written to `config/avatar_face.obj`, which `core/avatar_mesh.py`
uses instead of the built-in face when it is present and valid. With the default
`--style photo` the photo itself (cropped) and its face points are also saved as
`config/avatar_photo.png` / `config/avatar_photo.json`, and the HUD then shows
the real photo, animated (`core/photo_avatar.py`), instead of the wireframe.
Restart JARVIS to see it.

Usage (from the project folder):

    python tools/face_from_photo.py --download             # once: fetch the landmark model (~3.6 MB)
    python tools/face_from_photo.py photo.jpg              # make the face
    python tools/face_from_photo.py photo.jpg --preview out.png
    python tools/face_from_photo.py photo.jpg --strength 1.5   # exaggerate what makes it distinct
    python tools/face_from_photo.py photo.jpg --style wireframe  # holographic wireframe, no photo
    python tools/face_from_photo.py --reset                # back to the built-in face

Best photo: one face, looking at the camera, evenly lit, not too small.
Needs `pip install mediapipe` — only for this tool, not for running JARVIS.
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import avatar_mesh  # noqa: E402

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = ROOT / "config" / "face_landmarker.task"
OUT_PATH = avatar_mesh.CUSTOM_OBJ
PHOTO_PATH = ROOT / "config" / "avatar_photo.png"
PHOTO_META = ROOT / "config" / "avatar_photo.json"
PHOTO_SIZE = 512
CANON_PATH = avatar_mesh._OBJ
N_POINTS = 468


# ── reading the photo ────────────────────────────────────────────────────────
def download_model() -> None:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading the face landmark model from\n  {MODEL_URL}")
    tmp = MODEL_PATH.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, tmp)
    if tmp.stat().st_size < 100_000:
        tmp.unlink()
        raise RuntimeError("the download is too small to be the model; try again later")
    tmp.replace(MODEL_PATH)
    print(f"Saved {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")


def read_image(path: Path) -> np.ndarray:
    """RGB pixels. Goes through imdecode so Windows paths with any characters work."""
    import cv2
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise RuntimeError(f"could not read an image from {path.name}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def detect_landmarks(rgb: np.ndarray) -> np.ndarray:
    """All points (468 face + 10 iris) in pixel units, MediaPipe order. Largest face wins."""
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
    except ImportError as e:
        # Name the Python actually running: JARVIS runs from its .venv, which
        # does not see packages installed into the system Python.
        missing = getattr(e, "name", None) or str(e)
        raise RuntimeError(f"cannot load mediapipe (missing: {missing}) — run: "
                           f"\"{sys.executable}\" -m pip install mediapipe") from None
    if not MODEL_PATH.exists():
        raise RuntimeError(f"the landmark model is missing ({MODEL_PATH}); "
                           "run this tool once with --download")
    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)), num_faces=4)
    h, w = rgb.shape[:2]
    with vision.FaceLandmarker.create_from_options(opts) as lm:
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not res.face_landmarks:
        raise RuntimeError("no face found in the photo — use a clear, front-facing photo")
    faces = [np.array([[p.x * w, p.y * h, p.z * w] for p in f]) for f in res.face_landmarks]
    faces.sort(key=lambda f: np.ptp(f[:, 0]) * np.ptp(f[:, 1]), reverse=True)
    if len(faces) > 1:
        print(f"Found {len(faces)} faces; using the largest.")
    return faces[0]


# ── turning landmarks into a face model ─────────────────────────────────────
def load_canonical():
    verts, _ = avatar_mesh._load_obj(CANON_PATH)
    faces_txt = [ln for ln in CANON_PATH.read_text(encoding="utf-8").splitlines() if ln.startswith("f ")]
    return verts, faces_txt


def align(src: np.ndarray, dst: np.ndarray):
    """Similarity transform (Umeyama) taking src onto dst: removes head pose and
    photo scale, keeps the shape. Returns the aligned points and the rotation."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s0, d0 = src - mu_s, dst - mu_d
    u, sig, vt = np.linalg.svd(d0.T @ s0 / len(src))
    fix = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        fix[2, 2] = -1
    rot = u @ fix @ vt
    scale = np.trace(np.diag(sig) @ fix) / s0.var(0).sum()
    return (scale * (rot @ s0.T)).T + mu_d, rot


def mirror_pairs(canon: np.ndarray) -> np.ndarray:
    """For each point, the index of its left/right twin (itself on the midline)."""
    m = canon * np.array([-1.0, 1.0, 1.0])
    d = np.linalg.norm(canon[None, :, :] - m[:, None, :], axis=2)
    return d.argmin(1)


def make_face(points_px: np.ndarray, canon: np.ndarray, strength: float, symmetric: bool):
    # Image axes → model axes: y down → up, and MediaPipe's z (smaller = nearer
    # the camera) → +z out of the face.
    src = points_px * np.array([1.0, -1.0, -1.0])
    aligned, rot = align(src, canon)
    yaw = np.degrees(np.arctan2(rot[0, 2], rot[2, 2]))
    pitch = np.degrees(np.arcsin(np.clip(-rot[1, 2], -1, 1)))
    if abs(yaw) > 25 or abs(pitch) > 25:
        print(f"Note: the head is turned (yaw {yaw:.0f}°, pitch {pitch:.0f}°); "
              "a front-facing photo gives a truer face.")
    if symmetric:
        twin = mirror_pairs(canon)
        aligned = 0.5 * (aligned + aligned[twin] * np.array([-1.0, 1.0, 1.0]))
    return canon + strength * (aligned - canon)


def write_obj(verts: np.ndarray, faces_txt: list[str], photo: Path) -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# HUD avatar face made from a photo by tools/face_from_photo.py",
        f"# Photo: {photo.name}",
        "# Topology: MediaPipe canonical face model (Apache-2.0), 468 vertices.",
        "# Delete this file, or run the tool with --reset, to go back to the built-in face.",
    ]
    lines += [f"v {x:.4f} {y:.4f} {z:.4f}" for x, y, z in verts]
    lines += faces_txt
    tmp = OUT_PATH.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(OUT_PATH)


def save_photo(rgb: np.ndarray, pts: np.ndarray, photo: Path) -> None:
    """Crop a square portrait around the face and save it with its face points."""
    import json
    import cv2
    face = pts[:N_POINTS, :2]
    (x0, y0), (x1, y1) = face.min(0), face.max(0)
    fh = y1 - y0
    side = 2.4 * fh
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 + 0.22 * fh
    left, top = int(round(cx - side / 2)), int(round(cy - side / 2))
    side = int(round(side))
    h, w = rgb.shape[:2]
    pad = max(0, -left, -top, left + side - w, top + side - h)
    src = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE) if pad else rgb
    crop = src[top + pad: top + pad + side, left + pad: left + pad + side]
    k = PHOTO_SIZE / side
    crop = cv2.resize(crop, (PHOTO_SIZE, PHOTO_SIZE), interpolation=cv2.INTER_AREA)
    out = (pts - np.array([left, top, 0.0])) * k
    PHOTO_PATH.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("could not encode the portrait")
    buf.tofile(str(PHOTO_PATH))
    PHOTO_META.write_text(json.dumps({"source": photo.name, "size": PHOTO_SIZE,
                                      "points": np.round(out, 2).tolist()}), encoding="utf-8")


def remove_photo() -> bool:
    gone = False
    for path in (PHOTO_PATH, PHOTO_META, PHOTO_META.with_suffix(".cache.npz")):
        if path.exists():
            path.unlink()
            gone = True
    return gone


# ── preview ──────────────────────────────────────────────────────────────────
def render_preview(path: Path) -> None:
    """Built-in face beside the new one, drawn by the real avatar renderer."""
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtGui import QColor, QGuiApplication, QImage, QPainter
    app = QGuiApplication.instance() or QGuiApplication([])  # noqa: F841
    from core import avatar, photo_avatar

    side, gap = 420, 20
    img = QImage(side * 2 + gap, side, QImage.Format.Format_ARGB32)
    bg = QColor("#05080c")
    img.fill(bg)
    p = QPainter(img)
    for i, custom in enumerate((False, True)):
        avatar_mesh._CACHE = avatar_mesh.build_head(use_custom=custom)
        a = photo_avatar.make_avatar() if custom else avatar.HoloAvatar()
        for _ in range(30):
            a.step(1 / 30, 0.0, speaking=False)
        r = side / (a.SPAN + 0.5)
        a.paint(p, i * (side + gap) + side / 2, side * 0.08 + r, r,
                QColor("#00d4ff"), QColor("#ff9a3c"), bg)
    p.end()
    avatar_mesh._CACHE = None
    img.save(str(path))
    print(f"Preview (built-in left, new right): {path}")


# ── main ─────────────────────────────────────────────────────────────────────
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Give the HUD avatar the face from a photo.")
    ap.add_argument("photo", nargs="?", help="a photo with one clear, front-facing face")
    ap.add_argument("--strength", type=float, default=1.0,
                    help="how far to move from the standard face: 1 = as measured, "
                         "0.5 = halfway, 1.5 = exaggerated (default 1)")
    ap.add_argument("--no-symmetric", action="store_true",
                    help="keep the photo's left/right differences (default: make it symmetric)")
    ap.add_argument("--style", choices=("photo", "wireframe"), default="photo",
                    help="photo = show the photo itself, animated (default); "
                         "wireframe = the holographic wireframe head in this face's shape")
    ap.add_argument("--preview", metavar="PNG", help="also save a side-by-side picture")
    ap.add_argument("--download", action="store_true", help="download the landmark model")
    ap.add_argument("--reset", action="store_true", help="go back to the built-in face")
    a = ap.parse_args(argv)

    try:
        if a.reset:
            had_photo = remove_photo()
            if OUT_PATH.exists() or had_photo:
                if OUT_PATH.exists():
                    OUT_PATH.unlink()
                print("Custom face removed. Restart JARVIS to see the built-in face.")
            else:
                print("No custom face is set; JARVIS already uses the built-in face.")
            return 0
        if a.download:
            download_model()
            if not a.photo:
                return 0
        if not a.photo:
            ap.error("give a photo, or --download / --reset")
        if not 0.0 <= a.strength <= 3.0:
            ap.error("--strength must be between 0 and 3")

        photo = Path(a.photo)
        canon, faces_txt = load_canonical()
        rgb = read_image(photo)
        pts_all = detect_landmarks(rgb)
        pts = pts_all[:N_POINTS]
        verts = make_face(pts, canon, a.strength, symmetric=not a.no_symmetric)

        backup = OUT_PATH.read_bytes() if OUT_PATH.exists() else None
        write_obj(verts, faces_txt, photo)
        try:
            avatar_mesh.build_head(use_custom=True)
            avatar_mesh._check_landmarks(avatar_mesh._load_obj(OUT_PATH)[0])
        except Exception as e:
            if backup is None:
                OUT_PATH.unlink()
            else:
                OUT_PATH.write_bytes(backup)
            raise RuntimeError(f"the face from this photo did not pass the avatar's checks ({e}); "
                               "try a clearer, front-facing photo") from None
        moved = np.linalg.norm(verts - canon, axis=1).mean()
        print(f"New face saved: {OUT_PATH}  (average change {moved:.2f} units from the standard face)")
        if a.style == "photo":
            if len(pts_all) < N_POINTS + 10:
                raise RuntimeError("the landmark model returned no iris points; use --style wireframe")
            save_photo(rgb, pts_all, photo)
            print(f"Photo avatar saved: {PHOTO_PATH}")
        elif remove_photo():
            print("Photo avatar removed; the HUD will show the wireframe head.")
        if a.preview:
            render_preview(Path(a.preview))
        print("Restart JARVIS to see it. Undo with: python tools/face_from_photo.py --reset")
        return 0
    except Exception as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
