"""Deterministic frame renderer used by the Compositor (Requirement 13).

No generative model is called here. Everything is arithmetic on pixels: backgrounds, Ken Burns motion, scrims, text
layers loaded from bundled font files, transitions. The same inputs always produce the same frames.
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import config, media

W, H, FPS = config.FRAME_W, config.FRAME_H, config.FPS


# ----------------------------------------------------------------------------- colour
def hex_rgb(value: str) -> Tuple[int, int, int]:
    v = value.lstrip("#")
    return int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16)


def luminance(rgb: np.ndarray) -> np.ndarray:
    """WCAG relative luminance of an array (..., 3) of 0-255 sRGB values."""
    c = rgb.astype(np.float32) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]


def lum_of(rgb: Tuple[int, int, int]) -> float:
    return float(luminance(np.array([[rgb]], dtype=np.uint8))[0, 0])


def contrast_ratio(l1: float, l2: float) -> float:
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


# ----------------------------------------------------------------------------- easing
def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


def ease(name: str, x: float) -> float:
    x = _clamp(x)
    if name == "easeOutQuart":
        return 1 - (1 - x) ** 4
    if name == "easeInOutCubic":
        return 4 * x ** 3 if x < 0.5 else 1 - ((-2 * x + 2) ** 3) / 2
    if name == "easeOutBack":
        c1 = 1.70158
        c3 = c1 + 1
        return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2
    return 1 - (1 - x) ** 3  # easeOutCubic


# ----------------------------------------------------------------------------- fonts and text
_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}


def load_font(file_name: str, size: int) -> ImageFont.FreeTypeFont:
    key = (file_name, size)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(str(config.FONT_DIR / file_name), size)
    return _FONT_CACHE[key]


def wrap_text(text: str, font: ImageFont.FreeTypeFont, max_w: float) -> List[str]:
    words = text.split()
    lines: List[str] = []
    cur = ""
    for w in words:
        trial = (cur + " " + w).strip()
        if cur and font.getlength(trial) > max_w:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


def balance_lines(text: str, font: ImageFont.FreeTypeFont, max_w: float, n_lines: int) -> List[str]:
    """Wraps into n_lines lines of similar length (avoids one-word last lines)."""
    words = text.split()
    if n_lines <= 1 or len(words) <= 1:
        return [text]
    total = font.getlength(text)
    target = total / n_lines
    lines: List[str] = []
    cur = ""
    for w in words:
        trial = (cur + " " + w).strip()
        if cur and font.getlength(trial) > target * 1.08 and len(lines) < n_lines - 1:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    if cur:
        lines.append(cur)
    if any(font.getlength(l) > max_w for l in lines):
        return wrap_text(text, font, max_w)
    return lines


def fit_text(text: str, font_file: str, max_w: int, max_h: int, max_lines: int, max_size: int, min_size: int,
             line_gap: float = 1.12) -> Optional[Dict[str, Any]]:
    """Largest font size at which the text wraps into at most max_lines and fits max_h. None when it cannot fit."""
    size = max_size
    while size >= min_size:
        fnt = load_font(font_file, size)
        base = wrap_text(text, fnt, max_w)
        if len(base) <= max_lines:
            lines = balance_lines(text, fnt, max_w, len(base)) if len(base) > 1 else base
            line_h = int(size * line_gap)
            height = line_h * len(lines)
            width = int(max(fnt.getlength(l) for l in lines))
            if height <= max_h and width <= max_w:
                return {"lines": lines, "size": size, "line_h": line_h, "w": width, "h": height}
        size -= 2
    return None


def render_text_layer(lines: List[str], font_file: str, size: int, color: Tuple[int, int, int], align: str, block_w: int,
                      line_h: int, shadow: bool, accent_underline: Optional[Tuple[int, int, int]] = None,
                      pill: Optional[Tuple[Tuple[int, int, int], float]] = None) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Returns an RGBA array and the (dx, dy) offset of the text origin inside it."""
    fnt = load_font(font_file, size)
    pad = 28 if shadow else 6
    ppad_x, ppad_y = (34, 18) if pill else (0, 0)
    inner_w = block_w
    layer_w = inner_w + 2 * (pad + ppad_x)
    layer_h = line_h * len(lines) + 2 * (pad + ppad_y) + (14 if accent_underline else 0)
    img = Image.new("RGBA", (layer_w, layer_h), (0, 0, 0, 0))
    if pill:
        widest = max(fnt.getlength(l) for l in lines)
        pw = int(widest + 2 * ppad_x)
        ph = int(line_h * len(lines) + 2 * ppad_y)
        # the text block starts at pad + ppad_x; the pill extends ppad_x to the left of the widest line
        px = pad + (inner_w - int(widest)) // 2 if align == "center" else pad
        rect = Image.new("RGBA", (layer_w, layer_h), (0, 0, 0, 0))
        ImageDraw.Draw(rect).rounded_rectangle((px, pad, px + pw, pad + ph), radius=min(40, ph // 2),
                                                fill=pill[0] + (int(255 * pill[1]),))
        img = Image.alpha_composite(img, rect)
    if shadow:
        sh = Image.new("RGBA", (layer_w, layer_h), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh)
        for i, line in enumerate(lines):
            lw = fnt.getlength(line)
            x = pad + ppad_x + ((inner_w - lw) / 2 if align == "center" else 0)
            sd.text((x, pad + ppad_y + i * line_h + 4), line, font=fnt, fill=(0, 0, 0, 190))
        sh = sh.filter(ImageFilter.GaussianBlur(10))
        img = Image.alpha_composite(img, sh)
    d = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        lw = fnt.getlength(line)
        x = pad + ppad_x + ((inner_w - lw) / 2 if align == "center" else 0)
        y = pad + ppad_y + i * line_h
        d.text((x, y), line, font=fnt, fill=color + (255,))
    if accent_underline:
        widest = max(fnt.getlength(l) for l in lines)
        x0 = pad + ((inner_w - widest) / 2 if align == "center" else 0)
        y0 = pad + line_h * len(lines) + 4
        d.rounded_rectangle((x0, y0, x0 + min(widest, 220), y0 + 6), radius=3, fill=accent_underline + (255,))
    return np.asarray(img).copy(), (pad + ppad_x, pad + ppad_y)


# ----------------------------------------------------------------------------- blending
def blend_layer(frame: np.ndarray, layer: np.ndarray, x: int, y: int, opacity: float) -> None:
    if opacity <= 0.004:
        return
    h, w = layer.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    sub = layer[y0 - y:y1 - y, x0 - x:x1 - x]
    a = sub[..., 3:4].astype(np.float32) * (opacity / 255.0)
    region = frame[y0:y1, x0:x1].astype(np.float32)
    out = region + (sub[..., :3].astype(np.float32) - region) * a
    frame[y0:y1, x0:x1] = np.clip(out, 0, 255).astype(np.uint8)


def apply_mask(frame: np.ndarray, mask: np.ndarray, x: int, y: int, rgb: Tuple[int, int, int], alpha: float) -> None:
    """Blends a colour into the frame through a 0-1 float mask placed at (x, y)."""
    if alpha <= 0.004:
        return
    h, w = mask.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    m = mask[y0 - y:y1 - y, x0 - x:x1 - x][..., None] * alpha
    region = frame[y0:y1, x0:x1].astype(np.float32)
    color = np.array(rgb, dtype=np.float32)
    frame[y0:y1, x0:x1] = np.clip(region + (color - region) * m, 0, 255).astype(np.uint8)


def feather_mask(w: int, h: int, feather: int) -> np.ndarray:
    xs = np.minimum(np.arange(w), np.arange(w)[::-1]).astype(np.float32)
    ys = np.minimum(np.arange(h), np.arange(h)[::-1]).astype(np.float32)
    fx = np.clip(xs / max(1, feather), 0, 1)
    fy = np.clip(ys / max(1, feather), 0, 1)
    m = np.outer(fy, fx)
    return (m * m * (3 - 2 * m)).astype(np.float32)  # smoothstep


def band_mask(w: int, h: int, plateau_top: int, plateau_bottom: int) -> np.ndarray:
    """Full-width shade: 1.0 across the plateau rows, easing to 0 at the top and bottom edges."""
    ys = np.arange(h, dtype=np.float32)
    up = np.clip(ys / max(1.0, plateau_top), 0, 1)
    down = np.clip((h - 1 - ys) / max(1.0, h - 1 - plateau_bottom), 0, 1)
    prof = np.minimum(up, down)
    prof = prof * prof * (3 - 2 * prof)
    return np.repeat(prof[:, None], w, axis=1).astype(np.float32)


BOTTOM_ROWS = 760


def bottom_profile() -> np.ndarray:
    """Row weights of the shade behind plain captions: ramps in over 240 rows, then stays solid to the bottom edge."""
    return band_mask(1, BOTTOM_ROWS, 240, BOTTOM_ROWS - 1)[:, 0]


def vertical_gradient(h: int, top_alpha: float, bottom_alpha: float) -> np.ndarray:
    col = np.linspace(top_alpha, bottom_alpha, h, dtype=np.float32)
    return np.repeat(col[:, None], W, axis=1)


# ----------------------------------------------------------------------------- backgrounds
class TypoBG:
    """Palette gradient with a slow accent glow. Rendered at low resolution then upscaled (smooth by nature)."""

    LW, LH = 216, 384

    def __init__(self, design: Dict[str, Any], seed: int):
        self.bg = np.array(hex_rgb(design["palette"]["bg"]), dtype=np.float32)
        self.bg2 = np.array(hex_rgb(design["palette"]["bg2"]), dtype=np.float32)
        self.accent = np.array(hex_rgb(design["palette"]["accent"]), dtype=np.float32)
        self.phase = (seed % 628) / 100.0
        xs = np.linspace(0, 1, self.LW, dtype=np.float32)[None, :]
        ys = np.linspace(0, 1, self.LH, dtype=np.float32)[:, None]
        self.xs, self.ys = np.broadcast_arrays(xs, ys)
        rng = np.random.default_rng(seed)
        self.noise = [rng.integers(-2, 3, size=(H, W), dtype=np.int8) for _ in range(3)]
        self.light = design["theme"] == "light"

    def frame(self, t: float, index: int = 0) -> np.ndarray:
        g = np.clip(self.xs * 0.30 + self.ys * 0.70 + 0.06 * math.sin(t * 0.6 + self.phase), 0, 1)[..., None]
        base = self.bg * (1 - g) + self.bg2 * g
        cx = 0.5 + 0.24 * math.sin(0.33 * t + self.phase)
        cy = 0.40 + 0.16 * math.cos(0.27 * t + self.phase)
        d2 = ((self.xs - cx) ** 2) * 0.55 + ((self.ys - cy) ** 2) * 0.30
        glow = np.exp(-d2 / 0.07)[..., None] * (0.14 if self.light else 0.22)
        low = base * (1 - glow) + self.accent * glow
        img = Image.fromarray(np.clip(low, 0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
        out = np.asarray(img).astype(np.int16) + self.noise[index % 3][..., None]
        return np.clip(out, 0, 255).astype(np.uint8)


class CoverBG:
    """A still filling the frame with deterministic Ken Burns motion (pan, zoom, crop)."""

    def __init__(self, path: Path, camera: str, kb: float, zoom_offset: float, total: float):
        im = Image.open(path).convert("RGB")
        w, h = im.size
        s0 = max(W / w, H / h)
        self.prep = im.resize((max(W, int(math.ceil(w * s0))), max(H, int(math.ceil(h * s0)))), Image.LANCZOS)
        self.camera, self.kb, self.zoff, self.total = camera, kb, zoom_offset, max(0.5, total)
        self.pw, self.ph = self.prep.size

    def params(self, t: float) -> Tuple[float, float, float]:
        p = ease("easeInOutCubic", t / self.total)
        z0 = 1.0 + self.zoff
        if self.camera == "push_in":
            z, fx, fy = z0 + self.kb * p, 0.0, 0.0
        elif self.camera == "pull_out":
            z, fx, fy = z0 + self.kb * (1 - p), 0.0, 0.0
        elif self.camera == "drift_left":
            z, fx, fy = z0 + self.kb * 0.6, 0.5 - p, 0.0
        elif self.camera == "drift_right":
            z, fx, fy = z0 + self.kb * 0.6, p - 0.5, 0.0
        else:  # drift_up
            z, fx, fy = z0 + self.kb * 0.6, 0.0, 0.5 - p
        return z, fx, fy

    def frame(self, t: float, index: int = 0) -> np.ndarray:
        z, fx, fy = self.params(t)
        vw, vh = W / z, H / z
        slack_x, slack_y = max(0.0, self.pw - vw), max(0.0, self.ph - vh)
        cx = self.pw / 2 + fx * slack_x * 0.9
        cy = self.ph / 2 + fy * slack_y * 0.9
        cx = min(max(cx, vw / 2), self.pw - vw / 2)
        cy = min(max(cy, vh / 2), self.ph - vh / 2)
        a = 1.0 / z
        data = (a, 0, cx - (W / 2) * a, 0, a, cy - (H / 2) * a)
        return np.asarray(self.prep.transform((W, H), Image.AFFINE, data, resample=Image.BICUBIC))


class CardBG:
    """Source image shown as a card over a blurred, darkened copy of itself. Used when a cover crop would lose too much."""

    def __init__(self, path: Path, bbox: Tuple[int, int, int, int], kb: float, total: float, design: Dict[str, Any]):
        im = Image.open(path).convert("RGB")
        w, h = im.size
        s0 = max(W / w, H / h)
        bgimg = im.resize((int(math.ceil(w * s0)), int(math.ceil(h * s0))), Image.LANCZOS)
        left, top = (bgimg.width - W) // 2, (bgimg.height - H) // 2
        bgimg = bgimg.crop((left, top, left + W, top + H)).filter(ImageFilter.GaussianBlur(38))
        arr = np.asarray(bgimg).astype(np.float32)
        # Tint the blur toward the Design_System so source scenes keep the same look as the rest of the video.
        pal_bg = np.array(hex_rgb(design["palette"]["bg"]), dtype=np.float32)
        pal_bg2 = np.array(hex_rgb(design["palette"]["bg2"]), dtype=np.float32)
        ramp = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
        if design["theme"] == "light":
            # text on photos is light in light themes, so the card scene stays dark and warm
            scrim = np.array(hex_rgb(design["palette"]["scrim"]), dtype=np.float32)
            brand = scrim * 0.80 + pal_bg2 * 0.20 * (0.6 + 0.4 * ramp)
        else:
            brand = pal_bg * (1 - ramp) + pal_bg2 * ramp
        arr = arr * 0.22 + brand * 0.78
        x, y, bw, bh = bbox
        self.bbox = bbox
        scale = min(bw / w, bh / h)
        self.cw, self.ch = int(w * scale), int(h * scale)
        self.card = im.resize((int(self.cw * 1.12), int(self.ch * 1.12)), Image.LANCZOS)
        self.cx = x + bw // 2
        self.cy = y + bh // 2
        radius = 34
        mask = Image.new("L", (self.card.width, self.card.height), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, self.card.width, self.card.height), radius=int(radius * 1.12), fill=255)
        self.mask = mask
        # soft shadow baked into the static background
        sh = Image.new("L", (W, H), 0)
        ImageDraw.Draw(sh).rounded_rectangle((self.cx - self.cw // 2 + 10, self.cy - self.ch // 2 + 34,
                                              self.cx + self.cw // 2 - 10, self.cy + self.ch // 2 + 34), radius=radius, fill=210)
        sh = np.asarray(sh.filter(ImageFilter.GaussianBlur(34))).astype(np.float32)[..., None] / 255.0
        arr = arr * (1 - sh * 0.75) + 0 * sh
        self.static = np.clip(arr, 0, 255).astype(np.uint8)
        self.kb, self.total = kb, max(0.5, total)

    def frame(self, t: float, index: int = 0) -> np.ndarray:
        p = ease("easeInOutCubic", t / self.total)
        s = (1.0 + self.kb * 0.55 * p) / 1.12
        w, h = int(self.card.width * s), int(self.card.height * s)
        card = self.card.resize((w, h), Image.BICUBIC)
        m = self.mask.resize((w, h), Image.BICUBIC)
        frame = Image.fromarray(self.static.copy())
        frame.paste(card, (self.cx - w // 2, self.cy - h // 2), m)
        return np.asarray(frame)


class VideoBG:
    """Streams frames of a generated clip. Frames are requested in increasing order."""

    def __init__(self, path: Path, seconds: float):
        self.path = Path(path)
        self.seconds = seconds
        self.proc: Optional[subprocess.Popen] = None
        self.idx = -1
        self.last: Optional[np.ndarray] = None
        self.done = False

    def _open(self) -> None:
        cmd = [media.ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(self.path), "-an",
               "-vf", "scale=%d:%d:force_original_aspect_ratio=increase,crop=%d:%d" % (W, H, W, H), "-r", str(FPS),
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.idx = -1

    def frame(self, t: float, index: int = 0) -> np.ndarray:
        want = max(0, int(round(t * FPS)))
        if self.proc is None or want < self.idx:
            self.close()
            self._open()
            self.done = False
        size = W * H * 3
        while self.idx < want and not self.done:
            buf = self.proc.stdout.read(size) if self.proc and self.proc.stdout else b""
            if len(buf) < size:
                self.done = True
                break
            self.last = np.frombuffer(buf, dtype=np.uint8).reshape(H, W, 3)
            self.idx += 1
        if self.last is None:
            return np.zeros((H, W, 3), dtype=np.uint8)
        return self.last.copy()

    def close(self) -> None:
        if self.proc is not None:
            try:
                self.proc.kill()
            except OSError:
                pass
            self.proc = None


# ----------------------------------------------------------------------------- scene renderer
class SceneRenderer:
    def __init__(self, spec: Dict[str, Any], design: Dict[str, Any], run_dir: Path):
        self.spec, self.design, self.run_dir = spec, design, Path(run_dir)
        self.duration = spec["duration"]
        self.motion = design["motion"]
        self.layout = spec["layout"]
        bg = spec["bg"]
        kb = float(self.motion["ken_burns"])
        total = self.duration + 0.6
        self.bg_mode = bg["mode"]
        if bg["mode"] == "typographic":
            self.bg = TypoBG(design, spec["seed"])
        elif bg["mode"] == "video":
            self.bg = VideoBG(self.run_dir / bg["video"], bg.get("video_seconds") or self.duration)
        elif bg["mode"] == "card":
            self.bg = CardBG(self.run_dir / bg["image"], tuple(self.layout["card"]), kb, total, design)
        else:
            zp = float(spec.get("zoom_progress", 0.0))
            zoom_offset = (0.02 if spec["camera"] == "push_in" else 0.06) + 0.10 * zp
            self.bg = CoverBG(self.run_dir / bg["image"], spec["camera"], kb, zoom_offset, total)
        self.light_bg = design["theme"] == "light" and bg["mode"] == "typographic"
        self.palette = {k: hex_rgb(v) for k, v in design["palette"].items()}
        self.elements = []
        for el in self.layout["elements"]:
            if el.get("kind") == "bar":
                layer = np.zeros((el["line_h"], el["block_w"], 4), dtype=np.uint8)
                layer[..., :3] = el["color"]
                layer[..., 3] = 255
                ox = oy = 0
            else:
                layer, (ox, oy) = render_text_layer(
                    el["lines"], el["font"], el["size"], tuple(el["color"]), el["align"], el["block_w"], el["line_h"],
                    shadow=el.get("shadow", False), accent_underline=tuple(el["underline"]) if el.get("underline") else None,
                    pill=(tuple(el["pill"][0]), el["pill"][1]) if el.get("pill") else None)
            self.elements.append({**el, "layer": layer, "ox": ox, "oy": oy})
        self.panel_masks = []
        for pm in self.layout.get("panels", []):
            x0, y0, x1, y1 = pm["bbox"]
            if pm.get("mode") == "band":
                self.panel_masks.append((band_mask(x1 - x0, y1 - y0, pm["plateau"][0], pm["plateau"][1]), x0, y0, pm["alpha"]))
            else:
                self.panel_masks.append((feather_mask(x1 - x0, y1 - y0, pm["feather"]), x0, y0, pm["alpha"]))
        self.band_top = vertical_gradient(520, 0.42, 0.0)
        self.band_bottom = vertical_gradient(640, 0.0, 0.52)
        self.scrim_rgb = self.palette["scrim"]
        self.bottom_alpha = self.layout.get("bottom_alpha", 0.0)
        self.bottom_mask = np.repeat(bottom_profile()[:, None], W, axis=1)

    # -- backgrounds
    def background(self, t: float, index: int = 0) -> np.ndarray:
        frame = self.bg.frame(t, index)
        if not isinstance(frame, np.ndarray) or not frame.flags.writeable:
            frame = np.array(frame)
        if self.bg_mode in ("cover", "video"):
            apply_mask(frame, self.band_top, 0, 0, self.scrim_rgb, 1.0)
        return frame

    def sample_background(self, t: float) -> np.ndarray:
        """Background without scrims or text. Used for contrast planning."""
        if self.bg_mode == "video":
            proc = media.run(["-ss", "%.3f" % max(0.0, min(t, (self.spec["bg"].get("video_seconds") or self.duration) - 0.1)),
                              "-i", str(self.run_dir / self.spec["bg"]["video"]), "-frames:v", "1",
                              "-vf", "scale=%d:%d:force_original_aspect_ratio=increase,crop=%d:%d" % (W, H, W, H),
                              "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=False)
            buf = proc.stdout
            if len(buf) >= W * H * 3:
                return np.frombuffer(buf[:W * H * 3], dtype=np.uint8).reshape(H, W, 3).copy()
            return np.zeros((H, W, 3), dtype=np.uint8)
        frame = self.bg.frame(t, 0)
        return np.array(frame)

    # -- frame
    def frame(self, t: float, index: int = 0) -> np.ndarray:
        frame = self.background(t, index)
        if self.bg_mode in ("cover", "video"):
            apply_mask(frame, self.band_bottom, 0, H - 640, self.scrim_rgb, 1.0)
        if self.bottom_alpha > 0:
            apply_mask(frame, self.bottom_mask, 0, H - BOTTOM_ROWS, self.scrim_rgb, self.bottom_alpha)
        for mask, x0, y0, alpha in self.panel_masks:
            apply_mask(frame, mask, x0, y0, self.scrim_rgb, alpha)
        ease_name = self.motion["easing"]
        for el in self.elements:
            s, e = el["start"], el["end"]
            if t < s or t > e:
                continue
            t_in = float(el.get("in_s", self.motion["text_in_s"]))
            if el.get("reveal", True):
                prog = _clamp((t - s) / t_in)
                alpha = _clamp((t - s) / min(0.22, t_in))
                dy = int(round((1 - ease(ease_name, prog)) * el.get("travel", 22)))
            else:
                alpha, dy = 1.0, 0
            fade_out = el.get("fade_out", 0.22)
            if fade_out > 0:
                alpha = min(alpha, _clamp((e - t) / fade_out))
            blend_layer(frame, el["layer"], el["x"] - el["ox"], el["y"] - el["oy"] + dy, alpha)
        prog_info = self.spec.get("progress")
        if prog_info:
            idx, count = prog_info
            frac = (idx + _clamp(t / max(0.1, self.duration))) / float(count)
            bar = np.zeros((6, W - 2 * config.SAFE_LEFT - 24, 4), dtype=np.uint8)
            bar[..., :3] = self.palette["text"]
            bar[..., 3] = 70
            blend_layer(frame, bar, config.SAFE_LEFT + 12, config.SAFE_TOP + 8, 1.0)
            fill_w = max(2, int(bar.shape[1] * frac))
            fill = np.zeros((6, fill_w, 4), dtype=np.uint8)
            fill[..., :3] = self.palette["accent"]
            fill[..., 3] = 255
            blend_layer(frame, fill, config.SAFE_LEFT + 12, config.SAFE_TOP + 8, 1.0)
        return frame

    def close(self) -> None:
        if hasattr(self.bg, "close"):
            self.bg.close()


# ----------------------------------------------------------------------------- transitions
def transition_frame(kind: str, prev_frame: np.ndarray, cur_frame: np.ndarray, p: float, easing: str) -> np.ndarray:
    e = ease("easeInOutCubic", p)
    if kind == "push":
        shift = int(round(H * e))  # rows of the new frame that have entered from below
        out = prev_frame.copy()
        par = int(round(shift * 0.30))  # the old frame drifts up slowly (parallax)
        if par > 0:
            out[:H - par] = prev_frame[par:]
        if shift > 0:
            out[H - shift:] = cur_frame[:shift]
        return out
    # crossfade
    return np.clip(prev_frame.astype(np.float32) * (1 - e) + cur_frame.astype(np.float32) * e, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- segment worker
def render_segment(job: Dict[str, Any]) -> Dict[str, Any]:
    """Renders frames [n0, n1) of one scene to a lossless-ish H.264 segment. Runs in a worker process."""
    spec, prev = job["spec"], job.get("prev")
    design, run_dir = job["design"], Path(job["run_dir"])
    n0, n1 = job["n0"], job["n1"]
    out_path = Path(job["out"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cur = SceneRenderer(spec, design, run_dir)
    prev_r = SceneRenderer(prev, design, run_dir) if prev else None
    trans_kind = spec["transition"] if prev else "cut"
    trans_s = float(design["motion"]["transition_s"]) if trans_kind != "cut" else 0.0
    cmd = [media.ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "%dx%d" % (W, H), "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "12",
           "-pix_fmt", "yuv420p", "-x264-params", "open-gop=0:keyint=%d:min-keyint=%d" % (FPS, FPS), "-r", str(FPS), str(out_path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    frames = 0
    try:
        for n in range(n0, n1):
            t = n / float(FPS) - spec["start"]
            frame = cur.frame(max(0.0, t), n)
            if prev_r is not None and trans_s > 0 and t < trans_s:
                pframe = prev_r.frame(prev["duration"] + max(0.0, t), n)
                frame = transition_frame(trans_kind, pframe, frame, t / trans_s, design["motion"]["easing"])
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            frames += 1
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", "replace")
        proc.wait(timeout=120)
        if proc.returncode != 0:
            raise RuntimeError("segment encode failed: %s" % err[-600:])
    finally:
        cur.close()
        if prev_r is not None:
            prev_r.close()
        if proc.poll() is None:
            proc.kill()
    return {"scene": spec["id"], "frames": frames, "path": str(out_path)}
