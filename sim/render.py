"""粒子の様子をGIFや静止画にする（Pillowのみ使用）。"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .config import SimConfig

COLORS = np.array([[40, 110, 220], [240, 150, 30]], np.uint8)  # 色0=青、色1=橙


def render_frame(x: np.ndarray, color: np.ndarray, theta: float, cfg: SimConfig, size: int = 360) -> Image.Image:
    img = np.full((size, size, 3), 255, np.uint8)
    px = np.clip((x[:, 0] * size).astype(int), 0, size - 2)
    py = np.clip(((1 - x[:, 1]) * size).astype(int), 0, size - 2)
    rgb = COLORS[color]
    for ox in (0, 1):
        for oy in (0, 1):
            img[py + oy, px + ox] = rgb
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)

    def to_px(p):
        return (p[0] * size, (1 - p[1]) * size)

    R = cfg.tank_radius
    d.ellipse([to_px((0.5 - R, 0.5 + R)), to_px((0.5 + R, 0.5 - R))], outline=(0, 0, 0), width=2)
    sx, sy = 0.5 + cfg.shaft_offset, 0.5
    for k in range(cfg.n_blades):
        phi = theta + 2 * math.pi * k / cfg.n_blades
        c, s = math.cos(phi), math.sin(phi)
        hw = cfg.blade_width / 2
        corners = [(0, -hw), (cfg.blade_length, -hw), (cfg.blade_length, hw), (0, hw)]
        d.polygon([to_px((sx + c * lx - s * ly, sy + s * lx + c * ly)) for lx, ly in corners], fill=(60, 60, 60))
    h = cfg.hub_radius
    d.ellipse([to_px((sx - h, sy + h)), to_px((sx + h, sy - h))], fill=(60, 60, 60))
    return im


def save_gif(path: Path, xs: np.ndarray, color: np.ndarray, thetas: np.ndarray, cfg: SimConfig, fps: int = 20) -> None:
    frames = [render_frame(x, color, float(t), cfg) for x, t in zip(xs, thetas)]
    frames = [f.quantize(colors=16, method=Image.Quantize.MEDIANCUT) for f in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)


def save_strip(path: Path, xs: np.ndarray, color: np.ndarray, thetas: np.ndarray, cfg: SimConfig,
               size: int = 300) -> None:
    """複数フレームを横に並べた1枚の画像（報告用）。"""
    ims = [render_frame(x, color, float(t), cfg, size=size) for x, t in zip(xs, thetas)]
    strip = Image.new("RGB", (size * len(ims), size), (255, 255, 255))
    for i, im in enumerate(ims):
        strip.paste(im, (i * size, 0))
    strip.save(path)
