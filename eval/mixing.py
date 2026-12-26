"""混合の均一度。シミュレータの結果にも世界モデルの予測にも同じ関数を使う。"""
from __future__ import annotations

import numpy as np


def mixing_index(
    x: np.ndarray,
    color: np.ndarray,
    tank_radius: float,
    n_cells: int = 12,
    min_count: int = 8,
    center: float = 0.5,
) -> float:
    """槽を n_cells × n_cells の格子に区切り、各セルの色1の割合のばらつきから均一度を求める。

    均一度 = 1 − (セル間の分散) / (全体の割合 × (1 − 全体の割合))
    完全分離で0、完全混合で1。

    注意：1セルの粒子数 n が有限なので、完全にランダムに混ざっても分散は 0 にならず、
    均一度の上限はおよそ 1 − 1/n になる。粒子数が min_count 未満のセルは除く。
    """
    lo = center - tank_radius
    cell = np.floor((x - lo) / (2 * tank_radius) * n_cells).astype(int)
    ok = np.all((cell >= 0) & (cell < n_cells), axis=1)
    flat = cell[ok, 0] * n_cells + cell[ok, 1]
    c = color[ok].astype(np.float64)
    count = np.bincount(flat, minlength=n_cells * n_cells)
    ones = np.bincount(flat, weights=c, minlength=n_cells * n_cells)
    use = count >= min_count
    frac = ones[use] / count[use]
    weight = count[use] / count[use].sum()
    mean = float(np.sum(weight * frac))
    var = float(np.sum(weight * (frac - mean) ** 2))
    denom = mean * (1 - mean)
    if denom <= 0:
        return float("nan")
    return 1.0 - var / denom


def mixing_curve(xs: np.ndarray, color: np.ndarray, tank_radius: float, **kw) -> np.ndarray:
    """軌道（フレーム × 粒子 × 2）の各フレームの均一度。"""
    return np.array([mixing_index(x, color, tank_radius, **kw) for x in xs])
