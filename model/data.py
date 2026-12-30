"""データセットの読み込みと、モデルへの入力の組み立て。"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from .gns import BLADE, FLUID, WALL, GNSConfig

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "v1"
PLAN = ROOT / "experiments" / "dataset_v1_plan.json"


def load_plan() -> list[dict]:
    return json.loads(PLAN.read_text(encoding="utf-8"))["trajectories"]


def lowpass(a: np.ndarray, cutoff_hz: float, frame_dt: float = 0.01) -> np.ndarray:
    """時間方向（軸0）に、cutoff_hz より速い揺れを取り除く。位相がずれないよう前後両方向からかける。

    シミュレータは流体をわずかに圧縮できるものとして計算しているため、粒子の位置に約20Hzの
    音波のような細かい振動が乗る（振幅は粒子間隔の5%ほど）。加速度ではこれが支配的になるので取り除く。
    """
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, cutoff_hz, fs=1.0 / frame_dt, output="sos")
    return sosfiltfilt(sos, a.astype(np.float64), axis=0).astype(np.float32)


class Trajectory:
    """1本の軌道。位置はGPUではなくメモリ（numpy）に置き、必要なコマだけ取り出す。"""

    def __init__(self, entry: dict, radius: float, max_frames: int | None = None, smooth_hz: float = 0.0):
        c = entry["config"]
        d = np.load(DATA / entry["id"] / "trajectory.npz")
        sl = slice(None, max_frames)
        self.id, self.split, self.shape = entry["id"], entry["split"], entry["shape"]
        self.x = d["x"][sl]                                   # [T+1, Nf, 2]
        self.color = d["color"]
        self.theta = d["log_theta"][sl].astype(np.float64)
        self.omega = d["log_omega"][sl].astype(np.float32)
        self.torque = d["log_torque"][sl].astype(np.float32)  # torque[f] はコマ f-1 → f の平均トルク
        self.work = d["log_work"][sl].astype(np.float32)
        self.mixing = d["log_mixing"][sl].astype(np.float32)
        if smooth_hz > 0:
            self.x = lowpass(self.x, smooth_hz)
            self.torque[1:] = lowpass(self.torque[1:], smooth_hz)
        self.blade_body = d["blade_body"]
        wall = d["wall_x"]
        self.tank_radius = 0.4
        self.wall_full = wall
        # 壁の粒子は、流体粒子と辺でつながりうる内側の層だけ使う
        self.wall = wall[np.linalg.norm(wall - 0.5, axis=1) < self.tank_radius + radius]
        self.shaft = np.array([0.5 + c["shaft_offset"], 0.5], np.float32)
        self.mu = float(c["mu0"])
        self.config = c
        self.n_fluid, self.n_blade, self.n_wall = self.x.shape[1], len(self.blade_body), len(self.wall)
        self.node_type = np.concatenate([np.full(self.n_fluid, FLUID), np.full(self.n_blade, BLADE),
                                         np.full(self.n_wall, WALL)]).astype(np.int64)

    def __len__(self) -> int:
        return self.x.shape[0]

    def blade_pos(self, frame: int) -> np.ndarray:
        t = self.theta[frame]
        c, s = math.cos(t), math.sin(t)
        rot = np.array([[c, s], [-s, c]], np.float32)
        return self.blade_body @ rot + self.shaft

    def cond(self, frame: int, stride: int) -> np.ndarray:
        """条件：粘度（対数）、今の角速度、次のステップの角速度。おおよそ±1の範囲に収める。"""
        nxt = min(frame + stride, len(self) - 1)
        return np.array([(math.log10(self.mu) + 1.3) / 0.5, self.omega[frame] / 4.0, self.omega[nxt] / 4.0], np.float32)


def assemble(traj: Trajectory, fluid_hist: torch.Tensor, frame: int, cfg: GNSConfig, device) -> dict:
    """モデルへの入力を作る。

    fluid_hist: 流体粒子の位置の履歴 [history+1, Nf, 2]（最後が現在＝frame）。学習ではノイズを加えたもの、
    ロールアウトではモデル自身の予測を入れる。羽根と壁の位置は軌道の記録（＝操作として既知）から作る。
    """
    K, s = cfg.history, cfg.stride
    blade = torch.from_numpy(np.stack([traj.blade_pos(frame + (i - K) * s) for i in range(K + 2)])).to(device)
    wall = torch.from_numpy(traj.wall).to(device)
    pos = torch.cat([fluid_hist[-1], blade[K], wall])
    vel_f = fluid_hist[1:] - fluid_hist[:-1]                      # [K, Nf, 2]
    vel_b = blade[1:K + 1] - blade[:K]
    vel_w = torch.zeros(K, traj.n_wall, 2, device=device)
    vel_hist = torch.cat([vel_f, vel_b, vel_w], dim=1).permute(1, 0, 2)  # [N, K, 2]
    next_disp = torch.cat([torch.zeros(traj.n_fluid, 2, device=device), blade[K + 1] - blade[K],
                           torch.zeros(traj.n_wall, 2, device=device)])
    return {"pos": pos, "vel_hist": vel_hist, "next_disp": next_disp,
            "node_type": torch.from_numpy(traj.node_type).to(device),
            "cond": torch.from_numpy(traj.cond(frame, s)).to(device)}


def torque_target(traj: Trajectory, frame: int, stride: int) -> float:
    """frame → frame+stride の間の平均トルク。"""
    return float(traj.torque[frame + 1: frame + stride + 1].mean())


def compute_stats(trajs: list[Trajectory], stride: int, n_samples: int = 200, seed: int = 0) -> dict:
    """速度（1ステップの移動量）と加速度の標準偏差。入力と出力の正規化に使う。"""
    rng = np.random.default_rng(seed)
    vel, acc = [], []
    for _ in range(n_samples):
        t = trajs[rng.integers(len(trajs))]
        f = int(rng.integers(stride, len(t) - stride))
        v0 = t.x[f] - t.x[f - stride]
        v1 = t.x[f + stride] - t.x[f]
        vel.append(v1)
        acc.append(v1 - v0)
    return {"vel_std": float(np.concatenate(vel).std()), "acc_std": float(np.concatenate(acc).std())}
