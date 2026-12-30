"""流体の粒子が羽根を通り抜けている量を測る（長い羽根で均一度を高めに外す原因を調べるための診断）。

羽根と一緒に回る座標で見た粒子の角度が、羽根の腕の位置をまたいだら「通り抜け」と数える。
羽根の先端より外側を回り込む動きは数えない（軸からの距離が羽根の長さの80%より内側の粒子だけ対象）。
正解のシミュレーションでは羽根は固体なので、通り抜けはほぼ0のはず。

使い方：python -m experiments.stage4_crossing <モデル名> <軌道id> ...
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from model.data import Trajectory, load_plan
from model.rollout import load_model, rollout

ROOT = Path(__file__).resolve().parents[1]


def crossing_rate(x: np.ndarray, traj: Trajectory, frames: np.ndarray) -> tuple[float, np.ndarray]:
    """x: [ステップ, 粒子, 2]。戻り値：（羽根の届く範囲にいる粒子のうち1秒あたりに通り抜けた割合、時間ごとの値）"""
    n, L = traj.config["n_blades"], traj.config["blade_length"]
    period = 2 * np.pi / n
    # 腕の向き（羽根の座標）を境界粒子から求める
    b = traj.blade_body
    far = b[np.linalg.norm(b, axis=1) > 0.7 * L]
    arm0 = np.arctan2(far[:, 1], far[:, 0]) % period
    arm0 = float(np.angle(np.exp(1j * arm0 * n).mean()) / n)     # 周期をまたぐ平均
    d = x - traj.shaft
    r = np.linalg.norm(d, axis=2)
    psi = (np.arctan2(d[..., 1], d[..., 0]) - traj.theta[frames][:, None] - arm0 + period / 2) % period
    inside = (r > 0.04) & (r < 0.8 * L)
    both = inside[1:] & inside[:-1]
    # 腕は psi = period/2 にある。1ステップで腕をまたいだ粒子を数える（周期の端をまたぐ動きは腕の通過ではない）
    cross = both & ((psi[1:] - period / 2) * (psi[:-1] - period / 2) < 0) & (np.abs(psi[1:] - psi[:-1]) < period / 2)
    per_step = cross.sum(1) / np.maximum(both.sum(1), 1)
    dt = (frames[1] - frames[0]) * 0.01
    return float(per_step.mean() / dt), per_step / dt


def main() -> None:
    name, ids = sys.argv[1], sys.argv[2:]
    device = torch.device("cuda")
    model = load_model(ROOT / "checkpoints" / name, device)
    plan = {e["id"]: e for e in load_plan()}
    res = {}
    for i in ids:
        traj = Trajectory(plan[i], model.cfg.radius, None, model.cfg.smooth_hz)
        pred = rollout(model, traj, device)
        fr = pred["frames"]
        cp, _ = crossing_rate(pred["x"], traj, fr)
        ct, _ = crossing_rate(traj.x[fr], traj, fr)
        res[i] = {"steps": len(fr) - 1, "cross_per_s_pred": cp, "cross_per_s_true": ct}
        print(f"{i}: 1秒あたりに羽根を通り抜ける粒子の割合  予測 {cp:.4f} / 正解 {ct:.4f}", flush=True)
    out = ROOT / "reports" / "stage4" / f"crossing_{name}.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
