"""密度の制約（model/constraints.py）の上限を、学習用データの正解から決める。

学習用の軌道から時刻をまんべんなく取り、各流体粒子のまわりの密度（半径 h 以内の重みつき粒子数）を計算する。
上限は「正解の粒子の99.9%がこれ以下」の値にする。つまり正解ではほぼ働かず、正解に現れない詰まりだけを直す。
検証用・テスト用・設計探索用のデータは使わない。

使い方：python -m experiments.calibrate_density
"""
import json
from pathlib import Path

import numpy as np
import torch

from model.constraints import Constraints
from model.data import Trajectory, load_plan

ROOT = Path(__file__).resolve().parents[1]
H = 0.03


def main() -> None:
    device = torch.device("cuda")
    entries = [e for e in load_plan() if e["split"] == "train"][::3]
    vals = []
    for e in entries:
        traj = Trajectory(e, 0.02, None, 8.0)
        cons = Constraints(traj, device, True, {"h": H, "rho_max": 1.0})
        for f in np.linspace(20, len(traj) - 1, 8).astype(int):
            x = torch.from_numpy(traj.x[f]).to(device)
            bound = torch.cat([torch.from_numpy(traj.blade_pos(int(f))).to(device), cons.wall])
            vals.append(cons.rho(x, torch.cat([x, bound]))[0].cpu().numpy())
    v = np.concatenate(vals)
    res = {"h": H, "rho_max": float(np.percentile(v, 99.9)), "iters": 3,
           "calibration": {"n_traj": len(entries), "frames_per_traj": 8, "median": float(np.median(v)),
                           "p1": float(np.percentile(v, 1)), "p99": float(np.percentile(v, 99)),
                           "max": float(v.max()), "rule": "学習用の正解の99.9%点"}}
    (ROOT / "experiments" / "density_limit.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(res)


if __name__ == "__main__":
    main()
