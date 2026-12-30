"""長期予測の「余分な混合」と「密度のむら」を測る（均一度の誤差の原因を調べるための診断）。

- 近傍数（半径0.02以内の粒子数）の標準偏差と、近傍数が10未満の粒子の割合：密度のむら・空洞の目安
- 最初に隣どうしだった粒子の組の距離（中央値）：粒子がばらつく速さの目安。予測が正解より速く離れるなら、
  予測の誤差が余分な混合として働いている

使い方：python -m experiments.stage4_diagnose <モデル名> <軌道id> ...
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from model.data import Trajectory, load_plan
from model.rollout import load_model, rollout

ROOT = Path(__file__).resolve().parents[1]


def degree(x: np.ndarray, radius: float = 0.02) -> np.ndarray:
    p = torch.from_numpy(x).cuda()
    out = []
    for c in p.split(4096):
        out.append((torch.cdist(c, p) < radius).sum(1) - 1)
    return torch.cat(out).cpu().numpy()


def main() -> None:
    name, ids = sys.argv[1], sys.argv[2:]
    device = torch.device("cuda")
    model = load_model(ROOT / "checkpoints" / name, device)
    plan = {e["id"]: e for e in load_plan()}
    res = {}
    for i in ids:
        traj = Trajectory(plan[i], model.cfg.radius, None, model.cfg.smooth_hz)
        with torch.no_grad():
            pred = rollout(model, traj, device)
        fr, xp = pred["frames"], pred["x"]
        xt = traj.x[fr]
        # 最初に隣どうし（距離0.012未満）だった組
        p0 = torch.from_numpy(xt[0]).cuda()
        a, b = torch.nonzero(torch.triu(torch.cdist(p0, p0) < 0.012, diagonal=1), as_tuple=True)
        a, b = a.cpu().numpy(), b.cpu().numpy()
        rows = []
        for k in [0, 5, 12, 25, 50, 100, 200, len(fr) - 1]:
            if k >= len(fr):
                continue
            dp, dt = degree(xp[k]), degree(xt[k])
            rows.append({"t": round(k * 0.02, 2),
                         "deg_std_pred": float(dp.std()), "deg_std_true": float(dt.std()),
                         "low_pred": float((dp < 10).mean()), "low_true": float((dt < 10).mean()),
                         "high_pred": float((dp > 28).mean()), "high_true": float((dt > 28).mean()),
                         "pair_pred": float(np.median(np.linalg.norm(xp[k][a] - xp[k][b], axis=1))),
                         "pair_true": float(np.median(np.linalg.norm(xt[k][a] - xt[k][b], axis=1)))})
        res[i] = rows
        print(i, "steps", len(fr) - 1)
        for r in rows:
            print("  t=%5.2f 近傍数の標準偏差 %.1f/%.1f  疎(<10) %.3f/%.3f  密(>28) %.3f/%.3f  隣の組の距離 %.4f/%.4f（予測/正解）"
                  % (r["t"], r["deg_std_pred"], r["deg_std_true"], r["low_pred"], r["low_true"], r["high_pred"],
                     r["high_true"], r["pair_pred"], r["pair_true"]), flush=True)
    out = ROOT / "reports" / "stage4" / f"diagnose_{name}.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
