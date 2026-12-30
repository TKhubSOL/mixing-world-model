"""学習した世界モデルで長期予測（ロールアウト）を行い、シミュレータの結果と比べる。

使い方（リポジトリの直下で）:
    .venv\\Scripts\\python -m model.rollout checkpoints/<name> --split val --limit 3
結果は outputs/rollout/<name>/ に保存する。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.mixing import mixing_index  # noqa: E402
from model.constraints import Constraints  # noqa: E402
from model.data import Trajectory, assemble, load_plan  # noqa: E402
from model.gns import FLUID, GNS, GNSConfig  # noqa: E402


def load_model(ckpt_dir: Path, device) -> GNS:
    ck = torch.load(ckpt_dir / "model.pt", map_location=device)
    model = GNS(GNSConfig(**ck["config"]), ck["stats"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval()


@torch.no_grad()
def rollout(model: GNS, traj: Trajectory, device, n_steps: int | None = None, constraints=None) -> dict:
    """最初の history+1 コマだけ正解を与え、あとはモデル自身の予測を入力に戻して進める。

    羽根の動き（角度）は操作として既知なので、軌道の記録から与える。
    戻り値の frames は、予測の各ステップが対応する元データのコマ番号。
    """
    cfg = model.cfg
    K, s = cfg.history, cfg.stride
    start = K * s
    max_steps = (len(traj) - 1 - start) // s
    n_steps = min(n_steps or max_steps, max_steps)
    hist = torch.from_numpy(traj.x[[start + (i - K) * s for i in range(K + 1)]]).to(device)
    xs, torques = [hist[-1].cpu().numpy()], [0.0]
    for step in range(n_steps):
        frame = start + step * s
        try:
            acc, tq = model(**assemble(traj, hist, frame, cfg, device))
        except RuntimeError as err:
            if "破綻" not in str(err):
                raise
            print(f"  {traj.id}: ステップ {step} で予測が破綻したため打ち切り", flush=True)
            n_steps = step
            break
        new = model.step(hist[-1], hist[-2], acc[: traj.n_fluid])
        r = new - 0.5
        rn = r.norm(dim=1, keepdim=True).clamp_min(1e-9)
        new = torch.where(rn > traj.tank_radius, 0.5 + r * (traj.tank_radius / rn), new)  # 壁の外に出たら戻す
        if constraints is not None:
            new = constraints.apply(hist[-1], new.float(), frame, frame + s)
        hist = torch.cat([hist[1:], new[None]])
        xs.append(new.cpu().numpy())
        torques.append(float(model.target_to_torque(tq)))
    frames = start + s * np.arange(n_steps + 1)
    return {"x": np.stack(xs), "torque": np.array(torques), "frames": frames}


def evaluate(traj: Trajectory, pred: dict, frame_dt: float = 0.01) -> dict:
    """予測と正解を比べる。"""
    fr = pred["frames"]
    true_x = traj.x[fr]
    err = np.linalg.norm(pred["x"] - true_x, axis=2)                 # [ステップ, 粒子]
    mix_pred = np.array([mixing_index(x, traj.color, traj.tank_radius) for x in pred["x"]])
    mix_true = np.array([mixing_index(x, traj.color, traj.tank_radius) for x in true_x])
    s = int(fr[1] - fr[0])
    # エネルギー = Σ トルク × 角速度 × 時間。正解はシミュレータが記録した仕事の合計
    omega = np.array([traj.omega[f - s + 1: f + 1].mean() for f in fr[1:]])
    e_pred = float(np.sum(pred["torque"][1:] * omega) * s * frame_dt)
    e_true = float(traj.work[fr[0] + 1: fr[-1] + 1].sum())
    tq_true = np.array([0.0] + [traj.torque[f - s + 1: f + 1].mean() for f in fr[1:]])
    return {"time": (fr - fr[0]) * frame_dt, "pos_err_mean": err.mean(1), "pos_err_p90": np.percentile(err, 90, axis=1),
            "mix_pred": mix_pred, "mix_true": mix_true, "torque_pred": pred["torque"], "torque_true": tq_true,
            "energy_pred": e_pred, "energy_true": e_true,
            "eff_pred": float(mix_pred[-1] / e_pred) if e_pred > 0 else float("nan"),
            "eff_true": float(mix_true[-1] / e_true)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--plan", default=None, help="条件表のJSON（既定は dataset_v1_plan.json）")
    ap.add_argument("--data", default=None, help="軌道のフォルダ（既定は data/v1）")
    ap.add_argument("--constrain", default="", help="予測にかける制約。blade、density、blade+density（model/constraints.py）")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = Path(args.checkpoint)
    model = load_model(ckpt, device)
    if args.plan:
        import model.data as md
        md.PLAN = Path(args.plan).resolve()
        md.DATA = Path(args.data).resolve()
    entries = [e for e in load_plan() if (e["id"] in args.ids if args.ids else e["split"] == args.split)]
    if not args.ids:
        entries = entries[: args.limit]
    use = set(filter(None, args.constrain.split("+")))
    density = json.loads((ROOT / "experiments" / "density_limit.json").read_text(encoding="utf-8")) if "density" in use else None
    out = ROOT / "outputs" / "rollout" / (ckpt.name + ("+" + args.constrain if use else ""))
    out.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sim.config import SimConfig
    from sim.render import render_frame
    from PIL import Image

    summary = {}
    for e in entries:
        traj = Trajectory(e, model.cfg.radius, smooth_hz=model.cfg.smooth_hz)
        cons = Constraints(traj, device, "blade" in use, density) if use else None
        pred = rollout(model, traj, device, args.steps, cons)
        m = evaluate(traj, pred)
        summary[e["id"]] = {"split": e["split"], "steps": len(pred["frames"]) - 1,
                            "pos_err_final": float(m["pos_err_mean"][-1]),
                            "mix_true_final": float(m["mix_true"][-1]), "mix_pred_final": float(m["mix_pred"][-1]),
                            "mix_abs_err_max": float(np.abs(m["mix_pred"] - m["mix_true"]).max()),
                            "energy_true": m["energy_true"], "energy_pred": m["energy_pred"],
                            "eff_true": m["eff_true"], "eff_pred": m["eff_pred"],
                            "finite": bool(np.isfinite(pred["x"]).all())}
        print(e["id"], json.dumps(summary[e["id"]]), flush=True)

        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        ax[0].semilogy(m["time"][1:], m["pos_err_mean"][1:], label="mean"); ax[0].semilogy(m["time"][1:], m["pos_err_p90"][1:], label="90th pct")
        ax[0].axhline(1 / 128, color="gray", ls=":", label="particle spacing"); ax[0].set_ylabel("position error"); ax[0].legend()
        ax[1].plot(m["time"], m["mix_true"], label="simulator"); ax[1].plot(m["time"], m["mix_pred"], "--", label="world model")
        ax[1].set_ylabel("mixing index"); ax[1].set_ylim(0, 1); ax[1].legend()
        ax[2].plot(m["time"][1:], m["torque_true"][1:], lw=0.6, label="simulator"); ax[2].plot(m["time"][1:], m["torque_pred"][1:], lw=0.6, label="world model")
        ax[2].set_ylabel("blade torque"); ax[2].legend()
        for a in ax:
            a.set_xlabel("time [s]"); a.grid(alpha=0.3)
        fig.suptitle(f"{e['id']} ({e['split']})"); fig.tight_layout(); fig.savefig(out / f"{e['id']}.png", dpi=100); plt.close(fig)

        # 上段：シミュレータ、下段：世界モデル
        scfg = SimConfig.from_dict({k: v for k, v in traj.config.items()})
        n = len(pred["frames"])
        picks = [int(i) for i in np.linspace(0, n - 1, 6)]
        size = 260
        sheet = Image.new("RGB", (size * len(picks), size * 2), (255, 255, 255))
        for j, i in enumerate(picks):
            f = int(pred["frames"][i])
            sheet.paste(render_frame(traj.x[f], traj.color, traj.theta[f], scfg, size), (j * size, 0))
            sheet.paste(render_frame(pred["x"][i], traj.color, traj.theta[f], scfg, size), (j * size, size))
        sheet.save(out / f"{e['id']}_frames.png")
    (out / f"summary_{args.split if not args.ids else 'ids'}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
