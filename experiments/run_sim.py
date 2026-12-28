"""設定ファイルを1つ読んでシミュレーションを実行し、結果・GIF・グラフを保存する。

使い方（リポジトリの直下で）:
    .venv\\Scripts\\python -m experiments.run_sim experiments/configs/stage1_base.json
    .venv\\Scripts\\python -m experiments.run_sim <設定.json> --set mu0=0.1 omega=6 --name 別名
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.mixing import mixing_index  # noqa: E402
from sim.config import SimConfig  # noqa: E402
from sim.mpm import StirSim, blade_mask  # noqa: E402
from sim.render import save_gif  # noqa: E402


def run(cfg: SimConfig, out_dir: Path, gif_every: int = 5, quiet: bool = False, gif: bool = True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    sim = StirSim(cfg)
    n_frames = cfg.n_frames
    if not quiet:
        print(f"[{cfg.name}] 粒子数 {sim.n_particles}, 内部ステップ {cfg.substeps_per_frame}/フレーム "
              f"(dt={cfg.dt:.2e}), フレーム数 {n_frames}, arch={cfg.arch}")

    xs = np.zeros((n_frames + 1, sim.n_particles, 2), np.float32)
    vs = np.zeros_like(xs) if cfg.save_velocity else None
    shear = np.zeros((n_frames + 1, sim.n_particles), np.float16) if cfg.save_shear else None
    vort = np.zeros_like(shear) if cfg.save_shear else None
    log = {k: np.zeros(n_frames + 1) for k in
           ["time", "theta", "omega", "torque", "work", "mixing", "kinetic", "max_speed",
            "rho_mean", "rho_min", "rho_max", "void_frac", "n_in_blade", "max_radius",
            "shear_mean", "shear_p99"]}

    def record(f: int, torque: float, work: float) -> None:
        s = sim.state()
        xs[f] = s["x"]
        if vs is not None:
            vs[f] = s["v"]
        if shear is not None:
            shear[f] = s["shear"]
            vort[f] = s["vort"]
        log["shear_mean"][f] = s["shear"].mean()
        log["shear_p99"][f] = np.percentile(s["shear"], 99)
        speed = np.linalg.norm(s["v"], axis=1)
        log["time"][f] = sim.time
        log["theta"][f] = sim.theta
        log["omega"][f] = sim.omega_at(sim.time)
        log["torque"][f] = torque
        log["work"][f] = work
        log["mixing"][f] = mixing_index(s["x"], sim.color, cfg.tank_radius)
        log["kinetic"][f] = 0.5 * sim.p_mass * float(np.sum(speed ** 2))
        log["max_speed"][f] = speed.max()
        log["rho_mean"][f], log["rho_min"][f], log["rho_max"][f] = s["rho"].mean(), s["rho"].min(), s["rho"].max()
        log["void_frac"][f] = void_fraction(s["x"], sim.theta, cfg)
        log["n_in_blade"][f] = int(blade_mask(s["x"], cfg, sim.theta, margin=-0.5 * cfg.dx).sum())
        log["max_radius"][f] = np.linalg.norm(s["x"] - 0.5, axis=1).max()

    record(0, 0.0, 0.0)
    t0 = time.time()
    for f in range(1, n_frames + 1):
        r = sim.step_frame()
        record(f, r["torque"], r["work"])
        if not np.isfinite(xs[f]).all():
            raise FloatingPointError(f"フレーム {f} で粒子の位置が発散しました")
        if log["max_speed"][f] > 0.5 * cfg.sound_speed:
            raise FloatingPointError(
                f"フレーム {f} で粒子の速度が異常です（{log['max_speed'][f]:.3g}）。時間刻みが大きすぎる可能性があります")
        if not quiet and f % max(1, n_frames // 10) == 0:
            print(f"  {f}/{n_frames}  均一度 {log['mixing'][f]:.3f}  空洞率 {log['void_frac'][f]:.3f}  "
                  f"経過 {time.time() - t0:.0f}s")
    elapsed = time.time() - t0

    energy = float(np.sum(log["work"]))
    summary = {
        "name": cfg.name,
        "n_particles": sim.n_particles,
        "elapsed_sec": round(elapsed, 1),
        "final_mixing": float(log["mixing"][-1]),
        "stir_energy": energy,
        "mixing_efficiency": float(log["mixing"][-1] / energy) if energy > 0 else None,
        "rho_min": float(log["rho_min"][1:].min()),
        "rho_max": float(log["rho_max"].max()),
        "max_void_frac": float(log["void_frac"].max()),
        "max_speed": float(log["max_speed"].max()),
        "max_radius": float(log["max_radius"].max()),
        "max_n_in_blade": int(log["n_in_blade"].max()),
    }

    save = {"x": xs, "color": sim.color, "wall_x": sim.wall_x, "blade_body": sim.blade_body,
            **{f"log_{k}": v for k, v in log.items()}}
    if vs is not None:
        save["v"] = vs
    if shear is not None:
        save["shear"] = shear
        save["vort"] = vort
    np.savez_compressed(out_dir / "trajectory.npz", **save)
    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if gif:
        save_gif(out_dir / "stir.gif", xs[::gif_every], sim.color, log["theta"][::gif_every], cfg)
        plot_log(out_dir / "log.png", log, cfg)
    if not quiet:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def void_fraction(x: np.ndarray, theta: float, cfg: SimConfig, n: int = 40) -> float:
    """流体があるはずの領域のうち、粒子が1つも無いセルの割合（空洞の検出用）。

    槽を n×n に区切る。セルの4隅がすべて槽の内側かつ羽根の外側にあるセルだけを対象にする。
    """
    R = cfg.tank_radius
    edges = np.linspace(0.5 - R, 0.5 + R, n + 1)
    gx, gy = np.meshgrid(edges, edges, indexing="ij")
    corners = np.stack([gx.ravel(), gy.ravel()], axis=1)
    ok = (np.linalg.norm(corners - 0.5, axis=1) < R - 0.5 * cfg.dx) & ~blade_mask(corners, cfg, theta, margin=0.5 * cfg.dx)
    ok = ok.reshape(n + 1, n + 1)
    cell_ok = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]
    hist, _, _ = np.histogram2d(x[:, 0], x[:, 1], bins=[edges, edges])
    return float(((hist == 0) & cell_ok).sum() / max(1, cell_ok.sum()))


def plot_log(path: Path, log: dict, cfg: SimConfig) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = log["time"]
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    ax[0, 0].plot(t, log["mixing"]); ax[0, 0].set_title("mixing index"); ax[0, 0].set_ylim(0, 1)
    ax[0, 1].plot(t[1:], log["torque"][1:]); ax[0, 1].set_title("blade torque")
    ax[0, 2].plot(t, np.cumsum(log["work"])); ax[0, 2].set_title("cumulative stirring energy")
    ax[1, 0].plot(t, log["kinetic"]); ax[1, 0].set_title("kinetic energy of fluid")
    ax[1, 1].plot(t[1:], log["rho_mean"][1:], label="mean"); ax[1, 1].plot(t[1:], log["rho_min"][1:], label="min")
    ax[1, 1].plot(t[1:], log["rho_max"][1:], label="max"); ax[1, 1].legend(); ax[1, 1].set_title("density ratio at particles")
    ax[1, 2].plot(t, log["void_frac"], label="void fraction")
    ax[1, 2].set_title("void fraction (empty cells in fluid region)")
    for a in ax.ravel():
        a.set_xlabel("time [s]"); a.grid(alpha=0.3)
    fig.suptitle(f"{cfg.name}: blades={cfg.n_blades}, L={cfg.blade_length}, omega={cfg.omega}, mu0={cfg.mu0}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[], help="設定の上書き（例: mu0=0.1 omega=6）")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", default=None, help="出力先（既定: outputs/<name>）")
    ap.add_argument("--no-gif", action="store_true", help="GIFとグラフを作らない（データ生成用）")
    args = ap.parse_args()

    d = json.loads(Path(args.config).read_text(encoding="utf-8"))
    for kv in args.set:
        k, v = kv.split("=", 1)
        try:
            d[k] = json.loads(v)
        except json.JSONDecodeError:
            d[k] = v
    if args.name:
        d["name"] = args.name
    cfg = SimConfig.from_dict(d)
    run(cfg, Path(args.out) if args.out else ROOT / "outputs" / cfg.name, gif=not args.no_gif)


if __name__ == "__main__":
    main()
