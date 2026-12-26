"""段階2：シミュレータの妥当性確認。

1. 粘度を変える（回転数は固定）
2. 回転数を変える（粘度は固定）
3. 同じシードで2回実行して結果が一致するか

使い方（リポジトリの直下で）:
    .venv\\Scripts\\python -m experiments.stage2_validate
各条件は別プロセスで実行する（Taichiの初期化を条件ごとにやり直すため）。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = "experiments/configs/stage1_base.json"
OUT = ROOT / "outputs" / "stage2"
REPORT = ROOT / "reports" / "stage2"

VISCOSITIES = [0.01, 0.05, 0.2]
OMEGAS = [2.0, 4.0, 6.0]


def run(name: str, **overrides) -> Path:
    out = OUT / name
    if not (out / "summary.json").exists():
        sets = [f"{k}={v}" for k, v in overrides.items()]
        cmd = [sys.executable, "-m", "experiments.run_sim", BASE, "--name", name, "--out", str(out),
               "--set", "save_velocity=false", *sets]
        print(">>", name, overrides, flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    return out


def load(out: Path) -> dict:
    d = np.load(out / "trajectory.npz")
    r = {k[4:]: d[k] for k in d.files if k.startswith("log_")}
    r["x"] = d["x"]
    r["summary"] = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    return r


def main() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    visc = {mu: load(run(f"mu_{mu}", mu0=mu)) for mu in VISCOSITIES}
    omg = {w: load(run(f"omega_{w}", omega=w)) for w in OMEGAS}
    rep_a = load(run("repro_a"))
    rep_b = load(run("repro_b"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 4, figsize=(19, 8))
    for row, (runs, label) in enumerate([(visc, "mu"), (omg, "omega")]):
        for key, r in runs.items():
            t = r["time"]
            revs = r["theta"] / (2 * np.pi)
            energy = np.cumsum(r["work"])
            ax[row, 0].plot(t, r["mixing"], label=f"{label}={key}")
            ax[row, 1].plot(revs, r["mixing"], label=f"{label}={key}")
            ax[row, 2].plot(t[1:], r["torque"][1:], label=f"{label}={key}", lw=0.7)
            ax[row, 3].plot(energy, r["mixing"], label=f"{label}={key}")
        for a, (xl, yl) in zip(ax[row], [("time [s]", "mixing index"), ("blade revolutions", "mixing index"),
                                          ("time [s]", "blade torque"), ("stirring energy", "mixing index")]):
            a.set_xlabel(xl); a.set_ylabel(yl); a.grid(alpha=0.3); a.legend()
    ax[0, 0].set_title("viscosity sweep (omega=4)")
    ax[1, 0].set_title("rotation speed sweep (mu=0.05)")
    fig.tight_layout()
    fig.savefig(REPORT / "stage2_sweeps.png", dpi=110)
    plt.close(fig)

    # 再現性：同じ設定・同じシードの2回の実行で、粒子の位置がどれだけずれるか
    diff = np.linalg.norm(rep_a["x"] - rep_b["x"], axis=2)  # フレーム × 粒子
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].semilogy(rep_a["time"], diff.max(axis=1) + 1e-12, label="max over particles")
    ax[0].semilogy(rep_a["time"], diff.mean(axis=1) + 1e-12, label="mean over particles")
    ax[0].set_xlabel("time [s]"); ax[0].set_ylabel("position difference between two runs"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(rep_a["time"], rep_a["mixing"], label="run A"); ax[1].plot(rep_b["time"], rep_b["mixing"], "--", label="run B")
    ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("mixing index"); ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORT / "stage2_reproducibility.png", dpi=110)
    plt.close(fig)

    def half_time(r, level=0.5):
        i = np.argmax(r["mixing"] >= level)
        return float(r["time"][i]) if r["mixing"][i] >= level else None

    def row(r):
        s = r["summary"]
        mean_torque = float(np.mean(r["torque"][len(r["torque"]) // 2:]))
        return {"final_mixing": round(s["final_mixing"], 4), "time_to_0.5": half_time(r),
                "mean_torque_2nd_half": round(mean_torque, 4), "stir_energy": round(s["stir_energy"], 3),
                "mixing_efficiency": round(s["mixing_efficiency"], 4), "max_void_frac": round(s["max_void_frac"], 4),
                "rho_min": round(s["rho_min"], 3), "max_speed": round(s["max_speed"], 3)}

    table = {
        "viscosity_sweep": {str(k): row(r) for k, r in visc.items()},
        "omega_sweep": {str(k): row(r) for k, r in omg.items()},
        "reproducibility": {
            "identical": bool(np.array_equal(rep_a["x"], rep_b["x"])),
            "max_position_diff_first_frame": float(diff[1].max()),
            "max_position_diff_final": float(diff[-1].max()),
            "mean_position_diff_final": float(diff[-1].mean()),
            "final_mixing_A": float(rep_a["mixing"][-1]),
            "final_mixing_B": float(rep_b["mixing"][-1]),
            "max_abs_mixing_diff": float(np.abs(rep_a["mixing"] - rep_b["mixing"]).max()),
            "stir_energy_A": rep_a["summary"]["stir_energy"],
            "stir_energy_B": rep_b["summary"]["stir_energy"],
        },
    }
    (REPORT / "stage2_summary.json").write_text(json.dumps(table, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(table, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
