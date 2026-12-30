"""段階5：採用モデルの長期予測を、分割ごと・条件ごとに集計する。

入力：outputs/rollout/<モデル名>/summary_<分割>.json（model.rollout の出力）と data/v1/<id>/summary.json
出力：reports/stage5/summary.json, scatter.png
使い方：python -m experiments.stage5_generalization gns_br_push
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ["val", "test_seen", "test_shape", "test_visc", "test_both"]
FULL = 497


def key(i: str):
    return i.rsplit("_s", 1)[0]


def stats(rs: list[dict]) -> dict:
    a = lambda k: np.array([r[k] for r in rs])
    me = np.abs(a("mix_pred_final") - a("mix_true_final"))
    ee = np.abs(a("energy_pred") - a("energy_true")) / a("energy_true")
    rho = lambda x, y: float(spearmanr(a(x), a(y))[0]) if len(rs) >= 6 else None
    return {"n": len(rs), "completed": int(sum(r["steps"] >= FULL for r in rs)),
            "mix_abs_err_mean": float(me.mean()), "mix_abs_err_max": float(me.max()),
            "mix_bias": float((a("mix_pred_final") - a("mix_true_final")).mean()),
            "energy_rel_err_median": float(np.median(ee)), "energy_rel_err_max": float(ee.max()),
            "rho_mix": rho("mix_true_final", "mix_pred_final"), "rho_energy": rho("energy_true", "energy_pred"),
            "rho_eff": rho("eff_true", "eff_pred")}


def main() -> None:
    name = sys.argv[1]
    rows = []
    for sp in SPLITS:
        d = json.loads((ROOT / "outputs" / "rollout" / name / f"summary_{sp}.json").read_text(encoding="utf-8"))
        for i, r in d.items():
            rows.append({**r, "id": i, "split": sp, "shape": i.split("_w")[0],
                         "omega": int(re.search(r"_w(\d)", i).group(1)), "mu": float(re.search(r"mu([0-9.]+)", i).group(1))})
    out = {"model": name, "by_split": {sp: stats([r for r in rows if r["split"] == sp]) for sp in SPLITS}}
    out["all_test"] = stats([r for r in rows if r["split"] != "val"])
    ts = [r for r in rows if r["split"] == "test_shape"]
    out["test_shape_by_shape"] = {s: stats([r for r in ts if r["shape"] == s]) for s in sorted({r["shape"] for r in ts})}
    out["test_shape_by_omega"] = {str(w): stats([r for r in ts if r["omega"] == w]) for w in (2, 4, 6)}
    tv = [r for r in rows if r["split"] == "test_visc"]
    out["test_visc_by_mu"] = {str(m): stats([r for r in tv if r["mu"] == m]) for m in sorted({r["mu"] for r in tv})}
    out["collapsed"] = [{"id": r["id"], "steps": r["steps"]} for r in rows if r["steps"] < FULL]

    # 比較の基準：同じ条件で初期配置（シード）だけ違うシミュレーションどうしの差
    plan = json.loads((ROOT / "experiments" / "dataset_v1_plan.json").read_text(encoding="utf-8"))["trajectories"]
    sim = {}
    for t in plan:
        if t["split"] in ("train", "val", "test_seen"):
            s = json.loads((ROOT / "data" / "v1" / t["id"] / "summary.json").read_text(encoding="utf-8"))
            sim.setdefault(key(t["id"]), []).append((s["final_mixing"], s["stir_energy"]))
    dm, de = [], []
    for v in sim.values():
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                dm.append(abs(v[i][0] - v[j][0])); de.append(abs(v[i][1] - v[j][1]) / v[j][1])
    out["sim_vs_sim"] = {"pairs": len(dm), "mix_abs_diff_mean": float(np.mean(dm)), "mix_abs_diff_max": float(np.max(dm)),
                         "energy_rel_diff_median": float(np.median(de)), "energy_rel_diff_max": float(np.max(de))}
    (ROOT / "reports" / "stage5").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports" / "stage5" / "summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    colors = {"val": "0.6", "test_seen": "C0", "test_shape": "C1", "test_visc": "C2", "test_both": "C3"}
    for a, (t, p, lab, log) in zip(ax, [("mix_true_final", "mix_pred_final", "final mixing index", False),
                                        ("energy_true", "energy_pred", "stirring energy", True),
                                        ("eff_true", "eff_pred", "mixing efficiency", True)]):
        for sp in SPLITS:
            rs = [r for r in rows if r["split"] == sp]
            ok = [r for r in rs if r["steps"] >= FULL]; ng = [r for r in rs if r["steps"] < FULL]
            a.scatter([r[t] for r in ok], [r[p] for r in ok], c=colors[sp], s=28, label=sp)
            a.scatter([r[t] for r in ng], [r[p] for r in ng], c=colors[sp], s=60, marker="x")
        lo = min(min(r[t], r[p]) for r in rows); hi = max(max(r[t], r[p]) for r in rows)
        a.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        if log:
            a.set_xscale("log"); a.set_yscale("log")
        a.set_xlabel(f"simulator: {lab}"); a.set_ylabel(f"world model: {lab}"); a.grid(alpha=0.3)
    ax[0].legend(fontsize=8, title="x = collapsed")
    fig.suptitle(f"{name}: 10 s rollout vs simulator")
    fig.tight_layout(); fig.savefig(ROOT / "reports" / "stage5" / "scatter.png", dpi=110)
    print(json.dumps(out["sim_vs_sim"], ensure_ascii=False))


if __name__ == "__main__":
    main()
