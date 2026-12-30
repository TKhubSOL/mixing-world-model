"""問い2（設計探索での順位の信頼性）のための形状候補セット design_v1。

設計探索の場面を模擬する：学習にもテストにも使っていない新しい羽根形状の候補を、回転数と粘度をそろえて
世界モデルで順位づけし、シミュレータによる順位と比べる。回転数と粘度をそろえるのは、エネルギーの桁の差
（回転数・粘度でほぼ決まる）に頼らずに、形状の違いだけを当てられるかを見るため。

使い方（リポジトリの直下で）:
    .venv\\Scripts\\python -m experiments.design_v1 plan       条件表を experiments/design_v1_plan.json に書き出す
    .venv\\Scripts\\python -m experiments.design_v1 generate   シミュレータで data/design_v1/ に生成する（再開できる）
    .venv\\Scripts\\python -m experiments.design_v1 evaluate <モデル名>   順位の一致を集計する（先に model.rollout を実行）

候補・条件・指標は、シミュレータの結果も世界モデルの結果も見る前にここで固定する。結果を見てから変えない。

指標（1つの運転条件の中で、12候補について計算）:
    - スピアマンの順位相関、ケンドールの順位相関
    - 上位3候補の重なり（世界モデルの上位3のうち、シミュレータの上位3に入る数）
    - リグレット：世界モデルが1位に選んだ候補の、シミュレータでの値と、シミュレータの1位の値との差
対象の量：最終の均一度（高いほど良い）、攪拌エネルギー（低いほど良い）、混合効率＝均一度÷エネルギー（高いほど良い）
破綻した予測は除外せず、破綻時点の値を使う。
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "experiments" / "configs" / "stage1_base.json"
PLAN = ROOT / "experiments" / "design_v1_plan.json"
DATA = ROOT / "data" / "design_v1"

# 12候補。どれも dataset_v1 の学習用6形状・取り置き2形状のどちらにも無い組み合わせ。
# 枚数1〜4、長さ0.16〜0.34、偏心0〜0.08 は dataset_v1 に出てくる範囲の内側。
CANDIDATES = {
    "n1_L22": dict(n_blades=1, blade_length=0.22, shaft_offset=0.0),
    "n1_L34": dict(n_blades=1, blade_length=0.34, shaft_offset=0.0),
    "n2_L20": dict(n_blades=2, blade_length=0.20, shaft_offset=0.0),
    "n2_L24": dict(n_blades=2, blade_length=0.24, shaft_offset=0.0),
    "n2_L31": dict(n_blades=2, blade_length=0.31, shaft_offset=0.0),
    "n3_L16": dict(n_blades=3, blade_length=0.16, shaft_offset=0.0),
    "n3_L25": dict(n_blades=3, blade_length=0.25, shaft_offset=0.0),
    "n3_L34": dict(n_blades=3, blade_length=0.34, shaft_offset=0.0),
    "n4_L20": dict(n_blades=4, blade_length=0.20, shaft_offset=0.0),
    "n4_L25": dict(n_blades=4, blade_length=0.25, shaft_offset=0.0),
    "n2_L28_off04": dict(n_blades=2, blade_length=0.28, shaft_offset=0.04),
    "n3_L22_off06": dict(n_blades=3, blade_length=0.22, shaft_offset=0.06),
}
# 運転条件2つ（どちらも学習に使った回転数・粘度）。回転数6は採用モデルが破綻しやすいと分かっているので、
# 形状の順位づけという問いに集中するため入れない（この選択は結果を見る前のもの）。
CONDITIONS = {"w4_mu0.05": dict(omega=4.0, mu0=0.05), "w2_mu0.1": dict(omega=2.0, mu0=0.1)}
SEED = 5
COMMON = dict(t_end=10.0, frame_dt=0.01, save_velocity=False, save_shear=True, arch="cpu")


def build_plan() -> list[dict]:
    plan = []
    for cname, c in CONDITIONS.items():
        for shape, p in CANDIDATES.items():
            plan.append({"id": f"{shape}_w{c['omega']:g}_mu{c['mu0']:g}_s{SEED}", "split": cname, "shape": shape,
                         "seed": SEED, "config": {**p, **c, "seed": SEED, **COMMON}})
    return plan


def cmd_plan() -> None:
    PLAN.write_text(json.dumps({"version": "design_v1", "candidates": CANDIDATES, "conditions": CONDITIONS,
                                "trajectories": build_plan()}, indent=1, ensure_ascii=False), encoding="utf-8")
    print("候補", len(CANDIDATES), "× 条件", len(CONDITIONS), "=", len(build_plan()), "本")


def load_plan() -> list[dict]:
    plan = json.loads(PLAN.read_text(encoding="utf-8"))["trajectories"]
    if plan != build_plan():
        raise SystemExit("design_v1_plan.json がこのスクリプトの定義と一致しません（固定した条件表を変えないでください）")
    return plan


def cmd_generate() -> None:
    todo = [t for t in load_plan() if not (DATA / t["id"] / "summary.json").exists()]
    print(f"未生成 {len(todo)}本を生成します", flush=True)
    t0 = time.time()
    for i, t in enumerate(todo, 1):
        sets = [f"{k}={json.dumps(v)}" for k, v in t["config"].items()]
        cmd = [sys.executable, "-m", "experiments.run_sim", str(BASE), "--name", t["id"],
               "--out", str(DATA / t["id"]), "--no-gif", "--set", *sets]
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        print(f"[{i}/{len(todo)}] {t['id']} {'OK' if r.returncode == 0 else '失敗'}  経過 {time.time() - t0:.0f}s", flush=True)
        if r.returncode != 0:
            (DATA / t["id"]).mkdir(parents=True, exist_ok=True)
            (DATA / t["id"] / "error.txt").write_text(r.stdout[-3000:] + "\n" + r.stderr[-3000:], encoding="utf-8")


def cmd_evaluate(name: str) -> None:
    import numpy as np
    from scipy.stats import kendalltau, spearmanr
    out = {"model": name, "conditions": {}}
    for cname in CONDITIONS:
        d = json.loads((ROOT / "outputs" / "rollout" / name / f"summary_{cname}.json").read_text(encoding="utf-8"))
        ids = list(d)
        res = {"n": len(ids), "collapsed": [i for i in ids if d[i]["steps"] < 497], "table": {
            i: {k: d[i][k] for k in ("steps", "mix_true_final", "mix_pred_final", "energy_true", "energy_pred",
                                     "eff_true", "eff_pred")} for i in ids}}
        for q, t, p, higher in [("mixing", "mix_true_final", "mix_pred_final", True),
                                ("energy", "energy_true", "energy_pred", False),
                                ("efficiency", "eff_true", "eff_pred", True)]:
            tv = np.array([d[i][t] for i in ids]); pv = np.array([d[i][p] for i in ids])
            sgn = 1 if higher else -1
            top_t = set(np.argsort(-sgn * tv)[:3]); top_p = set(np.argsort(-sgn * pv)[:3])
            best_p = int(np.argmax(sgn * pv))
            res[q] = {"spearman": float(spearmanr(tv, pv)[0]), "kendall": float(kendalltau(tv, pv)[0]),
                      "top3_overlap": len(top_t & top_p),
                      "regret": float(abs(tv[np.argmax(sgn * tv)] - tv[best_p])),
                      "true_range": [float(tv.min()), float(tv.max())],
                      "true_best": ids[int(np.argmax(sgn * tv))], "model_best": ids[best_p],
                      "abs_err_mean": float(np.abs(pv - tv).mean())}
            print(f"{cname:10s} {q:10s} ρ={res[q]['spearman']:+.2f} τ={res[q]['kendall']:+.2f} 上位3の重なり {res[q]['top3_overlap']}/3 "
                  f"リグレット {res[q]['regret']:.3g}（正解の幅 {tv.min():.3g}〜{tv.max():.3g}） 正解1位 {res[q]['true_best']} / モデル1位 {res[q]['model_best']}")
        out["conditions"][cname] = res
    (ROOT / "reports" / "stage6").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports" / "stage6" / f"design_v1_{name}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"plan": cmd_plan, "generate": cmd_generate}.get(cmd, lambda: cmd_evaluate(sys.argv[2]))()
