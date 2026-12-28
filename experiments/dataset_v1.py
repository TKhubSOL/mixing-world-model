"""データセット v1 の条件表・分割の定義と、生成の実行。

使い方（リポジトリの直下で）:
    .venv\\Scripts\\python -m experiments.dataset_v1 plan       条件表を experiments/dataset_v1_plan.json に書き出す
    .venv\\Scripts\\python -m experiments.dataset_v1 generate   未生成の軌道を data/v1/ に生成する（途中で止めても再開できる）
    .venv\\Scripts\\python -m experiments.dataset_v1 check      生成結果を検査して data/v1/manifest.json を作る

条件表と分割はこのファイルで固定する。取り置き（学習に使わない条件）は生成の前に決めたもので、
結果を見てから変えない。変える必要が出たら v2 として別に作る。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "experiments" / "configs" / "stage1_base.json"
PLAN = ROOT / "experiments" / "dataset_v1_plan.json"
DATA = ROOT / "data" / "v1"

# ---- 羽根形状（幅 0.05、軸の半径 0.04 は共通） ----
TRAIN_SHAPES = {
    "n2_L28": dict(n_blades=2, blade_length=0.28, shaft_offset=0.0),
    "n1_L28": dict(n_blades=1, blade_length=0.28, shaft_offset=0.0),
    "n4_L28": dict(n_blades=4, blade_length=0.28, shaft_offset=0.0),
    "n2_L16": dict(n_blades=2, blade_length=0.16, shaft_offset=0.0),
    "n3_L22": dict(n_blades=3, blade_length=0.22, shaft_offset=0.0),
    "n2_L34": dict(n_blades=2, blade_length=0.34, shaft_offset=0.0),
}
HELDOUT_SHAPES = {
    # 外挿：軸の偏心は学習データに一度も出てこない
    "n2_L24_off08": dict(n_blades=2, blade_length=0.24, shaft_offset=0.08),
    # 内挿：枚数3も長さ0.28も学習データにあるが、この組み合わせは無い
    "n3_L28": dict(n_blades=3, blade_length=0.28, shaft_offset=0.0),
}
TRAIN_OMEGAS = [2.0, 4.0, 6.0]
TRAIN_MUS = [0.02, 0.05, 0.1]
HELDOUT_MUS = {"in_range": 0.07, "out_of_range": 0.2}   # 学習範囲 0.02〜0.1 の内側と外側

COMMON = dict(t_end=10.0, frame_dt=0.01, save_velocity=False, save_shear=True, arch="cpu")


def build_plan() -> list[dict]:
    plan: list[dict] = []

    def add(split: str, shape: str, params: dict, omega: float, mu: float, seed: int) -> None:
        tid = f"{shape}_w{omega:g}_mu{mu:g}_s{seed}"
        plan.append({"id": tid, "split": split, "shape": shape, "seed": seed,
                     "config": {**params, "omega": omega, "mu0": mu, "seed": seed, **COMMON}})

    # 学習：学習用の形状 × 回転数 × 粘度（シード0）
    for shape, p in TRAIN_SHAPES.items():
        for w in TRAIN_OMEGAS:
            for mu in TRAIN_MUS:
                add("train", shape, p, w, mu, seed=0)
    # 検証・テスト（学習と同じ条件、初期配置のシードだけ違う）。条件は決まった規則で12個ずつ選ぶ
    combos = [(s, w, mu) for s in TRAIN_SHAPES for w in TRAIN_OMEGAS for mu in TRAIN_MUS]
    for i, (s, w, mu) in enumerate(combos):
        if i % 9 in (0, 4):
            add("val", s, TRAIN_SHAPES[s], w, mu, seed=1)
        if i % 9 in (2, 7):
            add("test_seen", s, TRAIN_SHAPES[s], w, mu, seed=2)
    # 取り置き：未学習の形状（粘度と回転数は学習範囲）
    for shape, p in HELDOUT_SHAPES.items():
        for w in TRAIN_OMEGAS:
            for mu in TRAIN_MUS:
                add("test_shape", shape, p, w, mu, seed=3)
    # 取り置き：未学習の粘度（形状は学習済み、回転数は4）
    for shape, p in TRAIN_SHAPES.items():
        for mu in HELDOUT_MUS.values():
            add("test_visc", shape, p, 4.0, mu, seed=3)
    # 取り置き：形状も粘度も未学習
    for shape, p in HELDOUT_SHAPES.items():
        for mu in HELDOUT_MUS.values():
            add("test_both", shape, p, 4.0, mu, seed=3)

    ids = [t["id"] for t in plan]
    assert len(ids) == len(set(ids)), "軌道のIDが重複しています"
    return plan


def cmd_plan() -> None:
    plan = build_plan()
    doc = {
        "version": "v1",
        "base_config": str(BASE.relative_to(ROOT)).replace("\\", "/"),
        "train_shapes": TRAIN_SHAPES, "heldout_shapes": HELDOUT_SHAPES,
        "train_omegas": TRAIN_OMEGAS, "train_mus": TRAIN_MUS, "heldout_mus": HELDOUT_MUS,
        "counts": {s: sum(t["split"] == s for t in plan) for s in sorted({t["split"] for t in plan})},
        "trajectories": plan,
    }
    PLAN.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(doc["counts"], ensure_ascii=False), "合計", len(plan))


def load_plan() -> list[dict]:
    plan = json.loads(PLAN.read_text(encoding="utf-8"))["trajectories"]
    if plan != build_plan():
        raise SystemExit("dataset_v1_plan.json がこのスクリプトの定義と一致しません（固定した条件表を変えないでください）")
    return plan


def cmd_generate(limit: int | None) -> None:
    plan = load_plan()
    todo = [t for t in plan if not (DATA / t["id"] / "summary.json").exists()]
    if limit:
        todo = todo[:limit]
    print(f"全{len(plan)}本のうち未生成 {len(todo)}本を生成します", flush=True)
    t0 = time.time()
    for i, t in enumerate(todo, 1):
        sets = [f"{k}={json.dumps(v)}" for k, v in t["config"].items()]
        cmd = [sys.executable, "-m", "experiments.run_sim", str(BASE), "--name", t["id"],
               "--out", str(DATA / t["id"]), "--no-gif", "--set", *sets]
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        status = "OK" if r.returncode == 0 else "失敗"
        print(f"[{i}/{len(todo)}] {t['id']} {status}  経過 {time.time() - t0:.0f}s", flush=True)
        if r.returncode != 0:
            (DATA / t["id"]).mkdir(parents=True, exist_ok=True)
            (DATA / t["id"] / "error.txt").write_text(r.stdout[-3000:] + "\n" + r.stderr[-3000:], encoding="utf-8")


def cmd_check() -> None:
    plan = load_plan()
    rows, missing = [], []
    for t in plan:
        f = DATA / t["id"] / "summary.json"
        if not f.exists():
            missing.append(t["id"])
            continue
        s = json.loads(f.read_text(encoding="utf-8"))
        rows.append({**{k: t[k] for k in ("id", "split", "shape", "seed")},
                     **{k: t["config"][k] for k in ("n_blades", "blade_length", "shaft_offset", "omega", "mu0")},
                     **{k: s[k] for k in ("n_particles", "final_mixing", "stir_energy", "mixing_efficiency",
                                          "rho_min", "max_void_frac", "max_speed", "max_radius", "max_n_in_blade",
                                          "elapsed_sec")},
                     "file": f"{t['id']}/trajectory.npz"})
    (DATA / "manifest.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"生成済み {len(rows)} / {len(plan)}、未生成 {len(missing)}")
    if missing:
        print("未生成:", missing)
    if rows:
        import numpy as np
        for key in ("final_mixing", "stir_energy", "rho_min", "max_void_frac", "max_speed", "max_radius", "max_n_in_blade"):
            v = np.array([r[key] for r in rows], float)
            print(f"  {key:16s} 最小 {v.min():.4g}  中央 {np.median(v):.4g}  最大 {v.max():.4g}")
        print(f"  合計の計算時間 {sum(r['elapsed_sec'] for r in rows) / 60:.0f} 分")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["plan", "generate", "check"])
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    {"plan": cmd_plan, "generate": lambda: cmd_generate(a.limit), "check": cmd_check}[a.command]()
