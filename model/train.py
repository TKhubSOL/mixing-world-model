"""世界モデルの学習。

使い方（リポジトリの直下で）:
    .venv\\Scripts\\python -m model.train experiments/configs/gns_min.json
途中経過は checkpoints/<name>/log.csv、モデルは checkpoints/<name>/model.pt に保存する。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.data import Trajectory, assemble, compute_stats, load_plan, torque_target  # noqa: E402
from model.gns import FLUID, GNS, GNSConfig  # noqa: E402

DEFAULTS = {
    "name": "gns", "seed": 0,
    "model": {},                 # GNSConfig の上書き
    "steps": 20000,              # 学習ステップ数（1ステップ = グラフ1個）
    "lr": 1e-3, "lr_final": 1e-5,
    "amp": True,                 # 半精度計算（GPUメモリを約半分にする。他のプログラムとGPUを共有するため）
    "pushforward": 0,            # 学習時に、モデル自身の予測を最大この回数だけ続けた状態から次を予測させる（0なら使わない）
    "init_from": None,           # 学習済みモデル（checkpoints/<名前>）から学習を続ける場合の名前
    "noise_ratio": 0.5,          # 入力に加えるノイズの大きさ（加速度の標準偏差に対する比）
    "torque_weight": 0.1,        # 損失に占めるトルクの重み
    "train_split": "train", "val_split": "val",
    "max_train_traj": None,      # 学習に使う軌道数の上限（動作確認用）
    "max_frames": None,          # 各軌道の先頭から使うコマ数の上限（動作確認用）
    "val_every": 1000, "val_samples": 40,
}


def load_trajs(split: str, mcfg: GNSConfig, limit: int | None, max_frames: int | None) -> list[Trajectory]:
    entries = [e for e in load_plan() if e["split"] == split]
    if limit:
        entries = entries[:limit]
    return [Trajectory(e, mcfg.radius, max_frames, mcfg.smooth_hz) for e in entries]


def clamp_to_tank(x: torch.Tensor, radius: float) -> torch.Tensor:
    r = x - 0.5
    rn = r.norm(dim=1, keepdim=True).clamp_min(1e-9)
    return torch.where(rn > radius, 0.5 + r * (radius / rn), x)


def make_sample(traj: Trajectory, frame: int, model: GNS, noise_std: float, device, gen: torch.Generator | None,
                push: int = 0):
    """1サンプル分の入力と正解を作る。noise_std > 0 なら入力の履歴にノイズを加える。

    push > 0 のとき：push ステップ前の（乱れを加えた）正解から、モデル自身の予測を push 回続けて frame の状態を作り、
    そこから「正解の次の速度」になる動きを正解とする。勾配は最後の1ステップだけに流す（pushforward）。
    長期予測の途中で実際に現れる状態（空洞や偏り）から、正しい状態へ戻ることを学習させるため。
    """
    cfg = model.cfg
    K, s = cfg.history, cfg.stride
    if push > 0:
        f0 = frame - push * s
        hist = torch.from_numpy(traj.x[[f0 + (i - K) * s for i in range(K + 1)]]).to(device)
        if noise_std > 0:
            v_noise = (torch.randn(K, traj.n_fluid, 2, device=device, generator=gen) * (noise_std / K ** 0.5)).cumsum(0)
            hist = hist + torch.cat([torch.zeros(1, traj.n_fluid, 2, device=device), v_noise.cumsum(0)])
        try:
            with torch.no_grad():
                for j in range(push):
                    out, _ = model(**assemble(traj, hist, f0 + j * s, cfg, device))
                    new = clamp_to_tank(model.step(hist[-1], hist[-2], out[: traj.n_fluid].float()), traj.tank_radius)
                    hist = torch.cat([hist[1:], new[None]])
            nxt = torch.from_numpy(traj.x[frame + s]).to(device)
            if cfg.predict == "acc":
                # 正解は「次の速度が正解と同じになる」動き。位置のずれまで1ステップで戻させると正解が巨大になり、
                # 学習が壊れた（損失が0.18→44）。乱れを加える場合と同じ扱いにそろえる
                nxt = nxt + (hist[-1] - torch.from_numpy(traj.x[frame]).to(device))
            inputs = assemble(traj, hist, frame, cfg, device)
            return (inputs, model.target(hist[-1], hist[-2], nxt),
                    torch.tensor(torque_target(traj, frame, s), device=device))
        except RuntimeError as err:
            if "破綻" not in str(err):
                raise
            # 途中で破綻したら、通常のサンプルに切り替える
    idx = [frame + (i - K) * s for i in range(K + 1)]
    hist = torch.from_numpy(traj.x[idx]).to(device)                       # [K+1, Nf, 2]
    nxt = torch.from_numpy(traj.x[frame + s]).to(device)
    if noise_std > 0:
        # 速度に小さな乱れを積み重ねる（ロールアウト中に誤差が溜まった状態を学習時に模擬する。GNSの標準的な工夫）
        v_noise = torch.randn(K, traj.n_fluid, 2, device=device, generator=gen) * (noise_std / K ** 0.5)
        v_noise = v_noise.cumsum(0)
        p_noise = torch.cat([torch.zeros(1, traj.n_fluid, 2, device=device), v_noise.cumsum(0)])
        hist = hist + p_noise
        if cfg.predict == "acc":
            nxt = nxt + p_noise[-1]       # 加速度方式：正解の速度は乱れのない値になるようにする（GNSと同じ）
        # 移動量方式では次の位置は正解のまま。乱れた位置から正しい位置へ戻る動きを学習させる
    inputs = assemble(traj, hist, frame, cfg, device)
    return inputs, model.target(hist[-1], hist[-2], nxt), torch.tensor(torque_target(traj, frame, s), device=device)


def loss_fn(model: GNS, inputs: dict, acc_target: torch.Tensor, torque: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    acc_pred, tq_pred = model(**inputs)
    acc_pred, tq_pred = acc_pred.float(), tq_pred.float()
    fluid = inputs["node_type"] == FLUID
    l_acc = ((acc_pred[fluid] - acc_target) ** 2).mean()
    l_tq = (tq_pred - model.torque_to_target(torque)) ** 2
    return l_acc, l_tq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = {**DEFAULTS, **json.loads(Path(args.config).read_text(encoding="utf-8"))}
    for kv in args.set:
        k, v = kv.split("=", 1)
        cfg[k] = json.loads(v)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    gen = torch.Generator(device=device).manual_seed(cfg["seed"])
    mcfg = GNSConfig(**cfg["model"])
    out = ROOT / "checkpoints" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    train = load_trajs(cfg["train_split"], mcfg, cfg["max_train_traj"], cfg["max_frames"])
    val = load_trajs(cfg["val_split"], mcfg, cfg["max_train_traj"], cfg["max_frames"])
    stats = compute_stats(train, mcfg.stride)
    if cfg["init_from"]:
        ck = torch.load(ROOT / "checkpoints" / cfg["init_from"] / "model.pt", map_location=device)
        stats = ck["stats"]
    model = GNS(mcfg, stats).to(device)
    if cfg["init_from"]:
        model.load_state_dict(ck["model"])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{cfg['name']}] 学習 {len(train)}本 / 検証 {len(val)}本（読み込み {time.time() - t0:.0f}s）, "
          f"パラメータ数 {n_params:,}, device={device}, stats={stats}", flush=True)
    (out / "config.json").write_text(json.dumps({**cfg, "model": mcfg.to_dict(), "stats": stats,
                                                 "train_ids": [t.id for t in train]}, indent=1), encoding="utf-8")

    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    gamma = (cfg["lr_final"] / cfg["lr"]) ** (1 / max(1, cfg["steps"]))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma)
    noise_std = cfg["noise_ratio"] * stats["acc_std"]
    lo, s = mcfg.history * mcfg.stride, mcfg.stride

    # 検証用のサンプルは固定する（学習の途中経過を同じ条件で比べるため）
    vrng = np.random.default_rng(12345)
    val_samples = [(int(vrng.integers(len(val))), 0) for _ in range(cfg["val_samples"])]
    val_samples = [(i, int(vrng.integers(lo, len(val[i]) - s))) for i, _ in val_samples]

    use_amp = bool(cfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    def validate() -> tuple[float, float]:
        model.eval()
        la, lt = [], []
        with torch.no_grad():
            for i, f in val_samples:
                with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                    a, t = loss_fn(model, *make_sample(val[i], f, model, 0.0, device, None))
                la.append(a.item()); lt.append(t.item())
        model.train()
        return float(np.mean(la)), float(np.mean(lt))

    log = (out / "log.csv").open("w", encoding="utf-8")
    log.write("step,train_acc,train_torque,val_acc,val_torque,lr,elapsed\n")
    run_a, run_t, t0 = [], [], time.time()
    for step in range(1, cfg["steps"] + 1):
        traj = train[rng.integers(len(train))]
        push = int(rng.integers(0, cfg["pushforward"] + 1))
        frame = int(rng.integers(lo + push * s, len(traj) - s))
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            l_acc, l_tq = loss_fn(model, *make_sample(traj, frame, model, noise_std, device, gen, push))
        opt.zero_grad(set_to_none=True)
        scaler.scale(l_acc + cfg["torque_weight"] * l_tq).backward()
        scaler.step(opt); scaler.update(); sched.step()
        if step in (20, 200):
            print(f"  step {step}: {time.time() - t0:.0f}s", flush=True)
        run_a.append(l_acc.item()); run_t.append(l_tq.item())
        if step % cfg["val_every"] == 0 or step == cfg["steps"]:
            va, vt = validate()
            row = (step, np.mean(run_a), np.mean(run_t), va, vt, sched.get_last_lr()[0], time.time() - t0)
            log.write(",".join(f"{v:.6g}" for v in row) + "\n"); log.flush()
            print(f"  step {step}: train acc {row[1]:.4f} tq {row[2]:.4f} | val acc {va:.4f} tq {vt:.4f} | "
                  f"{row[6]:.0f}s", flush=True)
            run_a, run_t = [], []
            torch.save({"model": model.state_dict(), "config": mcfg.to_dict(), "stats": stats, "step": step},
                       out / "model.pt")
    if device.type == "cuda":
        print(f"GPUメモリの最大使用量 {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
