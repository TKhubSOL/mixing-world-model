"""長期予測の各ステップのあとにかける、物理的な制約（学習はしない、手で書いた補正）。

世界モデルの予測には、正解のシミュレーションでは起きない状態が2つ現れた（docs/PROGRESS.md 段階4の診断）。
  1. 流体の粒子が羽根を通り抜ける
  2. 粒子が1か所に詰まりすぎる
ここでは予測した位置を、この2つが起きないように最小限だけ動かす。

- blade：羽根と軸は固体。外にいた粒子は中に入れない（入ろうとしたら、来た側の表面に戻す）。
  はじめから中にいる粒子は羽根と一緒に回す（シミュレータの境界条件と同じ扱い）。
- density：まわりの粒子の密度が上限を超えたら、超えた分だけ押し広げる（位置ベースの密度制約）。
  上限は学習用データの正解から決める（experiments/calibrate_density.py）。正解ではほぼ働かない大きさ。
"""
from __future__ import annotations

import math

import torch

EPS = 1e-4


class Constraints:
    def __init__(self, traj, device, blade: bool = True, density: dict | None = None):
        c = traj.config
        self.traj, self.device = traj, device
        self.use_blade, self.density = blade, density
        self.n, self.L = int(c["n_blades"]), float(c["blade_length"])
        self.hw = 0.5 * float(c.get("blade_width", 0.05))
        self.hub = float(c.get("hub_radius", 0.04))
        self.shaft = torch.tensor(traj.shaft, device=device)
        wall = traj.wall_full
        if density:
            import numpy as np
            wall = wall[np.linalg.norm(wall - 0.5, axis=1) < traj.tank_radius + density["h"]]
        self.wall = torch.from_numpy(wall).to(device)

    # ---- 羽根 ----
    def _local(self, x: torch.Tensor, theta: float, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        phi = theta + 2 * math.pi * k / self.n
        c, s = math.cos(phi), math.sin(phi)
        rb = x - self.shaft
        return c * rb[:, 0] + s * rb[:, 1], -s * rb[:, 0] + c * rb[:, 1]

    def _world(self, lx: torch.Tensor, ly: torch.Tensor, theta: float, k: int) -> torch.Tensor:
        phi = theta + 2 * math.pi * k / self.n
        c, s = math.cos(phi), math.sin(phi)
        return torch.stack([c * lx - s * ly, s * lx + c * ly], dim=1) + self.shaft

    def blade(self, prev: torch.Tensor, new: torch.Tensor, th0: float, th1: float) -> torch.Tensor:
        new = new.clone()
        # 軸
        r0 = (prev - self.shaft).norm(dim=1)
        in_hub0 = r0 <= self.hub
        lx0, ly0 = self._local(prev, th0, 0)
        new[in_hub0] = self._world(lx0, ly0, th1, 0)[in_hub0]
        d1 = new - self.shaft
        r1 = d1.norm(dim=1).clamp_min(1e-9)
        push = (~in_hub0) & (r1 < self.hub)
        new[push] = (self.shaft + d1 * ((self.hub + EPS) / r1)[:, None])[push]
        # 腕
        done = in_hub0.clone()
        for k in range(self.n):
            lx0, ly0 = self._local(prev, th0, k)
            lx1, ly1 = self._local(new, th1, k)
            in0 = (lx0 >= 0) & (lx0 <= self.L) & (ly0.abs() <= self.hw) & ~done
            new[in0] = self._world(lx0, ly0, th1, k)[in0]            # 中にいた粒子は羽根と一緒に回る
            done |= in0
            span1 = (lx1 >= 0) & (lx1 <= self.L)
            in1 = span1 & (ly1.abs() <= self.hw)
            jumped = span1 & (lx0 >= 0) & (lx0 <= self.L) & (ly0 * ly1 < 0)   # 1ステップで板を飛び越えた
            hit = (in1 | jumped) & ~done
            tip = hit & (lx0 > self.L)                                # 先端から入ろうとした
            side = hit & ~tip & (lx0 >= 0)
            lx_new = torch.where(tip, torch.full_like(lx1, self.L + EPS), lx1)
            ly_new = torch.where(side, torch.sign(ly0) * (self.hw + EPS), ly1)
            fix = tip | side
            new[fix] = self._world(lx_new, ly_new, th1, k)[fix]
        return new

    # ---- 密度 ----
    def rho(self, x: torch.Tensor, others: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """各流体粒子のまわりの密度（重みつきの粒子数）。others は流体のあとに境界粒子を並べたもの。"""
        h = self.density["h"]
        d = torch.cdist(x, others)
        q2 = (d / h) ** 2
        w = (1 - q2).clamp_min(0) ** 3
        return w.sum(1) - 1.0, d, q2          # 自分自身の分（重み1）を引く

    def relax(self, new: torch.Tensor, blade_pos: torch.Tensor, frozen: torch.Tensor) -> torch.Tensor:
        h, rho_max, iters = self.density["h"], self.density["rho_max"], self.density.get("iters", 3)
        nf = new.shape[0]
        x = new.clone()
        bound = torch.cat([blade_pos, self.wall])
        for _ in range(iters):
            others = torch.cat([x, bound])
            rho, d, q2 = self.rho(x, others)
            c = (rho / rho_max - 1).clamp_min(0)                      # 上限を超えた分だけ
            if not bool((c > 0).any()):
                break
            # 密度の勾配：dW/dx_i = -6 (1-q^2)^2 (x_i - x_j) / h^2
            g = (-6.0 / (h * h * rho_max)) * (1 - q2).clamp_min(0) ** 2          # [Nf, N]
            diff = x[:, None, :] - others[None, :, :]
            gij = g[:, :, None] * diff                                 # ∂C_i/∂x_i のうち j の寄与
            grad_i = gij.sum(1)
            denom = (grad_i ** 2).sum(1) + (gij ** 2).sum((1, 2)) + 1e-6
            lam = -c / denom
            # 粒子 i の移動 = λ_i ∂C_i/∂x_i + Σ_j λ_j ∂C_j/∂x_i（流体どうしの分だけ）
            dx = lam[:, None] * grad_i - (lam[:, None, None] * gij[:, :nf]).sum(0)
            dx = dx.clamp(-0.25 * h, 0.25 * h)
            dx[frozen] = 0
            x = x + dx
        return x

    def apply(self, prev: torch.Tensor, new: torch.Tensor, frame0: int, frame1: int) -> torch.Tensor:
        th0, th1 = float(self.traj.theta[frame0]), float(self.traj.theta[frame1])
        if self.use_blade:
            new = self.blade(prev, new, th0, th1)
        if self.density:
            blade_pos = torch.from_numpy(self.traj.blade_pos(frame1)).to(self.device)
            lx0, ly0 = self._local(prev, th0, 0)
            frozen = (prev - self.shaft).norm(dim=1) <= self.hub
            for k in range(self.n):
                lx0, ly0 = self._local(prev, th0, k)
                frozen |= (lx0 >= 0) & (lx0 <= self.L) & (ly0.abs() <= self.hw)
            relaxed = self.relax(new, blade_pos, frozen)
            new = self.blade(new, relaxed, th1, th1) if self.use_blade else relaxed   # 押し広げた結果が羽根に入らないように
        return new
