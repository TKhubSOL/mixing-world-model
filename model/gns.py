"""グラフネットワーク型の学習シミュレータ（GNS方式）。

粒子をノード（点）、近くの粒子どうしを辺でつないだグラフを作り、
辺を通じて情報を何回かやり取り（メッセージパッシング）したあと、
各流体粒子の次の時刻の加速度と、羽根にかかるトルクを出力する。

ノードは3種類：流体粒子、羽根の境界粒子（剛体として回る）、壁の境界粒子（動かない）。
羽根の形状は境界粒子の配置としてモデルに与える。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

FLUID, BLADE, WALL = 0, 1, 2


@dataclass
class GNSConfig:
    hidden: int = 96            # 中間表現の次元
    mp_steps: int = 6           # メッセージパッシングの回数
    radius: float = 0.02        # 辺でつなぐ距離（粒子間隔 1/128 の約2.5倍）
    history: int = 3            # 入力に使う過去の速度の数
    stride: int = 2             # データの何コマを1ステップとするか（1コマ = 0.01秒）
    smooth_hz: float = 8.0      # 位置とトルクから、これより速い揺れを取り除く（0なら何もしない）
    predict: str = "vel"        # 出力の種類。"vel"=次の1ステップの移動量、"acc"=加速度（GNSの元の方式）
    use_cond: bool = True       # 粘度と回転数を条件として入力する
    blade_radius: float = 0.0   # 0より大きいとき、羽根→流体の辺だけこの距離までつなぐ（速い羽根の接近を前もって伝える）
    use_density: bool = False   # 各粒子のまわりの粒子数（密度の目安）を入力に加える
    torque_scale: float = 0.02  # トルクを asinh(τ/scale) に変換して学習する（大小の桁の差を縮める）

    def to_dict(self) -> dict:
        return asdict(self)


def mlp(n_in: int, n_hidden: int, n_out: int, norm: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(n_in, n_hidden), nn.ReLU(), nn.Linear(n_hidden, n_hidden), nn.ReLU(),
                               nn.Linear(n_hidden, n_out)]
    if norm:
        layers.append(nn.LayerNorm(n_out))
    return nn.Sequential(*layers)


def radius_graph(pos: torch.Tensor, node_type: torch.Tensor, radius: float,
                 blade_radius: float = 0.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """距離 radius 以内の組を辺にする。戻り値は（送り手, 受け手, 各ノードの近傍数）。壁の粒子は受け手にしない。

    blade_radius > radius のとき、羽根の粒子から流体の粒子への辺だけ blade_radius までつなぐ。
    近傍数は radius 以内の数（追加の辺は数えない）。
    """
    # セルに分けて近傍だけ調べる代わりに、全組の距離を分割して計算する（1万粒子なら十分速い）
    senders, receivers = [], []
    recv_idx = torch.nonzero(node_type != WALL).squeeze(1)
    for chunk in recv_idx.split(4096):
        d = torch.cdist(pos[chunk], pos)
        r, s = torch.nonzero(d < radius, as_tuple=True)
        r = chunk[r]
        keep = r != s
        senders.append(s[keep])
        receivers.append(r[keep])
    s_all, r_all = torch.cat(senders), torch.cat(receivers)
    degree = torch.bincount(r_all, minlength=pos.shape[0])
    if blade_radius > radius:
        b_idx = torch.nonzero(node_type == BLADE).squeeze(1)
        f_idx = torch.nonzero(node_type == FLUID).squeeze(1)
        d = torch.cdist(pos[f_idx], pos[b_idx])
        r, b = torch.nonzero((d >= radius) & (d < blade_radius), as_tuple=True)
        s_all, r_all = torch.cat([s_all, b_idx[b]]), torch.cat([r_all, f_idx[r]])
    if s_all.numel() > 60 * pos.shape[0]:
        # 粒子が1か所に固まると辺の数が爆発する。予測が破綻したとみなして止める
        raise RuntimeError("辺の数が異常に多い（粒子が固まっている）。予測が破綻しています")
    return s_all, r_all, degree


class GNS(nn.Module):
    def __init__(self, cfg: GNSConfig, stats: dict):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden
        # 入力の正規化に使う統計（学習データから計算したもの）
        self.register_buffer("vel_std", torch.tensor(float(stats["vel_std"])))
        self.register_buffer("acc_std", torch.tensor(float(stats["acc_std"])))
        n_node_in = 3 + 2 * cfg.history + 2 + (3 if cfg.use_cond else 0) + (1 if cfg.use_density else 0)
        self.enc_node = mlp(n_node_in, h, h)
        self.enc_edge = mlp(3, h, h)
        self.edge_fns = nn.ModuleList([mlp(3 * h, h, h) for _ in range(cfg.mp_steps)])
        self.node_fns = nn.ModuleList([mlp(2 * h, h, h) for _ in range(cfg.mp_steps)])
        self.dec_acc = mlp(h, h, 2, norm=False)
        self.dec_torque = mlp(h, h, 1, norm=False)

    def node_features(self, vel_hist: torch.Tensor, next_disp: torch.Tensor, node_type: torch.Tensor,
                      cond: torch.Tensor, degree: torch.Tensor | None = None) -> torch.Tensor:
        """vel_hist: [N, history, 2]（1ステップあたりの移動量）、next_disp: [N, 2]（境界粒子の次の移動量）"""
        n = node_type.shape[0]
        feats = [nn.functional.one_hot(node_type, 3).float(),
                 (vel_hist / self.vel_std).reshape(n, -1),
                 next_disp / self.vel_std]
        if self.cfg.use_cond:
            feats.append(cond.expand(n, -1))
        if self.cfg.use_density:
            # 流体の内部では近傍数は約17（半径0.02、粒子間隔1/128）。そこからのずれを入力にする
            feats.append((degree.float() / 17.0 - 1.0)[:, None])
        return torch.cat(feats, dim=1)

    def forward(self, pos: torch.Tensor, vel_hist: torch.Tensor, next_disp: torch.Tensor,
                node_type: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """戻り値：（全ノードの正規化された加速度 [N,2]、変換後のトルク（スカラー））"""
        s, r, degree = radius_graph(pos, node_type, self.cfg.radius, self.cfg.blade_radius)
        rel = (pos[s] - pos[r]) / self.cfg.radius
        e = self.enc_edge(torch.cat([rel, rel.norm(dim=1, keepdim=True)], dim=1))
        x = self.enc_node(self.node_features(vel_hist, next_disp, node_type, cond, degree))
        for edge_fn, node_fn in zip(self.edge_fns, self.node_fns):
            e = e + edge_fn(torch.cat([e, x[s], x[r]], dim=1))
            agg = torch.zeros_like(x).index_add_(0, r, e)
            x = x + node_fn(torch.cat([x, agg], dim=1))
        acc = self.dec_acc(x)
        torque = self.dec_torque(x[node_type == BLADE]).mean()
        return acc, torque

    # ---- 出力と位置の対応 ----
    @property
    def out_std(self) -> torch.Tensor:
        return self.vel_std if self.cfg.predict == "vel" else self.acc_std

    def target(self, cur: torch.Tensor, prev: torch.Tensor, nxt: torch.Tensor) -> torch.Tensor:
        """位置（前・今・次）から、正規化した正解の出力を作る。"""
        if self.cfg.predict == "vel":
            return (nxt - cur) / self.vel_std
        return ((nxt - cur) - (cur - prev)) / self.acc_std

    def step(self, cur: torch.Tensor, prev: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """モデルの出力（正規化済み）から次の位置を求める。"""
        if self.cfg.predict == "vel":
            return cur + out * self.vel_std
        return cur + (cur - prev) + out * self.acc_std

    # ---- トルクの変換 ----
    def torque_to_target(self, torque: torch.Tensor) -> torch.Tensor:
        return torch.asinh(torque / self.cfg.torque_scale)

    def target_to_torque(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sinh(z) * self.cfg.torque_scale
