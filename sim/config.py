"""シミュレーションの設定。JSONファイルから読み込み、結果と一緒に保存する。"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class SimConfig:
    # --- 識別 ---
    name: str = "run"
    seed: int = 0

    # --- 計算領域（1×1の正方形。中央に円形の槽） ---
    n_grid: int = 64            # 格子の分割数（1辺）
    ppc_side: int = 2           # 1セルの1辺あたりの粒子数（2 → 1セル4個）
    tank_radius: float = 0.4

    # --- 羽根 ---
    n_blades: int = 2           # 枚数
    blade_length: float = 0.28  # 軸の中心から先端までの長さ
    blade_width: float = 0.05   # 板の厚み（格子幅の3倍以上を推奨）
    hub_radius: float = 0.04    # 軸の半径
    shaft_offset: float = 0.0   # 軸の偏心（槽の中心からx方向にずらす量）

    # --- 操作 ---
    omega: float = 4.0          # 回転の角速度 [rad/s]
    ramp_time: float = 0.2      # 回転を0から立ち上げる時間 [s]

    # --- 流体 ---
    rho: float = 1.0            # 密度
    bulk_modulus: float = 400.0  # 体積弾性率（大きいほど非圧縮に近いが時間刻みが小さくなる）
    overfill: float = 0.03      # 基準密度を実密度よりこの割合だけ低く置く（槽に正の圧力をかけ空洞を防ぐ）
    mu0: float = 0.05           # 粘度（せん断ゼロのとき）
    # shear-thinning（Crossモデル）: mu = mu_inf + (mu0 - mu_inf) / (1 + (lam * せん断速度)^n)
    # lam = 0 ならニュートン流体（粘度一定）
    mu_inf: float = 0.0
    cross_lambda: float = 0.0
    cross_n: float = 1.0

    # --- 時間 ---
    t_end: float = 10.0         # シミュレーションする時間 [s]
    frame_dt: float = 0.02      # 保存間隔 [s]
    cfl: float = 0.3            # 音速に対する時間刻みの安全率
    visc_safety: float = 0.03   # 粘性に対する時間刻みの安全率（0.1では粘度0.2で発散、0.05では安定だった）

    # --- 実行 ---
    arch: str = "cpu"           # "cpu" または "gpu"
    cpu_threads: int = 0        # CPUのスレッド数（0=すべて使う。1にすると遅いが実行ごとの結果が完全に一致する）
    save_velocity: bool = True
    save_shear: bool = False    # 粒子ごとのせん断速度と渦度を保存する（float16）

    # ---- 派生量 ----
    @property
    def dx(self) -> float:
        return 1.0 / self.n_grid

    @property
    def sound_speed(self) -> float:
        return math.sqrt(self.bulk_modulus / self.rho)

    @property
    def substeps_per_frame(self) -> int:
        """1フレームあたりの内部ステップ数。安定条件から決める。"""
        dt_cfl = self.cfl * self.dx / self.sound_speed
        mu_max = max(self.mu0, self.mu_inf, 1e-12)
        dt_visc = self.visc_safety * self.dx ** 2 * self.rho / mu_max
        return max(1, math.ceil(self.frame_dt / min(dt_cfl, dt_visc)))

    @property
    def dt(self) -> float:
        return self.frame_dt / self.substeps_per_frame

    @property
    def n_frames(self) -> int:
        return int(round(self.t_end / self.frame_dt))

    def validate(self) -> None:
        tip = abs(self.shaft_offset) + self.blade_length
        if tip > self.tank_radius - 2 * self.dx:
            raise ValueError("羽根の先端が壁に近すぎます（格子2個分以上あけてください）")
        if self.blade_width < 2.5 * self.dx:
            raise ValueError("羽根が薄すぎて粒子がすり抜けます（格子幅の2.5倍以上にしてください）")
        tip_speed = abs(self.omega) * self.blade_length
        if tip_speed > 0.2 * self.sound_speed:
            raise ValueError("回転が速すぎます（先端速度が音速の2割を超えると圧縮性の誤差が大きい）")

    # ---- 入出力 ----
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SimConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"設定に未知の項目があります: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def from_json(cls, path: str | Path) -> "SimConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
