"""2次元 MLS-MPM による攪拌槽シミュレータ。

MLS-MPM：粒子が質量と運動量を持ち、毎ステップ「粒子→格子→粒子」と情報を移して
流体を計算する粒子法の一種。

- 流体：弱圧縮性。圧力は粒子の混み具合（密度）から、粘性応力は速度勾配 C から計算する。
  密度は、流体粒子に加えて壁と羽根を表す境界粒子も数えて求める（境界の近くで密度を低く見積もらないため）。
- 槽の壁：円の外側の格子点の速度を0にする（滑りなし）。
- 羽根：羽根の内側にある格子点の速度を、剛体回転の速度に置き換える。
  そのとき格子の運動量を書き換えた量から、羽根にかかるトルクを求める。
"""

import math

import numpy as np
import taichi as ti

from .config import SimConfig

_initialized_arch: str | None = None


def _init_taichi(arch: str, cpu_threads: int = 0) -> None:
    """Taichi は1プロセスで1回だけ初期化する。"""
    global _initialized_arch
    if _initialized_arch is not None:
        if _initialized_arch != arch:
            raise RuntimeError("同じプロセス内で arch を切り替えることはできません")
        ti.reset()
    kw = {"cpu_max_num_threads": cpu_threads} if cpu_threads > 0 else {}
    ti.init(arch=ti.gpu if arch == "gpu" else ti.cpu, default_fp=ti.f32, log_level=ti.WARN, **kw)
    _initialized_arch = arch


def blade_mask(points: np.ndarray, cfg: SimConfig, theta: float, margin: float = 0.0) -> np.ndarray:
    """各点が羽根または軸の内側にあるか（numpy版。初期配置と検査に使う）。"""
    shaft = np.array([0.5 + cfg.shaft_offset, 0.5])
    rb = points - shaft
    inside = np.linalg.norm(rb, axis=1) <= cfg.hub_radius + margin
    for k in range(cfg.n_blades):
        phi = theta + 2 * math.pi * k / cfg.n_blades
        c, s = math.cos(phi), math.sin(phi)
        lx = c * rb[:, 0] + s * rb[:, 1]
        ly = -s * rb[:, 0] + c * rb[:, 1]
        inside |= (lx >= -margin) & (lx <= cfg.blade_length + margin) & (np.abs(ly) <= cfg.blade_width / 2 + margin)
    return inside


def lattice(cfg: SimConfig) -> np.ndarray:
    """計算領域全体に、粒子間隔 h で並べた格子点。"""
    h = cfg.dx / cfg.ppc_side
    n = int(round(1.0 / h))
    idx = (np.arange(n) + 0.5) * h
    gx, gy = np.meshgrid(idx, idx, indexing="ij")
    return np.stack([gx.ravel(), gy.ravel()], axis=1)


def initial_particles(cfg: SimConfig) -> tuple[np.ndarray, np.ndarray]:
    """流体粒子の初期位置と色を作る。色は左半分が0、右半分が1。"""
    rng = np.random.default_rng(cfg.seed)
    h = cfg.dx / cfg.ppc_side
    pts = lattice(cfg)
    pts += rng.uniform(-0.25 * h, 0.25 * h, size=pts.shape)  # 格子状の並びを少し崩す
    r = np.linalg.norm(pts - 0.5, axis=1)
    keep = (r < cfg.tank_radius - 0.5 * h) & ~blade_mask(pts, cfg, theta=0.0, margin=0.5 * h)
    pts = pts[keep].astype(np.float32)
    color = (pts[:, 0] > 0.5).astype(np.int8)
    return pts, color


def boundary_particles(cfg: SimConfig) -> tuple[np.ndarray, np.ndarray]:
    """境界粒子（壁と羽根を表す、動かない／剛体として動く粒子）。

    戻り値: (壁の粒子の位置, 羽根の粒子の位置)。羽根は角度0のときの、軸の中心からの相対位置。
    シミュレータでは密度の計算に使い、世界モデルでは形状の入力に使う。
    """
    pts = lattice(cfg)
    r = np.linalg.norm(pts - 0.5, axis=1)
    wall = pts[(r >= cfg.tank_radius) & (r < cfg.tank_radius + 3 * cfg.dx)]
    blade = pts[blade_mask(pts, cfg, theta=0.0)] - np.array([0.5 + cfg.shaft_offset, 0.5])
    return wall.astype(np.float32), blade.astype(np.float32)


def rotate(points: np.ndarray, theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return points @ np.array([[c, s], [-s, c]], dtype=points.dtype)


@ti.data_oriented
class StirSim:
    def __init__(self, cfg: SimConfig):
        cfg.validate()
        self.cfg = cfg
        _init_taichi(cfg.arch, cfg.cpu_threads)
        # カーネル（Taichiでコンパイルされる関数）から定数として参照する値
        for key, val in cfg.to_dict().items():
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                setattr(self, "c_" + key, val)
        self.c_dx = cfg.dx

        x0, color = initial_particles(cfg)
        wall, blade = boundary_particles(cfg)
        self.color = color
        self.wall_x = wall
        self.blade_body = blade
        self.n_particles = len(x0)
        self.p_vol = (cfg.dx / cfg.ppc_side) ** 2
        self.p_mass = cfg.rho * self.p_vol
        # 基準密度を実際の密度より少し低く置き、槽全体に正の圧力をかけておく（空洞を防ぐ）
        self.rho_rest = cfg.rho / (1.0 + cfg.overfill)

        n, g = self.n_particles, cfg.n_grid
        self.x = ti.Vector.field(2, ti.f32, n)
        self.v = ti.Vector.field(2, ti.f32, n)
        self.C = ti.Matrix.field(2, 2, ti.f32, n)   # 速度勾配（APIC の affine 行列）
        self.rho_p = ti.field(ti.f32, n)            # 粒子位置での密度（記録用）
        self.shear_p = ti.field(ti.f32, n)          # せん断速度（変形の速さ。記録用）
        self.vort_p = ti.field(ti.f32, n)           # 渦度の大きさ（回転の速さ。記録用）
        self.wall = ti.Vector.field(2, ti.f32, len(wall))
        self.blade = ti.Vector.field(2, ti.f32, len(blade))
        self.grid_v = ti.Vector.field(2, ti.f32, (g, g))
        self.grid_m = ti.field(ti.f32, (g, g))      # 流体の質量
        self.grid_d = ti.field(ti.f32, (g, g))      # 流体＋境界粒子の質量（密度の計算用）
        self.torque_impulse = ti.field(ti.f32, ())  # トルク×時間の積算（フレームごとに読んで0に戻す）
        self.work = ti.field(ti.f32, ())            # 羽根がした仕事の積算

        self.x.from_numpy(x0)
        self.wall.from_numpy(wall)
        self.blade.from_numpy(blade)
        self.v.fill(0)
        self.C.fill(0)

        self.theta = 0.0
        self.time = 0.0

    def omega_at(self, t: float) -> float:
        """時刻 t の角速度。開始直後はなめらかに立ち上げる。"""
        cfg = self.cfg
        if cfg.ramp_time > 0 and t < cfg.ramp_time:
            return cfg.omega * 0.5 * (1 - math.cos(math.pi * t / cfg.ramp_time))
        return cfg.omega

    @ti.func
    def deposit_mass(self, pos):
        inv_dx = ti.static(float(self.c_n_grid))
        Xp = pos * inv_dx
        base = int(Xp - 0.5)
        fx = Xp - base
        w = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2]
        for di, dj in ti.static(ti.ndrange(3, 3)):
            self.grid_d[base + ti.Vector([di, dj])] += w[di][0] * w[dj][1] * self.p_mass

    @ti.kernel
    def substep(self, theta: ti.f32, omega: ti.f32, dt: ti.f32):
        dx = ti.static(self.c_dx)
        inv_dx = ti.static(float(self.c_n_grid))
        p_mass = ti.static(self.p_mass)
        I = ti.Matrix.identity(ti.f32, 2)
        shaft = ti.Vector([0.5 + self.c_shaft_offset, 0.5])
        cos_t, sin_t = ti.cos(theta), ti.sin(theta)

        for i, j in self.grid_m:
            self.grid_v[i, j] = [0.0, 0.0]
            self.grid_m[i, j] = 0.0
            self.grid_d[i, j] = 0.0

        # --- 密度：流体粒子と境界粒子（壁・羽根）の質量を格子に配る ---
        for p in self.x:
            self.deposit_mass(self.x[p])
        for p in self.wall:
            self.deposit_mass(self.wall[p])
        for p in self.blade:
            b = self.blade[p]
            self.deposit_mass(shaft + ti.Vector([cos_t * b.x - sin_t * b.y, sin_t * b.x + cos_t * b.y]))

        # --- 粒子 → 格子 ---
        for p in self.x:
            Xp = self.x[p] * inv_dx
            base = int(Xp - 0.5)
            fx = Xp - base
            w = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2]
            rho = 0.0
            for di, dj in ti.static(ti.ndrange(3, 3)):
                rho += w[di][0] * w[dj][1] * self.grid_d[base + ti.Vector([di, dj])]
            rho *= inv_dx * inv_dx
            self.rho_p[p] = rho
            # 圧力：密度が基準より高いほど大きい。引っ張り（負の圧力）は粒子の塊を作るので0で止める
            pressure = ti.max(self.c_bulk_modulus * (rho / self.rho_rest - 1.0), 0.0)
            C = self.C[p]
            D = 0.5 * (C + C.transpose())
            Dd = D - 0.5 * D.trace() * I                      # 体積変化を除いた変形速度
            shear_rate = ti.sqrt(2.0 * (Dd * Dd).sum())
            self.shear_p[p] = shear_rate
            self.vort_p[p] = ti.abs(C[1, 0] - C[0, 1])
            mu = self.c_mu_inf + (self.c_mu0 - self.c_mu_inf) / (
                1.0 + (self.c_cross_lambda * shear_rate) ** self.c_cross_n)
            stress = -pressure * I + 2.0 * mu * Dd
            vol = p_mass / rho
            affine = -dt * 4.0 * inv_dx * inv_dx * vol * stress + p_mass * C
            for di, dj in ti.static(ti.ndrange(3, 3)):
                offs = ti.Vector([di, dj])
                dpos = (offs.cast(ti.f32) - fx) * dx
                weight = w[di][0] * w[dj][1]
                self.grid_v[base + offs] += weight * (p_mass * self.v[p] + affine @ dpos)
                self.grid_m[base + offs] += weight * p_mass

        # --- 格子：境界条件 ---
        for i, j in self.grid_m:
            m = self.grid_m[i, j]
            if m > 0:
                v = self.grid_v[i, j] / m
                pos = ti.Vector([i * dx, j * dx])
                if (pos - 0.5).norm() >= self.c_tank_radius:
                    v = ti.Vector([0.0, 0.0])                 # 壁：滑りなし
                rb = pos - shaft
                inside = rb.norm() <= self.c_hub_radius
                loc = ti.Vector([cos_t * rb.x + sin_t * rb.y, -sin_t * rb.x + cos_t * rb.y])
                for k in ti.static(range(self.c_n_blades)):
                    ck = ti.static(math.cos(2 * math.pi * k / self.c_n_blades))
                    sk = ti.static(math.sin(2 * math.pi * k / self.c_n_blades))
                    lx = ck * loc.x + sk * loc.y
                    ly = -sk * loc.x + ck * loc.y
                    if 0.0 <= lx <= self.c_blade_length and ti.abs(ly) <= 0.5 * self.c_blade_width:
                        inside = True
                if inside:
                    vb = omega * ti.Vector([-rb.y, rb.x])     # 剛体回転の速度
                    dp = m * (vb - v)                         # 羽根が流体に与えた運動量
                    imp = rb.x * dp.y - rb.y * dp.x
                    self.torque_impulse[None] += imp
                    self.work[None] += imp * omega
                    v = vb
                self.grid_v[i, j] = v

        # --- 格子 → 粒子 ---
        for p in self.x:
            Xp = self.x[p] * inv_dx
            base = int(Xp - 0.5)
            fx = Xp - base
            w = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2]
            new_v = ti.Vector([0.0, 0.0])
            new_C = ti.Matrix.zero(ti.f32, 2, 2)
            for di, dj in ti.static(ti.ndrange(3, 3)):
                offs = ti.Vector([di, dj])
                dpos = (offs.cast(ti.f32) - fx) * dx
                weight = w[di][0] * w[dj][1]
                g_v = self.grid_v[base + offs]
                new_v += weight * g_v
                new_C += 4.0 * inv_dx * inv_dx * weight * g_v.outer_product(dpos)
            self.v[p] = new_v
            self.C[p] = new_C
            xn = self.x[p] + dt * new_v
            r = xn - 0.5
            rn = r.norm()
            if rn > self.c_tank_radius:                       # 念のため：壁の外に出たら戻す
                xn = 0.5 + r * (self.c_tank_radius / rn)
            self.x[p] = xn

    def step_frame(self) -> dict:
        """1フレーム分（frame_dt）進め、その間の羽根のトルクと仕事を返す。"""
        cfg = self.cfg
        dt = cfg.dt
        self.torque_impulse[None] = 0.0
        self.work[None] = 0.0
        for _ in range(cfg.substeps_per_frame):
            omega = self.omega_at(self.time)
            self.substep(self.theta, omega, dt)
            self.theta += omega * dt
            self.time += dt
        return {
            "torque": float(self.torque_impulse[None]) / cfg.frame_dt,  # フレーム内の平均トルク
            "work": float(self.work[None]),                             # フレーム内に羽根がした仕事
        }

    def state(self) -> dict:
        return {
            "x": self.x.to_numpy(),
            "v": self.v.to_numpy(),
            "rho": self.rho_p.to_numpy() / self.cfg.rho,  # 密度の比（1で初期の密度）
            # せん断速度と渦度。両者が等しければ単純せん断、渦度が0なら伸長流、せん断が0なら剛体回転。
            # 油滴の分裂のしやすさは、この2つ（変形の強さと流れの種類）で決まるとされる。
            "shear": self.shear_p.to_numpy(),
            "vort": self.vort_p.to_numpy(),
        }
