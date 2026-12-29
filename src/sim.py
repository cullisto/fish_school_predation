"""捕食者と被食者の群れの2次元シミュレータ。描画は知らない。

同じ設定とシードからは、何ステップずつ進めても同じ結果になる。
計算順序が変わると結果がずれるため、fastmath は使わない。
"""

from math import atan2, cos, floor, pi, radians, sin, sqrt
from typing import NamedTuple

import numpy as np
from numba import njit

from src.config import NEAREST, SPLIT, SURROUND, SimConfig


class State(NamedTuple):
    """全個体の状態。前半の n_prey 匹が被食者、残りが捕食者。"""

    pos: np.ndarray  # (n, 2)
    dir: np.ndarray  # (n, 2) 泳ぐ向きの単位ベクトル
    alive: np.ndarray  # (n,) 捕食者は現れるまで False
    caught_at: np.ndarray  # (n,) 捕食されたステップ。されていなければ -1
    attacks: np.ndarray  # 捕食者が襲った回数。失敗も含む
    catches: np.ndarray  # (n,) 捕食数。被食者は常に 0
    cooldown: np.ndarray  # (n,) 次に襲えるまでのステップ数
    target: np.ndarray  # (n,) SPLIT で追っている獲物。いなければ -1


@njit(cache=True)
def _offset(s, i, j, world):
    """i から見た j の位置と距離の2乗。端をまたぐ近い側で測る。"""
    dx = s.pos[j, 0] - s.pos[i, 0]
    dy = s.pos[j, 1] - s.pos[i, 1]
    dx -= world * floor(dx / world + 0.5)
    dy -= world * floor(dy / world + 0.5)
    return dx, dy, dx * dx + dy * dy


@njit(cache=True)
def _unit(x, y):
    """単位ベクトル。向きがなければ (0, 0)。"""
    m = sqrt(x * x + y * y)
    if m < 1e-9:
        return 0.0, 0.0
    return x / m, y / m


@njit(cache=True)
def _sees(s, i, dx, dy, d2, fov):
    ahead = s.dir[i, 0] * dx + s.dir[i, 1] * dy
    return ahead >= (cos(radians(fov / 2)) - 1e-9) * sqrt(d2)


@njit(cache=True)
def _repulsion(s, cfg, i, start, stop, radius):
    """半径 radius の反発領域にいる同種から離れる向き。死角は適用しない。"""
    x = y = 0.0
    for j in range(start, stop):
        if j != i and s.alive[j]:
            dx, dy, d2 = _offset(s, i, j, cfg.world)
            if d2 < radius * radius:
                ux, uy = _unit(dx, dy)
                x -= ux
                y -= uy
    return _unit(x, y)


@njit(cache=True)
def _prey_direction(s, cfg, i):
    """Couzin et al. (2002) の規則に、Wood & Ackland (2007) の逃走を加えた向き。"""
    x, y = _repulsion(s, cfg, i, 0, cfg.n_prey, cfg.repulsion)
    if x != 0 or y != 0:  # 反発が最優先
        return x, y

    ro = cfg.repulsion + cfg.orientation
    ra = ro + cfg.attraction
    for j in range(cfg.n_prey):
        if j == i or not s.alive[j]:
            continue
        dx, dy, d2 = _offset(s, i, j, cfg.world)
        if d2 > ra * ra or not _sees(s, i, dx, dy, d2, cfg.prey_fov):
            continue
        if d2 < ro * ro:
            x += s.dir[j, 0]
            y += s.dir[j, 1]
        else:
            ux, uy = _unit(dx, dy)
            x += ux
            y += uy
    x, y = _unit(x, y)
    if x == 0 and y == 0:
        x, y = s.dir[i, 0], s.dir[i, 1]

    fx = fy = 0.0
    for j in range(cfg.n_prey, len(s.alive)):
        if s.alive[j]:
            dx, dy, d2 = _offset(s, i, j, cfg.world)
            if 0 < d2 <= cfg.flee_radius**2 and _sees(s, i, dx, dy, d2, cfg.prey_fov):
                fx -= dx / d2  # 近い捕食者ほど強く避ける
                fy -= dy / d2
    fx, fy = _unit(fx, fy)
    return x + cfg.flee_weight * fx, y + cfg.flee_weight * fy


@njit(cache=True)
def _nearest_prey(s, cfg, i, radius):
    """捕食者 i の視野内で最も近い獲物。いなければ -1。"""
    target = -1
    nearest = radius * radius
    for j in range(cfg.n_prey):
        if s.alive[j]:
            dx, dy, d2 = _offset(s, i, j, cfg.world)
            if d2 <= nearest and _sees(s, i, dx, dy, d2, cfg.pred_fov):
                nearest = d2
                target = j
    return target


@njit(cache=True)
def _loneliest_prey(s, cfg, i):
    """捕食者 i に見える獲物のうち、最も近い仲間までの距離が最も長いもの。いなければ -1。"""
    target = -1
    longest = -1.0
    for j in range(cfg.n_prey):
        if not s.alive[j]:
            continue
        dx, dy, d2 = _offset(s, i, j, cfg.world)
        if d2 > cfg.pred_view**2 or not _sees(s, i, dx, dy, d2, cfg.pred_fov):
            continue
        gap = np.inf
        for k in range(cfg.n_prey):
            if k != j and s.alive[k]:
                gap = min(gap, _offset(s, j, k, cfg.world)[2])
        if gap > longest:
            longest = gap
            target = j
    return target


@njit(cache=True)
def _school_center(s, cfg, i, anchor):
    """捕食者 i から見た、獲物 anchor のいる群れの中心の位置。"""
    cx = cy = 0.0  # anchor から見た中心
    for _ in range(3):  # 平均をとり直して、群れの端から中ほどへ寄せる
        x = y = 0.0
        count = 0
        for j in range(cfg.n_prey):
            if s.alive[j]:
                dx, dy, _ = _offset(s, anchor, j, cfg.world)
                if (dx - cx) ** 2 + (dy - cy) ** 2 <= cfg.school_radius**2:
                    x += dx
                    y += dy
                    count += 1
        if count == 0:
            break
        cx, cy = x / count, y / count
    dx, dy, _ = _offset(s, i, anchor, cfg.world)
    return dx + cx, dy + cy


@njit(cache=True)
def _lead(s, cfg, i, j):
    """獲物 j がまっすぐ泳ぎ続けるとして、追いつける位置。lookahead 秒より先は読まない。"""
    dx, dy, d2 = _offset(s, i, j, cfg.world)
    vx, vy = s.dir[j, 0] * cfg.prey_speed, s.dir[j, 1] * cfg.prey_speed
    # |d + v t| = pred_speed t を満たす最小の t は、追いつけるなら d2 / gap になる。
    b = dx * vx + dy * vy
    root = b * b + (cfg.pred_speed**2 - cfg.prey_speed**2) * d2
    gap = sqrt(root) - b if root >= 0 else 0.0
    t = min(cfg.lookahead, d2 / gap) if gap > 1e-9 else cfg.lookahead
    return dx + vx * t, dy + vy * t


@njit(cache=True)
def _spread(s, cfg, i):
    """spread_radius 以内の仲間から離れる向き。近い仲間ほど強く避ける。"""
    x = y = 0.0
    for j in range(cfg.n_prey, len(s.alive)):
        if j != i:
            dx, dy, d2 = _offset(s, i, j, cfg.world)
            d = sqrt(d2)
            if d < cfg.spread_radius:
                ux, uy = _unit(dx, dy)
                x -= (cfg.spread_radius - d) * ux
                y -= (cfg.spread_radius - d) * uy
    return _unit(x, y)


@njit(cache=True)
def _pred_direction(s, cfg, i):
    """戦略ごとの向き。どの戦略も、自分に見える獲物をもとに動き、仲間の反発領域には入らない。"""
    x, y = _repulsion(s, cfg, i, cfg.n_prey, len(s.alive), cfg.pred_repulsion)
    if x != 0 or y != 0:
        return x, y
    ahead = s.dir[i, 0], s.dir[i, 1]
    nearest = _nearest_prey(s, cfg, i, cfg.pred_view)
    if nearest < 0:
        s.target[i] = -1
        return ahead
    if cfg.strategy == NEAREST:
        return _offset(s, i, nearest, cfg.world)[:2]
    if cfg.strategy == SURROUND:
        x, y = _unit(*_lead(s, cfg, i, nearest))
        away = _spread(s, cfg, i)
        return x + cfg.spread_weight * away[0], y + cfg.spread_weight * away[1]

    x, y = _school_center(s, cfg, i, nearest)
    distance = sqrt(x * x + y * y)
    if cfg.strategy == SPLIT:
        target = s.target[i]
        if target >= 0:  # 食べられるか見失ったら、追うのをやめる
            dx, dy, d2 = _offset(s, i, target, cfg.world)
            if not s.alive[target] or d2 > cfg.pred_view**2 or not _sees(s, i, dx, dy, d2, cfg.pred_fov):
                target = -1
        if target < 0 and distance <= cfg.split_radius:
            target = _loneliest_prey(s, cfg, i)
        s.target[i] = target
        if target >= 0:
            return _offset(s, i, target, cfg.world)[:2]
    if distance <= cfg.school_radius and x * ahead[0] + y * ahead[1] < 0:
        return ahead  # 中心を過ぎたら、群れを抜けるまでまっすぐ泳ぐ
    return x, y


@njit(cache=True)
def _turn(s, i, x, y, noise, limit):
    """目標の向きに揺らぎを加え、上限の角度まで曲がった向きを返す。"""
    vx, vy = s.dir[i, 0], s.dir[i, 1]
    if x == 0 and y == 0:
        x, y = vx, vy
    angle = atan2(vx * y - vy * x, vx * x + vy * y) + noise
    angle -= 2 * pi * floor(angle / (2 * pi) + 0.5)
    angle = min(max(angle, -limit), limit)
    return _unit(vx * cos(angle) - vy * sin(angle), vx * sin(angle) + vy * cos(angle))


@njit(cache=True)
def _keep_inside(s, cfg, i):
    """円い壁の外に出た個体を壁まで戻し、壁に沿う向きに変える。"""
    c = cfg.world / 2
    x, y = s.pos[i, 0] - c, s.pos[i, 1] - c
    r = sqrt(x * x + y * y)
    if r <= cfg.tank:
        return
    x, y = x / r, y / r
    s.pos[i, 0], s.pos[i, 1] = c + cfg.tank * x, c + cfg.tank * y
    out = s.dir[i, 0] * x + s.dir[i, 1] * y
    if out > 0:
        tx, ty = _unit(s.dir[i, 0] - out * x, s.dir[i, 1] - out * y)
        if tx == 0 and ty == 0:  # 壁に垂直に当たった
            tx, ty = -y, x
        s.dir[i, 0], s.dir[i, 1] = tx, ty


@njit(cache=True)
def _swim(s, cfg, rng, t, new):
    """全個体の向きを同時に決めてから、一定の速さで進める。"""
    n = len(s.alive)
    for i in range(n):
        if s.alive[i]:
            is_pred = i >= cfg.n_prey
            x, y = _pred_direction(s, cfg, i) if is_pred else _prey_direction(s, cfg, i)
            limit = radians(cfg.pred_turn if is_pred else cfg.prey_turn) * cfg.dt
            new[i, 0], new[i, 1] = _turn(s, i, x, y, cfg.noise * rng.standard_normal(), limit)
    for i in range(n):
        if s.alive[i]:
            speed = cfg.pred_speed if i >= cfg.n_prey else cfg.prey_speed
            for a in range(2):
                s.dir[i, a] = new[i, a]
                p = (s.pos[i, a] + new[i, a] * speed * cfg.dt) % cfg.world
                s.pos[i, a] = p if p < cfg.world else 0.0  # 丸めで端に乗るのを防ぐ
            if cfg.tank > 0:
                _keep_inside(s, cfg, i)


@njit(cache=True)
def _hunt(s, cfg, rng, t):
    """届く範囲で最も近い獲物を襲う。混乱効果があれば、獲物が密集しているほど失敗しやすい。"""
    for i in range(cfg.n_prey, len(s.alive)):
        if s.cooldown[i] > 0:
            s.cooldown[i] -= 1
            continue
        target = _nearest_prey(s, cfg, i, cfg.capture_radius)
        if target < 0:
            continue
        s.target[i] = -1
        s.attacks[i] += 1
        crowd = 1  # 狙った獲物自身を含む
        if cfg.confusion:
            for j in range(cfg.n_prey):
                if j != target and s.alive[j] and _offset(s, target, j, cfg.world)[2] <= cfg.confusion_radius**2:
                    crowd += 1
        if rng.random() * crowd < 1.0:  # 成功率は 1 / crowd
            s.alive[target] = False
            s.caught_at[target] = t
            s.catches[i] += 1
        s.cooldown[i] = int(round(cfg.attack_interval / cfg.dt)) - 1


@njit(cache=True)
def _advance(s, cfg, rng, t, stop):
    """ステップ t から stop まで進め、着いたステップを返す。被食者が全滅したら止まる。"""
    new = np.zeros_like(s.dir)
    while t < stop and s.alive[: cfg.n_prey].any():
        t += 1
        _swim(s, cfg, rng, t, new)
        if t > 0:
            _hunt(s, cfg, rng, t)
    return t


class Simulation:
    """1回分のシミュレーション。t は捕食者が現れるときを 0 とし、-warmup から始まる。"""

    def __init__(self, cfg: SimConfig, seed: int):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.t = -cfg.warmup
        n = cfg.n_prey + cfg.n_pred
        angle = self.rng.uniform(0, 2 * np.pi, n)
        self.state = State(
            pos=self._random_points(n),
            dir=np.column_stack((np.cos(angle), np.sin(angle))),
            alive=np.arange(n) < cfg.n_prey,
            caught_at=np.full(n, -1, dtype=np.int64),
            attacks=np.zeros(n, dtype=np.int64),
            catches=np.zeros(n, dtype=np.int64),
            cooldown=np.zeros(n, dtype=np.int64),
            target=np.full(n, -1, dtype=np.int64),
        )
        if self.t == 0:
            self._release()

    def _random_points(self, n: int) -> np.ndarray:
        """世界の中、壁があればその中の、一様な点。"""
        cfg = self.cfg
        if not cfg.tank:
            return self.rng.uniform(0, cfg.world, (n, 2))
        r, angle = cfg.tank * np.sqrt(self.rng.uniform(size=n)), self.rng.uniform(0, 2 * np.pi, n)
        return cfg.world / 2 + np.column_stack((r * np.cos(angle), r * np.sin(angle)))

    def _release(self) -> None:
        """捕食者を、どの被食者にも気づかれない場所に出す。空きがなければ、試した中で最も遠い場所にする。"""
        s, cfg = self.state, self.cfg
        prey = s.pos[: cfg.n_prey]
        for i in range(cfg.n_prey, len(s.alive)):
            points = self._random_points(100)
            d = points[:, None] - prey
            d -= cfg.world * np.round(d / cfg.world)
            nearest = np.hypot(d[..., 0], d[..., 1]).min(axis=1, initial=np.inf)
            free = np.flatnonzero(nearest > cfg.flee_radius)
            s.pos[i] = points[free[0] if len(free) else nearest.argmax()]
            s.alive[i] = True

    @property
    def done(self) -> bool:
        return self.t >= self.cfg.steps or not self.state.alive[: self.cfg.n_prey].any()

    def advance(self, count: int = 1) -> None:
        stop = min(self.t + count, self.cfg.steps)
        if self.t < 0:
            self.t = _advance(self.state, self.cfg, self.rng, self.t, min(stop, 0))
            if self.t == 0:
                self._release()
        self.t = _advance(self.state, self.cfg, self.rng, self.t, stop)

    def run(self) -> "Simulation":
        self.advance(self.cfg.warmup + self.cfg.steps)
        return self

    def catch_times(self) -> np.ndarray:
        """捕食のあった時刻を早い順に並べたもの。捕食者が現れてからの秒数で表す。"""
        t = self.state.caught_at
        return np.sort(t[t >= 0]) * self.cfg.dt

    def shape(self) -> tuple[float, float]:
        """群れの (向きのそろい, 回転)。どちらも 0 から 1 で、Couzin et al. (2002) の p と m にあたる。"""
        s, cfg = self.state, self.cfg
        alive = s.alive[: cfg.n_prey]
        if not alive.any():
            return 0.0, 0.0
        pos, dir = s.pos[: cfg.n_prey][alive], s.dir[: cfg.n_prey][alive]
        # 端がつながっているので、中心は座標を円周上の角度とみなして求める。
        center = np.angle(np.exp(2j * np.pi * pos / cfg.world).mean(axis=0)) / (2 * np.pi) * cfg.world
        out = pos - center
        out -= cfg.world * np.round(out / cfg.world)
        out /= np.maximum(np.hypot(*out.T), 1e-9)[:, None]
        spin = out[:, 0] * dir[:, 1] - out[:, 1] * dir[:, 0]
        return float(np.hypot(*dir.mean(axis=0))), float(abs(spin.mean()))

    def spacing(self) -> float:
        """最も近い仲間までの距離の平均。小さいほど群れが密集している。1匹以下なら nan。"""
        s, cfg = self.state, self.cfg
        pos = s.pos[: cfg.n_prey][s.alive[: cfg.n_prey]]
        if len(pos) < 2:
            return float("nan")
        d = pos[:, None] - pos
        d -= cfg.world * np.round(d / cfg.world)
        distance = np.hypot(d[..., 0], d[..., 1])
        np.fill_diagonal(distance, np.inf)
        return float(distance.min(axis=1).mean())
