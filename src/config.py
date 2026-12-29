"""シミュレーションの設定。NamedTuple なので、そのまま Numba の関数に渡せる。

被食者は Couzin et al. (2002) のモデル、逃走と捕食者の加え方は Wood & Ackland (2007) に従う。
長さの単位は既定の反発領域の半径で、およそ1体長にあたる。値の根拠は README.md にまとめた。
"""

from typing import NamedTuple

# 比べる条件。どれも make_config に渡す値で、互いに独立に選べる。
# 群れの形は、整列領域と誘引領域の幅で決まる。匹数と密度を変えても崩れにくい値を2次元で探した。
FORMS = {
    "swarm": dict(orientation=0.0, attraction=13.0),  # 向きがそろわず、その場に集まる
    "torus": dict(orientation=5.0, attraction=16.0),  # 輪を描いて回る
    "parallel": dict(orientation=12.0, attraction=3.0),  # 向きをそろえて進む
}
SIZES = {"50": dict(n_prey=50), "100": dict(n_prey=100), "200": dict(n_prey=200)}
# world を変えても群れの中の混み具合はあまり変わらないので、密度は仲間との間隔で変える。
DENSITIES = {"sparse": dict(repulsion=1.4), "normal": dict(repulsion=1.0), "dense": dict(repulsion=0.7)}


class SimConfig(NamedTuple):
    """時間は秒、角度は度。1ステップで dt 秒進む。make_config で作る。"""

    world: float = 60.0  # 正方形の1辺。端は反対側につながる
    dt: float = 0.1
    warmup: int = 1000  # 捕食者が現れるまでに、群れを作らせるステップ数
    steps: int = 2000  # 捕食者が現れてからのステップ数
    n_prey: int = 100
    n_pred: int = 4

    # 被食者。3つの領域は内側から反発、整列、誘引の順に並ぶ
    repulsion: float = 1.0  # 反発領域の半径
    orientation: float = 12.0  # 整列領域の幅
    attraction: float = 3.0  # 誘引領域の幅
    prey_speed: float = 3.0
    prey_turn: float = 40.0  # 1秒に曲がれる角度
    prey_fov: float = 270.0  # 視野角。後ろの残りが死角になる
    noise: float = 0.05  # 向きの揺らぎの標準偏差（ラジアン）
    flee_radius: float = 10.0  # 捕食者に気づく距離
    flee_weight: float = 2.0  # 群れの向きを 1 としたときの、逃げる向きの強さ

    # 捕食者
    pred_speed: float = 3.75
    pred_turn: float = 30.0
    pred_fov: float = 180.0
    pred_view: float = 20.0
    pred_repulsion: float = 1.0  # 捕食者どうしの反発領域の半径
    capture_radius: float = 1.0
    attack_interval: float = 1.0  # 成否によらず、襲う間隔の秒数
    confusion: bool = False  # 密集した獲物を捕まえにくくする
    confusion_radius: float = 6.0


def make_config(**values) -> SimConfig:
    """既定値を上書きする。型をそろえ、成り立たない値は ValueError にする。"""
    unknown = values.keys() - set(SimConfig._fields)
    if unknown:
        raise ValueError(f"未知の設定: {', '.join(sorted(unknown))}")
    # int と float が混ざると、Numba が型の組ごとにコンパイルし直す。
    # bool は文字列の "0" も偽になるように、いったん int にする。
    types = SimConfig.__annotations__
    cfg = SimConfig(**{k: bool(int(v)) if types[k] is bool else types[k](v) for k, v in values.items()})

    for name in ("world", "dt", "steps", "prey_speed", "pred_speed"):
        if not getattr(cfg, name) > 0:
            raise ValueError(f"{name} は正の値にする")
    for name, value in cfg._asdict().items():
        if not value >= 0:
            raise ValueError(f"{name} は0以上にする")
    for name in ("prey_fov", "pred_fov"):
        if getattr(cfg, name) > 360:
            raise ValueError(f"{name} は360以下にする")
    # 半周を超えると、同じ個体が両側に見えるはずなのに片側しか数えられない。
    if cfg.repulsion + cfg.orientation + cfg.attraction > cfg.world / 2:
        raise ValueError("3つの領域の合計は world の半分以下にする")
    for name in ("flee_radius", "pred_repulsion", "pred_view", "capture_radius", "confusion_radius"):
        if getattr(cfg, name) > cfg.world / 2:
            raise ValueError(f"{name} は world の半分以下にする")
    return cfg
