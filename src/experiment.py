"""レポート用の測定。1回のシミュレーションを1行にして、results/ に CSV で残す。

使い方: uv run python -m src.experiment [測定の名前 …]
"""

import argparse
import copy
import csv
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from src.config import FORMS, STRATEGIES, SimConfig, make_config
from src.sim import Simulation

RESULTS = Path(__file__).parent.parent / "results"

# 既定から1つずつ変える小魚のパラメータ
PARAMETERS = {
    "n_prey": (50, 100, 200),
    "repulsion": (0.5, 0.7, 1.0, 1.4, 2.0),
    "flee_weight": (0.0, 0.5, 1.0, 2.0, 4.0),
}
# 群れの形を決める、整列領域と誘引領域の幅
ORIENTATIONS = (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14)
ATTRACTIONS = (3, 8, 13)

# 先読み包囲の元の論文（Janosov et al., 2017）に合わせた条件と、そこから1つだけ変えた条件
PAPER = dict(tank=30, world=120, pred_speed=2.25, pred_view=60, pred_fov=360)
ENCIRCLE = {
    "paper": PAPER,
    "no_wall": {**PAPER, "tank": 0, "world": 60, "pred_view": 30},
    "limited_view": {**PAPER, "pred_view": 20, "pred_fov": 180},
    "fast_predator": {**PAPER, "pred_speed": 3.75},
    "ours": {},
}

# 条件は (CSV に書く名前, 群れの設定, 襲い方の一覧) で表す。襲い方は (CSV に書く名前, 変える設定) の並び。
# 同じ群れを使い回すので、襲い方で変えてよいのは、捕食者が現れるまでの動きに影響しない設定だけである。
HUNTS = [
    (dict(confusion=int(confusion), strategy=name), dict(strategy, confusion=confusion))
    for confusion in (False, True)
    for name, strategy in STRATEGIES.items()
]


def vary_parameters():
    """群れの形ごとに、小魚のパラメータを既定から1つずつ変える。"""
    default = {name: SimConfig._field_defaults[name] for name in PARAMETERS}
    changes = [{}] + [{name: v} for name, values in PARAMETERS.items() for v in values if v != default[name]]
    for form in FORMS:
        for change in changes:
            school = {**default, **change}
            yield dict(form=form, **school), dict(FORMS[form], **school, steps=600), HUNTS


def vary_zones():
    """整列領域と誘引領域の幅を細かく変え、集合から平行まで少しずつ移す。"""
    for attraction in ATTRACTIONS:
        for orientation in ORIENTATIONS:
            zones = dict(orientation=orientation, attraction=attraction)
            yield zones, dict(zones, steps=600), HUNTS


def split_surround():
    """先読み包囲の2つの動き、先読みと、仲間から離れることを別々に変える。"""
    hunts = [dict(lookahead=lookahead, spread_radius=spread) for lookahead in (0, 1.75) for spread in (0, 5, 10, 15, 20, 30)]
    for form in FORMS:
        yield dict(form=form), dict(FORMS[form], **STRATEGIES["surround"], steps=300), [(h, h) for h in hunts]


def test_encircling():
    """仲間から離れる動きが、どの条件で役に立つか。獲物が1匹のときは、捕まえるまで最大120秒続ける。"""
    hunts = [dict(spread_radius=spread) for spread in (0, 10, 20, 30)]
    for prey, times in ((1, dict(warmup=100, steps=1200)), (100, dict(steps=300))):
        for name, condition in ENCIRCLE.items():
            yield dict(prey=prey, condition=name), dict(condition, n_prey=prey, **STRATEGIES["surround"], **times), [(h, h) for h in hunts]


# 名前: (条件の一覧, シードの数)
EXPERIMENTS = {
    "parameters": (list(vary_parameters()), 64),
    "zones": (list(vary_zones()), 64),
    "surround": (list(split_surround()), 32),
    "encircle": (list(test_encircling()), 64),
}


def _fish(sim: Simulation):
    """生きている被食者の位置、捕食者の位置、端のつながりを考えた差の関数。"""
    s, cfg = sim.state, sim.cfg

    def offset(a, b):
        d = a - b
        return d - cfg.world * np.round(d / cfg.world)

    return s.pos[: cfg.n_prey][s.alive[: cfg.n_prey]], s.pos[cfg.n_prey :], offset


def crowd(sim: Simulation) -> float:
    """混乱効果の範囲にいる被食者の数の平均。自身を含む。"""
    prey, _, offset = _fish(sim)
    return float((np.hypot(*np.moveaxis(offset(prey[:, None], prey), -1, 0)) <= sim.cfg.confusion_radius).sum(axis=1).mean())


def enclosed(sim: Simulation) -> bool:
    """捕食者が全員、最も混んだ群れの中心から 20 以内にいて、どの隣どうしも180度未満の間隔で囲んでいるか。"""
    prey, pred, offset = _fish(sim)
    if not len(prey) or not len(pred):
        return False
    radius = sim.cfg.school_radius
    near = np.hypot(*np.moveaxis(offset(prey[:, None], prey), -1, 0)) <= radius
    middle = prey[near.sum(axis=1).argmax()]
    around = offset(prey, middle)
    center = around[np.hypot(*around.T) <= radius].mean(axis=0)
    x, y = (offset(pred, middle) - center).T
    angle = np.sort(np.arctan2(y, x))
    gap = np.diff(np.append(angle, angle[0] + 2 * np.pi)).max()
    return bool(np.hypot(x, y).max() <= 20 and gap < np.pi)


def side(sim: Simulation) -> np.ndarray:
    """捕食者ごとに、群れの中心が前にあれば 1、後ろにあれば -1。5 以内に獲物がいなければ 0。"""
    prey, pred, offset = _fish(sim)
    if not len(prey):
        return np.zeros(len(pred), dtype=int)
    d = offset(prey, pred[:, None])
    r = np.hypot(d[..., 0], d[..., 1])
    center = (d * (r <= sim.cfg.school_radius)[..., None]).sum(axis=1)  # 向きだけ使うので、割らなくてよい
    ahead = (center * sim.state.dir[sim.cfg.n_prey :]).sum(axis=1) >= 0
    return np.where(r.min(axis=1) <= 5, np.where(ahead, 1, -1), 0)


def hunt(sim: Simulation) -> dict:
    """30秒間襲わせた結果。それまでに捕食がなければ、最初の捕食があるか、時間が切れるまで続ける。

    near は獲物の 5 以内にいた時間の割合、crossings は群れの中心を通り過ぎた回数、
    enclosed は群れを囲んでいた時間の割合。どれも 0.5 秒ごとに調べる。
    """
    sides, inside, attacks = [side(sim)], [], 0
    while not sim.done and (sim.t < 300 or not sim.state.catches.any()):
        sim.advance(5)
        if sim.t <= 300:
            sides.append(side(sim))
            inside.append(enclosed(sim))
            attacks = int(sim.state.attacks.sum())
    times, sides = sim.catch_times(), np.array(sides)
    return dict(
        first=f"{times[0]:.1f}" if len(times) else "",  # 捕食がなければ空欄
        caught=int((times <= 30).sum()),
        attacks=attacks,
        near=f"{(sides[1:] != 0).mean():.3f}",
        crossings=int(((sides[:-1] == 1) & (sides[1:] == -1)).sum()),
        enclosed=f"{np.mean(inside):.3f}",
    )


def measure(job) -> list[dict]:
    """群れを1度だけ作り、その複製をそれぞれの襲い方で襲わせる。"""
    labels, values, hunts, seed = job
    school = Simulation(make_config(**values), seed)
    school.advance(school.cfg.warmup)
    polarization, rotation = school.shape()
    about = dict(seed=seed, polarization=f"{polarization:.3f}", rotation=f"{rotation:.3f}", crowd=f"{crowd(school):.2f}", spacing=f"{school.spacing():.3f}")
    rows = []
    for names, changes in hunts:
        sim = copy.deepcopy(school)
        sim.cfg = make_config(**{**values, **changes})
        rows.append({**labels, **names, **about, **hunt(sim)})
    return rows


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="レポート用の測定をする")
    parser.add_argument("names", nargs="*", metavar="名前", help=f"{', '.join(EXPERIMENTS)}。省くとすべて")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2), help="同時に動かす数")
    args = parser.parse_args(argv)
    unknown = set(args.names) - EXPERIMENTS.keys()
    if unknown:
        parser.error(f"未知の測定: {', '.join(sorted(unknown))}")
    RESULTS.mkdir(exist_ok=True)
    with Pool(args.workers) as pool:
        for name in args.names or EXPERIMENTS:
            cases, seeds = EXPERIMENTS[name]
            rows = sum(pool.map(measure, [(*case, seed) for case in cases for seed in range(seeds)], chunksize=2), [])
            with open(RESULTS / f"{name}.csv", "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, rows[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            print(f"{name}: {len(rows)} 回", flush=True)


if __name__ == "__main__":
    main()
