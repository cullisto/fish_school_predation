"""results/ の測定結果から、レポート用の図を figures/ に作る。

使い方: uv run python -m src.figures
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from src.config import FORMS, STRATEGIES, SimConfig, make_config
from src.experiment import ATTRACTIONS, ORIENTATIONS, PARAMETERS, RESULTS
from src.sim import Simulation

FIGURES = RESULTS.parent / "figures"
TEXT, MUTED, GRID, CONTEXT = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
PREDATOR = "#ec4647"  # 戦略の色と混同しないように、別の色にする

# 基準の最近傍は灰色にし、残りの3つを色で分ける。白黒でも読めるように、印の形も変える。
STYLES = {
    "nearest": ("最近傍", MUTED, "o"),
    "dash": ("中心突入", ORANGE, "s"),
    "surround": ("先読み包囲", BLUE, "D"),
    "split": ("分断狙い", AQUA, "^"),
}
FORM_NAMES = {"swarm": "集合", "torus": "回転", "parallel": "平行"}
RATE = "捕食数（匹/秒）"
CONFUSION = ("混乱効果なし", "混乱効果あり")
DEFAULT = {name: SimConfig._field_defaults[name] for name in PARAMETERS}

FONTS = ("Yu Gothic", "Meiryo", "Hiragino Sans", "Noto Sans CJK JP")  # 日本語が出るもの。入っている最初の1つを使う
plt.rcParams.update({
    "font.family": next((f for f in FONTS if f in font_manager.get_font_names()), "sans-serif"),
    "font.weight": "medium",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "medium",
    "axes.labelcolor": MUTED,
    "axes.labelweight": "medium",
    "axes.edgecolor": CONTEXT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid.axis": "y",
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "lines.linewidth": 1.6,
    "legend.frameon": False,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
})


def load(name: str) -> list[dict]:
    with open(RESULTS / f"{name}.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def stat(rows, value, **condition) -> tuple[float, float]:
    """条件に合う行の、値の平均と標準誤差。"""
    x = np.array([value(r) for r in rows if all(r[k] == str(v) for k, v in condition.items())], dtype=float)
    assert len(x) > 1, condition
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def rate(row) -> float:
    return int(row["caught"]) / 30


def first(limit: float):
    """最初の捕食までの秒数。limit 秒までに捕食がなければ limit とする。"""
    return lambda row: float(row["first"] or limit)


def draw(ax, x, points, color, marker, **style) -> None:
    mean, error = np.transpose(points)
    ax.errorbar(x, mean, error, color=color, marker=marker, markersize=6, markeredgecolor="white", markeredgewidth=0.8, elinewidth=1, **style)


def legend(fig, ax) -> None:
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=len(labels))


def save(fig, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


# --- 群れと捕食者の様子 ---


def draw_fish(ax, sim, center, trail=()) -> None:
    """center が真ん中にくるように描く。trail は捕食者の過去の位置。"""
    s, cfg = sim.state, sim.cfg

    def place(points):
        d = points - center
        return d - cfg.world * np.round(d / cfg.world)

    if len(trail):
        path = place(np.array(trail))
        path[1:][np.abs(np.diff(path, axis=0)).max(axis=2) > cfg.world / 2] = np.nan  # 端をまたぐ線は引かない
        for i in range(cfg.n_pred):
            ax.plot(*path[:, i].T, color=PREDATOR, linewidth=0.9, alpha=0.6)
    for part, color, scale in ((slice(cfg.n_prey), MUTED, 34), (slice(cfg.n_prey, None), PREDATOR, 17)):
        alive = s.alive[part]
        ax.quiver(*place(s.pos[part][alive]).T, *s.dir[part][alive].T, color=color, pivot="mid", scale=scale, width=0.012 if scale > 20 else 0.02, headwidth=3.5, headlength=4, headaxislength=3.6)
    half = cfg.world / 2
    ax.set(xlim=(-half, half), ylim=(-half, half), aspect="equal", xticks=[], yticks=[])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set(visible=True, color=GRID)


def middle(sim) -> np.ndarray:
    """つながった世界での、被食者の位置の平均。"""
    s, cfg = sim.state, sim.cfg
    angle = 2j * np.pi * s.pos[: cfg.n_prey][s.alive[: cfg.n_prey]] / cfg.world
    return np.angle(np.exp(angle).mean(axis=0)) / (2 * np.pi) * cfg.world


def forms() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.6), layout="constrained")
    seeds = (0, 0, 2)  # 平行は、世界を一周する帯にならなかった例を選ぶ
    for ax, (form, name), seed in zip(axes, FORM_NAMES.items(), seeds):
        sim = Simulation(make_config(**FORMS[form], n_pred=0), seed)
        sim.advance(sim.cfg.warmup)
        draw_fish(ax, sim, middle(sim))
        polarization, rotation = sim.shape()
        ax.set_title(name)
        ax.set_xlabel(f"向きのそろい {polarization:.2f}、回転 {rotation:.2f}")
    save(fig, "1_forms")


def strategies() -> None:
    fig, axes = plt.subplots(1, 4, figsize=(9, 2.6), layout="constrained")
    for ax, (key, (name, _, _)) in zip(axes, STYLES.items()):
        sim = Simulation(make_config(**STRATEGIES[key]), 1)
        sim.advance(sim.cfg.warmup)
        trail = []
        for _ in range(100):
            sim.advance()
            trail.append(sim.state.pos[sim.cfg.n_prey :].copy())
        draw_fish(ax, sim, middle(sim), trail)
        ax.set_title(name)
        ax.set_xlabel(f"10秒で {len(sim.catch_times())} 匹を捕食")
    save(fig, "2_strategies")


# --- 戦略の比較 ---


def compare() -> None:
    """既定の匹数、間隔、逃げる強さでの、捕食数と最初の捕食までの時間。"""
    rows = load("parameters")
    fig, axes = plt.subplots(2, 2, figsize=(7, 5), layout="constrained")
    for column, title in enumerate(CONFUSION):
        for row, (value, label) in enumerate(((rate, RATE), (first(60), "最初の捕食まで（秒）"))):
            ax = axes[row, column]
            for k, (strategy, (text, color, marker)) in enumerate(STYLES.items()):
                points = [stat(rows, value, **DEFAULT, form=f, strategy=strategy, confusion=column) for f in FORM_NAMES]
                draw(ax, np.arange(3) + (k - 1.5) * 0.17, points, color, marker, linestyle="none", label=text)
            ax.set(xticks=range(3), xticklabels=FORM_NAMES.values(), xlim=(-0.5, 2.5), ylim=0, ylabel=label)
            if row == 0:
                ax.set_title(title)
    legend(fig, axes[0, 0])
    save(fig, "3_compare")


def zones() -> None:
    """整列領域と誘引領域の幅を細かく変えたときの、群れの状態と捕食数。"""
    rows = load("zones")
    fig, axes = plt.subplots(3, 3, figsize=(7.4, 6.4), sharex=True, sharey="row", height_ratios=(0.7, 1, 1), layout="constrained")
    for column, attraction in enumerate(ATTRACTIONS):
        for name, text, style in (("polarization", "向きのそろい", "-"), ("rotation", "回転", "--")):
            means = [stat(rows, lambda r: float(r[name]), orientation=o, attraction=attraction)[0] for o in ORIENTATIONS]
            axes[0, column].plot(ORIENTATIONS, means, style, color=TEXT)
            if column == 0:
                axes[0, 0].text(14, 0.88 if means[-1] > 0.5 else 0.12, text, ha="right", va="center", fontsize=8)
        axes[0, column].set(title=f"誘引領域の幅 {attraction}", ylim=(0, 1.08))
        for confusion in (0, 1):
            ax = axes[1 + confusion, column]
            for strategy, (text, color, marker) in STYLES.items():
                points = [stat(rows, rate, orientation=o, attraction=attraction, strategy=strategy, confusion=confusion) for o in ORIENTATIONS]
                draw(ax, ORIENTATIONS, points, color, marker, label=text)
            ax.set(xticks=(0, 5, 10, 14))
    axes[0, 0].set_ylabel("群れの状態")
    for confusion, title in enumerate(CONFUSION):
        axes[1 + confusion, 0].set_ylabel(f"{title}\n{RATE}")
        axes[1 + confusion, 0].set_ylim(bottom=0)
    fig.supxlabel("整列領域の幅", fontsize=9, color=MUTED)
    legend(fig, axes[1, 0])
    save(fig, "4_zones")


def binned(rows, key: str, edges, value) -> tuple[list, list]:
    """key の実測値で行を区切り、区切りごとの (key の平均の並び, value の平均と標準誤差の並び) にする。"""
    x = np.array([float(r[key]) for r in rows])
    y = np.array([value(r) for r in rows], dtype=float)
    groups = [(x >= low) & (x < high) for low, high in zip(edges, edges[1:])]
    return [x[g].mean() for g in groups], [(np.nanmean(y[g]), np.nanstd(y[g], ddof=1) / np.sqrt(np.isfinite(y[g]).sum())) for g in groups]


ALIGNED = (0, 0.15, 0.3, 0.6, 0.9, 0.98, 1.01)
CROWDED = (0, 8, 14, 19, 24, 30, 36, 101)


def reasons() -> None:
    """捕食数の差がどこから生じるか。横軸は設定値ではなく、捕食者が現れたときの群れの実測値にする。"""
    rows = load("zones")
    n_pred = SimConfig._field_defaults["n_pred"]
    polarization, crowd = ("polarization", ALIGNED, "向きのそろい"), ("crowd", CROWDED, "混み具合（6 以内の匹数）")
    panels = (
        (0, polarization, lambda r: float(r["near"]), "獲物の近くにいた時間の割合"),
        (0, polarization, lambda r: int(r["crossings"]) / 30, "群れの中心を通り過ぎた回数（回/秒）"),
        (0, polarization, lambda r: rate(r) / n_pred / float(r["near"]) if float(r["near"]) else np.nan, "近くにいる間の捕食数（匹/秒）"),
        (1, polarization, lambda r: int(r["attacks"]) / 30, "襲撃の回数（回/秒）"),
        (1, crowd, lambda r: int(r["caught"]) / int(r["attacks"]) if int(r["attacks"]) else np.nan, "襲撃の成功率"),
        (1, crowd, rate, RATE),
    )
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 5), layout="constrained")
    for ax, (confusion, (key, edges, xlabel), value, title) in zip(axes.flat, panels):
        for strategy, (text, color, marker) in STYLES.items():
            draw(ax, *binned([r for r in rows if (r["strategy"], r["confusion"]) == (strategy, str(confusion))], key, edges, value), color, marker, label=text)
        ax.set(xlabel=xlabel, ylim=0, xlim=0)
        ax.set_title(title, fontsize=9)
    for title, ax in zip(CONFUSION, axes[:, 0]):
        ax.set_ylabel(title, color=TEXT)
    legend(fig, axes[0, 0])
    save(fig, "5_reasons")


def vary(parameter: str, xlabel: str, output: str) -> None:
    """小魚のパラメータを1つだけ、既定から変えたときの捕食数。"""
    rows, values = load("parameters"), PARAMETERS[parameter]
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.8), sharex=True, sharey="row", layout="constrained")
    for confusion, title in enumerate(CONFUSION):
        for ax, (form, form_name) in zip(axes[confusion], FORM_NAMES.items()):
            for strategy, (text, color, marker) in STYLES.items():
                points = [stat(rows, rate, **{**DEFAULT, parameter: v}, form=form, strategy=strategy, confusion=confusion) for v in values]
                draw(ax, values, points, color, marker, label=text)
            ax.set(xticks=values, xticklabels=[f"{v:g}" for v in values])
            if confusion == 0:
                ax.set_title(form_name)
        axes[confusion, 0].set_ylabel(f"{title}\n{RATE}")
        axes[confusion, 0].set_ylim(bottom=0)  # 段の目盛りは共通なので、3枚とも描いてから決める
    fig.supxlabel(xlabel, fontsize=9, color=MUTED)
    legend(fig, axes[0, 0])
    save(fig, output)


# --- 先読み包囲の内訳 ---


def surround() -> None:
    """先読みと、仲間から離れる動きの効果。"""
    rows = load("surround")
    spreads = (0, 5, 10, 15, 20, 30)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), sharey=True, layout="constrained")
    for ax, (form, name) in zip(axes, FORM_NAMES.items()):
        for lookahead, text, color, marker in ((1.75, "先読みあり", BLUE, "D"), (0, "先読みなし", CONTEXT, "o")):
            draw(ax, spreads, [stat(rows, rate, lookahead=lookahead, spread_radius=r, form=form) for r in spreads], color, marker, label=text)
        ax.set(title=name, xticks=(0, 10, 20, 30))
    axes[0].set_ylabel(RATE)
    axes[0].set_ylim(bottom=0)
    axes[1].set_xlabel("離れようとする仲間までの距離（0 なら離れない）")
    legend(fig, axes[0])
    save(fig, "9_surround")


def encircle() -> None:
    """仲間から離れる動きが役に立つのは、どの条件か。"""
    rows = load("encircle")
    spreads = (0, 10, 20, 30)
    names = {"paper": "元の論文の条件", "no_wall": "壁をなくす", "limited_view": "視野を狭める", "fast_predator": "捕食者を速くする", "ours": "今回の条件"}
    markers = dict(zip(names, "Dsv^o"))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), layout="constrained")
    panels = ((1, first(120), "捕まえるまでの時間（秒、最大120）", "獲物が1匹のとき"), (100, rate, RATE, "獲物が100匹の群れのとき"))
    for ax, (prey, value, label, title) in zip(axes, panels):
        for key, name in names.items():
            color = BLUE if key == "paper" else TEXT if key == "ours" else CONTEXT
            points = [stat(rows, value, prey=prey, condition=key, spread_radius=r) for r in spreads]
            draw(ax, spreads, points, color, markers[key], label=name, zorder=2 if color == CONTEXT else 3)
        ax.set(title=title, ylabel=label, xticks=spreads, ylim=0)
    fig.supxlabel("離れようとする仲間までの距離（0 なら離れない）", fontsize=9, color=MUTED)
    legend(fig, axes[0])
    save(fig, "10_encircle")


def main() -> None:
    forms()
    strategies()
    compare()
    zones()
    reasons()
    vary("n_prey", "被食者の匹数", "6_size")
    vary("repulsion", "反発領域の半径（小さいほど密になる）", "7_spacing")
    vary("flee_weight", "逃げる向きの強さ（0 なら逃げない）", "8_flee")
    surround()
    encircle()
    print(f"{FIGURES} に図を作った")


if __name__ == "__main__":
    main()
