"""シミュレーションを画面で見る。計算は sim.py に任せ、ここでは描画と操作だけを行う。"""

import argparse
import os
from collections import deque

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame

from src.config import DENSITIES, FORMS, SIZES, STRATEGIES, SimConfig, make_config
from src.sim import Simulation

FPS = 60
TRAIL_SECONDS = 6  # 捕食者の軌跡を残すシミュレーション上の時間
PANEL = 300
SPEEDS = (0.25, 0.5, 1, 2, 4, 8, 16)  # 1フレームあたりのステップ数

WATER = (10, 24, 38)
PANEL_BG = (20, 34, 50)
TEXT = (226, 232, 238)
MUTED = (142, 158, 174)
PREY = (150, 205, 235)
PRED = (240, 84, 72)
TRAIL = (112, 48, 50)
SELECTED = (255, 255, 255)
# 選んだ被食者の領域。赤は捕食者に関わるものだけに使う。
REPULSION, ORIENTATION, ATTRACTION = (255, 208, 50), (90, 150, 255), (150, 156, 164)

LABELS = {
    **{"swarm": "集合", "torus": "回転", "parallel": "平行"},
    **{"sparse": "疎", "normal": "標準", "dense": "密"},
    **{"nearest": "最近傍", "dash": "中心突入", "surround": "先読み包囲", "split": "分断狙い"},
}
# 数字キー 1 から順に割り当てる条件
CONDITIONS = (*FORMS.values(), *SIZES.values(), *DENSITIES.values())
HELP = (
    ("Space", "一時停止 / 再開"),
    ("S", "1ステップ進める"),
    ("↑ ↓", "速度を変える"),
    ("W", "捕食者の登場まで飛ばす"),
    ("1 2 3", "集合 / 回転 / 平行"),
    ("4 5 6", "50 / 100 / 200 匹"),
    ("7 8 9", "疎 / 標準 / 密"),
    ("P", "捕食者の戦略を変える"),
    ("R", "最初から"),
    ("N", "次のシードで最初から"),
    ("クリック", "個体を選ぶ"),
    ("Esc", "終了"),
)


def label(cfg: SimConfig, conditions: dict) -> str:
    """conditions のうち、設定と一致するものの表示名。"""
    return next((LABELS[k] for k, v in conditions.items() if v.items() <= cfg._asdict().items()), "独自")


class Viewer:
    def __init__(self, cfg: SimConfig, seed: int = 0):
        pygame.init()
        # 日本語入力が有効だと、文字キーが変換に取られて届かない。
        pygame.key.stop_text_input()
        pygame.display.set_caption("捕食者と被食者の群れ")
        desktop = pygame.display.get_desktop_sizes()[0]
        side = max(480, min(820, desktop[1] - 120))
        self.screen = pygame.display.set_mode((side + PANEL, side), pygame.RESIZABLE)
        names = "meiryo,yugothicui,hiraginosans,notosanscjkjp,msgothic"
        self.font = pygame.font.SysFont(names, 16)
        self.title = pygame.font.SysFont(names, 22, bold=True)

        self.cfg, self.seed = cfg, seed
        self.running, self.paused = True, False
        self.speed = SPEEDS.index(1)
        self.restart()

    # --- 再生 ---

    def restart(self) -> None:
        self.sim = Simulation(self.cfg, self.seed)
        self.due = 0.0  # まだ進めていない端数のステップ
        self.selected = None
        self.marks = []  # 捕食のあった [位置, 残りフレーム数]
        self.trail = deque()  # 捕食者の (ステップ, 位置)
        self.error = ""

    def change(self, condition: dict) -> None:
        """条件を1つ変えて、最初から始める。ほかの設定と両立しなければ変えない。"""
        try:
            self.cfg = make_config(**{**self.cfg._asdict(), **condition})
        except ValueError as e:
            self.error = str(e)
        else:
            self.restart()

    def advance(self, count: int) -> None:
        before = self.sim.state.alive.copy()
        self.sim.advance(count)
        self.marks += [[self.sim.state.pos[i].copy(), 30] for i in np.flatnonzero(before & ~self.sim.state.alive)]
        if self.sim.t >= 0:
            self.trail.append((self.sim.t, self.sim.state.pos[self.cfg.n_prey :].copy()))
        while self.trail and self.trail[0][0] < self.sim.t - TRAIL_SECONDS / self.cfg.dt:
            self.trail.popleft()

    def update(self) -> None:
        if self.paused or self.sim.done:
            return
        self.marks = [[p, left - 1] for p, left in self.marks if left > 1]
        self.due += SPEEDS[self.speed]
        count = int(self.due)
        self.due -= count
        if count:
            self.advance(count)

    # --- 操作 ---

    def handle(self, event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.select(event.pos)
        elif event.type == pygame.KEYDOWN:
            self.press(event.key)

    def press(self, key: int) -> None:
        if key == pygame.K_ESCAPE:
            self.running = False
        elif key == pygame.K_SPACE:
            self.paused = not self.paused
        elif key == pygame.K_s:
            self.paused = True
            self.advance(1)
        elif key in (pygame.K_UP, pygame.K_DOWN):
            self.speed = min(max(self.speed + (1 if key == pygame.K_UP else -1), 0), len(SPEEDS) - 1)
        elif key == pygame.K_w:
            self.advance(max(0, -self.sim.t))
        elif key == pygame.K_p:
            self.change(dict(strategy=(self.cfg.strategy + 1) % len(STRATEGIES)))
        elif pygame.K_1 <= key <= pygame.K_9:
            self.change(CONDITIONS[key - pygame.K_1])
        elif key == pygame.K_r:
            self.restart()
        elif key == pygame.K_n:
            self.seed += 1
            self.restart()

    def select(self, point) -> None:
        """クリックした位置に最も近い個体を選ぶ。近くにいなければ選択を外す。"""
        side = self.side
        if point[0] >= side or point[1] >= side:
            return
        s, world = self.sim.state, self.cfg.world
        d = s.pos - np.array(point) / side * world
        d -= world * np.round(d / world)
        distance = np.where(s.alive, np.hypot(*d.T), np.inf)
        i = int(distance.argmin())
        self.selected = i if distance[i] * side / world <= 20 else None

    # --- 描画 ---

    @property
    def side(self) -> int:
        """水槽を描く正方形の1辺（ピクセル）。"""
        w, h = self.screen.get_size()
        return max(1, min(w - PANEL, h))

    def draw(self) -> None:
        self.screen.fill(PANEL_BG)
        side = self.side
        self.draw_world(self.screen.subsurface((0, 0, side, side)))
        self.draw_panel(side + 20)
        if self.error:  # 情報欄には収まらないので、水槽の上に出す
            self.screen.blit(self.font.render(self.error, True, TEXT, PANEL_BG), (12, 12))

    def ranges(self, i: int):
        """個体 i の (名前, 半径, 色)。"""
        cfg = self.cfg
        if i >= cfg.n_prey:
            return (("視野", cfg.pred_view, PRED),)
        ro = cfg.repulsion + cfg.orientation
        return (
            ("反発", cfg.repulsion, REPULSION),
            ("整列", ro, ORIENTATION),
            ("誘引", ro + cfg.attraction, ATTRACTION),
            ("逃走", cfg.flee_radius, PRED),
        )

    def draw_world(self, surface) -> None:
        s, cfg = self.sim.state, self.cfg
        scale = self.side / cfg.world
        surface.fill(WATER)
        if self.selected is not None:
            i = self.selected
            heading = np.arctan2(s.dir[i, 1], s.dir[i, 0])
            half = np.radians(cfg.pred_fov if i >= cfg.n_prey else cfg.prey_fov) / 2
            # 端をまたぐ範囲は、反対側にも描く。
            for shift in np.ndindex(3, 3):
                center = (s.pos[i] + (np.array(shift) - 1) * cfg.world) * scale
                for name, radius, color in self.ranges(i):
                    whole = name == "反発" or half >= np.pi  # 反発だけは死角がない
                    arc = np.linspace(heading - half, heading + half, 60) if not whole else np.linspace(0, 2 * np.pi, 60)
                    points = center + np.column_stack((np.cos(arc), np.sin(arc))) * radius * scale
                    pygame.draw.aalines(surface, color, True, points if whole else [center, *points])
        if cfg.tank:
            pygame.draw.circle(surface, MUTED, (self.side / 2, self.side / 2), cfg.tank * scale, 1)
        path = [pos for _, pos in self.trail]
        for a, b in zip(path, path[1:]):
            for i in np.flatnonzero(np.abs(a - b).max(axis=1) < cfg.world / 2):  # 端をまたぐ線は引かない
                pygame.draw.aaline(surface, TRAIL, a[i] * scale, b[i] * scale)
        for pos, left in self.marks:
            pygame.draw.circle(surface, PRED, pos * scale, 4 + (30 - left) * 0.5, 2)
        for i in np.flatnonzero(s.alive):
            is_pred = i >= cfg.n_prey
            color = PRED if is_pred else PREY
            forward = s.dir[i]
            side = np.array((-forward[1], forward[0]))
            size = (1.1 if is_pred else 0.5) * scale
            p = s.pos[i] * scale
            shape = (p + forward * size, p - forward * size * 0.8 + side * size * 0.55, p - forward * size * 0.8 - side * size * 0.55)
            pygame.draw.polygon(surface, color, shape)
            pygame.draw.aalines(surface, color, True, shape)
            if i == self.selected:
                pygame.draw.circle(surface, SELECTED, p, size + 5, 2)

    def draw_panel(self, x: int) -> None:
        sim, cfg = self.sim, self.cfg
        s = sim.state
        y = 16

        def line(text, color=TEXT, font=self.font, value=None, gap=24):
            nonlocal y
            self.screen.blit(font.render(text, True, color), (x, y))
            if value is not None:
                image = font.render(value, True, TEXT)
                self.screen.blit(image, (x + PANEL - 40 - image.get_width(), y))
            y += gap

        if sim.t < 0:
            line(f"捕食者の登場まで {-sim.t * cfg.dt:.0f} 秒", font=self.title, gap=36)
        else:
            line(f"{sim.t * cfg.dt:.1f} 秒", font=self.title, gap=36)
        state = "終了" if sim.done else "一時停止" if self.paused else "再生中"
        line("速度", MUTED, value=f"×{SPEEDS[self.speed]:g}  {state}")
        line("シード", MUTED, value=str(self.seed), gap=34)

        times = sim.catch_times()
        line("被食者", MUTED, value=f"{s.alive[: cfg.n_prey].sum()} / {cfg.n_prey} 匹")
        line("捕食者", MUTED, value=f"{cfg.n_pred} 匹")
        line("戦略", MUTED, value=label(cfg, STRATEGIES))
        line("最初の捕食", MUTED, value=f"{times[0]:.1f} 秒" if len(times) else "—")
        line("捕食数", MUTED, value=f"毎秒 {len(times) / (sim.t * cfg.dt):.2f} 匹" if sim.t > 0 else "—")
        line("混乱効果", MUTED, value="あり" if cfg.confusion else "なし", gap=34)

        polarization, rotation = sim.shape()
        line("群れの設定", MUTED, value=f"{label(cfg, FORMS)}・{label(cfg, DENSITIES)}")
        line("向きのそろい", MUTED, value=f"{polarization:.2f}")
        line("回転", MUTED, value=f"{rotation:.2f}")
        spacing = sim.spacing()
        line("最も近い仲間まで", MUTED, value="—" if np.isnan(spacing) else f"{spacing:.2f}", gap=34)

        if self.selected is not None:
            i = self.selected
            if i >= cfg.n_prey:
                line(f"捕食者 {i - cfg.n_prey}", PRED, value=f"{s.catches[i]} 匹を捕食")
            else:
                caught = s.caught_at[i]
                line(f"被食者 {i}", PREY, value="生存" if caught < 0 else f"{caught * cfg.dt:.1f} 秒に捕食")
            for name, radius, color in self.ranges(i):
                pygame.draw.line(self.screen, color, (x, y + 11), (x + 18, y + 11), 3)
                self.screen.blit(self.font.render(name, True, MUTED), (x + 28, y))
                line("", value=f"{radius:g} まで")
            y += 10

        # 操作の説明は下端に置き、重なるほど窓が低いときは省く。
        top = self.screen.get_height() - 24 * len(HELP) - 12
        if top >= y:
            y = top
            for key, text in HELP:
                line(key, MUTED, value=text)

    def run(self) -> None:
        clock = pygame.time.Clock()
        while self.running:
            for event in pygame.event.get():
                self.handle(event)
            self.update()
            self.draw()
            pygame.display.flip()
            clock.tick(FPS)
        pygame.quit()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="捕食者と被食者の群れを画面で見る")
    parser.add_argument("--form", choices=FORMS, default="parallel", help="群れの形")
    parser.add_argument("--prey", type=int, default=100, help="被食者の匹数")
    parser.add_argument("--density", choices=DENSITIES, default="normal", help="群れの密度")
    parser.add_argument("--strategy", choices=STRATEGIES, default="nearest", help="捕食者の戦略")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--set", nargs="+", default=[], metavar="名前=値", help="設定を上書きする。例: --set n_pred=2 flee_weight=0")
    args = parser.parse_args(argv)
    try:
        chosen = {**FORMS[args.form], **DENSITIES[args.density], **STRATEGIES[args.strategy], "n_prey": args.prey}
        cfg = make_config(**{**chosen, **dict(item.partition("=")[::2] for item in args.set)})
    except ValueError as e:
        parser.error(str(e))
    Viewer(cfg, args.seed).run()


if __name__ == "__main__":
    main()
