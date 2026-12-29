import io
import os
import unittest
from contextlib import redirect_stderr

os.environ["SDL_VIDEODRIVER"] = "dummy"  # 窓を出さない

import numpy as np
import pygame

from src.config import DENSITIES, FORMS, SIZES, STRATEGIES, make_config
from src.sim import Simulation
from src.viewer import SPEEDS, Viewer, label, main

CFG = make_config(n_prey=40, n_pred=4, warmup=50, steps=300)


class ViewerTests(unittest.TestCase):
    def setUp(self):
        self.viewer = Viewer(CFG)
        self.addCleanup(pygame.quit)

    def press(self, *keys):
        for key in keys:
            self.viewer.handle(pygame.event.Event(pygame.KEYDOWN, key=key))

    def test_playback_matches_simulation(self):
        v = self.viewer
        self.press(pygame.K_UP)
        for _ in range(CFG.warmup + CFG.steps):
            v.update()
            v.draw()
        self.assertTrue(v.sim.done)
        for a, b in zip(v.sim.state, Simulation(CFG, 0).run().state):
            np.testing.assert_array_equal(a, b)

    def test_pause_step_and_speed(self):
        v = self.viewer
        self.press(pygame.K_SPACE)
        v.update()
        self.assertEqual(v.sim.t, -50)
        self.press(pygame.K_s, pygame.K_s)
        self.assertEqual((v.sim.t, v.paused), (-48, True))
        self.press(pygame.K_SPACE, *[pygame.K_DOWN] * 10)
        self.assertEqual(SPEEDS[v.speed], 0.25)
        for _ in range(8):
            v.update()
        self.assertEqual(v.sim.t, -46)
        self.press(*[pygame.K_UP] * 10)
        v.update()
        self.assertEqual(v.sim.t, -46 + SPEEDS[-1])

    def test_skip_warmup_and_seed(self):
        v = self.viewer
        self.press(pygame.K_w)
        self.assertEqual(v.sim.t, 0)
        self.press(pygame.K_s, pygame.K_w)  # 登場した後は何もしない
        self.assertEqual(v.sim.t, 1)
        self.press(pygame.K_n)
        self.assertEqual((v.seed, v.sim.t), (1, -50))

    def test_conditions_are_changed_one_at_a_time(self):
        v = self.viewer
        self.press(pygame.K_2, pygame.K_4, pygame.K_7)
        expected = {**FORMS["torus"], **SIZES["50"], **DENSITIES["sparse"]}
        self.assertEqual((v.sim.cfg, v.sim.t), (CFG._replace(**expected), -50))
        self.press(pygame.K_1, pygame.K_6, pygame.K_9)
        expected = {**FORMS["swarm"], **SIZES["200"], **DENSITIES["dense"]}
        self.assertEqual(v.sim.cfg, CFG._replace(**expected))
        self.press(pygame.K_3, pygame.K_5, pygame.K_8)
        self.assertEqual(v.sim.cfg, CFG._replace(n_prey=100))
        self.assertEqual([label(v.cfg, c) for c in (FORMS, DENSITIES)], ["平行", "標準"])
        self.assertEqual(label(CFG._replace(repulsion=1.2), DENSITIES), "独自")

    def test_strategies(self):
        v = self.viewer
        names = []
        for strategy in STRATEGIES.values():
            self.assertEqual(v.sim.cfg, CFG._replace(**strategy))
            names.append(label(v.cfg, STRATEGIES))
            self.press(pygame.K_w)
            v.advance(1)
            v.selected = CFG.n_prey
            v.draw()
            self.press(pygame.K_p)
        self.assertEqual((v.cfg, len(set(names))), (CFG, 4))

    def test_trail_keeps_recent_positions(self):
        v = self.viewer
        v.advance(49)
        self.assertEqual(len(v.trail), 0)  # 捕食者はまだいない
        for _ in range(101):
            v.advance(1)
        self.assertEqual((v.trail[0][0], v.trail[-1][0]), (40, 100))
        np.testing.assert_array_equal(v.trail[-1][1], v.sim.state.pos[CFG.n_prey :])

    def test_impossible_condition_is_not_applied(self):
        v = self.viewer
        v.cfg = CFG._replace(world=40.0)
        v.restart()
        self.press(pygame.K_s, pygame.K_2)  # 回転の領域は合計 22 で、世界の半分を超える
        self.assertEqual((v.cfg, v.sim.t), (CFG._replace(world=40.0), -49))
        self.assertIn("world", v.error)
        v.draw()
        self.press(pygame.K_1)
        self.assertEqual((v.cfg, v.error), (CFG._replace(world=40.0, **FORMS["swarm"]), ""))

    def test_select_nearest_even_across_the_border(self):
        v = self.viewer
        s = v.sim.state
        s.pos[:] = 22.0
        s.pos[7] = (CFG.world - 0.05, 9.0)
        y = 9.0 * v.side / CFG.world
        for x in (1, v.side - 1):
            v.selected = None
            v.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(x, y)))
            self.assertEqual(v.selected, 7)
        v.draw()
        v.select((v.side + 5, 10))  # 情報欄のクリックでは変わらない
        self.assertEqual(v.selected, 7)
        v.select((v.side // 4, v.side * 3 // 4))
        self.assertIsNone(v.selected)
        s.alive[7] = False
        v.select((1, y))
        self.assertIsNone(v.selected)

    def test_draws_at_every_stage_and_window_size(self):
        v = self.viewer
        for size in ((1120, 820), (320, 200), (900, 300)):
            v.screen = pygame.display.set_mode(size)
            v.restart()
            for count in (0, 50, 1, 299):  # 登場前、登場した瞬間、直後、終了
                v.advance(count)
                for v.selected in (None, 0, CFG.n_prey):
                    v.draw()
        self.press(pygame.K_ESCAPE)
        self.assertFalse(v.running)

    def test_bad_arguments(self):
        for argv in (["--set", "typo=1"], ["--set", "world"], ["--set", "world=-1"], ["--form", "ball"], ["--density", "thick"], ["--prey", "-1"], ["--strategy", "shark"]):
            with self.subTest(argv), self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                main(argv)


if __name__ == "__main__":
    unittest.main()
