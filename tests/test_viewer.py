import io
import os
import unittest
from contextlib import redirect_stderr

os.environ["SDL_VIDEODRIVER"] = "dummy"  # 窓を出さない

import numpy as np
import pygame

from src.config import FORMS, make_config
from src.sim import Simulation
from src.viewer import SPEEDS, Viewer, main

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

    def test_skip_warmup_seed_and_form(self):
        v = self.viewer
        self.press(pygame.K_w)
        self.assertEqual(v.sim.t, 0)
        self.press(pygame.K_s, pygame.K_w)  # 登場した後は何もしない
        self.assertEqual(v.sim.t, 1)
        self.press(pygame.K_n)
        self.assertEqual((v.seed, v.sim.t), (1, -50))
        for key, form in zip((pygame.K_1, pygame.K_2, pygame.K_3), FORMS.values()):
            self.press(key)
            self.assertEqual(v.sim.cfg, CFG._replace(**form))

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
        for argv in (["--set", "typo=1"], ["--set", "world"], ["--set", "world=-1"], ["--form", "ball"]):
            with self.subTest(argv), self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                main(argv)


if __name__ == "__main__":
    unittest.main()
