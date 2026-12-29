import itertools
import unittest

import numpy as np

from src.config import DENSITIES, FORMS, SIZES, STRATEGIES, make_config
from src.sim import Simulation

EAST, NORTH, WEST, SOUTH = (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)


def scene(prey, pred=(), **values):
    """(位置, 向き) を並べた場面。揺らぎはなく、捕食者は最初からいる。"""
    zones = dict(orientation=8, attraction=6)
    cfg = make_config(**{"n_prey": len(prey), "n_pred": len(pred), "warmup": 0, "noise": 0, **zones, **values})
    sim = Simulation(cfg, 0)
    for i, (pos, dir) in enumerate((*prey, *pred)):
        sim.state.pos[i], sim.state.dir[i] = pos, dir
    return sim


def turned(sim, i=0):
    """1ステップで曲がった角度（度）。左回りが正。"""
    before = sim.state.dir[i].copy()
    sim.advance()
    after = sim.state.dir[i]
    return np.degrees(np.arctan2(before[0] * after[1] - before[1] * after[0], before @ after))


class ConfigTests(unittest.TestCase):
    def test_types_and_errors(self):
        cfg = make_config(world=50, n_prey=3.0, confusion="0")
        self.assertEqual([type(v) for v in (cfg.world, cfg.n_prey, cfg.confusion)], [float, int, bool])
        self.assertEqual((cfg.confusion, make_config(confusion="1").confusion), (False, True))
        self.assertEqual(make_config(**cfg._asdict()), cfg)
        bad = (dict(world=0), dict(n_prey=-1), dict(pred_view=31), dict(attraction=22), dict(repulsion=16), dict(pred_repulsion=31), dict(prey_fov=361), dict(school_radius=31), dict(split_radius=31), dict(spread_radius=31), dict(strategy=4), dict(tank=15.1), dict(typo=1), dict(dt=float("nan")))
        for values in bad:
            with self.subTest(values), self.assertRaises(ValueError):
                make_config(**values)


class CouzinTests(unittest.TestCase):
    """場面の領域は、反発が 1、整列が 9、誘引が 15 まで。1ステップに最大 4 度曲がる。"""

    def test_each_zone(self):
        cases = (
            ("反発: 左の相手から離れる", (20, 20.9), EAST, -4),
            ("整列: 相手の向きにそろえる", (20, 15), NORTH, 4),
            ("誘引: 左の相手に近づく", (20, 30), EAST, 4),
            ("範囲外", (20, 35.5), NORTH, 0),
        )
        for name, pos, dir, expected in cases:
            with self.subTest(name):
                self.assertAlmostEqual(turned(scene([((20, 20), EAST), (pos, dir)])), expected)

    def test_repulsion_comes_first(self):
        crowd = [((20, 30), NORTH)] * 5
        self.assertAlmostEqual(turned(scene([((20, 20), EAST), ((20, 20.9), EAST), *crowd])), -4)

    def test_both_zones_are_summed(self):
        """整列は右、誘引は左で、数の多い方に曲がる。"""
        south, up = ((20, 25), (0.0, -1.0)), ((20, 30), EAST)
        self.assertAlmostEqual(turned(scene([((20, 20), EAST), south, south, up])), -4)
        self.assertAlmostEqual(turned(scene([((20, 20), EAST), south, up, up])), 4)

    def test_blind_angle(self):
        """死角は後ろの 90 度。反発だけは死角でも働く。"""
        behind, beside = (15, 20.5), (17, 24)
        self.assertAlmostEqual(turned(scene([((20, 20), EAST), (behind, NORTH)])), 0)
        self.assertAlmostEqual(turned(scene([((20, 20), EAST), (beside, NORTH)])), 4)
        self.assertAlmostEqual(turned(scene([((20, 20), EAST), (behind, NORTH)], prey_fov=360)), 4)
        self.assertAlmostEqual(turned(scene([((20, 20), EAST), ((19.2, 20.2), EAST)])), -4)

    def test_across_the_border(self):
        self.assertAlmostEqual(turned(scene([((20, 55), EAST), ((20, 5), EAST)])), 4)

    def test_constant_speed_and_noise(self):
        sim = scene([((20, 20), EAST)], noise=0.05, prey_turn=360)
        angles = [turned(sim) for _ in range(1500)]
        self.assertAlmostEqual(np.std(np.radians(angles)), 0.05, delta=0.004)
        self.assertAlmostEqual(np.mean(angles), 0, delta=0.4)
        before = sim.state.pos[0].copy()
        sim.advance()
        d = sim.state.pos[0] - before
        self.assertAlmostEqual(np.hypot(*(d - 60 * np.round(d / 60))), 0.3)

    def test_wall(self):
        """壁に斜めに当たると壁に沿って泳ぎ、垂直に当たっても外へは出ない。"""
        wall = dict(world=60, tank=10)
        sim = scene([((39.9, 30), (0.6, 0.8)), ((20.1, 30), WEST)], **wall, orientation=0, attraction=0)
        sim.advance()
        np.testing.assert_allclose(np.hypot(*(sim.state.pos - 30).T), 10)
        np.testing.assert_allclose((sim.state.dir * (sim.state.pos - 30)).sum(axis=1), 0, atol=1e-9)
        self.assertGreater(sim.state.dir[0, 1], 0.9)
        sim = Simulation(make_config(**wall, warmup=100, steps=100, n_prey=20), 0)
        while not sim.done:
            sim.advance(10)
            self.assertLessEqual(np.hypot(*(sim.state.pos[sim.state.alive] - 30).T).max(), 10 + 1e-9)

    def test_known_group_forms(self):
        """原論文と同じく、整列領域と誘引領域の幅で群れの形が変わる。"""
        result = {}
        for name, form in FORMS.items():
            values = []
            for seed in range(4):
                sim = Simulation(make_config(**form, n_pred=0, warmup=2000), seed)
                sim.advance(1500)
                for _ in range(10):
                    sim.advance(50)
                    values.append(sim.shape())
            result[name] = np.mean(values, axis=0)
        self.assertLess(result["swarm"].max(), 0.3)
        self.assertLess(result["torus"][0], 0.35)
        self.assertGreater(result["torus"][1], 0.45)
        self.assertGreater(result["parallel"][0], 0.9)
        self.assertLess(result["parallel"][1], 0.2)

    def test_size_and_density_keep_form(self):
        """匹数と密度を変えても、群れの形は保たれる。回転は平行に落ち着くこともあるので除く。"""
        for size, density in itertools.product(SIZES.values(), DENSITIES.values()):
            for form in ("swarm", "parallel"):
                sim = Simulation(make_config(**FORMS[form], **size, **density, n_pred=0), 0)
                sim.advance(900)
                shapes = []
                for _ in range(5):
                    sim.advance(20)
                    shapes.append(sim.shape())
                polarization, rotation = np.mean(shapes, axis=0)
                with self.subTest(form=form, **size, **density):
                    self.assertLess(rotation, 0.4)
                    if form == "parallel":
                        self.assertGreater(polarization, 0.8)
                    else:
                        self.assertLess(polarization, 0.4)

    def test_density_changes_spacing(self):
        spacing = {}
        for name, density in DENSITIES.items():
            sims = [Simulation(make_config(**FORMS["parallel"], **density, n_pred=0), seed) for seed in range(4)]
            for sim in sims:
                sim.advance(1000)
            spacing[name] = np.mean([sim.spacing() for sim in sims])
        self.assertGreater(spacing["sparse"], 1.2 * spacing["normal"])
        self.assertLess(spacing["dense"], 0.9 * spacing["normal"])

    def test_density_changes_only_prey(self):
        """1.2 離れた被食者は、疎なら離れ、標準なら向きをそろえる。0.9 離れた捕食者は、密度によらず離れる。"""
        for name, expected in (("sparse", -4), ("normal", 4), ("dense", 4)):
            prey = [((20, 20), EAST), ((20, 21.2), NORTH)]
            hunters = [((50, 50), EAST), ((50, 50.9), EAST)]
            with self.subTest(name):
                self.assertAlmostEqual(turned(scene(prey, **DENSITIES[name])), expected)
                self.assertAlmostEqual(turned(scene([((5, 5), EAST)], hunters, **DENSITIES[name]), 1), -3)

    def test_spacing(self):
        sim = scene([((20, 59.5), EAST), ((20, 0.5), EAST), ((20, 3.5), EAST)])
        self.assertAlmostEqual(sim.spacing(), (1 + 1 + 3) / 3)
        sim.state.alive[1] = False
        self.assertAlmostEqual(sim.spacing(), 4)
        sim.state.alive[2] = False
        self.assertTrue(np.isnan(sim.spacing()))


class PredationTests(unittest.TestCase):
    def test_flee(self):
        fish, below = ((20, 20), EAST), ((20, 12), EAST)
        self.assertAlmostEqual(turned(scene([fish], [below])), 4)
        self.assertAlmostEqual(turned(scene([fish], [((20, 9), EAST)])), 0)  # 気づく距離の外
        self.assertAlmostEqual(turned(scene([fish], [((12, 20), EAST)])), 0)  # 死角
        self.assertAlmostEqual(turned(scene([fish], [below], flee_weight=0)), 0)

    def test_chase_nearest_visible(self):
        hunter = ((20, 20), EAST)
        for prey, expected in ((((20, 30), (20, 8)), 3), (((20, 32), (20, 10)), -3), (((10, 20), (10, 21)), 0)):
            with self.subTest(prey):
                self.assertAlmostEqual(turned(scene([(p, EAST) for p in prey], [hunter]), 2), expected)

    def test_catch_rate(self):
        """成功率は 1 / 獲物から混乱半径以内の匹数（獲物自身を含む）。"""

        def caught(confusion, others, x):
            total = 0
            cfg = dict(steps=1, confusion=confusion, flee_weight=0)
            sim = scene([((20.5, 20), EAST)] + [((x, 20), EAST)] * others, [((20, 20), EAST)], **cfg)
            start = [a.copy() for a in sim.state]
            for _ in range(600):
                for a, b in zip(sim.state, start):
                    a[:] = b
                sim.t = 0
                total += sim.run().state.catches.sum()
            return total / 600

        self.assertEqual(caught(True, 0, 23), 1)
        self.assertEqual(caught(False, 4, 23), 1)
        self.assertAlmostEqual(caught(True, 4, 23), 1 / 5, delta=0.05)
        self.assertEqual(caught(True, 4, 27), 1)

    def test_attack_interval(self):
        for steps, expected in ((10, 1), (11, 2), (20, 2), (21, 3)):  # 1秒は10ステップ
            sim = scene([((20, 20), EAST)] * 30, [((20, 20), EAST)], steps=steps, prey_speed=3.75, repulsion=0, orientation=0, attraction=0, flee_weight=0)
            sim.state.pos[:30, 0] += 0.5
            self.assertEqual(sim.run().state.catches[30], expected)
            np.testing.assert_allclose(sim.catch_times(), 0.1 + np.arange(expected))

    def test_predators_appear_after_warmup(self):
        sim = Simulation(make_config(warmup=300), 1)
        s, n = sim.state, sim.cfg.n_prey
        self.assertEqual(sim.t, -300)
        sim.advance(299)
        self.assertFalse(s.alive[n:].any())
        sim.advance()
        self.assertEqual((sim.t, s.alive[n:].all(), s.alive[:n].all()), (0, True, True))
        d = s.pos[n:, None] - s.pos[:n]
        d -= 60 * np.round(d / 60)
        self.assertGreater(np.hypot(d[..., 0], d[..., 1]).min(), sim.cfg.flee_radius)

    def test_stops_when_all_prey_are_caught(self):
        sim = scene([((20.5, 20), EAST)], [((20, 20), EAST)]).run()
        self.assertEqual((sim.t, sim.state.caught_at[0], sim.done, sim.shape()), (1, 1, True, (0, 0)))

    def test_same_result_in_any_chunk_size(self):
        for strategy in STRATEGIES.values():
            cfg = make_config(warmup=100, steps=400, confusion=True, confusion_radius=2, **strategy)
            whole = Simulation(cfg, 0).run()
            self.assertGreater(len(whole.catch_times()), 0)
            for chunk in (1, 7):
                sim = Simulation(cfg, 0)
                while not sim.done:
                    sim.advance(chunk)
                self.assertEqual(sim.t, whole.t)
                for a, b in zip(sim.state, whole.state):
                    np.testing.assert_array_equal(a, b)
            self.assertFalse(np.array_equal(Simulation(cfg, 1).run().state.pos, whole.state.pos))

    def test_invariants(self):
        for name, strategy in STRATEGIES.items():
            with self.subTest(name):
                self.check_invariants(Simulation(make_config(warmup=100, steps=400, **strategy), 0))

    def check_invariants(self, sim):
        cfg, s = sim.cfg, sim.state
        while not sim.done:
            before, dead = s.dir.copy(), ~s.alive
            frozen = s.pos[dead].copy()
            sim.advance()
            self.assertTrue(((s.pos >= 0) & (s.pos < cfg.world)).all())
            np.testing.assert_allclose(np.hypot(*s.dir.T), 1)
            limit = np.where(np.arange(len(dead)) < cfg.n_prey, cfg.prey_turn, cfg.pred_turn) * cfg.dt
            angle = np.degrees(np.arccos(np.clip((before * s.dir).sum(axis=1), -1, 1)))
            self.assertTrue((angle <= limit + 1e-4).all())
            if sim.t != 0:
                np.testing.assert_array_equal(s.pos[dead], frozen)
            self.assertEqual(s.catches.sum(), (~s.alive[: cfg.n_prey]).sum())
            self.assertEqual(s.catches.sum(), (s.caught_at >= 0).sum())


class StrategyTests(unittest.TestCase):
    """捕食者がその場で向きを変えられるようにして、目指す向きを確かめる。"""

    def heading(self, name, prey, pred, i=0, target=-1, prey_dir=EAST, **values):
        """捕食者 i が向かう向き（度）。東が 0、北が 90。target は SPLIT で追っている獲物。"""
        sim = scene([(p, prey_dir) for p in prey], pred, pred_turn=3600, **STRATEGIES[name], **values)
        sim.state.target[len(prey) + i] = target
        sim.advance()
        x, y = sim.state.dir[len(prey) + i]
        return np.degrees(np.arctan2(y, x)) % 360

    def assertHeading(self, actual, x, y):
        self.assertAlmostEqual((actual - np.degrees(np.arctan2(y, x)) + 180) % 360 - 180, 0, places=5)

    def test_only_visible_prey_matters(self):
        """獲物が見えない捕食者は、仲間に見えていてもまっすぐ泳ぐ。"""
        pred = [((15, 30), EAST), ((30, 45), NORTH)]
        for name in STRATEGIES:
            with self.subTest(name):
                self.assertHeading(self.heading(name, [(30, 30)], pred, spread_weight=0), 1, 0)
                self.assertHeading(self.heading(name, [(30, 30)], pred, i=1), 0, 1)

    def test_dash_through_the_center(self):
        prey = [(30, 32), (34, 32), (30, 36), (34, 36)]  # 中心は (32, 34)
        for name in ("dash", "split"):  # SPLIT も、中心から 5 より遠ければ同じ
            for x, y, dir in ((20, 30, EAST), (26, 34, NORTH), (32, 40, SOUTH)):
                with self.subTest(name, x=x, y=y):
                    self.assertHeading(self.heading(name, prey, [((x, y), dir)]), 32 - x, 34 - y)
        self.assertHeading(self.heading("dash", prey, [((33, 33), EAST)]), 1, 0)  # 中心を過ぎたら直進する
        self.assertHeading(self.heading("dash", prey, [((33, 33), EAST)], school_radius=1), 1, -1)

    def test_school_center_across_the_border(self):
        prey = [(59, 28), (1, 28), (59, 32), (1, 32), (59, 45)]  # 最後の1匹は遠いので、群れに数えない
        self.assertHeading(self.heading("dash", prey, [((45, 30), EAST)]), 1, 0)

    def test_surround_leads_the_prey(self):
        """2 先を横切る獲物には 8/9 秒で追いつく。遠ければ 1.75 秒先の位置を狙う。"""
        alone = dict(prey_dir=NORTH, spread_weight=0)
        for gap, ahead in ((2, 8 / 3), (10, 3 * 1.75)):
            with self.subTest(gap=gap):
                self.assertHeading(self.heading("surround", [(20 + gap, 30)], [((20, 30), EAST)], **alone), gap, ahead)
        for speed in (1, 3):  # 追いつけない速さなら、読む秒数の上限を使う
            with self.subTest(speed=speed):
                self.assertHeading(self.heading("surround", [(22, 30)], [((20, 30), EAST)], pred_speed=speed, **alone), 2, 3 * 1.75)
        self.assertHeading(self.heading("surround", [(22, 30)], [((20, 30), EAST)], lookahead=0, **alone), 1, 0)

    def test_surround_keeps_away_from_others(self):
        """獲物は真東へ逃げるので、向きのずれは仲間だけで決まる。近い仲間ほど強く避ける。"""
        for others, y in (((25,), 0.86), ((35,), -0.86), ((28, 38), 0.86), ((25, 35), 0), ((19,), 0)):
            pred = [((20, 30), EAST), *[((20, other), EAST) for other in others]]
            with self.subTest(others):
                self.assertHeading(self.heading("surround", [(30, 30)], pred), 1, y)

    def test_split_takes_the_loneliest(self):
        prey = [*[(30, 30)] * 4, (36, 36)]  # 中心は (31.2, 31.2)
        self.assertHeading(self.heading("split", prey, [((20, 30), EAST)]), 11.2, 1.2)
        self.assertHeading(self.heading("split", prey, [((28, 30), EAST)]), 8, 6)
        self.assertHeading(self.heading("split", prey, [((28, 30), EAST)], split_radius=1), 3.2, 1.2)

    def test_split_keeps_the_target(self):
        """選んだ獲物は、襲うか見失うまで追う。"""
        prey = [*[(30, 30)] * 4, (36, 36)]
        self.assertHeading(self.heading("split", prey, [((20, 30), EAST)], target=4), 16, 6)
        self.assertHeading(self.heading("split", prey, [((20, 30), EAST)], target=4, pred_view=15), 11.2, 1.2)
        sim = scene([((20.5, 20), EAST), ((25, 25), EAST)], [((20, 20), EAST)], **STRATEGIES["split"])
        sim.state.target[2] = 1
        sim.advance()
        self.assertEqual((sim.state.catches[2], sim.state.target[2]), (1, -1))


if __name__ == "__main__":
    unittest.main()
