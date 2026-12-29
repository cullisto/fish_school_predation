import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import experiment, figures
from src.config import make_config
from src.sim import Simulation


class ExperimentTests(unittest.TestCase):
    def test_cases_are_valid_and_distinct(self):
        for name, (cases, _) in experiment.EXPERIMENTS.items():
            with self.subTest(name):
                labels = []
                for school, values, hunts in cases:
                    for names, changes in hunts:
                        make_config(**{**values, **changes})
                        labels.append(tuple({**school, **names}.items()))
                self.assertEqual(len(set(labels)), len(labels))

    def test_reused_school_matches_separate_runs(self):
        """群れを使い回しても、襲い方ごとに最初から計算した結果と変わらない。"""
        for name, (cases, _) in experiment.EXPERIMENTS.items():
            school, values, hunts = cases[-1]
            values = {**values, "warmup": 100, "steps": 300}
            rows = experiment.measure((school, values, hunts, 1))
            for (names, changes), row in zip(hunts, rows, strict=True):
                with self.subTest(name, **names):
                    sim = Simulation(make_config(**{**values, **changes}), 1).run()
                    times = sim.catch_times()
                    self.assertEqual(row, {**row, **school, **names})
                    self.assertEqual((row["caught"], row["attacks"]), (len(times), sim.state.attacks.sum()))
                    self.assertEqual(row["first"], f"{times[0]:.1f}" if len(times) else "")

    def test_hunt_continues_until_first_catch(self):
        far = dict(n_prey=1, n_pred=1, warmup=0, pred_speed=0.01, prey_speed=0.01)
        row = experiment.hunt(Simulation(make_config(**far, steps=400), 0))
        self.assertEqual((row["first"], row["caught"], row["near"]), ("", 0, "0.000"))
        sim = Simulation(make_config(**far, steps=2000), 0)
        sim.state.pos[:], sim.state.dir[:] = [(30, 30), (30, 27)], [(1, 0), (0, 1)]
        sim.cfg = sim.cfg._replace(pred_speed=0.05, flee_weight=0.0)
        row = experiment.hunt(sim)  # 2 進むのに40秒ほどかかる
        self.assertGreater(float(row["first"]), 30)
        self.assertEqual((row["caught"], row["attacks"], row["near"]), (0, 0, "1.000"))

    def test_crowd(self):
        sim = Simulation(make_config(n_prey=4, n_pred=0, warmup=0), 0)
        sim.state.pos[:] = [(59, 30), (1, 30), (4, 30), (30, 30)]  # 1匹目と2匹目は端をまたいで隣りあう
        self.assertEqual(experiment.crowd(sim), 2.5)

    def test_side(self):
        sim = Simulation(make_config(n_prey=3, n_pred=3, warmup=0), 0)
        sim.state.pos[:] = [(1, 30), (59, 30), (4, 30), (56, 30), (1, 28), (30, 30)]
        sim.state.dir[3:] = [(1, 0), (0, -1), (1, 0)]
        self.assertEqual(experiment.side(sim).tolist(), [1, -1, 0])
        sim.state.alive[:3] = False
        self.assertEqual(experiment.side(sim).tolist(), [0, 0, 0])

    def test_enclosed(self):
        sim = Simulation(make_config(n_prey=5, n_pred=4, warmup=0), 0)
        sim.state.pos[:5] = [(59, 30), (1, 30), (0, 31), (0, 29), (30, 0)]  # 群れは端をまたぐ。最後の1匹は遠い
        for x, y, expected in ((10, 30, True), (50, 25, False), (25, 30, False)):
            sim.state.pos[5:] = [(50, 30), (0, 40), (0, 20), (x, y)]
            with self.subTest(x=x, y=y):
                self.assertEqual(experiment.enclosed(sim), expected)

    def test_main_writes_csv(self):
        cases = [(dict(n=n), dict(n_prey=n, warmup=0, steps=20), [({}, {})]) for n in (1, 5)]
        with tempfile.TemporaryDirectory() as folder, patch.object(experiment, "RESULTS", Path(folder)), patch.object(experiment, "EXPERIMENTS", {"small": (cases, 2)}):
            experiment.main(["small", "--workers", "1"])
            with open(Path(folder) / "small.csv", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        self.assertEqual([(r["n"], r["seed"]) for r in rows], [("1", "0"), ("1", "1"), ("5", "0"), ("5", "1")])


class FigureTests(unittest.TestCase):
    def test_statistics(self):
        rows = [dict(form="a", first=f, caught=c) for f, c in (("2.0", "30"), ("", "60"))] + [dict(form="b", first="9", caught="0")] * 2
        self.assertEqual(figures.stat(rows, figures.rate, form="a"), (1.5, 0.5))
        self.assertEqual(figures.stat(rows, figures.first(60), form="a")[0], 31)

    def test_binned(self):
        rows = [dict(x=x, y=y) for x, y in ((0, 1), (0.5, 3), (1, 5), (1.5, float("nan")), (1.5, 7))]
        x, points = figures.binned(rows, "x", (0, 1, 2), lambda r: r["y"])
        self.assertEqual((x[0], points), (0.25, [(2, 1), (6, 1)]))


if __name__ == "__main__":
    unittest.main()
