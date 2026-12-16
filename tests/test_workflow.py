"""End-to-end and paper-analysis tests using generated inputs only."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from lagtcn import analysis, experiment, figures, report
from lagtcn.settings import LOAD_2012

if __package__:
    from .test_reproduction import fixture
else:
    from test_reproduction import fixture


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_plan_and_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "full"
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                experiment.main(["--output-dir", str(dest), "--datasets", *analysis.SETTINGS,
                                 "--graphs", "all", "--seeds", "42", "43", "44", "--plan-only"])
            plan = json.loads(stream.getvalue())
            self.assertEqual(len(plan["datasets"])*len(plan["graphs"])*len(plan["seeds"]), 99)
            self.assertFalse(dest.exists())
        self.assertEqual(experiment.candidates("A", 15), [0, 1, 2, 4, 8, 14])
        rows = [dict(value=i, wape_pct=w, smase=m) for i, (w, m) in
                enumerate([(2., 1.), (1., 2.), (1., 1.5), (1.000001, .1)])]
        self.assertEqual(experiment.select_control(rows), 2)

    def test_formulae(self):
        truth = np.array([[[2., 4.], [3., 4.]], [[30., 20.], [25., 22.]]])
        pred = truth + np.arange(truth.size).reshape(truth.shape)
        scale = np.array([3., 5.])
        contributions = analysis.origin_losses(truth, pred, scale)
        np.testing.assert_allclose(contributions.mean(0), [100*28/truth.sum(), (2.5/3 + 4.5/5)/2])
        np.testing.assert_allclose(analysis.holm([.03, .01, .02, .8]), [.06, .04, .06, .8])
        d = np.arange(7, dtype=float) - 2
        result = analysis.paired_test(np.full(len(d), 10.), 10.-d, lag=1)
        self.assertAlmostEqual(result["gain_pct"], 10.)
        # Centered sum of squares 28 plus lag-one product sum 16.
        self.assertAlmostEqual(result["ci_high"], 10 + 1.95996398454*10*np.sqrt(44)/7, places=7)
        with self.assertRaises(ValueError):
            analysis.paired_test(d, d)

    def test_pair_first_then_average(self):
        records = {"reconciliation": [
            dict(dataset=LOAD_2012, model="H", method="bu", wape_pct=after, smase=after,
                 gain_wape_pct=100*(1-after/base), gain_smase=100*(1-after/base))
            for base, after in [(1., .5), (100., 100.)]
        ]}
        item = analysis._aggregate(records, "reconciliation").iloc[0]
        self.assertEqual(item.gain_wape_pct, 25.)
        data = pd.DataFrame([
            [LOAD_2012, "H", 1, 1., .5], [LOAD_2012, "H", 2, 2., .4],
            [LOAD_2012, "I", 2, 3., .7], [LOAD_2012, "I", 1, 4., .4]],
            columns=analysis.SCHEMAS["graphs"].split())
        delta = figures.graph_differences(data).set_index("seed")
        self.assertEqual(delta.loc[1, "wape_pct_minus_H"], 3.)
        self.assertAlmostEqual(delta.loc[2, "smase_minus_H"], .3)
        with self.assertRaisesRegex(ValueError, "same dataset and seed"):
            figures.graph_differences(data.iloc[1:])

    def test_paired_comparisons(self):
        z = np.arange(36, dtype=float).reshape(-1, 1)
        base = np.broadcast_to(z + 10, (36, 2))
        values = {"H": [base - 1, base + 1], "chronos2": [base + 3], "DLINEAR": [base]}
        rows = analysis._pairs({LOAD_2012: values})
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertEqual(row["n_origins"], 36)
            if row["model"] == "DLINEAR":
                self.assertEqual((row["gain_pct"], row["p_holm"]), (0., 1.))
            else:
                self.assertAlmostEqual(row["gain_pct"], 300/(base.mean()+3))
                self.assertEqual(row["p_holm"], 0.)

    def test_dataset_and_partial_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / LOAD_2012
            out = root / "run"
            fixture(ds)
            with self.assertRaisesRegex(ValueError, "incomplete prepared"):
                experiment._bind_data(out, ds, True)
            args = ["--smoke", "--device", "cpu", "--data-root", tmp, "--output-dir", str(out)]
            with patch.object(experiment.train, "main", side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    experiment.main(args)
            self.assertFalse((out / LOAD_2012 / "H" / "seed_42").exists())
            with (ds / "hierarchy.csv").open("a") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "dataset changed"):
                experiment.main([*args, "--resume"])

    def test_templates_and_incomplete_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "empty"
            report.templates(src)
            self.assertTrue(all(pd.read_csv(f).empty for f in src.glob("*.csv")))
            with self.assertRaises(ValueError):
                report.render(src, Path(tmp) / "wrong", paper=True)
            table = pd.DataFrame([[LOAD_2012, "H", 42, 1., 2.]]*2,
                                 columns=analysis.SCHEMAS["graphs"].split())
            table.to_csv(src / "graphs.csv", index=False)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                report.render(src, Path(tmp) / "wrong")
            stats = pd.DataFrame([[LOAD_2012, "DLINEAR", "smase", 0., -1., 1., .125, .25, 48]],
                                 columns=analysis.SCHEMAS["paired"].split())
            stats.to_csv(src / "paired.csv", index=False)
            with self.assertRaisesRegex(ValueError, "Holm"):
                report._read(src, "paired", False)
            with self.assertRaisesRegex(ValueError, "paired origins"):
                report._read(src, "paired", True)
            (src / "summary.json").write_text(json.dumps(
                {"smoke": False, "lagtcn_schedules": [{"epochs": 1, "patience": 20}]}))
            with self.assertRaisesRegex(ValueError, "epoch limit"):
                report.render(src, Path(tmp) / "wrong", paper=True)

    def test_run_score_plot_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root / LOAD_2012)
            out = root / "check"
            args = ["--smoke", "--device", "cpu", "--graphs", "H", "I", "--data-root", tmp,
                    "--output-dir", str(out)]
            experiment.main(args)
            index = json.loads((out / "report/report.json").read_text())
            self.assertTrue(index["smoke"])
            self.assertIn("figure4_significance", index["skipped"])
            self.assertEqual(len(index["figures"]), 5)
            for stem in index["figures"]:
                for ext in ["pdf", "png"]:
                    self.assertGreater((out / "report" / f"{stem}.{ext}").stat().st_size, 1000)
            for stem in ("table1_datasets", "table2_levels"):
                self.assertTrue((out / "report" / f"{stem}.tex").exists())
            base = out / LOAD_2012 / "H" / "seed_42"
            scores = pd.read_csv(out / "summary/scores.csv")
            self.assertEqual(len(scores), 5)
            self.assertTrue((scores.best_epoch == 1).all())
            overall = pd.read_csv(out / "summary/overall.csv")
            self.assertTrue((overall.n == 1).all() and overall.smase_sd.isna().all())
            for row in scores[scores.model == "H"].itertuples():
                if row.method == "base":
                    stats = json.loads((base / "metrics.json").read_text())["test"]
                else:
                    stats = json.loads((base / f"{row.method}.json").read_text())["metrics"]
                    self.assertLess(row.coherence_max_abs, 1e-8)
                self.assertAlmostEqual(row.wape_pct, stats["wape_pct"])
                self.assertAlmostEqual(row.smase, stats["smase"])
            with self.assertRaisesRegex(ValueError, "smoke"):
                report.render(out / "summary", root / "full", paper=True)
            with self.assertRaises(FileExistsError):
                experiment.main(args)
            with self.assertRaisesRegex(ValueError, "plan"):
                experiment.main([*args, "--resume", "--seeds", "44"])
            (base / "bu.npz").rename(base / "old_bu.npz")
            with patch.object(experiment.train, "main", side_effect=AssertionError("retrained")), \
                    patch.object(report, "render"):
                experiment.main([*args, "--resume"])
            self.assertEqual(len(list(base.glob("bu.interrupted-*.json"))), 1)
            with np.load(base / "bu.npz") as after, np.load(base / "old_bu.npz") as before:
                np.testing.assert_array_equal(after["predictions"], before["predictions"])
            timing = json.loads((base / "timing.json").read_text())
            (base / "timing.json").write_text(json.dumps(dict(timing, run_id="other")))
            with self.assertRaisesRegex(ValueError, "latency"):
                analysis.summarize(out / "runs.csv", root / "wrong")
            (base / "timing.json").write_text(json.dumps(timing))
            with np.load(base / "base_predictions.npz") as archive:
                data = dict(archive)
            data["target_timestamps"] += np.timedelta64(1, "h")
            np.savez_compressed(base / "base_predictions.npz", **data)
            with self.assertRaises(ValueError):
                analysis.summarize(out / "runs.csv", root / "wrong")


if __name__ == "__main__":
    unittest.main()
