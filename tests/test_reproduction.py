"""CPU regression tests on synthetic inputs. No downloads or external data."""
import io
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from sklearn.covariance import LedoitWolf

from data_preparation.GEFCom2017FinalMatch_4level.causal_data import causal_fill
from data_preparation.prepare import (
    _competition_days, check_hourly, load_qualifying, normalize_train_only, prepare_dataset,
)
from lagtcn import LAGTCN, graphs, reconciliation as rec, train
from lagtcn.data import HierarchicalLoadDataset
from lagtcn.metrics import forecast_metrics, seasonal_scale
from lagtcn.provenance import write_provenance
from lagtcn.settings import FINAL, LOAD_2012, QUALIFYING, SETTINGS

ROOT = Path(__file__).resolve().parents[1]


def fixture(folder):
    folder.mkdir()
    (folder / "hierarchy.csv").write_text("Top,Bottom\nT,A\nT,B\n")
    (folder / "hierarchy_info.json").write_text(
        json.dumps({"node_order": ["T", "A", "B"], "middle_levels": []})
    )
    matrix = np.array([[1, 1], [1, 0], [0, 1]])
    np.savetxt(folder / "sum_matrix.csv", matrix, delimiter=",")
    graphs.write_structural_graphs(folder)
    index = pd.date_range("2005-01-01", periods=300, freq="h")
    raw = np.random.default_rng(35).uniform(2, 40, size=(len(index), 2)) @ matrix.T
    pd.DataFrame(raw, index=index, columns=["T", "A", "B"]).to_csv(
        folder / SETTINGS[LOAD_2012].csv_name, index_label="timestamp"
    )
    values, params = normalize_train_only(raw)
    np.save(folder / "node_values.npy", values)
    (folder / "normalization_params.json").write_text(json.dumps(params))


class ReproductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_all_mappings_and_controls(self):
        expected = {LOAD_2012: (64, .0005, .5, 16, .6),
                    QUALIFYING: (128, .001, .9, 4, .95), FINAL: (128, .0005, .7, 96, .5)}
        for name, spec in SETTINGS.items():
            paths, order = graphs.load_hierarchy_paths(
                ROOT / "data_preparation" / name / "hierarchy.csv"
            )
            self.assertEqual(tuple(map(len, graphs.hierarchy_levels(paths))), spec.levels)
            matrix = graphs.summing_matrix(paths, order)
            published = np.loadtxt(ROOT / "data_preparation" / name / "sum_matrix.csv", delimiter=",")
            np.testing.assert_array_equal(published, matrix)
            np.testing.assert_array_equal(matrix[-len(paths):], np.eye(len(paths)))
            for mode in graphs.VALID_GRAPH_MODES:
                args = train._parse_args(["--dataset", name, "--graph-mode", mode])
                self.assertEqual(train._validate_graph_args(args)[0], mode)
                self.assertEqual((args.patch_len, args.patch_stride), (24, 12))
            args = train._parse_args(["--dataset", name, "--graph-mode", "H+S+A+D"])
            self.assertEqual((args.hidden_dim, args.learning_rate, args.static_threshold,
                              args.adaptive_top_k, args.dynamic_threshold), expected[name])

    def test_parsing(self):
        for typo in ("H+typo", "HG+S", "H+", "S+S", "H+I", "H++A"):
            with self.assertRaises(ValueError):
                graphs.normalize_graph_mode(typo)
        self.assertEqual(graphs.normalize_graph_mode("A + H"), "H+A")
        for text, order in [("Top,Middle,Bottom\nT,CT,CT\n", ["T", "CT_mid", "CT"]),
                            ("Top,Middle,Bottom\n21,,1\n", ["21", "1"])]:
            with patch.object(Path, "open", return_value=io.StringIO(text)):
                self.assertEqual(graphs.load_hierarchy_paths("test.csv")[1], order)

    def test_optional_controls(self):
        args = train._parse_args(["--residual-scale-mode", "learnable"])
        self.assertEqual(args.residual_scale_init, 0.5)
        self.assertEqual(train._parse_args([]).residual_scale_init, 1.0)
        kwargs = dict(threshold=0., include_self_loops=False, use_weights=False)
        scores = np.full((3, 3), 0.5, dtype=np.float32)
        expected = 1 - np.eye(3)
        np.testing.assert_array_equal(graphs.build_threshold_similarity_adj(scores, **kwargs),
                                      expected)
        actual = graphs.build_threshold_similarity_adj_torch(torch.from_numpy(scores), **kwargs)
        np.testing.assert_array_equal(actual.numpy(), expected)

    def test_published_2012_gap(self):
        hours = [f"h{i}" for i in range(1, 25)]
        keys = ["zone_id", "year", "month", "day"]
        rows = [[1, year, 6, 30, *([year - 2003] * 24)] for year in range(2004, 2008)]
        rows.append([1, 2008, 6, 30, *([8] * 6), *([None] * 18)])
        rows[0][-1] = None
        history = pd.DataFrame(rows, columns=keys + hours)
        solution = pd.DataFrame([[1, 2004, 6, 30, *([1] * 24)]], columns=keys + hours)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "GEFCom2012.zip"
            with ZipFile(source, "w") as archive:
                for name, frame in [("history", history), ("solution", solution)]:
                    archive.writestr(f"GEFCOM2012_Data/Load/Load_{name}.csv",
                                     frame.to_csv(index=False))
            result = _competition_days(source, ["1"], hours)
            day = result.loc[("1", 2008, 6, 30)]
            np.testing.assert_array_equal(day.to_numpy(), [8] * 6 + [2.5] * 18)

    def test_local_data_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / LOAD_2012
            fixture(folder)
            flat = HierarchicalLoadDataset(folder)
            files = [p for p in folder.iterdir() if p.name not in {"hierarchy.csv", "sum_matrix.csv"}]
            prepared = folder / "processed"
            prepared.mkdir()
            for file in files:
                file.rename(prepared / file.name)
            for directory in (folder, prepared):
                ds = HierarchicalLoadDataset(directory)
                np.testing.assert_array_equal(ds.values, flat.values)
                np.testing.assert_array_equal(ds.sum_matrix, flat.sum_matrix)
                self.assertEqual(ds.node_names, flat.node_names)
                self.assertEqual(graphs.write_structural_graphs(directory)[0].parent, prepared)
            with self.assertRaises(FileExistsError):
                prepare_dataset(LOAD_2012, output=prepared)

    def test_legacy_params_require_explicit_trust(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / LOAD_2012
            fixture(folder)
            params = folder / "normalization_params.json"
            np.save(folder / "normalization_params.npy", json.loads(params.read_text()))
            params.unlink()
            with self.assertRaisesRegex(ValueError, "trusted legacy"):
                HierarchicalLoadDataset(folder)
            ds = HierarchicalLoadDataset(folder, trust_legacy_params=True)
            self.assertIsNone(ds.observed_mask)
            self.assertIsNone(ds.build_id)

    def test_qualifying_inputs(self):
        index = pd.date_range("2005-01-01", periods=3, freq="h")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            f = folder / "NH_huorly.csv"
            f.write_text("Date,Hour,DEMAND\n2005-01-01,1,2\n2005-01-01,2,4\n2005-01-01,3,5\n")
            for filename in ("NH_huorly.csv", "NH_hourly.csv"):
                if f.name != filename:
                    f = f.rename(folder / filename)
                self.assertEqual(load_qualifying(folder, ["NH"], index).shape, (3, 1))
            f.write_text("Date,Hour,DEMAND\n2005-01-01,1.5,2\n")
            with self.assertRaisesRegex(ValueError, "Hour|hour"):
                load_qualifying(folder, ["NH"], index)
            with self.assertRaises(ValueError):
                load_qualifying(folder, ["ME"], index)
            with self.assertRaises(ValueError):
                check_hourly(pd.Series([2., 5.], index=index[[0, 2]]), index, "gap")

    def test_causality(self):
        raw = np.arange(200, dtype=float).reshape(100, 2)
        _, before = normalize_train_only(raw)
        raw[80:] *= 200
        self.assertEqual(normalize_train_only(raw)[1], before)
        raw[38, 0] = np.nan
        filled, _, lineage = causal_fill(pd.DataFrame(
            raw, index=pd.date_range("2005-01-01", periods=100, freq="h")
        ))
        self.assertEqual(lineage[0]["donor_positions"], [14])
        self.assertEqual(filled.iloc[38, 0], raw[14, 0])

    def test_loader_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / LOAD_2012
            fixture(folder)
            ds = HierarchicalLoadDataset(folder)
            tr, val, test, meta = ds.make_splits()
            self.assertEqual(meta["dropped_boundary_origins"], 46)
            self.assertLess(tr.target_timestamps[-1][-1], val.target_timestamps[0][0])
            self.assertLess(val.target_timestamps[-1][-1], test.target_timestamps[0][0])
            name = folder / SETTINGS[LOAD_2012].csv_name
            df = pd.read_csv(name, index_col=0, parse_dates=True)
            df.index = df.index[:100].append(df.index[100:] + pd.Timedelta(hours=1))
            df.to_csv(name)
            with self.assertRaisesRegex(ValueError, "hourly"):
                HierarchicalLoadDataset(folder)
            (folder / "hierarchy_info.json").write_text('{"node_order":["T","B","A"]}')
            with self.assertRaisesRegex(ValueError, "order"):
                graphs.write_structural_graphs(folder)

    def test_hierarchy_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / LOAD_2012
            fixture(folder)
            np.save(folder / "adj_hierarchy.npy", np.eye(3))
            with self.assertRaisesRegex(ValueError, "adj_hierarchy"):
                HierarchicalLoadDataset(folder)
            graphs.write_structural_graphs(folder)
            (folder / "hierarchy_info.json").write_text('{"node_order":["T","A","B"]}')
            with self.assertRaisesRegex(ValueError, "middle_levels"):
                HierarchicalLoadDataset(folder)

    def test_patch_contrast_and_gradients(self):
        x = torch.tensor([[[1., 2., 3.], [2., 2., 2.]]])
        u = LAGTCN._patch_input(x)
        torch.testing.assert_close(u[0, 1], x[0, 1])
        torch.testing.assert_close(u[0, 0], x[0, 0] + (x[0, 0] - 2) / (2/3)**.5)
        for mode in sorted(graphs.VALID_GRAPH_MODES):
            m = LAGTCN(5, 1, 64, 24, 2, 0., 1., 168)
            m.set_graph_config(dict(graph_mode=mode, adaptive_top_k=2,
                                    static_threshold=.5, dynamic_threshold=.5))
            m.set_static_graph_sources(np.eye(5), np.eye(5))
            m.set_hierarchy_metadata(np.vstack([np.ones(4), np.eye(4)]), [], 1)
            y = m(torch.randn(2, 5, 1, 168))
            y.sum().backward()
            self.assertEqual(tuple(y.shape), (2, 5, 24))
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()
                                if p.grad is not None))

    def test_score_and_covariance(self):
        truth = np.array([[[1., 9.]]])
        values = forecast_metrics(truth, np.array([[[0., 9.]]]), scale=np.array([2.]))
        self.assertEqual(values["wape_pct"], 10.)
        self.assertEqual(values["smase"], .25)
        np.testing.assert_array_equal(seasonal_scale(np.arange(30.)[:, None]), [24.])
        residuals = np.random.default_rng(42).normal(size=(16, 3, 2))
        residuals[:, :, 1] *= 3
        weights = rec.estimate_mint_shrink_weight(np.zeros_like(residuals), residuals)
        self.assertEqual(weights.shape, (2, 3, 3))
        for h in range(2):
            expected = LedoitWolf().fit(residuals[:, :, h]).covariance_
            np.testing.assert_allclose(weights[h], expected)
        with self.assertRaises(ValueError):
            rec.reconcile_td_fp(np.ones((2, 3)), np.array([[1, 0], [1, 0], [0, 1]]))

    def test_nonnegative_solver(self):
        matrix = np.array([[1., 1.], [1., 0.], [0., 1.]])
        base = np.array([[1., -4., 10.], [3., 1., 2.]])
        result, diag = rec.reconcile_mint_shrink(base, matrix, mint_weight=np.eye(3)[None])
        # For origin 0 the constrained optimum has b1=0, b2=(1+10)/2.
        np.testing.assert_allclose(result[:, :, 0], [[5.5, 0., 5.5], [3., 1., 2.]])
        self.assertEqual(diag["n_nnls_solves"], 1)
        self.assertEqual(diag["n_failures"], 0)
        td, _ = rec.reconcile_td_fp(np.array([[6., -3., 0.], [-1., 3., 1.]]), matrix)
        np.testing.assert_array_equal(td[:, :, 0], [[6., 3., 3.], [0., 0., 0.]])

    def test_training_and_reconciliation(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / LOAD_2012
            fixture(folder)
            matrix = np.loadtxt(folder / "sum_matrix.csv", delimiter=",")
            write_provenance(folder, replace(SETTINGS[LOAD_2012], hours=300), {}, "synthetic",
                             [{"position": 270, "node_index": 1}], matrix)
            mask = HierarchicalLoadDataset(folder).observed_mask
            np.testing.assert_array_equal(mask[270], [False, True, False])
            out = folder / "run"
            args = ["train", "--device", "cpu", "--epochs", "1", "--batch-size", "4",
                    "--data-root", tmp, "--output-dir", str(out), "--gradient-accumulation-steps", "3"]
            with patch.object(sys, "argv", args):
                train.main()
            config = json.loads((out / "config.json").read_text())
            self.assertEqual(config["max_grad_norm"], 5.0)
            scores = json.loads((out / "metrics.json").read_text())
            for split in ("validation", "test"):
                self.assertEqual(scores[split]["build_id"], config["build_id"])
            base, val = out / "base_predictions.npz", out / "validation_predictions.npz"
            common = ["--base-archive", str(base), "--sum-matrix", str(folder / "sum_matrix.csv")]
            for method in rec.METHODS:
                result = out / (method + ".npz")
                flags = ["--validation-archive", str(val)] if method == "mint_shrink" else []
                rec.main([*common, "--method", method, "--output", str(result), *flags])
                with np.load(result) as archive:
                    self.assertEqual(archive["build_id"].item(), config["build_id"])
                    self.assertEqual((~archive["observed_mask"]).sum(), 2)
                    pred = archive["predictions"]
                    self.assertGreaterEqual(pred.min(), 0.)
                    np.testing.assert_allclose(pred[:, 0], pred[:, 1:].sum(axis=1))
                stats = json.loads(result.with_suffix(".json").read_text())
                self.assertEqual(len(stats["metrics"]["by_lead"]), 24)
                self.assertEqual(stats["metrics"]["target_coverage"]["flagged_cells"], 2)
                self.assertEqual(stats["n_failures"], 0)
            with np.load(val) as data:
                original = dict(data)
            bad = out / "wrong.npz"
            for field, value in [("node_names", ["T", "B", "A"]), ("run_id", "other"),
                                 ("build_id", "other"), ("observed_mask", np.zeros(2)),
                                 ("target_timestamps", original["target_timestamps"] + np.timedelta64(30, "h")),
                                 ("split", "test")]:
                np.savez(bad, **{**original, field: value})
                with self.assertRaises(ValueError, msg=field):
                    rec.main([*common, "--method", "mint_shrink", "--validation-archive",
                              str(bad), "--output", str(out / "reject.npz")])
            for key in ("run_id", "split", "sum_matrix"):
                np.savez(bad, **{k: v for k, v in original.items() if k != key})
                with self.assertRaisesRegex(ValueError, key):
                    rec.main([*common, "--method", "mint_shrink", "--validation-archive",
                              str(bad), "--output", str(out / "reject.npz")])
            with self.assertRaisesRegex(ValueError, "same file"):
                rec.main([*common, "--method", "mint_shrink", "--validation-archive",
                          str(base), "--output", str(out / "reject.npz")])


if __name__ == "__main__":
    unittest.main()
