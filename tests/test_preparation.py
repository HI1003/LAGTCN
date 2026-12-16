"""Offline regression tests for source selection, masks and archive readers."""
import io
import json
import tempfile
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from data_preparation.prepare import (
    _competition_days, _publish_new_build, _read_inputs, load_qualifying, prepare_dataset,
)
from lagtcn.data import HierarchicalLoadDataset
from lagtcn.graphs import hierarchy_levels, load_hierarchy_paths
from lagtcn.metrics import score_forecast
from lagtcn.provenance import sha256
from lagtcn.settings import FINAL, LOAD_2012, QUALIFYING, SETTINGS

ROOT = Path(__file__).resolve().parents[1] / "data_preparation"


def bottom_nodes(dataset):
    return hierarchy_levels(load_hierarchy_paths(ROOT / dataset / "hierarchy.csv")[0])[-1]


def nested_archive(folder, match, members):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as inner:
        for name, contents in members.items():
            inner.writestr(name, contents)
    source = folder / "Data.zip"
    with ZipFile(source, "w") as outer:
        outer.writestr(f"GEFCom2017 {match} Match.zip", buffer.getvalue())
    return source


class PreparationTests(unittest.TestCase):
    def test_2012_gap_and_external_completion(self):
        index = pd.date_range("2004-01-01", periods=SETTINGS[LOAD_2012].hours, freq="h")
        days = index[::24]
        table = pd.DataFrame(dict(zone_id=1, year=days.year, month=days.month, day=days.day))
        for h in range(1, 25):
            table[f"h{h}"] = days.year - 2000 + h
        gap = days.get_loc("2008-06-30")
        history = table.copy()
        history.loc[gap, "h7":] = np.nan
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "GEFCom2012.zip"
            csv = Path(tmp) / "Load_GEFCom2012.csv"
            table.to_csv(csv, index=False)
            with ZipFile(archive, "w") as z:
                z.writestr("GEFCOM2012_Data/Load/Load_history.csv", history.to_csv(index=False))
                z.writestr("GEFCOM2012_Data/Load/Load_solution.csv", table[:1].to_csv(index=False))
            loads, inputs, reader, cells = _read_inputs(LOAD_2012, archive, ["1"], index)
            self.assertEqual(reader, "competition_zip")
            self.assertEqual(inputs, {archive.name: sha256(archive)})
            self.assertEqual(len(cells), 18)
            self.assertEqual(cells[0]["timestamp"], "2008-06-30 06:00:00")
            self.assertEqual(cells[-1]["timestamp"], "2008-06-30 23:00:00")
            self.assertEqual(loads.iloc[cells[0]["position"], 0], 12.5)
            self.assertEqual(index[cells[0]["donor_positions"]].year.tolist(), list(range(2004, 2008)))
            _, _, reader, cells = _read_inputs(LOAD_2012, csv, ["1"], index)
            self.assertEqual(reader, "completed_daily_csv")
            self.assertEqual(len(cells), 18)
            self.assertTrue(all(not c["donor_positions"] and
                                c["method"] == "external_completion_unknown" for c in cells))

    def test_2012_inconsistent_solution(self):
        hours = [f"h{i}" for i in range(1, 25)]
        history = pd.DataFrame([[1, 2008, 6, 30, *([1] * 24)]],
                               columns=["zone_id", "year", "month", "day", *hours])
        for column, value, message in [("day", 29, "outside"), ("h1", 2, "conflicting")]:
            with self.subTest(column=column):
                source = io.BytesIO()
                solution = history.copy()
                solution[column] = value
                with ZipFile(source, "w") as z:
                    for name, frame in [("history", history), ("solution", solution)]:
                        z.writestr(f"GEFCOM2012_Data/Load/Load_{name}.csv", frame.to_csv(index=False))
                with self.assertRaisesRegex(ValueError, message):
                    _competition_days(source, ["1"], hours)

    def test_publish_retries_only_transient_windows_errors(self):
        with tempfile.TemporaryDirectory() as tmp, patch("data_preparation.prepare.time.sleep"):
            stage, target = Path(tmp) / "stage", Path(tmp) / "target"
            stage.mkdir()
            locked = PermissionError("busy")
            locked.winerror = 5
            with patch.object(Path, "rename", side_effect=[locked, target]) as rename:
                _publish_new_build(stage, target)
                self.assertEqual(rename.call_count, 2)
            with patch.object(Path, "rename", side_effect=locked) as rename:
                with self.assertRaises(PermissionError):
                    _publish_new_build(stage, target)
                self.assertEqual(rename.call_count, 4)
            with patch.object(Path, "rename", side_effect=PermissionError("denied")) as rename:
                with self.assertRaises(PermissionError):
                    _publish_new_build(stage, target)
                self.assertEqual(rename.call_count, 1)
            target.mkdir()
            with self.assertRaises(FileExistsError):
                _publish_new_build(stage, target)
            self.assertTrue(stage.is_dir())

    def test_mask_reports_coverage_without_filtering_scores(self):
        truth = np.ones((3, 3, 2))
        mask = np.ones_like(truth, dtype=bool)
        mask[1, :2, 0] = False
        args = (truth, mask.astype(float), np.array([[1, 1], [1, 0], [0, 1]]),
                np.ones(3), [0, 1, 1])
        result = score_forecast(*args, observed_mask=mask)
        self.assertEqual(result.pop("target_coverage"), dict(
            total_cells=18, flagged_cells=2, total_origins=3, flagged_origins=1
        ))
        self.assertEqual(result, score_forecast(*args))
        self.assertGreater(result["wape"], 0)

    @unittest.skipUnless(all(find_spec(m) for m in ("xlwt", "xlrd", "openpyxl")), "install .[test]")
    def test_qualifying_archive(self):
        import openpyxl
        import xlwt

        bottom = bottom_nodes(QUALIFYING)
        aliases = {"NEMASSBOST": "NEMA", "WCMASS": "WCMA", "SEMASS": "SEMA"}
        # Use one consecutive synthetic hour per annual workbook.
        index = pd.date_range("2003-03-01", periods=15, freq="h")
        members = {}
        for hour, year in enumerate(range(2003, 2018), 1):
            modern = year == 2017
            book = openpyxl.Workbook() if modern else xlwt.Workbook()
            if modern:
                book.remove(book.active)
            for col, name in enumerate(bottom):
                sheet = name if year < 2016 else aliases.get(name, name)
                headers = (["Date", "Hour", "-", "DEMAND"] if year < 2016
                           else ["Date", "Hr_End", "-", "RT_Demand"])
                rows = [headers, ["2003-03-01", hour, 0, col + 1.005]]
                if modern:
                    ws = book.create_sheet(sheet)
                    for row in rows:
                        ws.append(row)
                else:
                    ws = book.add_sheet(sheet)
                    for i, row in enumerate(rows):
                        for j, value in enumerate(row):
                            ws.write(i, j, value)
            content = io.BytesIO()
            book.save(content)
            members[f"{year}_smd_hourly." + ("xlsx" if modern else "xls")] = content.getvalue()
        with tempfile.TemporaryDirectory() as tmp:
            source = nested_archive(Path(tmp), "Qualifying", members)
            frame = load_qualifying(source, bottom, index)
            self.assertEqual(list(frame.columns), bottom)
            np.testing.assert_allclose(frame.iloc[12], np.arange(8) + 1.005)
            for i in (13, 14):
                np.testing.assert_allclose(frame.iloc[i], np.arange(8) + 1.01)
            spec = replace(SETTINGS[QUALIFYING], hours=len(index))
            with patch.dict(SETTINGS, {QUALIFYING: spec}):
                with self.assertRaisesRegex(ValueError, "dataset directory name"):
                    prepare_dataset(QUALIFYING, source, output=Path(tmp) / "wrong_name")
                folder = prepare_dataset(QUALIFYING, source, output=Path(tmp) / QUALIFYING)
                ds = HierarchicalLoadDataset(folder)
                self.assertEqual(ds.values.shape, (15, 15, 1))
                np.testing.assert_allclose(ds.raw_values[:, -8:], frame.to_numpy())
                self.assertTrue(ds.observed_mask.all())
                self.assertEqual(len(ds.make_splits(1, 1)[2]), 2)
                lineage = folder / "imputation_lineage.json"
                self.assertEqual(json.loads(lineage.read_text()), [])
                lineage.unlink()
                with self.assertRaisesRegex(ValueError, "missing imputation_lineage"):
                    HierarchicalLoadDataset(folder)
            ws["D2"] = 1.0049
            content = io.BytesIO()
            book.save(content)
            members["2017_smd_hourly.xlsx"] = content.getvalue()
            source = nested_archive(Path(tmp), "Qualifying", members)
            with self.assertRaisesRegex(ValueError, "thousandths"):
                load_qualifying(source, bottom, index)

    @unittest.skipUnless(find_spec("openpyxl"), "install .[test]")
    def test_final_archive_build_and_reload(self):
        from openpyxl import Workbook

        bottom = bottom_nodes(FINAL)
        spec = replace(SETTINGS[FINAL], hours=480)
        missing_days = [1, 3, 5, 7, 9, 11, 17]

        def workbook():
            book = Workbook(write_only=True)
            sheet = book.create_sheet()
            sheet.append(["meter_id", "date", *[f"h{i}" for i in range(1, 25)]])
            for day, stamp in enumerate(pd.date_range(spec.first_day, periods=20)):
                for col, name in enumerate(bottom):
                    loads = [col + h + day for h in range(24)]
                    if day in missing_days:
                        loads[2] = None
                    sheet.append([name.zfill(4), stamp.to_pydatetime(), *loads])
            content = io.BytesIO()
            book.save(content)
            return content.getvalue()

        with tempfile.TemporaryDirectory() as tmp, patch.dict(SETTINGS, {FINAL: spec}):
            root = Path(tmp)
            raw = workbook()
            source = nested_archive(root, "Final", {"load.xlsx": raw})
            folder = prepare_dataset(FINAL, source, output=root / FINAL)
            ds = HierarchicalLoadDataset(folder)
            self.assertEqual(ds.values.shape, (480, 158, 1))
            self.assertEqual(ds.raw_values[26, -141], 2)
            self.assertEqual(np.flatnonzero(~ds.observed_mask.all(axis=1)).tolist(),
                             [day * 24 + 2 for day in missing_days])
            self.assertEqual((~ds.observed_mask).sum(), 7 * 158)
            cells = json.loads((folder / "imputation_lineage.json").read_text())
            self.assertEqual(len(cells), 987)
            self.assertEqual(cells[0]["method"], "observed_lag_24")
            self.assertEqual(cells[-1]["method"], "observed_lag_168")
            self.assertEqual(cells[-1]["split"], "validation")
            _, val, test, _ = ds.make_splits()
            self.assertTrue(ds.target_mask(test).all())
            self.assertEqual((~ds.target_mask(val)).sum(), 22 * 158)
            info = json.loads((folder / "data_provenance.json").read_text())
            self.assertEqual(info["inputs"], {"Data.zip": sha256(source)})
            self.assertEqual(ds.build_id, info["build_id"])
            original = root / "load.xlsx"
            original.write_bytes(raw)
            other = prepare_dataset(FINAL, original, output=root / "separate" / FINAL)
            other_ds = HierarchicalLoadDataset(other)
            np.testing.assert_array_equal(ds.values, other_ds.values)
            self.assertNotEqual(ds.build_id, other_ds.build_id)
            with self.assertRaises(FileExistsError):
                prepare_dataset(FINAL, source, output=folder)
            (folder / "imputation_lineage.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "imputation_lineage"):
                HierarchicalLoadDataset(folder)
            missing_days[-1] = 18
            bad = nested_archive(root, "Final", {"load.xlsx": workbook()})
            with self.assertRaisesRegex(ValueError, "before test"):
                prepare_dataset(FINAL, bad, output=root / "bad" / FINAL)
            self.assertFalse((root / "bad" / FINAL).exists())
