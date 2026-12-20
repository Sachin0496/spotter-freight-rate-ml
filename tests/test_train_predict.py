"""Exercise the submission path with saved rates, without fitting any models."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src import train_predict
from src.data import load_datasets


class PredictionExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.val, cls.template, cls.december = load_datasets()
        cls.validation_rates = pd.read_csv(train_predict.ROOT / "validation_predictions.csv").set_index("load_id")
        cls.chart_rates = pd.read_csv(train_predict.ROOT / "data/december_chart_inputs.csv").set_index("date")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "data").mkdir()
        self.validation_path = self.root / "validation_predictions.csv"
        self.chart_path = self.root / "data/december_chart_inputs.csv"
        self.validation_path.write_text("previous validation")
        self.chart_path.write_text("previous chart")
        self.template = self.template.copy()
        self.december = self.december.copy()
        self.validation_rates = self.validation_rates.copy()
        self.chart_rates = self.chart_rates.copy()

    def replay(self):
        def predict(rows):
            if "load_id" in rows:
                return rows["load_id"].map(self.validation_rates["predicted_rate"]).to_numpy()
            return rows["date"].map(self.chart_rates["predicted_rate"]).to_numpy()

        features = Mock(train_clean_mask_=np.ones(len(self.train), dtype=bool))
        features.transform.side_effect = lambda rows, is_train: rows
        model = Mock()
        model.predict_rate.side_effect = predict
        inputs = (self.train, self.val, self.template, self.december)
        with (
            patch.multiple(train_predict, ROOT=self.root, ARTIFACTS_DIR=self.root, ENSEMBLE_WEIGHTS=[("replay", 1.0)]),
            patch.object(train_predict, "load_datasets", return_value=inputs),
            patch.object(train_predict, "FreightFeatureBuilder") as builder,
            patch.object(train_predict, "build_model", return_value=model),
            redirect_stdout(io.StringIO()),
        ):
            builder.return_value.fit.return_value = features
            train_predict.main()

    def assert_rejected(self, error, field):
        with self.assertRaisesRegex(error, field):
            self.replay()
        self.assertEqual(self.validation_path.read_text(), "previous validation")
        self.assertEqual(self.chart_path.read_text(), "previous chart")
        self.assertFalse((self.root / "final_prediction_summary.json").exists())

    def test_duplicate_template_id(self):
        self.template.loc[0, "load_id"] = self.template.loc[1, "load_id"]
        self.assert_rejected(ValueError, "prediction template")

    def test_repeated_validation_load(self):
        self.val = pd.concat([self.val, self.val.iloc[:1]], ignore_index=True)
        self.assert_rejected(ValueError, "validation data")

    def test_infinite_validation_rate(self):
        self.validation_rates.at["TE-000001", "predicted_rate"] = np.inf
        self.assert_rejected(SystemExit, "predicted_rate")

    def test_december_rate_rounds_to_zero(self):
        self.chart_rates.at["2025-12-01", "predicted_rate"] = 0.004
        self.assert_rejected(SystemExit, "December predicted_rate")

    def test_duplicate_december_date(self):
        self.december.loc[0, "date"] = self.december.loc[1, "date"]
        self.assert_rejected(ValueError, "December inputs")

    def test_wrong_fixed_lane(self):
        self.december.loc[0, "distance"] = 361
        self.assert_rejected(SystemExit, "December distance")

    def test_shuffled_templates_preserve_load_alignment_and_calendar_statistics(self):
        self.template = self.template.iloc[::-1]
        self.december = self.december.iloc[::-1]
        self.replay()
        saved = pd.read_csv(self.validation_path)
        self.assertEqual(saved["load_id"].tolist(), self.template["load_id"].tolist())
        pd.testing.assert_frame_equal(saved.set_index("load_id").sort_index(), self.validation_rates.sort_index())
        summary = json.loads((self.root / "final_prediction_summary.json").read_text())
        for section in (summary["december_chart_stats"], summary["component_dec_summary"]["replay"]):
            for day in ("01", "15", "31"):
                self.assertEqual(section[f"dec{day}"], self.chart_rates.at[f"2025-12-{day}", "predicted_rate"])
        pd.testing.assert_frame_equal(pd.read_csv(self.chart_path).set_index("date"), self.chart_rates)
