"""Check YAML workflow selection without constructing models or starting training."""

import copy
import importlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.FeatureProbe import CRMProbe, ComplexSpectrumProbe
from models.JNF_CORE_v1_probe import CORE as JNFModel
from models.SpatialNet_CORE_v3_probe import CORE as SpatialModel
from utils.data.dataloader_extraction import ExtractionDataset
from utils.losses.loss_hybrid import HybridLoss
from utils.losses.loss_probe import ProbeLoss
from utils.training.probe_training_config import load_probe_training_config
from utils.training.training_queue import _prepare_jobs


CONFIGS = PROJECT_ROOT / "configs" / "training"
CASES = (
    ("2D", "jnf_probe", "extraction_2d", JNFModel, CRMProbe),
    ("3D", "spatial_probe", "extraction_3d", SpatialModel, ComplexSpectrumProbe),
)


class ProbeYamlFixtures(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)

    @staticmethod
    def document(dimension="2D", *, probe=True):
        suffix = "_probe" if probe else ""
        return yaml.safe_load((CONFIGS / f"cfg_train_{dimension}{suffix}.yaml").read_text())

    def write_document(self, document, name="config.yaml"):
        path = self.folder / name
        path.write_text(yaml.safe_dump(document, allow_unicode=True, sort_keys=False))
        return path

    @staticmethod
    def load(path, dimension="2D", **options):
        _, _, task, model, probe = next(case for case in CASES if case[0] == dimension)
        # The real loader checks actual constructor signatures, not dummy permissive kwargs.
        # It must only inspect these classes; no model, loss or Dataset is instantiated.
        return load_probe_training_config(
            path, model, ExtractionDataset, HybridLoss, probe, ProbeLoss, task, **options,
        )

    @staticmethod
    def prepare(path, dimension="2D", *, probe=True, **options):
        suffix = "_probe" if probe else ""
        job = {
            "name": "yaml_workflow_test",
            "entry": f"scripts/training/train_{dimension}{suffix}.py",
            "config_path": str(path),
            **options,
        }
        return _prepare_jobs({"jobs": [job]}, gpu_count=1)[0]


class WorkflowLoadingTests(ProbeYamlFixtures):
    def test_repository_yamls_select_both_workflows_with_real_signatures(self):
        for dimension, kind, task, _, _ in CASES:
            with self.subTest(dimension=dimension):
                config = self.load(CONFIGS / f"cfg_train_{dimension}_probe.yaml", dimension)
                self.assertEqual(config["workflow_kind"], kind)
                self.assertEqual(config["task"], task)
                self.assertEqual(config["probe"]["feature_names"], self.document(dimension)["probe"]["feature_names"])

    def test_actual_entries_pass_yaml_workflow_to_launcher(self):
        for dimension, kind, task, _, _ in CASES:
            with self.subTest(dimension=dimension):
                entry = importlib.import_module(f"scripts.training.train_{dimension}_probe")
                sentinel = object()
                with patch.object(entry, "launch_training", return_value=sentinel) as launch:
                    result = entry.main()
                self.assertIs(result, sentinel)
                launch.assert_called_once()
                _, config = launch.call_args.args
                self.assertEqual(config["workflow_kind"], kind)
                self.assertEqual(config["task"], task)

    def test_missing_workflow_is_rejected(self):
        document = self.document()
        document.pop("workflow_kind")
        with self.assertRaisesRegex(ValueError, "workflow_kind"):
            self.load(self.write_document(document))

    def test_unknown_or_nonstring_workflow_is_rejected(self):
        for value in (None, False, 10, [], {}, "normal", "unknown_probe"):
            with self.subTest(value=value):
                document = self.document()
                document["workflow_kind"] = value
                with self.assertRaisesRegex(ValueError, "workflow_kind"):
                    self.load(self.write_document(document))

    def test_workflow_must_match_the_entry_task(self):
        for dimension, wrong_kind in (("2D", "spatial_probe"), ("3D", "jnf_probe")):
            with self.subTest(dimension=dimension):
                document = self.document(dimension)
                document["workflow_kind"] = wrong_kind
                with self.assertRaisesRegex(ValueError, "workflow_kind"):
                    self.load(self.write_document(document), dimension)

    def test_overrides_are_applied_before_workflow_selection(self):
        document = self.document()
        document["workflow_kind"] = "invalid_before_override"
        config = self.load(self.write_document(document), overrides={"workflow_kind": "jnf_probe"})
        self.assertEqual(config["workflow_kind"], "jnf_probe")

    def test_replacement_is_applied_before_workflow_selection_and_override(self):
        document = self.document()
        document["workflow_kind"] = "invalid_before_replacement"
        path = self.write_document(document)
        config = self.load(path, replace_sections={"workflow_kind": "jnf_probe"})
        self.assertEqual(config["workflow_kind"], "jnf_probe")
        with self.assertRaisesRegex(ValueError, "workflow_kind"):
            self.load(path, replace_sections={"workflow_kind": "jnf_probe"},
                      overrides={"workflow_kind": "invalid_final_override"})

    def test_resolved_workflow_survives_saved_config_roundtrip(self):
        for dimension, kind, _, _, _ in CASES:
            with self.subTest(dimension=dimension):
                original = self.load(CONFIGS / f"cfg_train_{dimension}_probe.yaml", dimension)
                saved = self.write_document(original, f"saved_{dimension}.yaml")
                restored = self.load(saved, dimension)
                self.assertEqual(restored["workflow_kind"], kind)
                self.assertEqual(restored, original)


class QueueWorkflowTests(ProbeYamlFixtures):
    def test_both_probe_queues_include_stage_two_epochs(self):
        for dimension, kind, _, _, _ in CASES:
            with self.subTest(dimension=dimension):
                document = self.document(dimension)
                prepared = self.prepare(CONFIGS / f"cfg_train_{dimension}_probe.yaml", dimension)
                self.assertEqual(prepared["configuration"]["workflow_kind"], kind)
                self.assertEqual(prepared["target_epochs"], document["trainer"]["epochs"] + document["probe"]["epochs"])

    def test_spatial_ablation_counts_only_base_epochs(self):
        document = self.document("3D")
        prepared = self.prepare(CONFIGS / "cfg_train_3D_probe.yaml", "3D",
                                overrides={"network_config": {"doa_injection_depth": 5}})
        self.assertEqual(prepared["configuration"]["workflow_kind"], "spatial_probe")
        self.assertEqual(prepared["target_epochs"], document["trainer"]["epochs"])

    def test_normal_queue_remains_normal_without_workflow_field(self):
        document = self.document(probe=False)
        prepared = self.prepare(CONFIGS / "cfg_train_2D.yaml", probe=False)
        self.assertNotIn("workflow_kind", prepared["configuration"])
        self.assertEqual(prepared["target_epochs"], document["trainer"]["epochs"])

    def test_probe_without_yaml_kind_is_not_silently_treated_as_normal(self):
        document = self.document()
        document.pop("workflow_kind")
        with self.assertRaisesRegex(ValueError, "workflow_kind"):
            self.prepare(self.write_document(document))

    def test_queue_selects_workflow_after_overrides_and_replacements(self):
        document = self.document()
        document["workflow_kind"] = "invalid_before_merge"
        path = self.write_document(document)
        prepared = self.prepare(path, replace_sections={"workflow_kind": "invalid_replacement"},
                                overrides={"workflow_kind": "jnf_probe", "trainer": {"epochs": 7}, "probe": {"epochs": 3}})
        self.assertEqual(prepared["configuration"]["workflow_kind"], "jnf_probe")
        self.assertEqual(prepared["target_epochs"], 10)

    def test_queue_rejects_invalid_workflow_and_noninteger_probe_epochs(self):
        for overrides in ({"workflow_kind": "unknown_probe"}, {"workflow_kind": []}, {"probe": {"epochs": 2.5}}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.prepare(CONFIGS / "cfg_train_2D_probe.yaml", overrides=overrides)

    def test_normal_entry_cannot_be_mislabeled_as_probe(self):
        document = self.document(probe=False)
        document["workflow_kind"] = "jnf_probe"
        document["probe"] = copy.deepcopy(self.document()["probe"])
        with self.assertRaisesRegex(ValueError, "workflow_kind|Probe|入口"):
            self.prepare(self.write_document(document), probe=False)


if __name__ == "__main__":
    unittest.main()
