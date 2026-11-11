"""Standard-library contract tests; never import or execute the archived cores."""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "tandem_ta.py"
SPEC = importlib.util.spec_from_file_location("tandem_ta_launcher", SCRIPT)
launcher = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = launcher
SPEC.loader.exec_module(launcher)


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.repo = self.root / "repo"
        self.config_dir = self.repo / "configs"
        self.config_dir.mkdir(parents=True)
        self.paths = self.config_dir / "paths.local.json"
        self.raw = {key: "../../resources/" + key for key in launcher.DATA_KEYS}
        self.raw["work_root"] = "../work"
        self.raw["path_map"] = {"/original/data": "../../relocated-data"}
        self.write_paths()

    def write_paths(self):
        self.paths.write_text(json.dumps(self.raw), encoding="utf-8")

    def settings(self):
        return launcher.load_settings(str(self.paths), self.repo)

    def args(self, method="Single15", operation="train", *extra):
        return launcher.make_parser().parse_args([
            "run", "--method", method, "--operation", operation,
            "--paths", str(self.paths), *extra,
        ])

    def plan(self, method="Single15", operation="train", *extra):
        return launcher.build_plan(self.args(method, operation, *extra), self.settings(), self.repo)

    def test_config_resolves_relative_paths_and_path_map(self):
        settings = self.settings()
        self.assertEqual(settings.work_root, self.repo / "work")
        self.assertEqual(Path(settings.data["dataset_root"]), self.root / "resources" / "dataset_root")
        self.assertEqual(Path(settings.data["path_map"]["/original/data"]), self.root / "relocated-data")
        target = launcher.write_config(settings)
        self.assertEqual(target, self.repo / "work" / "configs" / "data.json")
        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), settings.data)

    def test_configure_dry_run_does_not_create_work(self):
        with contextlib.redirect_stdout(io.StringIO()):
            result = launcher.main(["configure", "--paths", str(self.paths), "--dry-run"])
        self.assertEqual(result, 0)
        self.assertFalse((self.repo / "work").exists())

    def test_missing_or_unknown_settings_are_rejected(self):
        del self.raw["stage1_best"]
        self.write_paths()
        with self.assertRaisesRegex(launcher.LauncherError, "stage1_best"):
            self.settings()
        self.raw["stage1_best"] = "SET_ME"
        self.raw["typo_root"] = "typo"
        self.write_paths()
        with self.assertRaisesRegex(launcher.LauncherError, "Unknown"):
            self.settings()

    def test_work_and_output_cannot_use_original_resource_directories(self):
        self.raw["work_root"] = self.raw["project_root"] + "/work"
        self.write_paths()
        with self.assertRaisesRegex(launcher.LauncherError, "input resource"):
            self.settings()
        self.raw["work_root"] = "../work"
        self.write_paths()
        with self.assertRaisesRegex(launcher.LauncherError, "input resource"):
            self.plan("FiveScale", "train", "--output", str(self.root / "resources" / "project_root" / "model"))
        with self.assertRaisesRegex(launcher.LauncherError, "input resource"):
            self.plan("FiveScale", "train", "--output", str(self.repo / "reproduction" / "training" / "run"))

    def test_exact_method_core_and_training_flags(self):
        for name, method in launcher.METHODS.items():
            with self.subTest(method=name):
                extra = ["--scale-selection", str(self.root / "selection" / "selected.json")] if method.single_scale else []
                plan = self.plan(name, "train", *extra)
                self.assertEqual(plan.cwd.name, method.core)
                self.assertEqual(plan.command[plan.command.index("--experiment") + 1], method.experiment)
                self.assertEqual(plan.environment["PYTHONPATH"].split(os.pathsep)[0], str(plan.cwd))
                self.assertEqual(plan.environment["PYTHONDONTWRITEBYTECODE"], "1")
                self.assertEqual("--no-background" in plan.command, method.no_background)
                if method.single_scale:
                    self.assertEqual(plan.command[plan.command.index("--single-scale") + 1], "15")
                if method.observation_ablation:
                    self.assertEqual(plan.command[plan.command.index("--observation-ablation") + 1], "zero_single15")
                    self.assertIn("--compile", plan.command)

    def test_single_scale_receipt_and_candidate_workflow(self):
        with self.assertRaisesRegex(launcher.LauncherError, "scale-selection"):
            self.plan()
        for scale in (5, 15, 30, 50, 100):
            plan = self.plan("Single15", "train", "--single-scale-candidate", "--candidate-scale", str(scale))
            self.assertIn("--single-scale-candidate", plan.command)
            self.assertEqual(plan.output.name, f"S_scale{scale}_seed2026")
        with self.assertRaisesRegex(launcher.LauncherError, "restricted"):
            self.plan("Single15", "train", "--single-scale-candidate", "--seed", "2027")

    def test_paper_training_defaults_use_two_cuda_ranks_and_explicit_policy(self):
        for name in ("FiveScale", "Direct-DL", "InSampleBG"):
            with self.subTest(method=name):
                plan = self.plan(name, "train")
                self.assertEqual(plan.command[:7], [sys.executable, "-m", "torch.distributed.run",
                                                    "--standalone", "--nproc_per_node=2", "-m",
                                                    "tandem_reset.train"])
                for flag, value in (("--device", "cuda"), ("--precision", "bf16"),
                                    ("--compile-mode", "default"), ("--microbatch", "1"),
                                    ("--workers", "6")):
                    self.assertEqual(plan.command[plan.command.index(flag) + 1], value)
                self.assertEqual(plan.command.count("--compile"), 1)

    def test_nosmooth_default_uses_one_rank_and_the_frozen_policy(self):
        plan = self.plan("Single15-NoSmooth", "train", "--scale-selection",
                         str(self.root / "selection" / "selected.json"))
        self.assertEqual(plan.command[:3], [sys.executable, "-m", "tandem_reset.train"])
        self.assertNotIn("torch.distributed.run", plan.command)
        for flag, value in (("--precision", "bf16"), ("--compile-mode", "default"),
                            ("--microbatch", "1"), ("--workers", "6")):
            self.assertEqual(plan.command[plan.command.index(flag) + 1], value)
        self.assertEqual(plan.command.count("--compile"), 1)

    def test_gpu_overrides_reject_invalid_cpu_ddp_and_nosmooth_counts(self):
        with self.assertRaisesRegex(launcher.LauncherError, "CPU training requires --gpus 1"):
            self.plan("FiveScale", "train", "--device", "cpu")
        with self.assertRaisesRegex(launcher.LauncherError, "requires --gpus 1"):
            self.plan("Single15-NoSmooth", "train", "--gpus", "2")
        with self.assertRaisesRegex(launcher.LauncherError, "at least 1"):
            self.plan("FiveScale", "train", "--gpus", "0")
        with self.assertRaisesRegex(launcher.LauncherError, "not valid"):
            self.plan("Single15", "audit", "--gpus", "1")
        plan = self.plan("FiveScale", "train", "--gpus", "1", "--device", "cpu")
        self.assertEqual(plan.command[:3], [sys.executable, "-m", "tandem_reset.train"])
        self.assertEqual(plan.command[plan.command.index("--device") + 1], "cpu")

    def test_special_preparation_cannot_build_the_wrong_cache(self):
        for name in ("Direct-DL", "InSampleBG", "Single15-NoSmooth"):
            with self.subTest(method=name), self.assertRaisesRegex(launcher.LauncherError, "dedicated"):
                self.plan(name, "prepare")

    def test_infer_requires_explicit_seal_and_valid_coverage(self):
        with self.assertRaisesRegex(launcher.LauncherError, "final-evaluation"):
            self.plan("Single15", "infer")
        with self.assertRaisesRegex(launcher.LauncherError, "used together"):
            self.plan("Single15", "infer", "--checkpoint", str(self.root / "weights" / "best.pt"),
                      "--final-evaluation", "--condition", "empty")
        plan = self.plan("Single15", "infer", "--checkpoint", str(self.root / "weights" / "best.pt"),
                         "--final-evaluation", "--condition", "empty", "--coverage", "0", "--device", "cuda:1")
        self.assertEqual(plan.command[2], "tandem_reset.infer_local")
        self.assertEqual(plan.command[plan.command.index("--device") + 1], "cuda:1")

    def test_nonempty_outputs_rejected_but_existing_audit_cache_allowed(self):
        output = self.root / "new-runs" / "occupied"
        output.mkdir(parents=True)
        (output / "receipt.json").write_text("{}")
        with self.assertRaisesRegex(launcher.LauncherError, "not an empty"):
            self.plan("FiveScale", "train", "--output", str(output))
        plan = self.plan("Single15", "audit", "--cache", str(output))
        self.assertIsNone(plan.output)
        with self.assertRaisesRegex(launcher.LauncherError, "input resource"):
            self.plan("Single15", "audit", "--cache", str(self.root / "resources" / "dataset_root"))

    def test_inference_checks_external_identity_metadata_and_checkpoint_hash(self):
        checkpoint = self.root / "weights" / "best.pt"
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(b"test weight bytes; never unpickled")
        plan = self.plan("Single15", "infer", "--checkpoint", str(checkpoint), "--final-evaluation")
        with self.assertRaisesRegex(launcher.LauncherError, "companion"):
            launcher.verify_checkpoint(plan)
        metadata = checkpoint.parent / "run_config.json"
        metadata.write_text(json.dumps({"experiment": "B", "single_scale": None, "no_background": False}))
        with self.assertRaisesRegex(launcher.LauncherError, "mismatch"):
            launcher.verify_checkpoint(plan)
        metadata.write_text(json.dumps({"experiment": "S", "single_scale": 15, "no_background": False}))
        completion = checkpoint.parent / "training_complete.json"
        completion.write_text(json.dumps({"best_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}))
        launcher.verify_checkpoint(plan)
        checkpoint.write_bytes(b"changed")
        with self.assertRaisesRegex(launcher.LauncherError, "SHA-256 differs"):
            launcher.verify_checkpoint(plan)
        metadata.write_text(json.dumps({"experiment": "S", "single_scale": 15}))
        with self.assertRaisesRegex(launcher.LauncherError, "incomplete"):
            launcher.verify_checkpoint(plan)

    def test_nosmooth_requires_explicit_ablation_metadata(self):
        checkpoint = self.root / "nosmooth-weights" / "best.pt"
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(b"not imported")
        metadata = {"experiment": "S", "single_scale": 15, "no_background": False}
        metadata_path = checkpoint.parent / "run_config.json"
        metadata_path.write_text(json.dumps(metadata))
        plan = self.plan("Single15-NoSmooth", "infer", "--checkpoint", str(checkpoint), "--final-evaluation")
        with self.assertRaisesRegex(launcher.LauncherError, "observation_ablation"):
            launcher.verify_checkpoint(plan)
        metadata["observation_ablation"] = "zero_single15"
        metadata_path.write_text(json.dumps(metadata))
        launcher.verify_checkpoint(plan)

    def test_select_scale_output_is_file_and_existing_receipt_reaches_core_guard(self):
        receipt = self.repo / "work" / "selected_scale.json"
        receipt.parent.mkdir(parents=True)
        receipt.write_text("{}")
        plan = self.plan("Single15", "select-scale")
        self.assertEqual(plan.output, receipt)
        self.assertEqual(plan.output_kind, "selection-file")
        self.assertIn("--runs", plan.command)

    def test_input_output_overlap_and_irrelevant_options_are_rejected(self):
        cache = self.root / "cache"
        with self.assertRaisesRegex(launcher.LauncherError, "input resource"):
            self.plan("FiveScale", "train", "--cache", str(cache), "--output", str(cache / "model"))
        with self.assertRaisesRegex(launcher.LauncherError, "not valid"):
            self.plan("FiveScale", "train", "--final-evaluation")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.args("FiveScale", "train", "--", "--experiment", "S")

    def test_dry_run_never_launches_or_imports_torch(self):
        before = set(sys.modules)
        with mock.patch.object(launcher.subprocess, "run") as child, contextlib.redirect_stdout(io.StringIO()):
            result = launcher.main(["run", "--paths", str(self.paths), "--method", "FiveScale",
                                    "--operation", "train", "--dry-run"])
        self.assertEqual(result, 0)
        child.assert_not_called()
        self.assertFalse((self.repo / "work").exists())
        self.assertNotIn("torch", set(sys.modules) - before)

    def test_execution_passes_exact_core_cwd_and_environment(self):
        plan = self.plan("Single15", "audit")
        with mock.patch.object(launcher, "build_plan", return_value=plan), \
                mock.patch.object(launcher, "validate_execution") as validate, \
                mock.patch.object(launcher.subprocess, "run", return_value=mock.Mock(returncode=7)) as child, \
                contextlib.redirect_stdout(io.StringIO()):
            result = launcher.main(["run", "--paths", str(self.paths), "--method", "Single15", "--operation", "audit"])
        self.assertEqual(result, 7)
        validate.assert_called_once_with(plan)
        child.assert_called_once_with(plan.command, cwd=plan.cwd, env=plan.environment, check=False)

    def test_native_path_portability_and_spaces(self):
        self.raw["dataset_root"] = "../../resources/data with spaces"
        self.write_paths()
        self.assertEqual(Path(self.settings().data["dataset_root"]).name, "data with spaces")
        foreign = "Z:/data" if os.name != "nt" else "/mnt/data"
        with self.assertRaises(launcher.LauncherError):
            launcher.resolve_path(foreign, self.root)


if __name__ == "__main__":
    unittest.main()
