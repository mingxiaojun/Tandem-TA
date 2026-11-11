#!/usr/bin/env python3
"""Portable, standard-library launcher for the unchanged Tandem-TA cores.

No core is imported here. In particular, listing, configuring and dry runs do
not import torch, probe a GPU, prepare a cache or open evaluation data.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import shlex
import subprocess
import sys
import tempfile
from typing import Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_KEYS = (
    "project_root", "dataset_root", "station_root", "background_root",
    "stage1_stats", "terrain_npy", "stage1_best",
)
DIRECTORY_KEYS = DATA_KEYS[:4]
FILE_KEYS = DATA_KEYS[4:]


class LauncherError(ValueError):
    """An actionable configuration or command error."""


@dataclass(frozen=True)
class Method:
    core: str
    experiment: str
    single_scale: int | None = None
    no_background: bool = False
    observation_ablation: str | None = None


METHODS = {
    "Single15": Method("reset_v103", "S", 15),
    "FiveScale": Method("reset_v103", "B"),
    "Direct-DL": Method("direct_dl", "A_std"),
    "NoTerrain": Method("reset_v103", "D"),
    "Single15-NoTerrain": Method("reset_v103", "F", 15),
    "NoBGReg": Method("reset_v103", "B", no_background=True),
    "InSampleBG": Method("insample_bg", "B_inSample"),
    "Single15-NoSmooth": Method("nosmooth", "S", 15,
                                observation_ablation="zero_single15"),
}


@dataclass(frozen=True)
class Settings:
    source: Path
    work_root: Path
    data: dict

    @property
    def config(self) -> Path:
        return self.work_root / "configs" / "data.json"


@dataclass(frozen=True)
class Plan:
    command: list[str]
    cwd: Path
    environment: dict[str, str]
    inputs: tuple[tuple[Path, str], ...]
    output: Path | None
    output_kind: str | None
    data: dict
    method: Method


def read_object(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise LauncherError(f"Cannot read JSON object {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise LauncherError(f"Expected a JSON object in {path}")
    return value


def resolve_path(value: str, base: Path, *, expand_user: bool = True) -> Path:
    if not isinstance(value, str) or not value.strip() or "SET_ME" in value:
        raise LauncherError(f"Set a nonempty path instead of {value!r}")
    text = os.path.expandvars(value)
    if expand_user:
        text = os.path.expanduser(text)
    if os.name != "nt" and (PureWindowsPath(text).drive or "\\" in text):
        raise LauncherError(f"Use a native Linux path on this host, not {value!r}")
    path = Path(text)
    if os.name == "nt" and path.root and not path.drive:
        raise LauncherError(f"Use a drive-qualified Windows path, not {value!r}")
    return (path if path.is_absolute() else base / path).resolve()


def normalize_data(raw: Mapping, base: Path, *, expand_user: bool = True) -> dict:
    missing = [key for key in DATA_KEYS if key not in raw]
    if missing:
        raise LauncherError("Missing required data path(s): " + ", ".join(missing))
    data = {key: str(resolve_path(raw[key], base, expand_user=expand_user))
            for key in DATA_KEYS}
    mapping = raw.get("path_map", {})
    if not isinstance(mapping, dict) or any(not isinstance(k, str) or not k for k in mapping):
        raise LauncherError("path_map must be an object with nonempty source-prefix keys")
    data["path_map"] = {
        old: str(resolve_path(new, base, expand_user=expand_user))
        for old, new in mapping.items()
    }
    return data


def protected_directories(data: Mapping) -> list[Path]:
    roots = [Path(data[key]).resolve() for key in DIRECTORY_KEYS]
    roots.extend(Path(data[key]).resolve().parent for key in FILE_KEYS)
    # Explicit relocation destinations may expose further original resources.
    roots.extend(Path(value).resolve() for value in data.get("path_map", {}).values())
    return roots


def within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def protect_output(path: Path, data: Mapping, extra: Sequence[Path] = ()) -> None:
    for root in [*protected_directories(data), *extra]:
        if within(path, root):
            raise LauncherError(f"Output {path} is inside an input resource directory {root}; "
                                "choose a separate work/output location")


def load_settings(path: str, repo_root: Path = REPO_ROOT) -> Settings:
    source = resolve_path(path, Path.cwd())
    raw = read_object(source)
    unknown = set(raw) - set(DATA_KEYS) - {"work_root", "path_map"}
    if unknown:
        raise LauncherError("Unknown paths setting(s): " + ", ".join(sorted(unknown)))
    data = normalize_data(raw, source.parent)
    work = (resolve_path(raw["work_root"], source.parent)
            if "work_root" in raw else (repo_root / "work").resolve())
    protect_output(work, data, [repo_root / "reproduction"])
    if work / "configs" / "data.json" == source:
        raise LauncherError("The paths file must be separate from the generated configs/data.json")
    return Settings(source, work, data)


def write_config(settings: Settings) -> Path:
    target = settings.config
    protect_output(target, settings.data)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent,
                                         prefix=".data-", suffix=".json", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(settings.data, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, target)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return target


def require_empty_directory(path: Path) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise LauncherError(f"Output already exists and is not an empty directory: {path}; "
                            "choose a new output directory")


def build_plan(args: argparse.Namespace, settings: Settings,
               repo_root: Path = REPO_ROOT) -> Plan:
    method = METHODS[args.method]
    core = (repo_root / "reproduction" / "training" / method.core).resolve()
    config = (resolve_path(args.config, Path.cwd()) if args.config else settings.config)
    # Custom core configs retain the core's relative-path semantics. A missing
    # generated config is useful in dry-run before configure has been executed.
    data = (normalize_data(read_object(config), config.parent, expand_user=False)
            if config.exists() else settings.data)
    operation = args.operation
    allowed = {
        "prepare": {"workers", "output"},
        "audit": {"cache", "workers", "deep"},
        "train": {"cache", "output", "seed", "device", "workers", "gpus", "scale_selection",
                  "single_scale_candidate", "candidate_scale"},
        "infer": {"checkpoint", "output", "device", "coverage", "replicate", "condition",
                  "final_evaluation", "save_fields"},
        "select-scale": {"runs", "cache", "output"},
    }
    operational = set().union(*allowed.values())
    for name in operational - allowed[operation]:
        value = getattr(args, name)
        if value is not None and value is not False:
            raise LauncherError(f"--{name.replace('_', '-')} is not valid for {operation}")
    if operation == "prepare" and method.core != "reset_v103":
        raise LauncherError(f"{args.method} does not use generic prepare. Follow the dedicated "
                            "source/cache preparation and frozen preflight steps in "
                            "docs/REPRODUCING.md and its archived core README; "
                            "the launcher will not build a substitute base cache.")

    def protect(path: Path, extra: Sequence[Path] = ()) -> None:
        protected = [repo_root / "reproduction", *extra]
        protect_output(path, settings.data, protected)
        protect_output(path, data, protected)

    def user_path(value: str | None, default: Path | None = None,
                  name: str | None = None) -> Path:
        if value is not None:
            return resolve_path(value, Path.cwd())
        if default is not None:
            return default.resolve()
        raise LauncherError(f"--{name} is required for {operation}")

    cache = user_path(args.cache, settings.work_root / "cache" / method.core)
    seed = args.seed if args.seed is not None else 2026
    command = [sys.executable, "-m", "tandem_reset." +
               {"infer": "infer_local", "select-scale": "select_scale"}.get(operation, operation)]
    inputs: list[tuple[Path, str]] = []
    output = None
    output_kind = None
    if operation in {"prepare", "train", "infer"}:
        command += ["--config", str(config)]
        inputs.append((config, "file"))
    if operation == "prepare":
        output = user_path(args.output, cache)
        command += ["--output", str(output), "--workers", str(args.workers or 0)]
        output_kind = "directory"
    elif operation == "audit":
        # The core rewrites audit receipts in this existing cache.
        protect(cache)
        command += ["--cache", str(cache)]
        inputs.append((cache, "directory"))
        if args.workers is not None:
            command += ["--workers", str(args.workers)]
        if args.deep:
            command.append("--deep")
    elif operation == "train":
        gpus = args.gpus if args.gpus is not None else (1 if method.observation_ablation else 2)
        device = args.device or "cuda"
        if gpus < 1:
            raise LauncherError("--gpus must be at least 1")
        if gpus > 1 and device.split(":", 1)[0] != "cuda":
            raise LauncherError("--gpus greater than 1 requires a CUDA device; "
                                "explicit CPU training requires --gpus 1 and never uses a GPU fallback")
        if method.observation_ablation and gpus != 1:
            raise LauncherError("The frozen Single15-NoSmooth training requires --gpus 1")
        candidate = bool(args.single_scale_candidate)
        if args.candidate_scale is not None and not candidate:
            raise LauncherError("--candidate-scale requires --single-scale-candidate")
        if candidate and (args.method != "Single15" or seed != 2026):
            raise LauncherError("Scale candidates are restricted to Single15's S core and seed 2026")
        if candidate and args.scale_selection:
            raise LauncherError("Scale candidate training must not use --scale-selection")
        if method.no_background and seed != 2026:
            raise LauncherError("The frozen NoBGReg sensitivity permits only seed 2026")
        if args.method == "InSampleBG" and seed != 2026:
            raise LauncherError("The frozen InSampleBG sensitivity permits only seed 2026")
        scale = args.candidate_scale or method.single_scale
        tag = (f"S_scale{scale}_seed2026" if candidate else f"{args.method}_seed{seed}")
        output = user_path(args.output, settings.work_root / "runs" / tag)
        command += ["--cache", str(cache), "--output", str(output),
                    "--experiment", method.experiment, "--seed", str(seed),
                    "--device", device, "--precision", "bf16", "--compile",
                    "--compile-mode", "default", "--microbatch", "1",
                    "--workers", str(args.workers if args.workers is not None else 6)]
        inputs.append((cache, "directory"))
        if scale is not None:
            command += ["--single-scale", str(scale)]
        if candidate:
            command.append("--single-scale-candidate")
        elif method.single_scale is not None:
            selection = user_path(args.scale_selection, name="scale-selection")
            command += ["--scale-selection", str(selection)]
            inputs.append((selection, "file"))
        elif args.scale_selection is not None:
            raise LauncherError("--scale-selection is only valid for Single15/F15 configurations")
        if method.no_background:
            command.append("--no-background")
        if method.observation_ablation:
            if args.device and args.device != "cuda":
                raise LauncherError("The frozen Single15-NoSmooth training requires --device cuda")
            if args.workers is not None and args.workers != 6:
                raise LauncherError("The frozen Single15-NoSmooth training requires --workers 6")
            command += ["--observation-ablation", method.observation_ablation]
        if gpus > 1:
            command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                       f"--nproc_per_node={gpus}", "-m", *command[2:]]
        output_kind = "directory"
    elif operation == "infer":
        if not args.final_evaluation:
            raise LauncherError("infer requires explicit --final-evaluation after models and rules are locked")
        checkpoint = user_path(args.checkpoint, name="checkpoint")
        coverage = args.coverage if args.coverage is not None else 1.0
        condition = args.condition or "real"
        replicate = args.replicate if args.replicate is not None else 0
        if (condition == "empty") != (coverage == 0):
            raise LauncherError("--condition empty and --coverage 0 must be used together")
        output = user_path(args.output, settings.work_root / "inference" / args.method /
                           f"{checkpoint.stem}_c{coverage:g}_r{replicate}_{condition}")
        command += ["--checkpoint", str(checkpoint), "--output", str(output),
                    "--device", args.device or "cuda", "--coverage", str(coverage),
                    "--replicate", str(replicate), "--condition", condition, "--final-evaluation"]
        if args.save_fields:
            command.append("--save-fields")
        inputs.append((checkpoint, "file"))
        output_kind = "directory"
    else:
        if args.method != "Single15":
            raise LauncherError("select-scale is restricted to Single15's unchanged S candidate core")
        runs = user_path(args.runs, settings.work_root / "runs")
        output = user_path(args.output, settings.work_root / "selected_scale.json")
        command += ["--runs", str(runs), "--cache", str(cache), "--output", str(output)]
        inputs.extend(((runs, "directory"), (cache, "directory")))
        output_kind = "selection-file"

    if output is not None:
        extra = [path if kind == "directory" else path.parent for path, kind in inputs]
        protect(output, extra)
        if output_kind == "directory":
            require_empty_directory(output)
        elif output.exists() and not output.is_file():
            raise LauncherError(f"Scale-selection output must be a JSON file: {output}")
    environment = os.environ.copy()
    prior = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = str(core) + (os.pathsep + prior if prior else "")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return Plan(command, core, environment, tuple(inputs), output, output_kind, data, method)


def verify_checkpoint(plan: Plan) -> None:
    """Verify external identity metadata without importing torch or unpickling."""
    checkpoint = Path(plan.command[plan.command.index("--checkpoint") + 1])
    metadata_path = checkpoint.parent / "run_config.json"
    if not metadata_path.is_file():
        raise LauncherError(f"Missing external checkpoint companion {metadata_path}; copy the "
                            "original run_config.json alongside the matching best.pt")
    metadata = read_object(metadata_path)
    required = ("experiment", "single_scale", "no_background")
    missing = [key for key in required if key not in metadata]
    if missing:
        raise LauncherError(f"Checkpoint identity is incomplete in {metadata_path}: " + ", ".join(missing))
    expected = {"experiment": plan.method.experiment, "single_scale": plan.method.single_scale,
                "no_background": plan.method.no_background}
    for key, value in expected.items():
        if metadata[key] != value or (key == "no_background" and not isinstance(metadata[key], bool)):
            raise LauncherError(f"Checkpoint method mismatch in {metadata_path}: {key}="
                                f"{metadata[key]!r}, expected {value!r}")
    ablation = metadata.get("observation_ablation")
    if plan.method.observation_ablation:
        if ablation != plan.method.observation_ablation:
            raise LauncherError(f"Checkpoint observation_ablation must be "
                                f"{plan.method.observation_ablation!r} in {metadata_path}")
    elif ablation not in (None, "none"):
        raise LauncherError(f"Unexpected checkpoint observation_ablation={ablation!r} in {metadata_path}")
    completion_path = checkpoint.parent / "training_complete.json"
    if completion_path.is_file():
        completion = read_object(completion_path)
        if "best_sha256" in completion:
            expected_sha = completion["best_sha256"]
            if (not isinstance(expected_sha, str) or len(expected_sha) != 64
                    or any(c not in "0123456789abcdefABCDEF" for c in expected_sha)):
                raise LauncherError(f"Invalid best_sha256 in {completion_path}")
            digest = hashlib.sha256()
            with checkpoint.open("rb") as handle:
                for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != expected_sha.lower():
                raise LauncherError(f"Checkpoint SHA-256 differs from training_complete.json: {checkpoint}")


def validate_execution(plan: Plan) -> None:
    if not (plan.cwd / "tandem_reset" / "__init__.py").is_file():
        raise LauncherError(f"Archived core is missing at {plan.cwd}")
    for path, kind in plan.inputs:
        exists = path.is_file() if kind == "file" else path.is_dir()
        if not exists:
            hint = " Run configure first." if path.name == "data.json" else ""
            raise LauncherError(f"Required {kind} is missing: {path}.{hint}")
    # Audit and selection do not load raw data. All other operations do.
    if "--config" in plan.command:
        for key in DATA_KEYS:
            path = Path(plan.data[key])
            exists = path.is_dir() if key in DIRECTORY_KEYS else path.is_file()
            if not exists:
                raise LauncherError(f"Required external resource {key} is missing: {path}")
    if "--checkpoint" in plan.command:
        verify_checkpoint(plan)


def display_plan(plan: Plan) -> None:
    printable = subprocess.list2cmdline(plan.command) if os.name == "nt" else shlex.join(plan.command)
    print(json.dumps({"cwd": str(plan.cwd), "command": plan.command,
                      "display_command": printable,
                      "environment": {key: plan.environment[key]
                                      for key in ("PYTHONPATH", "PYTHONDONTWRITEBYTECODE")}},
                     indent=2, ensure_ascii=False))


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List paper-method to immutable-core mappings", allow_abbrev=False)
    configure = sub.add_parser("configure", help="Write the relocated core data config", allow_abbrev=False)
    configure.add_argument("--paths", required=True, help="Flat JSON paths file; paths are relative to this file")
    configure.add_argument("--dry-run", action="store_true", help="Print the config without writing any files")
    run = sub.add_parser("run", help="Run one unchanged core operation", allow_abbrev=False)
    run.add_argument("--method", choices=tuple(METHODS), required=True)
    run.add_argument("--operation", choices=("prepare", "audit", "train", "infer", "select-scale"), required=True)
    run.add_argument("--paths", required=True)
    for name in ("config", "cache", "output", "checkpoint", "scale-selection", "runs"):
        run.add_argument("--" + name, help="Native path; relative to the current working directory")
    run.add_argument("--seed", type=int, choices=(2026, 2027, 2028))
    run.add_argument("--device", help="Core device, default cuda; never falls back automatically to CPU")
    run.add_argument("--gpus", type=int,
                     help="Training processes/GPUs: default 2; frozen Single15-NoSmooth requires 1")
    run.add_argument("--workers", type=int)
    run.add_argument("--coverage", type=float, choices=(0, .25, .5, .75, 1))
    run.add_argument("--replicate", type=int, choices=range(5))
    run.add_argument("--condition", choices=("real", "zero", "empty"))
    run.add_argument("--final-evaluation", action="store_true")
    run.add_argument("--save-fields", action="store_true")
    run.add_argument("--deep", action="store_true", help="Deep cache audit")
    run.add_argument("--single-scale-candidate", action="store_true", help="Train one S seed-2026 development candidate")
    run.add_argument("--candidate-scale", type=int, choices=(5, 15, 30, 50, 100))
    run.add_argument("--dry-run", action="store_true", help="Print the subprocess plan without importing the core or writing files")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            for name, method in METHODS.items():
                flags = ["--experiment", method.experiment]
                if method.single_scale is not None:
                    flags += ["--single-scale", str(method.single_scale)]
                if method.no_background:
                    flags.append("--no-background")
                if method.observation_ablation:
                    flags += ["--observation-ablation", method.observation_ablation]
                print(f"{name}: reproduction/training/{method.core}; {' '.join(flags)}")
            return 0
        if getattr(args, "workers", None) is not None and args.workers < 0:
            raise LauncherError("--workers must be at least 0")
        settings = load_settings(args.paths)
        if args.command == "configure":
            if args.dry_run:
                print(json.dumps({"output": str(settings.config), "config": settings.data},
                                 indent=2, ensure_ascii=False))
            else:
                print(write_config(settings))
            return 0
        plan = build_plan(args, settings)
        display_plan(plan)
        if args.dry_run:
            return 0
        validate_execution(plan)
        sys.stdout.flush()
        return subprocess.run(plan.command, cwd=plan.cwd, env=plan.environment, check=False).returncode
    except (LauncherError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
