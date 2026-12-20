"""Snapshot/provenance support for run_question_validity.sh; never submits jobs."""
from __future__ import annotations

import argparse
import importlib.metadata
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile

from common import BASELINE, read_json, write_json
from infer import MODELS, check_environment, main as infer_main, model_entry, parser as inference_parser, validate_args
from vllm_compat import verify_patch

HERE = Path(__file__).resolve().parent


def source_dir(out):
    return out / "source" / "R-Zero" / "inki-server" / HERE.name


def snapshot(out):
    baseline_files = [f"R-Zero/reward/{name}" for name in (
        "prompts.py", "answer_equiv.py", "verifier_client.py", "cosine_prompts.py")]
    archive = subprocess.run(["git", "archive", "HEAD", *baseline_files], cwd=BASELINE.parent,
                             check=True, capture_output=True).stdout
    source = out / "source"
    source.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(source, filter="data")
    for relative in baseline_files:
        shutil.copy2(BASELINE.parent / relative, source / relative)
    target = source_dir(out)
    target.mkdir(parents=True)
    for path in HERE.iterdir():
        if path.is_file() and path.suffix in {".py", ".sh", ".md", ".txt"}:
            shutil.copy2(path, target / path.name)
    return target


def prepare(args):
    out = Path(args.out).resolve()
    extra = args.inference_args
    if extra[:1] == ["--"]:
        extra = extra[1:]
    if args.resume:
        if extra:
            raise ValueError("Resume uses saved settings; overrides are not allowed")
        plan = read_json(out / "plan.json")
        if not (source_dir(out) / "runtime.py").is_file():
            raise ValueError("Saved code snapshot is missing")
    else:
        if out.exists():
            raise ValueError("Use a new output directory, or --resume for an existing run")
        if args.model not in MODELS:
            raise ValueError(f"Unknown model: {args.model}; choose one of {list(MODELS)}")
        argv = ["generate", "--model", args.model, "--lock", str(out / "models.lock.json"),
                "--out", str(out / "data"), *extra]
        parsed = inference_parser().parse_args(argv)
        validate_args(parsed)
        if (parsed.model != args.model or parsed.lock != str(out / "models.lock.json")
                or parsed.out != str(out / "data") or parsed.tp is not None or parsed.resume):
            raise ValueError("Model, lock, output, resume and TP are controlled by the job script")
        plan = {"schema": 2, "model": args.model, "env": sys.prefix, "argv": argv}
        if not args.dry_run:
            check_environment()
            parsed.lock = str(Path(args.lock).resolve())
            model_entry(parsed)  # Reject missing/incomplete weights before taking a snapshot.
            out.mkdir(parents=True)
            snapshot(out)
            shutil.copy2(args.lock, out / "models.lock.json")
            write_json(out / "plan.json", plan)
    if args.dry_run:
        script = source_dir(out) / "run_question_validity.sh" if args.resume else HERE / "run_question_validity.sh"
        print(json.dumps(plan, indent=2))
        print("\nResource defaults from run_question_validity.sh (sbatch options may override):")
        print("\n".join(line for line in script.read_text().splitlines() if line.startswith("#SBATCH ")))
        print("\n" + shlex.join(["sbatch", "--export=NONE", str(source_dir(out) / script.name), "--run", str(out)]))
    else:
        print(out)


def execute(out):
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("GPU inference requires a Slurm worker")
    if int(os.environ.get("SLURM_NNODES", "1")) != 1:
        raise ValueError("This script supports exactly one node per model")
    if HERE != source_dir(out):
        raise ValueError("Execute the saved source snapshot, not the working tree")
    plan = read_json(out / "plan.json")
    if Path(sys.prefix).resolve() != Path(plan["env"]).resolve():
        raise ValueError("Use the Conda environment saved in plan.json")
    import torch
    gpus = torch.cuda.device_count()
    if gpus < 1:
        raise ValueError("No allocated GPU is visible")
    write_json(out / f"environment-{os.environ['SLURM_JOB_ID']}.json", {
        "job_id": os.environ["SLURM_JOB_ID"], "python": sys.version, "executable": sys.executable,
        "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
        "cuda": torch.version.cuda, "tensor_parallel_size": gpus,
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(gpus)],
        "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip(),
        "vllm_source_patch": verify_patch(),
    })
    argv = [*plan["argv"], "--tp", str(gpus)]
    if (out / "data" / "manifest.json").exists():
        argv.append("--resume")
    print(f"Run: {out}; model: {plan['model']}; allocated GPUs / TP: {gpus}", flush=True)
    infer_main(argv)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="qwen35-27b")
    p.add_argument("--lock", default=str(HERE / "models.lock.json"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--execute", action="store_true")
    p.add_argument("inference_args", nargs=argparse.REMAINDER)
    args = p.parse_args(argv)
    if args.execute:
        if args.resume or args.dry_run or args.inference_args:
            p.error("--execute uses only the saved run")
        execute(Path(args.out).resolve())
    else:
        prepare(args)


if __name__ == "__main__":
    main()
