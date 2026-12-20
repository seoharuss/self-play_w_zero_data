"""Shared validation and official UGMathBench metric aggregation (CPU only)."""

import ast
from collections import defaultdict
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
MAX_NEW_TOKENS = 2048
PRECISION = 1e-3  # eval_rule.py CLI default, not R-Zero's answer comparator.
JUDGE_TIMEOUT_SECONDS = 5


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def enable_official_imports():
    # Prompt creation needs chardet, but must retain r-self's parser precedence.
    if str(HERE / "runtime/grader_deps") not in sys.path:
        sys.path.append(str(HERE / "runtime/grader_deps"))
    sys.path.insert(0, str(HERE / "upstream"))


def verify_assets():
    lock = read_json(HERE / "assets.lock.json")
    for relative, entry in lock["files"].items():
        data = (HERE / relative).read_bytes()
        if len(data) != entry["bytes"] or digest(data) != entry["sha256"]:
            raise ValueError(f"Pinned asset mismatch: {relative}")
    return lock


def variants(lock):
    result = []
    ids = set()
    for subject in lock["subjects"]:
        originals = read_json(HERE / "data" / f"{subject}.json")
        for original in originals:
            if original["id"] in ids or original["subject"] != subject:
                raise ValueError(f"Duplicate ID or subject mismatch: {original['id']}")
            ids.add(original["id"])
            for v in lock["versions"]:
                item = {k: original[k] for k in ("id", "subject", "topic", "subtopic", "level")}
                item.update(version=v, problem=original[f"problem_v{v}"],
                            answer=original[f"answer_v{v}"],
                            answer_type=original[f"answer_type_v{v}"],
                            options=original[f"options_v{v}"])
                if not isinstance(item["problem"], str) or not all(
                        isinstance(item[k], list) for k in ("answer", "answer_type", "options")):
                    raise ValueError(f"Unexpected official schema: {item['id']} v{v}")
                result.append(item)
    if len(ids) != lock["problems"] or len(result) != 3 * lock["problems"]:
        raise ValueError("Incomplete dataset")
    return result


def key(item):
    return f"{item['id']}/v{item['version']}"


def source_fingerprint():
    paths = sorted(HERE.glob("*.py")) + sorted((HERE / "upstream").glob("*.py"))
    return {str(p.relative_to(HERE)): digest(p.read_bytes()) for p in paths}


def model_path(run, iteration):
    run = Path(run)
    if iteration == 0:
        lock = run / "source/inki-server/instruction_diverse_exp/w-o_grpo/models.qwen3-4b-instruct-2507.lock.json"
        model = Path(read_json(lock)["qwen3-4b-instruct-2507"]["path"])
    else:
        model = run / f"checkpoints/iter{iteration}_solver_full/global_step_15/actor/huggingface"
        if not (model / ".export_complete").is_file():
            raise ValueError(f"Incomplete Solver export: {model}")
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        if not (model / name).is_file():
            raise FileNotFoundError(model / name)
    return model


def model_identity(model):
    index = model / "model.safetensors.index.json"
    names = sorted(set(read_json(index)["weight_map"].values())) if index.exists() else ["model.safetensors"]
    weights = {}
    for name in names:
        st = (model / name).stat()
        if not st.st_size:
            raise ValueError(f"Empty model shard: {name}")
        weights[name] = {"bytes": st.st_size, "mtime_ns": st.st_mtime_ns}
    configuration = ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json")
    return {"path": str(model), "weights": weights,
            "configuration_sha256": {name: digest((model / name).read_bytes())
                                     for name in configuration if (model / name).is_file()}}


def official_stop_tokens():
    tree = ast.parse((HERE / "upstream/generate_open.py").read_text())
    return next(ast.literal_eval(node.value) for node in ast.walk(tree)
                if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "stop_tokens" for t in node.targets))


def official_prompts(items, tokenizer):
    enable_official_imports()
    from utils import make_prompt_with_template
    copies = [dict(item) for item in items]
    make_prompt_with_template(tokenizer, copies, sys_prompt="")
    return [item["prompt"] for item in copies]


def load_official_grader():
    """Load the unchanged official item function without importing vLLM into graders."""
    enable_official_imports()
    sys.path.insert(0, str(HERE / "runtime/grader_deps"))
    from judge_rule import Judger
    tree = ast.parse((HERE / "upstream/eval_rule.py").read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "eval_for_single_item")
    namespace = {"ugmath_judger": Judger(strict_extract=True)}
    exec(compile(ast.Module(body=[function], type_ignores=[]),
                 str(HERE / "upstream/eval_rule.py"), "exec"), namespace)
    return namespace["eval_for_single_item"]


def check_inputs(run, iteration, items):
    model = model_path(run, iteration)
    identity = model_identity(model)
    enable_official_imports()
    # Import/construct the grader now, so ANTLR mismatches fail before a GPU job.
    load_official_grader()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    prompts = official_prompts(items, tokenizer)
    max_prompt = max(len(ids) for ids in tokenizer(
        prompts, add_special_tokens=False, return_attention_mask=False)["input_ids"])
    context = max(4096, math.ceil((max_prompt + MAX_NEW_TOKENS) / 256) * 256)
    if context > read_json(model / "config.json")["max_position_embeddings"]:
        raise ValueError("Official prompt plus output exceeds the model context")
    packages = {name: version(name) for name in
                ("vllm", "torch", "transformers", "sympy", "numpy", "datasets", "pandas",
                 "antlr4-python3-runtime", "chardet")}
    return {"model": identity, "max_prompt_tokens": max_prompt, "max_model_len": context,
            "environment": packages}


def aggregate(rows):
    if not rows:
        raise ValueError("Cannot aggregate empty results")
    groups = defaultdict(dict)
    for item in rows:
        v = item["version"]
        if v not in (1, 2, 3) or v in groups[item["id"]]:
            raise ValueError(f"Unexpected or duplicate version: {key(item)}")
        groups[item["id"]][v] = bool(item["correctness"])
    if any(set(g) != {1, 2, 3} for g in groups.values()):
        raise ValueError("All three versions are required for every problem")
    n = len(groups)
    acc = {str(v): 100 * sum(g[v] for g in groups.values()) / n for v in (1, 2, 3)}
    aacc = sum(acc.values()) / 3
    eacc = 100 * sum(all(g.values()) for g in groups.values()) / n
    delta = aacc - eacc
    return {"problems": n, "responses": len(rows), "Acc_version_pct": acc,
            "AAcc_pct": aacc, "EAcc_pct": eacc, "Delta_pp": delta,
            "RE_pct": 100 * delta / eacc if eacc else None}


def summarize(rows):
    subjects = defaultdict(list)
    levels = defaultdict(list)
    for row in rows:
        subjects[row["subject"]].append(row)
        levels[str(row["level"])].append(row)
    return {"overall": aggregate(rows),
            "subjects": {name: aggregate(group) for name, group in sorted(subjects.items())},
            "levels": {name: aggregate(group) for name, group in sorted(levels.items())}}
