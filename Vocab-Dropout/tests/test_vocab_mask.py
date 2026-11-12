"""The vocabulary-dropout mask, where a rollout's mask comes from, and that every file
Vocab-Dropout does not change is still R-Zero's (CPU only: no model is loaded)."""
import argparse
import asyncio
import filecmp
import importlib
import hashlib
import os
import subprocess
import sys
import types

import pandas as pd
import pytest

RECIPE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RZERO = os.path.join(os.path.dirname(RECIPE), "R-Zero")
sys.path[:0] = [os.path.join(RECIPE, "rollout"), os.path.dirname(os.path.abspath(__file__))]
import vocab_mask  # noqa: E402


class Tok:
    """20,000 ordinary ids, then three special ones and two more that nothing protects."""

    name_or_path = "fake"
    vocab_size = 20000
    eos_token_id = pad_token_id = 20000
    bos_token_id = unk_token_id = None
    additional_special_tokens_ids = [20001, 20002]

    def __len__(self):
        return 20005

    def encode(self, text, add_special_tokens=False):
        return [sum(map(ord, text)) % 100, 100 + len(text)]


BLOCKED = 20003  # one of the two ids that nothing protects: outside every mask


def digest(seed):
    return hashlib.sha256(str(vocab_mask.allowed_ids(Tok(), 0.85, seed)[0]).encode()).hexdigest()


def test_mask_keeps_alpha_of_the_vocabulary_and_everything_protected():
    ids, allowed = vocab_mask.allowed_ids(Tok(), 0.85, vocab_mask.mask_seed(42, 1, "train", 0))
    protected = vocab_mask.protected_ids(Tok())
    assert ids == sorted(allowed) and protected <= allowed
    assert {20000, 20001, 20002} <= protected and len(protected) > 20
    assert 0.84 < len(ids) / Tok.vocab_size < 0.86
    # Above tokenizer.vocab_size only protected ids exist: 20003 and 20004 are in no mask.
    assert [i for i in ids if i >= Tok.vocab_size] == [20000, 20001, 20002]


def test_no_two_masks_of_a_run_are_the_same():
    # The seed's spelling is part of a run's definition: changing it changes every mask.
    assert vocab_mask.mask_seed(42, 1, "train", 0) == "42/iter1/train/0"
    seeds = {vocab_mask.mask_seed(42, it, phase, k) for it in (1, 2) for phase in ("train", "gen0", "gen1") for k in (0, 1)}
    seeds.add(vocab_mask.mask_seed(43, 1, "train", 0))
    assert len(seeds) == 13 and len({digest(s) for s in seeds}) == 13


def test_a_seed_gives_the_same_mask_in_another_process():
    # Question generation builds its masks in four processes, each with its own hash seed.
    seed = vocab_mask.mask_seed(42, 3, "gen2", 5)
    paths = [os.path.join(RECIPE, "rollout"), os.path.join(RECIPE, "tests")]
    code = f"import sys; sys.path[:0] = {paths!r}; import test_vocab_mask as t; print(t.digest({seed!r}))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env={**os.environ, "PYTHONHASHSEED": "7"})
    assert out.stdout.split()[-1] == digest(seed)


def test_check_stops_on_a_token_outside_the_mask():
    ids, allowed = vocab_mask.allowed_ids(Tok(), 0.85, "s")
    vocab_mask.check(ids[:50], allowed, "s")
    with pytest.raises(RuntimeError, match="1 of 51 generated tokens are outside mask s"):
        vocab_mask.check(ids[:50] + [BLOCKED], allowed, "s")


def _prompt_rows(tmp_path, iteration):
    out = str(tmp_path / f"prompts{iteration}.parquet")
    args = ["--out_path", out, "--n", "12", "--alpha", "0.85", "--seed", "42", "--iteration", str(iteration), "--rows_per_mask", "4"]
    subprocess.run([sys.executable, os.path.join(RECIPE, "data", "build_dummy.py"), *args], check=True)
    return pd.read_parquet(out)["extra_info"].tolist()


def test_a_training_step_has_one_mask_and_every_step_a_new_one(tmp_path):
    rows = _prompt_rows(tmp_path, 1)
    seeds = [r["vd_mask_seed"] for r in rows]
    assert [r["index"] for r in rows] == list(range(12)) and {r["vd_alpha"] for r in rows} == {0.85}
    assert seeds[0:4] == [seeds[0]] * 4 and seeds[4:8] == [seeds[4]] * 4 and len(set(seeds)) == 3
    assert not set(seeds) & {r["vd_mask_seed"] for r in _prompt_rows(tmp_path, 2)}


def test_agent_loop_sends_the_rows_mask(monkeypatch):
    pytest.importorskip("verl")
    import vd_agent_loop
    from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop

    seed = vocab_mask.mask_seed(42, 1, "train", 0)
    ids, _ = vocab_mask.allowed_ids(Tok(), 0.85, seed)
    sent = {}

    async def base_run(self, sampling_params, **kwargs):
        sent.update(params=sampling_params)
        return types.SimpleNamespace(response_ids=kwargs["raw_prompt"])

    monkeypatch.setattr(SingleTurnAgentLoop, "run", base_run)
    loop = vd_agent_loop.VocabDropoutAgentLoop.__new__(vd_agent_loop.VocabDropoutAgentLoop)
    loop.tokenizer = Tok()

    def run(alpha, response):
        return asyncio.run(loop.run(params, raw_prompt=response, extra_info={"vd_alpha": alpha, "vd_mask_seed": seed}))

    params = {"temperature": 1.0, "top_p": 0.99}
    assert run(0.85, ids[:9]).response_ids == ids[:9]
    assert sent["params"] == {**params, "allowed_token_ids": ids} and "allowed_token_ids" not in params
    with pytest.raises(RuntimeError, match="outside mask"):
        run(0.85, [BLOCKED])
    # alpha 1.0 is R-Zero's rollout: the same parameters, and nothing is checked.
    run(1.0, [BLOCKED])
    assert sent["params"] is params


def test_question_generation_gives_every_256_prompts_a_mask(tmp_path, monkeypatch):
    """question_generate.py with vLLM replaced: which prompt gets which mask, and the check."""
    seen = {}

    class Params:
        def __init__(self, **kwargs):
            self.allowed = kwargs.get("allowed_token_ids")

    class LLM:
        def __init__(self, **kwargs):
            pass

        def generate(self, prompts, sampling_params):
            seen.update(prompts=prompts, params=sampling_params)
            tokens = seen.get("tokens") or [1]
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text="<question>q</question>\\boxed{1}", token_ids=tokens)])] * len(prompts)

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=LLM, SamplingParams=Params))
    monkeypatch.syspath_prepend(RECIPE)
    generate = importlib.import_module("question_gen.question_generate")
    tok = Tok()
    tok.apply_chat_template = lambda chat, **kwargs: "prompt"
    monkeypatch.setattr(generate, "AutoTokenizer", types.SimpleNamespace(from_pretrained=lambda model: tok))

    def run(alpha):
        generate.main(argparse.Namespace(model="m", num_samples=600, seed="2", save_name="s", out_dir=str(tmp_path), alpha=alpha, mask_seed=42, iteration=3))
        return seen["params"]

    params = run(0.85)
    assert len(seen["prompts"]) == len(params) == 600
    # Shard 2 of iteration 3: prompts 0-255, 256-511 and 512-599 have a mask each.
    for first, last, index in ((0, 255, 0), (256, 511, 1), (512, 599, 2)):
        assert params[first] is params[last] and params[first].allowed == vocab_mask.allowed_ids(tok, 0.85, f"42/iter3/gen2/{index}")[0]
    assert len(pd.read_json(tmp_path / "s_2.json")) == 600
    seen["tokens"] = [BLOCKED]
    with pytest.raises(RuntimeError, match="outside mask 42/iter3/gen2/0"):
        run(0.85)
    # alpha 1.0 sends no mask and checks nothing.
    assert {p.allowed for p in run(1.0)} == {None}


def test_protected_ids_on_qwen3():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Base", local_files_only=True)
    except OSError:
        pytest.skip("Qwen/Qwen3-4B-Base is not in the HF cache")
    protected = vocab_mask.protected_ids(tok)
    # 14 special ids, all of them from tokenizer.vocab_size up, and 44 format ids.
    assert len(protected) == 58 and sum(i >= tok.vocab_size for i in protected) == 14 and tok.eos_token_id in protected
    newline, digits = tok.encode("\n", add_special_tokens=False), tok.encode("7", add_special_tokens=False)
    assert set(newline + digits) <= protected


# --- what must stay the same as R-Zero ------------------------------------------------
# Everything else R-Zero has is shared: the trainer call, both rewards, the format check, the
# prompts, the filter and its pseudo-labels, the solver stage, the verifier and the evaluation.
DIFFERS_FROM_RZERO = {
    "README.md",
    "run_rzero.sh",
    "launchers/common.sh",
    "launchers/launch_rzero_4b.sh",
    "launchers/launch_rzero_8b.sh",
    "challenger_train.sh",
    "env_prelude.sh",
    "data/build_dummy.py",
    "question_gen/question_generate.py",
    "question_gen/run_parallel.sh",
}


def test_shared_files_are_r_zeros():
    if not os.path.isdir(RZERO):
        pytest.skip("no ../R-Zero to compare with")
    # R-Zero's tracked files, so that a run's leftovers there are not taken for recipe files;
    # without git, in a `git archive` snapshot, every file there is one.
    git = subprocess.run(["git", "-C", RZERO, "ls-files"], capture_output=True, text=True)
    files = git.stdout.split("\n")[:-1] if git.returncode == 0 and git.stdout else [
        os.path.relpath(os.path.join(root, name), RZERO)
        for root, dirs, names in os.walk(RZERO)
        if "__pycache__" not in root and ".pytest_cache" not in root
        for name in names
    ]
    # A file that is missing here comes back in `errors`.
    _, mismatch, errors = filecmp.cmpfiles(RZERO, RECIPE, [f for f in files if f not in DIFFERS_FROM_RZERO], shallow=False)
    assert len(files) > 40 and mismatch + errors == []
