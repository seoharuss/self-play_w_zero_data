"""The benchmarks of the evaluation: which they are, that a question is the user message
alone, and how the responses are sampled."""

import os
import sys

import pandas as pd

RECIPE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RECIPE, "evaluate"))
sys.path.insert(0, RECIPE)
import benchmarks  # noqa: E402
import gen_eval_responses  # noqa: E402
from reward.prompts import SOLVER_SYSTEM, solver_chat  # noqa: E402

DATA = os.path.join(RECIPE, "benchmarks", "data")
# benchmark -> (questions, responses per question)
BENCHMARKS = {
    "gsm8k": (1319, 16),
    "math500": (500, 16),
    "minervamath": (272, 16),
    "olympiadbench": (674, 16),
    "imoanswerbench": (400, 16),
    "beyondaime": (100, 16),
    "amc23": (40, 64),
    "aime24": (30, 64),
    "aime25": (30, 64),
    "aime26": (30, 64),
    "hmmt_feb_2025": (30, 64),
    "hmmt_feb_2026": (33, 64),
}


def test_the_benchmarks_are_the_parquets_in_the_data_directory():
    assert benchmarks.SAMPLES == {ds: k for ds, (_, k) in BENCHMARKS.items()}
    assert sorted(os.listdir(DATA)) == sorted(f"{ds}.parquet" for ds in BENCHMARKS)


def test_a_question_is_the_user_message_alone():
    for ds, (questions, _) in BENCHMARKS.items():
        df = pd.read_parquet(os.path.join(DATA, f"{ds}.parquet"))
        assert len(df) == questions and set(df["data_source"]) == {ds}, ds
        for prompt, reward_model in zip(df["prompt"], df["reward_model"]):
            assert [m["role"] for m in prompt] == ["user"], ds
            question = prompt[0]["content"]
            # The instruction is the system prompt's, for every benchmark alike.
            assert question.strip() and "reason step by step" not in question, ds
            assert str(reward_model["ground_truth"]).strip(), ds
    assert solver_chat("Q") == [{"role": "system", "content": SOLVER_SYSTEM}, {"role": "user", "content": "Q"}]


def test_responses_are_sampled_at_temperature_1_with_nothing_else_set():
    for ds, (_, k) in BENCHMARKS.items():
        sp = gen_eval_responses.sampling_params(ds, 7)
        assert (sp.n, sp.temperature, sp.max_tokens, sp.stop_token_ids) == (k, 1.0, 16384, [7]), ds
        # vLLM's defaults, under which the model's distribution is sampled as it is.
        assert (sp.top_p, sp.top_k, sp.min_p, sp.repetition_penalty, sp.presence_penalty, sp.frequency_penalty) == (1.0, 0, 0.0, 1.0, 0.0, 0.0), ds
