"""Challenger format check and repetition penalty, including the official -1 - 1/n."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reward"))
import challenger_reward as cr  # noqa: E402


GOOD = "<question>\nWhat is 2+2?\n</question>\n\n\\boxed{4}"


def test_good():
    assert cr.parse_challenger_output(GOOD) == ("What is 2+2?", "4")


def test_nested_braces():
    assert cr.parse_challenger_output("<question>q</question> \\boxed{\\frac{1}{2}}")[1] == "\\frac{1}{2}"


def test_generation_and_reward_share_one_check():
    src = open(os.path.join(os.path.dirname(__file__), "..", "question_gen", "question_generate.py"), encoding="utf-8").read()
    assert "parse_challenger_output(response)" in src and "findall" not in src


def test_prompts_use_the_official_dash():
    root = os.path.join(os.path.dirname(__file__), "..")
    for name in ("data/build_dummy.py", "question_gen/question_generate.py"):
        src = open(os.path.join(root, name), encoding="utf-8").read()
        assert "anything else\\u2014no explanations" in src and "else - no" not in src


def test_rejections():
    bad = {
        "no tags": "What is 2+2? \\boxed{4}",
        "no close": "<question>q \\boxed{4}",
        "two opens": "<question><question>q</question> \\boxed{4}",
        "two closes": "<question>q</question></question> \\boxed{4}",
        "two questions": "<question>a</question><question>b</question> \\boxed{4}",
        "reversed": "</question>q<question> \\boxed{4}",
        "empty question": "<question>  </question> \\boxed{4}",
        "no box": "<question>q</question>",
        "two boxes": "<question>q</question> \\boxed{4} \\boxed{5}",
        "empty box": "<question>q</question> \\boxed{}",
        "unbalanced box": "<question>q</question> \\boxed{4",
        "placeholder": "<question>q</question> \\boxed{final_answer}",
        "placeholder spaced": "<question>q</question> \\boxed{ final answer }",
        "placeholder escaped": "<question>q</question> \\boxed{final\\_answer}",
        "placeholder text": "<question>q</question> \\boxed{\\text{final_answer}}",
    }
    for name, text in bad.items():
        assert cr.parse_challenger_output(text) is None, name


def test_failed_rollouts_are_singletons():
    q = "a brand new problem about primes and their sums over the integers"
    shares = cr.cluster_share(["", "", "", q])
    assert shares[:3] == [0.25, 0.25, 0.25] and shares[3] == 0.25


def test_identical_questions_share_a_cluster_over_whole_batch():
    q = "a brand new problem about primes and their sums over the integers"
    shares = cr.cluster_share([q, q, q, ""])
    assert shares == [0.75, 0.75, 0.75, 0.25]


def test_clustering_keeps_multiplicity(monkeypatch):
    # Average linkage: {A x10, B} is close to C only through the copies of A.
    A, B, C = "a", "b", "c"
    d = {(A, B): 0.1, (A, C): 0.45, (B, C): 0.95}

    def fake(sents):
        m = cr.np.zeros((len(sents), len(sents)), dtype=cr.np.float32)
        for i, x in enumerate(sents):
            for j, y in enumerate(sents):
                if x != y:
                    m[i, j] = d.get((x, y), d.get((y, x)))
        return m

    monkeypatch.setattr(cr, "_bleu_distance_matrix", fake)
    shares = cr.cluster_share([A] * 10 + [B, C])
    # Weighted average distance (10*.45 + .95)/11 = .495 merges C; unweighted (.45+.95)/2 would not.
    assert shares[-1] == 1.0


def test_all_failed():
    assert cr.cluster_share(["", ""]) == [0.5, 0.5]


def test_parallel_bleu_matches_serial(monkeypatch=None):
    import random
    rng = random.Random(0)
    words = [f"w{i}" for i in range(60)]
    sents = [" ".join(rng.choices(words, k=25)) for _ in range(300)]
    par = cr._bleu_distance_matrix(sents)
    for i, j in ((0, 1), (5, 200), (299, 17)):
        a, b = min(i, j), max(i, j)
        row = cr._bleu_row(a, [s.split() for s in sents])[1]
        assert abs(par[a, b] - row[b - a - 1]) < 1e-5 and par[a, b] == par[b, a]


def test_score_formula(monkeypatch):
    def fake_answers(items):
        return [{"question": x["question"], "answer": x["answer"], "results": ["1", "2"] if x["question"] else []} for x in items]

    seen = {}

    def fake_votes(questions, boxed_lists):
        seen["questions"] = questions
        return [("1", 0.5, 2) for _ in questions]

    monkeypatch.setattr(cr, "solver_answers", fake_answers)
    monkeypatch.setattr(cr, "majority_votes", fake_votes)
    n = 4
    out = cr.compute_score(
        data_sources=[""] * n,
        solution_strs=[GOOD, "garbage", "<question>q</question> \\boxed{final_answer}", "<question>other distinct problem text here</question> \\boxed{7}"],
        ground_truths=[""] * n,
        extra_infos=[{}] * n,
    )
    assert out[0]["format"] == 1.0 and abs(out[0]["score"] - 0.75) < 1e-9
    assert out[3]["p_hat"] == 0.5
    # Format failures never reach the solver or the verifier.
    assert len(seen["questions"]) == 2
    for bad in out[1:3]:
        assert bad["format"] == 0.0 and abs(bad["score"] - (-1 - 1 / n)) < 1e-9
