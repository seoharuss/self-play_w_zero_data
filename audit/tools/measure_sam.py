#!/usr/bin/env python
"""Measure R-Diverse's Skill-Aware Measurement (SAM) on questions this repo already generated:
how often the question-to-code step fails, what the code embeddings' cosine similarities look
like against the paper's thresholds, how large the two penalties come out, and how long each
part takes. It was written before R-Diverse/ existed, so it has its own extraction, clustering
and penalty, and takes R-Zero's BLEU share for comparison.

Three steps, each its own process (the coder is a vLLM engine, the embedder a HF model):

    python measure_sam.py codegen --run_dir <iteration dir> --prompt_file <supp>/utils/prompts.py --work <dir>
    python measure_sam.py embed   --work <dir>
    python measure_sam.py analyze --run_dir <iteration dir> --work <dir> --out <json>

<iteration dir> holds generated/, filtered/ and logs/rollouts_challenger/ of one full-length
iteration. The prompt is read from the supplementary code's file as text, never imported.
The generation settings, the code extraction, the pooling and the clustering follow the
supplementary code (start_vllm_server_code.py, caller_penalty.py).
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import re
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "R-Zero", "reward"))

CODER = "Qwen/Qwen2.5-Coder-7B-Instruct"
EMBEDDER = "jinaai/jina-code-embeddings-1.5b"
CODE2CODE_QUERY = "Find an equivalent code snippet given the following code snippet:\n"
TAU_MAX, TAU_MEAN, GAMMA, CLUSTER_TAU = 0.5, 0.25, 0.5, 0.3


# --- the supplementary code's extraction, start_vllm_server_code.py --------------------
def extract_code(raw: str) -> str | None:
    m = re.search(r"<CODE>(.*?)</CODE>", raw, re.DOTALL) or re.search(r"<CODE>(.*)", raw, re.DOTALL)
    code = m.group(1).strip() if m else ""
    if not code:
        m = re.search(r"```(?:python)?\s*(.*?)```", raw, re.DOTALL)
        code = m.group(1).strip() if m else ""
    return code if code and "def solver" in code else None


def load_questions(run_dir: str) -> dict:
    """Rollouts per training step, the generated pool, and the filter's scores."""
    from answer_equiv import parse_challenger_output

    steps = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "logs/rollouts_challenger/*.jsonl"))):
        rows = [json.loads(line) for line in open(path)]
        steps[int(os.path.basename(path).split(".")[0])] = [
            {"question": (parse_challenger_output(r["output"]) or ("",))[0], "p_hat": r.get("p_hat"), "valid": r.get("validity_valid", 1.0)}
            for r in rows
        ]
    pool, scores = {}, {}
    for path in sorted(glob.glob(os.path.join(run_dir, "generated/*.json"))):
        shard = int(path.rsplit("_", 1)[1].split(".")[0])
        pool[shard] = [r["question"] for r in json.load(open(path)) if r["score"] == 0]
    for path in sorted(glob.glob(os.path.join(run_dir, "filtered/*_results.json"))):
        shard = int(path.rsplit("_", 2)[1])
        scores[shard] = {r["question"]: r["score"] for r in json.load(open(path))}
    return {"steps": steps, "pool": pool, "scores": scores}


def codegen(args) -> None:
    import vllm
    from transformers import AutoTokenizer

    tree = ast.parse(open(args.prompt_file, encoding="utf-8").read())
    template = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "QUESTION_TO_CODE_PROMPT")
    data = load_questions(args.run_dir)
    questions = sorted({r["question"] for rows in data["steps"].values() for r in rows} | {q for qs in data["pool"].values() for q in qs} | {""})

    tok = AutoTokenizer.from_pretrained(CODER)
    t0 = time.time()
    llm = vllm.LLM(model=CODER, tokenizer=CODER, gpu_memory_utilization=0.5)
    load_s = time.time() - t0
    sp = vllm.SamplingParams(max_tokens=1024, temperature=0.0, top_p=1.0, stop=["</CODE>"], stop_token_ids=[tok.eos_token_id])
    prompts = [
        tok.apply_chat_template([{"role": "user", "content": template.format(question=q)}], tokenize=False, add_generation_prompt=True)
        for q in questions
    ]
    out, attempts, pending = {}, [], list(range(len(questions)))
    for _ in range(3):  # the supplementary code retries a failure up to 3 times, at temperature 0
        t0 = time.time()
        res = llm.generate([prompts[i] for i in pending], sampling_params=sp, use_tqdm=False)
        secs = time.time() - t0
        failed = []
        for i, r in zip(pending, res):
            o = r.outputs[0]
            code = extract_code(o.text)
            out[questions[i]] = {"code": code, "raw": o.text, "tokens": len(o.token_ids), "finish": o.finish_reason, "prompt_tokens": len(r.prompt_token_ids)}
            if code is None:
                failed.append(i)
        attempts.append({"n": len(pending), "failed": len(failed), "secs": secs, "out_tokens": sum(len(r.outputs[0].token_ids) for r in res)})
        pending = failed
        if not pending:
            break
    os.makedirs(args.work, exist_ok=True)
    json.dump({"codes": out, "attempts": attempts, "load_secs": load_s}, open(os.path.join(args.work, "codes.json"), "w"))
    print(json.dumps({"load_secs": load_s, "attempts": attempts}, indent=1))


def embed(args) -> None:
    import torch
    from transformers import AutoModel, AutoTokenizer

    codes = sorted({v["code"] for v in json.load(open(os.path.join(args.work, "codes.json")))["codes"].values() if v["code"]})
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(EMBEDDER)
    model = AutoModel.from_pretrained(EMBEDDER).to("cuda:0").eval()
    load_s = time.time() - t0
    info = {"n_codes": len(codes), "load_secs": load_s, "dtype": str(next(model.parameters()).dtype), "padding_side": tok.padding_side}

    def run(texts, pooling):
        chunks, truncated = [], 0
        for i in range(0, len(texts), 16):
            enc = tok(texts[i : i + 16], padding=True, truncation=True, max_length=1024, return_tensors="pt").to("cuda:0")
            truncated += int((enc["attention_mask"].sum(1) == 1024).sum())
            with torch.no_grad():
                h = model(**enc).last_hidden_state
            mask = enc["attention_mask"]
            if pooling == "mean":  # the supplementary code
                e = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(-1, keepdim=True)
            else:  # the model card: last real token
                last = mask.shape[1] - 1 - mask.flip(1).argmax(1) if tok.padding_side == "right" else torch.full((len(h),), mask.shape[1] - 1, device=h.device)
                e = h[torch.arange(len(h)), last]
            chunks.append(torch.nn.functional.normalize(e.float(), p=2, dim=1).cpu().numpy())
        return np.vstack(chunks), truncated

    t0 = time.time()
    mean_emb, info["truncated_at_1024"] = run(codes, "mean")
    info["embed_secs_mean"] = time.time() - t0
    info["peak_gpu_gib"] = torch.cuda.max_memory_allocated() / 2**30
    card_emb, _ = run([CODE2CODE_QUERY + c for c in codes], "last")
    np.save(os.path.join(args.work, "emb_mean.npy"), mean_emb)
    np.save(os.path.join(args.work, "emb_card.npy"), card_emb)
    json.dump({"codes": codes, **info}, open(os.path.join(args.work, "embed.json"), "w"))
    print(json.dumps(info, indent=1))


def pct(x) -> dict:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return {"n": 0}
    q = np.percentile(x, [5, 25, 50, 75, 95])
    return {"n": int(x.size), "mean": round(float(x.mean()), 4), "p5": round(q[0], 4), "p25": round(q[1], 4), "p50": round(q[2], 4), "p75": round(q[3], 4), "p95": round(q[4], 4), "max": round(float(x.max()), 4)}


def sam_share(emb: np.ndarray) -> np.ndarray:
    """cluster_share_per_code: average linkage on 1 - cosine at 0.3, share among valid codes."""
    from sklearn.cluster import AgglomerativeClustering

    if len(emb) < 2:
        return np.ones(len(emb))
    dist = 1 - emb @ emb.T
    np.fill_diagonal(dist, 0)
    labels = AgglomerativeClustering(n_clusters=None, distance_threshold=CLUSTER_TAU, metric="precomputed", linkage="average").fit_predict(dist)
    return np.bincount(labels)[labels] / len(emb)


def map_penalty(new: np.ndarray, mem: np.ndarray) -> dict:
    sims = new @ mem.T
    mx, mn = sims.max(1), sims.mean(1)
    pen = GAMMA * np.maximum(0, mx - TAU_MAX) + (1 - GAMMA) * np.maximum(0, mn - TAU_MEAN)
    return {"max_sim": pct(mx), "mean_sim": pct(mn), "frac_max_over_tau": round(float((mx > TAU_MAX).mean()), 4), "frac_mean_over_tau": round(float((mn > TAU_MEAN).mean()), 4), "p_map": pct(pen), "_pen": pen}


def analyze(args) -> None:
    from challenger_reward import cluster_share as bleu_share

    data = load_questions(args.run_dir)
    gen = json.load(open(os.path.join(args.work, "codes.json")))
    emb_info = json.load(open(os.path.join(args.work, "embed.json")))
    row = {c: i for i, c in enumerate(emb_info.pop("codes"))}
    codes = {q: v["code"] for q, v in gen["codes"].items()}
    result = {"coder": {"load_secs": gen["load_secs"], "attempts": gen["attempts"]}, "embedder": emb_info}

    asked = [q for q in codes if q]
    ok = [q for q in asked if codes[q]]
    result["coder"].update(
        n_questions=len(asked),
        n_code_ok=len(ok),
        fail_reasons={k: sum(1 for q in asked if not codes[q] and gen["codes"][q]["finish"] == k) for k in ("stop", "length")},
        failed=[{"question": q[:300], "raw": gen["codes"][q]["raw"][:300]} for q in asked if not codes[q]],
        hit_1024_tokens=sum(1 for q in asked if gen["codes"][q]["finish"] == "length"),
        out_tokens=pct([gen["codes"][q]["tokens"] for q in asked]),
        prompt_tokens=pct([gen["codes"][q]["prompt_tokens"] for q in asked]),
        empty_question_output=gen["codes"][""]["raw"][:600],
        distinct_codes=len(set(codes[q] for q in ok)),
    )

    band = lambda lo, hi: [q for s in data["scores"] for q, sc in data["scores"][s].items() if lo <= sc <= hi and codes.get(q)]
    for name in ("mean", "card"):
        emb = np.load(os.path.join(args.work, f"emb_{name}.npy"))
        vec = lambda qs: emb[[row[codes[q]] for q in qs]]
        res = result[f"pooling_{name}"] = {}
        rng = np.random.default_rng(0)
        pool_ok = [q for s in sorted(data["pool"]) for q in data["pool"][s] if codes.get(q)]
        sample = vec(list(rng.choice(pool_ok, 2000, replace=False)))
        res["random_pair_cosine_pool"] = pct((sample @ sample.T)[np.triu_indices(2000, 1)])

        # Within one training step: the batch penalty, next to the port's BLEU share.
        res["per_step"] = {}
        for step, rows in sorted(data["steps"].items()):
            qs = [r["question"] for r in rows]
            fmt = [q for q in qs if q]
            coded = [q for q in fmt if codes.get(q)]
            share = sam_share(vec(coded))
            entry = {"rollouts": len(qs), "format_ok": len(fmt), "code_ok": len(coded), "sam_share": pct(share), "sam_in_cluster_of_2plus": round(float((share > 1.5 / len(coded)).mean()), 4)}
            if name == "mean":
                b = np.array([s for s, q in zip(bleu_share(qs), qs) if q])
                entry.update(bleu_share_port=pct(b), bleu_in_cluster_of_2plus=round(float((b > 1.5 / len(qs)).mean()), 4))
            if codes.get(""):
                every = [q for q in qs if codes.get(q)]
                entry["supp_format_failure_share"] = round(float(sam_share(vec(every))[every.index("")]), 4) if "" in every else None
            res["per_step"][step] = entry

        # Against a memory bank: band-passing questions of half the pool as the memory.
        memory = [q for s in (0, 1) for q, sc in data["scores"].get(s, {}).items() if 0.25 <= sc <= 0.75 and codes.get(q)]
        last = max(data["steps"])
        new_sets = {
            "step1_rollouts": [r["question"] for r in data["steps"][1] if r["question"] and codes.get(r["question"])],
            f"step{last}_rollouts": [r["question"] for r in data["steps"][last] if r["question"] and codes.get(r["question"])],
            "other_half_of_pool": [q for s in (2, 3) for q in data["pool"].get(s, []) if codes.get(q)],
        }
        res["memory"] = {"size": len(memory), "band_0.25_0.75_all": len(band(0.25, 0.75)), "band_0.3_0.8_all": len(band(0.3, 0.8))}
        for key, qs in new_sets.items():
            m = map_penalty(vec(qs), vec(memory))
            m.pop("_pen")
            res["memory"][key] = m
        if codes.get(""):
            res["memory"]["supp_format_failure_p_map"] = round(float(map_penalty(vec([""]), vec(memory))["_pen"][0]), 4)
        res["memory"]["size_sensitivity_other_half"] = {
            n: {k: v for k, v in map_penalty(vec(new_sets["other_half_of_pool"]), vec(memory[:n])).items() if k in ("frac_max_over_tau", "frac_mean_over_tau", "p_map")}
            for n in (100, 300, 1000, len(memory))
        }

        # The reward's parts on the last step's rollouts that have a usable p_hat.
        if name == "mean":
            rows = [r for r in data["steps"][last] if r["question"] and codes.get(r["question"]) and r["valid"] == 1.0 and r["p_hat"] is not None]
            qs = [r["question"] for r in rows]
            coded_all = [r["question"] for r in data["steps"][last] if r["question"] and codes.get(r["question"])]
            share_all = dict(zip(coded_all, sam_share(vec(coded_all))))
            p = np.array([r["p_hat"] for r in rows])
            unc = np.minimum(p, 1 - p)
            rep = np.array([share_all[q] for q in qs])
            pen = map_penalty(vec(qs), vec(memory))["_pen"]
            eq11 = unc - rep - pen
            clamped = np.maximum(0, 2 * unc - rep - pen)
            result["reward_parts_last_step"] = {
                "n": len(rows),
                "uncertainty_min_s_1ms": pct(unc),
                "p_rep": pct(rep),
                "p_map": pct(pen),
                "std": {"uncertainty": round(float(unc.std()), 4), "p_rep": round(float(rep.std()), 4), "p_map": round(float(pen.std()), 4)},
                "eq11_reward": pct(eq11),
                "eq11_below_minus1": round(float((eq11 < -1).mean()), 4),
                "clamped_2x_reward": pct(clamped),
                "clamped_2x_at_zero": round(float((clamped == 0).mean()), 4),
                "rzero_port_reward_at_zero": round(float((np.maximum(0, 2 * unc - np.array([s for s, r in zip(bleu_share([r["question"] for r in data["steps"][last]]), data["steps"][last]) if r in rows])) == 0).mean()), 4),
            }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(result, open(args.out, "w"), indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["codegen", "embed", "analyze"])
    p.add_argument("--run_dir")
    p.add_argument("--prompt_file")
    p.add_argument("--work", required=True)
    p.add_argument("--out")
    a = p.parse_args()
    {"codegen": codegen, "embed": embed, "analyze": analyze}[a.step](a)
