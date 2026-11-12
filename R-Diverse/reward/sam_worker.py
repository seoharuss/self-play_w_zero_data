# Licensed under the Apache License, Version 2.0
"""One GPU's share of one SAM phase (reward/sam.py starts these and reads their output).

    sam_worker.py code  <questions.json> <responses.json>   the code model's raw responses
    sam_worker.py embed <codes.json>     <embeddings.npy>   L2-normalized, one row per code

Each phase is its own process, so its model leaves the GPU when the phase ends.
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sam import CODER, CODER_SAMPLING, EMBED_DIM, EMBED_MAX_TOKENS, EMBEDDER, PROMPT  # noqa: E402

EMBED_BATCH = 64


def code(questions: list, out_path: str) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(CODER)
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": PROMPT.format(question=q)}], tokenize=False, add_generation_prompt=True
        )
        for q in questions
    ]
    # In-process engine with explicit sampling: `vllm serve` would add the sampling
    # defaults of the model's generation_config.json (repetition penalty, top_k).
    model = LLM(model=CODER, tokenizer=CODER, gpu_memory_utilization=float(os.environ["RDIVERSE_CODER_MEM_UTIL"]))
    sampling = SamplingParams(stop_token_ids=[tokenizer.eos_token_id], **CODER_SAMPLING)
    responses = [r.outputs[0].text for r in model.generate(prompts, sampling, use_tqdm=False)]
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(responses, fh)


def embed(codes: list, out_path: str) -> None:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(EMBEDDER)
    # fp32 as in the supplementary code; the model's own config says bf16.
    model = AutoModel.from_pretrained(EMBEDDER, torch_dtype=torch.float32).to("cuda").eval()
    emb = np.zeros((len(codes), EMBED_DIM), dtype=np.float32)
    order = sorted(range(len(codes)), key=lambda i: len(codes[i]))  # similar lengths share a batch
    with torch.no_grad():
        for start in range(0, len(order), EMBED_BATCH):
            idx = order[start : start + EMBED_BATCH]
            enc = tokenizer(
                [codes[i] for i in idx], padding=True, truncation=True, max_length=EMBED_MAX_TOKENS, return_tensors="pt"
            ).to("cuda")
            mask = enc["attention_mask"].unsqueeze(-1)
            pooled = (model(**enc).last_hidden_state * mask).sum(1) / mask.sum(1)
            emb[idx] = torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy()
    np.save(out_path, emb)


if __name__ == "__main__":
    mode, in_path, out_path = sys.argv[1:]
    with open(in_path, encoding="utf-8") as fh:
        items = json.load(fh)
    t0 = time.time()
    {"code": code, "embed": embed}[mode](items, out_path)
    print(f"[sam] {mode}: {len(items)} items in {time.time() - t0:.1f}s on GPU {os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
