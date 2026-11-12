# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""
Reward manager that holds one training step's rollouts and scores them as a batch.

RewardLoopWorker calls run_single once per rollout, as each one finishes. The
challenger's repetition penalty is defined over the whole batch, and the solver's
reward verifies a whole step in one pass, so nothing is scored until the last rollout
has arrived. RZERO_CHUNK_EXPECT must be train_batch_size * rollout.n, and the actor
must accept that many concurrent calls (VERL_REWARD_WORKER_MAX_CONCURRENCY in
patches/verl-core-rzero-fixes.patch). Use with reward.num_workers=1.

Failures raise, stopping the run: zero rewards from a grader outage, or a penalty
computed over part of a batch, would corrupt training without any visible error.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from typing import Any, Dict, List

from verl import DataProto
from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rzero_timing import record  # noqa: E402

CHUNK_EXPECT = int(os.environ["RZERO_CHUNK_EXPECT"])
# Bounds waiting for the batch, so a lost rollout cannot hang the step forever.
MAX_WAIT_SECS = float(os.getenv("RZERO_MAX_WAIT_SECS", "14400"))


class _Chunk:
    def __init__(self) -> None:
        self.payloads: List[Dict[str, Any]] = []
        self.results: List[Dict[str, Any]] = []
        self.done = asyncio.Event()
        self.error: Exception | None = None


class RZeroBatchManager(RewardManagerBase):
    def __init__(self, config, tokenizer, compute_score, reward_router_address=None, reward_model_tokenizer=None):
        super().__init__(config, tokenizer, compute_score)
        self._chunk: _Chunk | None = None

    def _payload(self, data: DataProto) -> Dict[str, Any]:
        item = data[0]
        response_ids = item.batch["responses"]
        valid_len = item.batch["attention_mask"][-response_ids.shape[-1] :].sum()
        return {
            "data_source": item.non_tensor_batch.get("data_source", ""),
            "solution_str": self.tokenizer.decode(response_ids[:valid_len], skip_special_tokens=True),
            "ground_truth": item.non_tensor_batch["reward_model"].get("ground_truth"),
            "extra_info": dict(item.non_tensor_batch.get("extra_info") or {}),
        }

    async def _score(self, chunk: _Chunk) -> None:
        t0 = time.time()
        while len(chunk.payloads) < CHUNK_EXPECT:
            if time.time() - t0 > MAX_WAIT_SECS:
                raise RuntimeError(f"only {len(chunk.payloads)}/{CHUNK_EXPECT} rollouts after {MAX_WAIT_SECS}s")
            await asyncio.sleep(0.2)
        # Rollouts arriving from here on belong to a new chunk.
        self._chunk = None
        payloads = chunk.payloads
        print(f"[batch] compute_score start n={len(payloads)} after {time.time() - t0:.0f}s", flush=True)
        # From the first finished rollout to the last, not the whole generation.
        record("rollout_tail", time.time() - t0)
        t0 = time.time()
        results = await asyncio.get_running_loop().run_in_executor(
            None,
            lambda: self.compute_score(
                data_sources=[p["data_source"] for p in payloads],
                solution_strs=[p["solution_str"] for p in payloads],
                ground_truths=[p["ground_truth"] for p in payloads],
                extra_infos=[p["extra_info"] for p in payloads],
            ),
        )
        if len(results) != len(payloads):
            raise RuntimeError(f"compute_score returned {len(results)} results for {len(payloads)} rollouts")
        chunk.results = results
        print(f"[batch] compute_score done n={len(payloads)} in {time.time() - t0:.1f}s", flush=True)
        record("reward_total", time.time() - t0)

    async def run_single(self, data: DataProto) -> dict:
        payload = self._payload(data)
        if self._chunk is None:
            self._chunk = _Chunk()
        chunk = self._chunk
        idx = len(chunk.payloads)
        chunk.payloads.append(payload)

        if idx == 0:
            try:
                await self._score(chunk)
            except BaseException as exc:  # cancellation too: the others must not wait on results
                chunk.error = exc
                self._chunk = None
                print(f"!!! [batch] reward failed: {exc!r}", flush=True)
                raise
            finally:
                chunk.done.set()
        else:
            await chunk.done.wait()
            if chunk.error is not None:
                raise RuntimeError(f"reward batch failed: {chunk.error}")

        result = chunk.results[idx]
        return {
            "reward_score": float(result["score"]),
            "reward_extra_info": {k: v for k, v in result.items() if isinstance(v, (int, float, str, bool))},
        }
