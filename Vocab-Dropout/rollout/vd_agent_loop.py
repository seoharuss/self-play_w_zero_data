"""verl's single-turn agent loop with the vocabulary-dropout mask on the challenger's rollouts.

verl builds one request per rollout and passes its sampling parameters to vLLM as they are,
so the mask goes in as SamplingParams.allowed_token_ids and verl itself is unchanged. Which
mask a rollout gets is written in its dataset row (data/build_dummy.py): the n rollouts of a
prompt share a row, and the rows of a training step share a mask. The actor computes
log-probabilities without the mask, over the full vocabulary, as in the paper.

Registered by agent_loops.yaml, which challenger_train.sh passes to the trainer.
"""

from typing import Any

import vocab_mask
from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop


class VocabDropoutAgentLoop(SingleTurnAgentLoop):
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        seed = kwargs["extra_info"]["vd_mask_seed"]
        mask = vocab_mask.allowed_ids(self.tokenizer, kwargs["extra_info"]["vd_alpha"], seed)
        if mask is None:  # no dropout: R-Zero's rollout
            return await super().run(sampling_params, **kwargs)
        output = await super().run({**sampling_params, "allowed_token_ids": mask[0]}, **kwargs)
        vocab_mask.check(output.response_ids, mask[1], seed)
        return output
