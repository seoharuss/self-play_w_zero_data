"""The benchmarks of the evaluation and how their responses are generated. One definition:
run_solver_eval.sh takes its list of benchmarks from here and gen_eval_responses.py its
sampling.

Every question gets k sampled responses and a benchmark's score is their mean, mean@k.
Nothing is decoded greedily.
"""

# benchmark (benchmarks/data/<name>.parquet) -> k
SAMPLES = {
    "gsm8k": 16,
    "math500": 16,
    "minervamath": 16,
    "olympiadbench": 16,
    "imoanswerbench": 16,
    "beyondaime": 16,
    "amc23": 64,
    "aime24": 64,
    "aime25": 64,
    "aime26": 64,
    "hmmt_feb_2025": 64,
    "hmmt_feb_2026": 64,
}
# The only sampling parameter set: top_p, top_k and the rest stay at vLLM's defaults, which
# leave the distribution as it is.
TEMPERATURE = 1.0
MAX_TOKENS = 16384

# What a directory of responses was generated under: run_solver_eval.sh reuses responses
# only where this is unchanged.
SETTINGS = f"temperature={TEMPERATURE} max_tokens={MAX_TOKENS} n=" + ",".join(f"{ds}:{k}" for ds, k in SAMPLES.items())

if __name__ == "__main__":
    import sys

    print(SETTINGS if sys.argv[1:] == ["settings"] else " ".join(SAMPLES))
