"""CPU regressions for the worker failures observed on 2026-11-23."""
import os
from pathlib import Path
import subprocess
import sys


def test_flashinfer_curand_headers_compile_and_cuda_runtime_links(tmp_path):
    probe = tmp_path / "curand_probe.cu"
    probe.write_text("#include <cuda_runtime.h>\n#include <curand.h>\n#include <curand_kernel.h>\n"
                     'extern "C" int runtime_version(int *v) { return cudaRuntimeGetVersion(v); }\n')
    environment = Path(__file__).with_name("environment.sh")
    result = subprocess.run([
        "bash", "-c", 'set -euo pipefail\nsource "$1"\n'
        '"$CUDA_HOME/bin/nvcc" -std=c++17 -Xcompiler=-fPIC -c "$2" -o "$3.o"\n'
        'c++ -shared "$3.o" -L"$CUDA_HOME/lib64" -L"$CUDA_HOME/lib64/stubs" '
        '-Wl,--no-undefined -lcudart -lcuda -o "$3.so"',
        "cuda-build-check", str(environment), str(probe), str(tmp_path / "probe"),
    ], env={**os.environ, "QV_ENV": sys.prefix, "PATH": f"{sys.prefix}/bin:/usr/bin:/bin"},
        text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr


def test_hc_padding_excluded_but_real_missing_weights_still_detected(monkeypatch):
    import torch
    from vllm.model_executor.layers import linear as layers
    from vllm.model_executor import parameter
    from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig
    from vllm.models.qwen4_exp.nvidia import hyperconnection

    # Real checkpoint loading on small CPU tensors; no GPU or process group.
    for module in (layers, parameter):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(hyperconnection, "hc_up_gate_mix_supported", lambda *args: False)
    hc = hyperconnection.GatedResidual(HyperConnectionConfig(params_dtype=torch.float32))
    linear = hc.input_mix_weight_down_block_inject
    assert linear.weight.device.type == "cpu" and hc.pad_size > 0

    def load(shards):
        for shard_id, rows in shards:
            weight = torch.full((rows, hc.hyper_hidden_size), float(shard_id + 1))
            weight.shard_id = shard_id
            set(linear.load_weights([("weight", weight)]))

    load([(0, hc.hc_lowrank)])
    assert linear.pop_missing_shards() == ["weight.1"]
    load([(0, hc.hc_lowrank), (1, hc.hc_count)])
    assert linear.pop_missing_shards() == []
    assert torch.all(linear.weight[:hc.hc_lowrank] == 1)
    assert torch.all(linear.weight[hc.hc_lowrank:hc.hc_lowrank + hc.hc_count] == 2)

    # Original false positive, changing only the tracking metadata.
    linear.shard_ids = (0, 1, 2)
    load([(0, hc.hc_lowrank), (1, hc.hc_count)])
    assert linear.pop_missing_shards() == ["weight.2"]
