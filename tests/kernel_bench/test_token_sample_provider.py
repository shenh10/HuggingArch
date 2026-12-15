"""The measured reference for the typed logits-to-token boundary."""
from __future__ import annotations

import torch

from kernel_bench.env import Env
from kernel_bench.invocation import Invocation
from kernel_bench.providers import all_providers


def _provider():
    return next(
        provider for provider in all_providers()
        if provider.signature == "token_sample"
        and provider.library == "torch")


def test_token_sample_has_a_torch_greedy_reference_provider():
    provider = _provider()
    assert provider.kernel_impl == "torch_argmax_token_sample"
    assert provider.serves.activation  # the closed declaration is non-empty


def test_the_reference_writes_i32_ids_matching_argmax():
    provider = _provider()
    invocation = Invocation(
        signature="token_sample", op="token_sample",
        dims={"B": 2, "s_sampled": 3, "n_vocab": 5},
        dtype_env={"activation": "bf16"}, phase="decode", tp=1)
    env = Env(torch_version=torch.__version__, device=None,
              device_name=None, gpu_sku=None, peak_bw_gbps=None,
              libs={"torch": torch.__version__}, library="torch")
    logits = torch.tensor(
        [[[0., -1., 2., 1., -2.],
          [3., 2., 1., 0., -1.],
          [-2., -1., 0., 1., 2.]],
         [[2., 2., 0., -1., -2.],
          [0., 1., 2., 3., 4.],
          [4., 0., 1., 2., 3.]]],
        dtype=torch.float32)
    case = provider.build(invocation, env, {"logits": logits})
    output = case.run()
    assert output.dtype == torch.int32
    assert torch.equal(output, logits.argmax(dim=-1).to(torch.int32))
