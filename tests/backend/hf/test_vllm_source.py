"""vLLM's model files as reference source for the spec agents: which files a
checkpoint's architectures name (its module, a package's CUDA files, the MTP
draft vLLM's speculative config assigns it), staged beside the modeling
files and citable by their path. Runs on an in-memory vLLM tree; no network."""
from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from backend.hf import vllm_source
from backend.hf.vllm_source import (
    FetchFailed, NON_SEMANTIC_DIRS, NotInVllm, REGISTRY_PATH, Resolved,
    SPECULATIVE_PATH, VllmModelSource, VllmTree, mtp_architectures,
    registry_modules,
)
from backend.spec_worker._prompts.system import source_files_section
from backend.spec_worker.overlay import stage_vllm_source
from backend.spec_worker.review_evidence import SnapshotFacts

REGISTRY = '''
_TEXT_GENERATION_MODELS = {
    "DeepseekV3ForCausalLM": ("deepseek_v2", "DeepseekV3ForCausalLM"),
    "HYV3ForCausalLM": ("hy_v3", "HYV3ForCausalLM"),
    "HYV4ForCausalLM": ("vllm.models.hy_v4", "HYV4ForCausalLM"),
    "MiMoV2ForCausalLM": ("mimo_v2", "MiMoV2ForCausalLM"),
}
_SPECULATIVE_DECODING_MODELS = {
    "DeepSeekMTPModel": ("deepseek_mtp", "DeepSeekMTP"),
    "HYV3MTPModel": ("hy_v3_mtp", "HYV3MTP"),
    "HYV4MTPModel": ("vllm.models.hy_v4", "HYV4MTP"),
    "MiMoV2MTPModel": ("mimo_v2_mtp", "MiMoV2MTP"),
}
'''

SPECULATIVE = '''
class SpeculativeConfig:
    @staticmethod
    def hf_config_override(hf_config):
        if hf_config.model_type in ("deepseek_v3", "deepseek_v32"):
            hf_config.model_type = "deepseek_mtp"
        if hf_config.model_type == "deepseek_mtp":
            hf_config.update({"architectures": ["DeepSeekMTPModel"]})
        if hf_config.model_type == "hy_v3":
            hf_config.model_type = "hy_v3_mtp"
            hf_config.update({"architectures": ["HYV3MTPModel"]})
        if hf_config.model_type == "hy_v4":
            hf_config.update({"architectures": ["HYV4MTPModel"]})
        return hf_config
'''

FILES = {
    REGISTRY_PATH: REGISTRY,
    SPECULATIVE_PATH: SPECULATIVE,
    "vllm/model_executor/models/deepseek_v2.py": "class DeepseekV3ForCausalLM: ...\n",
    "vllm/model_executor/models/deepseek_mtp.py": "class DeepSeekMTP: ...\n",
    "vllm/model_executor/models/hy_v3.py": "class HYV3ForCausalLM: ...\n",
    "vllm/model_executor/models/hy_v3_mtp.py": "self.enorm = RMSNorm(config.hidden_size)\n",
    "vllm/model_executor/models/mimo_v2.py": "class MiMoV2ForCausalLM: ...\n",
    "vllm/model_executor/models/mimo_v2_mtp.py": "class MiMoV2MTP: ...\n",
    "vllm/models/hy_v4/__init__.py": "from .nvidia.model import HYV4ForCausalLM\n",
    "vllm/models/hy_v4/nvidia/model.py": (
        "from vllm.model_executor.models.deepseek_v2 import DeepseekV2MLP\n"
        "from vllm.model_executor.models.utils import maybe_prefix\n"
        "class HYV4ForCausalLM: ...\n"),
    "vllm/model_executor/models/utils.py": "def maybe_prefix(): ...\n",
    "vllm/models/hy_v4/nvidia/mtp.py": "self.eh_proj = nn.Linear(2 * h, h)\n",
    "vllm/models/hy_v4/amd/model.py": "class HYV4ForCausalLM: ...\n",
}


class _Tree(VllmTree):
    def read(self, path: str) -> str:
        return FILES[path]


TREE = _Tree(commit="c0ffee", paths=frozenset(FILES))


def _paths(config):
    return [f["path"] for f in VllmModelSource.for_config(config, TREE).files]


def test_registry_maps_each_architecture_to_its_module():
    reg = registry_modules(REGISTRY)
    assert reg["HYV3ForCausalLM"] == "hy_v3"
    assert reg["HYV4MTPModel"] == "vllm.models.hy_v4"


def test_the_mtp_draft_follows_the_model_type_rewrites():
    archs = set(registry_modules(REGISTRY))
    assert mtp_architectures(SPECULATIVE, "deepseek_v3", archs) == ["DeepSeekMTPModel"]
    assert mtp_architectures(SPECULATIVE, "hy_v3", archs) == ["HYV3MTPModel"]
    assert mtp_architectures(SPECULATIVE, "qwen3", archs) == []


def test_a_model_brings_its_module_and_its_mtp_draft():
    assert _paths({"architectures": ["HYV3ForCausalLM"], "model_type": "hy_v3"}) == [
        "vllm/model_executor/models/hy_v3.py", "vllm/model_executor/models/hy_v3_mtp.py"]
    assert _paths({"architectures": ["DeepseekV3ForCausalLM"], "model_type": "deepseek_v3"}) == [
        "vllm/model_executor/models/deepseek_v2.py", "vllm/model_executor/models/deepseek_mtp.py"]


def test_an_mtp_module_beside_the_models_own_counts_without_an_override():
    assert _paths({"architectures": ["MiMoV2ForCausalLM"], "model_type": "mimo_v2"}) == [
        "vllm/model_executor/models/mimo_v2.py", "vllm/model_executor/models/mimo_v2_mtp.py"]


def test_a_package_brings_its_cuda_files_not_its_rocm_ones():
    source = VllmModelSource.for_config({"architectures": ["HYV4ForCausalLM"],
                                         "model_type": "hy_v4"}, TREE)
    assert [f["path"] for f in source.files] == [
        "vllm/models/hy_v4/__init__.py", "vllm/models/hy_v4/nvidia/model.py",
        "vllm/models/hy_v4/nvidia/mtp.py", "vllm/model_executor/models/deepseek_v2.py"]
    # a registered model module it imports comes along, marked imported; a
    # helper module (utils) does not
    assert source.imported == ("vllm/model_executor/models/deepseek_v2.py",)


def test_an_architecture_vllm_lacks_brings_nothing():
    unknown = VllmModelSource.for_config({"architectures": ["Unknown"]}, TREE)
    assert isinstance(unknown, NotInVllm)
    assert unknown.architectures == ("Unknown",)
    empty = VllmModelSource.for_config({}, TREE)
    assert isinstance(empty, NotInVllm)
    assert empty.architectures == ()


def _kimi_k3_tree(*, fail_path: str | None = None):
    """Simulated 153+ file `vllm.models.kimi_k3` tree mirroring the real layout:
    semantic `nvidia/` + `common/` files alongside 91 `specialized_decode/`,
    24 `nvidia/ops/`, 7 `xpu/`, `amd/`, and unreferenced sibling subpackages."""
    reg = '''
_MULTIMODAL_MODELS = {
    "KimiK31ForConditionalGeneration": (
        "vllm.models.kimi_k3",
        "KimiK3ForConditionalGeneration",
    ),
}
_SPECULATIVE_DECODING_MODELS = {
    "KimiK3MTPModel": ("vllm.models.kimi_k3", "KimiK3MTP"),
}
'''
    spec = '''
class SpeculativeConfig:
    @staticmethod
    def hf_config_override(hf_config):
        if hf_config.model_type == "kimi_k3":
            hf_config.update({"architectures": ["KimiK3MTPModel"]})
        return hf_config
'''
    files: dict[str, str] = {
        REGISTRY_PATH: reg,
        SPECULATIVE_PATH: spec,
        "vllm/models/kimi_k3/__init__.py": (
            "if TYPE_CHECKING:\n"
            "    from .nvidia.model import KimiK3ForConditionalGeneration\n"
            "    from .nvidia.mtp import KimiK3MTP\n"
            "elif current_platform.is_rocm():\n"
            "    from .amd.model import KimiK3ForConditionalGeneration\n"
            "elif current_platform.is_xpu():\n"
            "    from .xpu.model import KimiK3ForConditionalGeneration\n"
            "else:\n"
            "    from .nvidia.model import KimiK3ForConditionalGeneration\n"
            "    from .nvidia.mtp import KimiK3MTP\n"
        ),
        "vllm/models/kimi_k3/nvidia/model.py": (
            "from vllm.models.kimi_k3.nvidia.dsa import KimiK3DSAAttention\n"
            "from vllm.models.kimi_k3.nvidia import kda\n"
            "from vllm.models.kimi_k3.nvidia.mla import MultiHeadLatentAttention\n"
            "from vllm.models.kimi_k3.nvidia.ops import attn_res\n"
            "from .specialized_decode.runtime.decode import SpecializedDecode\n"
            "class KimiK3ForConditionalGeneration:\n"
            "    def forward(self, input_ids):\n"
            "        return input_ids\n"
        ),
        "vllm/models/kimi_k3/nvidia/dsa.py": (
            "from vllm.models.kimi_k3.nvidia.mla import _gate\n"
            "class KimiK3DSAAttention:\n"
            "    def forward(self, x): return x\n"
        ),
        "vllm/models/kimi_k3/nvidia/kda.py": (
            "from vllm.models.kimi_k3.nvidia.ops.kda_conv import conv\n"
            "class KimiK3DeltaAttention:\n"
            "    def forward(self, x): return x\n"
        ),
        "vllm/models/kimi_k3/nvidia/mla.py": (
            "def _gate(x): return x\n"
            "class MultiHeadLatentAttention:\n"
            "    def forward(self, x): return x\n"
        ),
        "vllm/models/kimi_k3/nvidia/mtp.py": (
            "from ..common.mtp import MTPBase\n"
            "class KimiK3MTP(MTPBase):\n"
            "    def forward(self, x): return x\n"
        ),
        "vllm/models/kimi_k3/common/mtp.py": "class MTPBase: ...\n",
        # Unreferenced sibling files inside nvidia/ (outside the import closure)
        "vllm/models/kimi_k3/nvidia/dense_draft.py": "class DenseDraft: ...\n",
        "vllm/models/kimi_k3/nvidia/kv_balanced_mla/kernel.py": "def k(): ...\n",
    }
    for i in range(91):
        files[f"vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/k{i:02d}.py"] = "pass\n"
    for i in range(24):
        files[f"vllm/models/kimi_k3/nvidia/ops/op{i:02d}.py"] = "pass\n"
    for name in ("__init__", "linear", "mla", "model", "mtp"):
        files[f"vllm/models/kimi_k3/xpu/{name}.py"] = "pass\n"
    for name in ("__init__", "model", "mtp"):
        files[f"vllm/models/kimi_k3/amd/{name}.py"] = "pass\n"
    # Total non-amd files in kimi_k3 exceeds 120; with amd exceeds 130.
    reads: list[str] = []

    class _KimiTree(VllmTree):
        def read(self, path: str) -> str:
            reads.append(path)
            if fail_path is not None and path == fail_path:
                req = httpx.Request("GET", f"https://raw.githubusercontent.com/{path}")
                resp = httpx.Response(500, request=req)
                raise httpx.HTTPStatusError("500 Internal Server Error", request=req, response=resp)
            return files[path]

    return _KimiTree(commit="deadbeef", paths=frozenset(files)), reads


def test_kimi_k3_semantic_closure_excludes_specialized_decode_xpu_ops_and_unreferenced():
    tree, reads = _kimi_k3_tree()
    assert {"amd", "xpu", "specialized_decode", "cutedsl", "ops"}.issubset(NON_SEMANTIC_DIRS)

    result = VllmModelSource.for_config(
        {"architectures": ["KimiK31ForConditionalGeneration"], "model_type": "kimi_k3"},
        tree,
    )
    assert isinstance(result, Resolved)
    paths = [f["path"] for f in result.files]
    assert paths == [
        "vllm/models/kimi_k3/__init__.py",
        "vllm/models/kimi_k3/common/mtp.py",
        "vllm/models/kimi_k3/nvidia/dsa.py",
        "vllm/models/kimi_k3/nvidia/kda.py",
        "vllm/models/kimi_k3/nvidia/mla.py",
        "vllm/models/kimi_k3/nvidia/model.py",
        "vllm/models/kimi_k3/nvidia/mtp.py",
    ]
    # Excluded kernel/backend subtrees and unreferenced siblings are never even read.
    for forbidden in ("specialized_decode", "/xpu/", "/amd/", "/ops/",
                      "kv_balanced_mla", "dense_draft.py"):
        assert not any(forbidden in p for p in reads), forbidden


def test_http_500_on_single_file_returns_fetch_failed_not_none():
    tree, _reads = _kimi_k3_tree(fail_path="vllm/models/kimi_k3/nvidia/dsa.py")
    result = VllmModelSource.for_config(
        {"architectures": ["KimiK31ForConditionalGeneration"], "model_type": "kimi_k3"},
        tree,
    )
    assert result is not None
    assert isinstance(result, FetchFailed)
    assert not isinstance(result, NotInVllm)
    assert "HTTPStatusError" in result.reason
    assert "500" in result.reason
    assert result.architectures == ("KimiK31ForConditionalGeneration",)


def test_get_retries_transient_500_and_does_not_retry_404(monkeypatch):
    monkeypatch.setattr(vllm_source, "_RETRY_BACKOFF", (0.0, 0.0))
    calls: list[int] = []

    def fake_get(url, **kwargs):
        req = httpx.Request("GET", url)
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(500, request=req)
        return httpx.Response(200, text="ok", request=req)

    monkeypatch.setattr(vllm_source.httpx, "get", fake_get)
    assert vllm_source._get("https://raw.githubusercontent.com/x").text == "ok"
    assert len(calls) == 2

    calls.clear()
    monkeypatch.setattr(
        vllm_source.httpx, "get",
        lambda url, **kw: (calls.append(1) or httpx.Response(404, request=httpx.Request("GET", url))),
    )
    with pytest.raises(httpx.HTTPStatusError):
        vllm_source._get("https://raw.githubusercontent.com/missing")
    assert len(calls) == 1


def test_staged_files_are_cited_by_their_vllm_path(tmp_path):
    source = VllmModelSource.for_config(
        {"architectures": ["HYV3ForCausalLM"], "model_type": "hy_v3"}, TREE)
    staged = stage_vllm_source(tmp_path, source.files)
    assert staged[1] == str((tmp_path / "source/vllm/model_executor/models/hy_v3_mtp.py").resolve())
    facts = SnapshotFacts.from_run({}, staged)
    check = facts.check_source("vllm/model_executor/models/hy_v3_mtp.py", 1, 1,
                               "self.enorm = RMSNorm(config.hidden_size)", "raw")
    assert check.status == "verified", check
    section = source_files_section(staged)
    assert "vLLM's implementation (reference)" in section
    assert "## Full source files" in section


def test_a_path_that_leaves_the_source_dir_is_refused(tmp_path):
    with pytest.raises(ValueError):
        stage_vllm_source(tmp_path, [{"path": "../escape.py", "text": "x"}])
