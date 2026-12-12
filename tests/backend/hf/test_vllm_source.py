"""vLLM's model files as reference source for the spec agents: which files a
checkpoint's architectures name (its module, a package's CUDA files, the MTP
draft vLLM's speculative config assigns it), staged beside the modeling
files and citable by their path. Runs on an in-memory vLLM tree; no network."""
from __future__ import annotations

import ast
import sys
import threading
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
    semantic `nvidia/` + `common/` + directly-imported `nvidia/ops/` files
    alongside 91 `specialized_decode/`, 24 unreferenced `nvidia/ops/`, nested
    `ops/cute_dsl/` and `ops/third_party/`, 7 `xpu/`, `amd/`, and unreferenced
    sibling subpackages."""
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
        # Semantic ops imported directly by model.py / kda.py (with nested
        # cute_dsl/ and third_party/ imports that MUST remain excluded).
        "vllm/models/kimi_k3/nvidia/ops/attn_res.py": (
            "def attn_res(x, blocks):\n"
            "    return x\n"
        ),
        "vllm/models/kimi_k3/nvidia/ops/kda_conv.py": (
            "from .cute_dsl.kda_skinny_gemm import gemm\n"
            "from .third_party.kda.chunk import chunk_kda\n"
            "def conv(x): return x\n"
        ),
        "vllm/models/kimi_k3/nvidia/ops/cute_dsl/kda_skinny_gemm.py": "def gemm(): ...\n",
        "vllm/models/kimi_k3/nvidia/ops/third_party/kda/chunk.py": "def chunk_kda(): ...\n",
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


def test_kimi_k3_semantic_closure_includes_semantic_ops_and_excludes_dsl_backend_unreferenced():
    tree, reads = _kimi_k3_tree()
    assert "ops" not in NON_SEMANTIC_DIRS
    assert {"amd", "xpu", "cpu", "specialized_decode", "cutedsl",
            "cute_dsl", "kernels", "third_party"}.issubset(NON_SEMANTIC_DIRS)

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
        "vllm/models/kimi_k3/nvidia/ops/attn_res.py",
        "vllm/models/kimi_k3/nvidia/ops/kda_conv.py",
    ]
    # Excluded hardware/DSL/third_party subtrees and unreferenced siblings/ops
    # are never even read.
    for forbidden in ("specialized_decode", "/xpu/", "/amd/", "/cute_dsl/",
                      "/third_party/", "/ops/op",
                      "kv_balanced_mla", "dense_draft.py"):
        assert not any(forbidden in p for p in reads), forbidden


def _make_tree(files: dict[str, str], *, commit: str = "abcd1234"):
    reads: list[str] = []

    class _MemTree(VllmTree):
        def read(self, path: str) -> str:
            reads.append(path)
            return files[path]

    return _MemTree(commit=commit, paths=frozenset(files)), reads


def test_wildcard_import_with_dynamic_getattr_falls_back_to_allowed():
    reg = '_M = {"FooForCausalLM": ("vllm.models.foo", "FooForCausalLM")}\n'
    files = {
        REGISTRY_PATH: reg,
        SPECULATIVE_PATH: "",
        "vllm/models/foo/__init__.py": (
            "from importlib import import_module\n"
            "from .common import *\n"
            "def __getattr__(name):\n"
            "    return getattr(import_module('.nvidia.model', __name__), name)\n"
        ),
        "vllm/models/foo/common.py": "HELPER = 1\n",
        "vllm/models/foo/nvidia/model.py": (
            "class FooForCausalLM:\n"
            "    def forward(self, x): return x\n"
        ),
        "vllm/models/foo/amd/model.py": "class FooForCausalLM: ...\n",
    }
    tree, _reads = _make_tree(files)
    result = VllmModelSource.for_config({"architectures": ["FooForCausalLM"]}, tree)
    assert isinstance(result, Resolved)
    paths = [f["path"] for f in result.files]
    assert "vllm/models/foo/nvidia/model.py" in paths
    assert "vllm/models/foo/common.py" in paths
    assert "vllm/models/foo/amd/model.py" not in paths


def test_empty_class_name_with_dynamic_getattr_falls_back_to_allowed():
    # Both missing-class tuple and explicit empty class string force fallback.
    reg = (
        '_M = {\n'
        '    "FooEmpty": ("vllm.models.foo", ""),\n'
        '    "FooShort": ("vllm.models.foo",),\n'
        '    "FooNamed": ("vllm.models.foo", "FooNamed"),\n'
        '}\n'
    )
    files = {
        REGISTRY_PATH: reg,
        SPECULATIVE_PATH: "",
        "vllm/models/foo/__init__.py": (
            "from importlib import import_module\n"
            "from .common import FooNamed\n"
            "def __getattr__(name):\n"
            "    return getattr(import_module('.nvidia.model', __name__), name)\n"
        ),
        "vllm/models/foo/common.py": "class FooNamed: ...\n",
        "vllm/models/foo/nvidia/model.py": (
            "class FooEmpty:\n"
            "    def forward(self, x): return x\n"
        ),
        "vllm/models/foo/amd/model.py": "pass\n",
    }
    tree, _reads = _make_tree(files)
    for archs in (["FooEmpty"], ["FooShort"], ["FooNamed", "FooEmpty"]):
        result = VllmModelSource.for_config({"architectures": archs}, tree)
        assert isinstance(result, Resolved)
        paths = [f["path"] for f in result.files]
        assert "vllm/models/foo/nvidia/model.py" in paths, archs
        assert "vllm/models/foo/amd/model.py" not in paths


def test_subpackage_dynamic_getattr_falls_back_to_allowed():
    reg = '_M = {"FooForCausalLM": ("vllm.models.foo", "FooForCausalLM")}\n'
    files = {
        REGISTRY_PATH: reg,
        SPECULATIVE_PATH: "",
        "vllm/models/foo/__init__.py": "from .nvidia import FooForCausalLM\n",
        "vllm/models/foo/nvidia/__init__.py": (
            "from importlib import import_module\n"
            "def __getattr__(name):\n"
            "    if name == 'FooForCausalLM':\n"
            "        return getattr(import_module('.model', __name__), name)\n"
            "    raise AttributeError(name)\n"
        ),
        "vllm/models/foo/nvidia/model.py": (
            "class FooForCausalLM:\n"
            "    def forward(self, x): return x\n"
        ),
        "vllm/models/foo/amd/model.py": "pass\n",
    }
    tree, _reads = _make_tree(files)
    result = VllmModelSource.for_config({"architectures": ["FooForCausalLM"]}, tree)
    assert isinstance(result, Resolved)
    paths = [f["path"] for f in result.files]
    assert "vllm/models/foo/nvidia/model.py" in paths
    assert "vllm/models/foo/amd/model.py" not in paths


def test_static_two_level_reexport_stays_narrowed_to_closure():
    reg = '_M = {"FooForCausalLM": ("vllm.models.foo", "FooForCausalLM")}\n'
    files = {
        REGISTRY_PATH: reg,
        SPECULATIVE_PATH: "",
        "vllm/models/foo/__init__.py": "from .nvidia import FooForCausalLM\n",
        "vllm/models/foo/nvidia/__init__.py": "from .model import FooForCausalLM\n",
        "vllm/models/foo/nvidia/model.py": (
            "class FooForCausalLM:\n"
            "    def forward(self, x): return x\n"
        ),
        "vllm/models/foo/nvidia/unused.py": "pass\n",
    }
    tree, reads = _make_tree(files)
    result = VllmModelSource.for_config({"architectures": ["FooForCausalLM"]}, tree)
    assert isinstance(result, Resolved)
    paths = [f["path"] for f in result.files]
    assert paths == [
        "vllm/models/foo/__init__.py",
        "vllm/models/foo/nvidia/__init__.py",
        "vllm/models/foo/nvidia/model.py",
    ]
    assert "vllm/models/foo/nvidia/unused.py" not in reads


def test_non_target_platform_branch_stubs_neither_fool_coverage_nor_pollute_closure():
    # Case 1: main branch uses dynamic __getattr__, while is_xpu() imports a stub.
    # Must NOT fool _init_covers_classes into dropping nvidia/model.py.
    reg = '_M = {"FooForCausalLM": ("vllm.models.foo", "FooForCausalLM")}\n'
    files_spoof = {
        REGISTRY_PATH: reg,
        SPECULATIVE_PATH: "",
        "vllm/models/foo/__init__.py": (
            "from importlib import import_module\n"
            "from vllm.platforms import current_platform\n"
            "if current_platform.is_xpu():\n"
            "    from .vl_stub import FooForCausalLM\n"
            "elif current_platform.is_cpu():\n"
            "    class FooForCausalLM: pass\n"
            "def __getattr__(name):\n"
            "    return getattr(import_module('.nvidia.model', __name__), name)\n"
        ),
        "vllm/models/foo/vl_stub.py": "class FooForCausalLM: pass\n",
        "vllm/models/foo/nvidia/model.py": (
            "class FooForCausalLM:\n"
            "    def forward(self, x): return x\n"
        ),
        "vllm/models/foo/xpu/model.py": "pass\n",
    }
    tree1, _ = _make_tree(files_spoof)
    res1 = VllmModelSource.for_config({"architectures": ["FooForCausalLM"]}, tree1)
    assert isinstance(res1, Resolved)
    assert "vllm/models/foo/nvidia/model.py" in [f["path"] for f in res1.files]

    # Case 2: DeepSeek-V4 style dispatch where is_xpu()/is_cpu() import vl_stub.py
    # and else: imports common/vl_model.py + nvidia/model.py. vl_stub.py must not
    # pollute the closure or even be read.
    files_dsv4 = {
        REGISTRY_PATH: (
            '_M = {"DeepseekV4ForConditionalGeneration": '
            '("vllm.models.deepseek_v4", "DeepseekV4ForConditionalGeneration")}\n'
        ),
        SPECULATIVE_PATH: "",
        "vllm/models/deepseek_v4/__init__.py": (
            "from vllm.platforms import current_platform\n"
            "if current_platform.is_rocm():\n"
            "    from .amd.model import DeepseekV4ForConditionalGeneration\n"
            "elif current_platform.is_xpu():\n"
            "    from .vl_stub import DeepseekV4ForConditionalGeneration\n"
            "elif current_platform.is_cpu():\n"
            "    from .vl_stub import DeepseekV4ForConditionalGeneration\n"
            "else:\n"
            "    from .common.vl_model import DeepseekV4ForConditionalGeneration\n"
        ),
        "vllm/models/deepseek_v4/vl_stub.py": "class DeepseekV4ForConditionalGeneration: pass\n",
        "vllm/models/deepseek_v4/common/vl_model.py": (
            "class DeepseekV4ForConditionalGeneration:\n"
            "    def forward(self, x): return x\n"
        ),
        "vllm/models/deepseek_v4/amd/model.py": "pass\n",
    }
    tree2, reads2 = _make_tree(files_dsv4)
    res2 = VllmModelSource.for_config(
        {"architectures": ["DeepseekV4ForConditionalGeneration"]}, tree2)
    assert isinstance(res2, Resolved)
    paths2 = [f["path"] for f in res2.files]
    assert paths2 == [
        "vllm/models/deepseek_v4/__init__.py",
        "vllm/models/deepseek_v4/common/vl_model.py",
    ]
    assert "vllm/models/deepseek_v4/vl_stub.py" not in reads2

    # Case 3: is_cuda() positive guard skips else: fallback branch.
    files_cuda = {
        REGISTRY_PATH: reg,
        SPECULATIVE_PATH: "",
        "vllm/models/foo/__init__.py": (
            "from vllm.platforms import current_platform\n"
            "if current_platform.is_cuda():\n"
            "    from .nvidia.model import FooForCausalLM\n"
            "else:\n"
            "    from .generic_stub import FooForCausalLM\n"
        ),
        "vllm/models/foo/nvidia/model.py": (
            "class FooForCausalLM:\n"
            "    def forward(self, x): return x\n"
        ),
        "vllm/models/foo/generic_stub.py": "class FooForCausalLM: pass\n",
    }
    tree3, reads3 = _make_tree(files_cuda)
    res3 = VllmModelSource.for_config({"architectures": ["FooForCausalLM"]}, tree3)
    assert isinstance(res3, Resolved)
    assert [f["path"] for f in res3.files] == [
        "vllm/models/foo/__init__.py",
        "vllm/models/foo/nvidia/model.py",
    ]
    assert "vllm/models/foo/generic_stub.py" not in reads3


def test_registered_arch_with_no_resolved_paths_returns_fetch_failed_not_not_in_vllm():
    reg = (
        '_M = {\n'
        '    "DriftForCausalLM": ("vllm.models.drift", "DriftForCausalLM"),\n'
        '    "AmdOnlyForCausalLM": ("vllm.models.amd_only", "AmdOnlyForCausalLM"),\n'
        '}\n'
    )
    files = {
        REGISTRY_PATH: reg,
        SPECULATIVE_PATH: "",
        # Only excluded backend files exist under amd_only; drift has no files at all.
        "vllm/models/amd_only/amd/model.py": "class AmdOnlyForCausalLM: pass\n",
    }
    tree, _ = _make_tree(files)
    for arch in ("DriftForCausalLM", "AmdOnlyForCausalLM"):
        result = VllmModelSource.for_config({"architectures": [arch]}, tree)
        assert isinstance(result, FetchFailed), (arch, result)
        assert not isinstance(result, NotInVllm)
        assert result.architectures == (arch,)


def test_cross_package_import_uses_same_semantic_closure_resolution():
    reg = (
        '_M = {\n'
        '    "MainForCausalLM": ("vllm.models.main_pkg", "MainForCausalLM"),\n'
        '    "OtherForCausalLM": ("vllm.models.other_pkg", "OtherForCausalLM"),\n'
        '}\n'
    )
    files = {
        REGISTRY_PATH: reg,
        SPECULATIVE_PATH: "",
        "vllm/models/main_pkg/__init__.py": "from .nvidia.model import MainForCausalLM\n",
        "vllm/models/main_pkg/nvidia/model.py": (
            "from vllm.models.other_pkg import OtherForCausalLM\n"
            "class MainForCausalLM(OtherForCausalLM):\n"
            "    def forward(self, x): return x\n"
        ),
        "vllm/models/other_pkg/__init__.py": "from .nvidia.model import OtherForCausalLM\n",
        "vllm/models/other_pkg/nvidia/model.py": (
            "from .ops.core_op import core_op\n"
            "class OtherForCausalLM:\n"
            "    def forward(self, x): return core_op(x)\n"
        ),
        "vllm/models/other_pkg/nvidia/ops/core_op.py": "def core_op(x): return x\n",
        "vllm/models/other_pkg/nvidia/unused.py": "pass\n",
        "vllm/models/other_pkg/amd/model.py": "pass\n",
    }
    tree, reads = _make_tree(files)
    result = VllmModelSource.for_config({"architectures": ["MainForCausalLM"]}, tree)
    assert isinstance(result, Resolved)
    assert [f["path"] for f in result.files] == [
        "vllm/models/main_pkg/__init__.py",
        "vllm/models/main_pkg/nvidia/model.py",
        "vllm/models/other_pkg/__init__.py",
        "vllm/models/other_pkg/nvidia/model.py",
        "vllm/models/other_pkg/nvidia/ops/core_op.py",
    ]
    assert result.imported == (
        "vllm/models/other_pkg/__init__.py",
        "vllm/models/other_pkg/nvidia/model.py",
        "vllm/models/other_pkg/nvidia/ops/core_op.py",
    )
    assert "vllm/models/other_pkg/nvidia/unused.py" not in reads
    assert "vllm/models/other_pkg/amd/model.py" not in reads


def test_ast_import_statement_is_followed_in_closure():
    reg = '_M = {"FooForCausalLM": ("vllm.models.foo", "FooForCausalLM")}\n'
    files = {
        REGISTRY_PATH: reg,
        SPECULATIVE_PATH: "",
        "vllm/models/foo/__init__.py": "from .nvidia.model import FooForCausalLM\n",
        "vllm/models/foo/nvidia/model.py": (
            "import vllm.models.foo.nvidia.ops.attn_res\n"
            "import vllm.models.foo.nvidia.helper as helper\n"
            "class FooForCausalLM:\n"
            "    def forward(self, x): return x\n"
        ),
        "vllm/models/foo/nvidia/ops/attn_res.py": "def attn_res(x): return x\n",
        "vllm/models/foo/nvidia/helper.py": "def h(x): return x\n",
        "vllm/models/foo/nvidia/unused.py": "pass\n",
    }
    tree, reads = _make_tree(files)
    result = VllmModelSource.for_config({"architectures": ["FooForCausalLM"]}, tree)
    assert isinstance(result, Resolved)
    assert [f["path"] for f in result.files] == [
        "vllm/models/foo/__init__.py",
        "vllm/models/foo/nvidia/helper.py",
        "vllm/models/foo/nvidia/model.py",
        "vllm/models/foo/nvidia/ops/attn_res.py",
    ]
    assert "vllm/models/foo/nvidia/unused.py" not in reads


def test_vllm_tree_read_many_real_concurrent_path_and_error_propagation(monkeypatch, tmp_path):
    """Exercises the real `type(self) is VllmTree` ThreadPoolExecutor branch in
    `VllmTree.read_many` (not an in-memory subclass): verifies concurrent fetches,
    disk cache writes, and HTTP 500 error propagation to `FetchFailed`."""
    monkeypatch.setattr(vllm_source, "_CACHE_DIR", tmp_path)
    monkeypatch.setattr(vllm_source, "_RETRY_BACKOFF", (0.0, 0.0))

    reg = '_M = {"FooForCausalLM": ("vllm.models.foo", "FooForCausalLM")}\n'
    payloads = {
        REGISTRY_PATH: reg,
        SPECULATIVE_PATH: "",
        "vllm/models/foo/__init__.py": "from .nvidia.model import FooForCausalLM\n",
        "vllm/models/foo/nvidia/model.py": (
            "from .a import A\n"
            "from .b import B\n"
            "from .c import C\n"
            "class FooForCausalLM:\n"
            "    def forward(self, x): return x\n"
        ),
        "vllm/models/foo/nvidia/a.py": "A = 1\n",
        "vllm/models/foo/nvidia/b.py": "B = 2\n",
        "vllm/models/foo/nvidia/c.py": "C = 3\n",
    }
    commit = "112233445566"
    prefix = f"{vllm_source._RAW}/{commit}/"
    barrier = threading.Barrier(3, timeout=5.0)
    tids: set[int] = set()
    lock = threading.Lock()

    def fake_get(url, **kwargs):
        req = httpx.Request("GET", url)
        assert url.startswith(prefix)
        rel = url[len(prefix):]
        if rel.endswith(("/a.py", "/b.py", "/c.py")):
            # Only succeeds without timeout if read_many fetches concurrently.
            barrier.wait()
            with lock:
                tids.add(threading.get_ident())
        return httpx.Response(200, text=payloads[rel], request=req)

    monkeypatch.setattr(vllm_source.httpx, "get", fake_get)
    tree = VllmTree(commit=commit, paths=frozenset(payloads))
    assert type(tree) is VllmTree
    res = VllmModelSource.for_config({"architectures": ["FooForCausalLM"]}, tree)
    assert isinstance(res, Resolved)
    assert len(tids) >= 2
    assert [f["path"] for f in res.files] == [
        "vllm/models/foo/__init__.py",
        "vllm/models/foo/nvidia/a.py",
        "vllm/models/foo/nvidia/b.py",
        "vllm/models/foo/nvidia/c.py",
        "vllm/models/foo/nvidia/model.py",
    ]
    # Cached on disk: subsequent read_many needs zero network calls.
    monkeypatch.setattr(
        vllm_source.httpx, "get",
        lambda url, **kw: (_ for _ in ()).throw(AssertionError(f"unexpected fetch {url}")),
    )
    assert tree.read_many(["vllm/models/foo/nvidia/a.py", "vllm/models/foo/nvidia/b.py"]) == {
        "vllm/models/foo/nvidia/a.py": "A = 1\n",
        "vllm/models/foo/nvidia/b.py": "B = 2\n",
    }

    # Uncached commit where one concurrent worker hits HTTP 500 -> FetchFailed.
    commit_err = "998877665544"
    prefix_err = f"{vllm_source._RAW}/{commit_err}/"

    def fake_get_500(url, **kwargs):
        req = httpx.Request("GET", url)
        rel = url[len(prefix_err):]
        if rel == "vllm/models/foo/nvidia/b.py":
            return httpx.Response(500, request=req)
        return httpx.Response(200, text=payloads[rel], request=req)

    monkeypatch.setattr(vllm_source.httpx, "get", fake_get_500)
    err_tree = VllmTree(commit=commit_err, paths=frozenset(payloads))
    err_res = VllmModelSource.for_config({"architectures": ["FooForCausalLM"]}, err_tree)
    assert isinstance(err_res, FetchFailed)
    assert "500" in err_res.reason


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


def test_platform_device_vocabularies_and_truth_gate(monkeypatch):
    target = vllm_source._TARGET_DEVICE
    non_target = vllm_source._NON_TARGET_DEVICE_TYPES

    for name in (target, *non_target):
        assert name.isidentifier() and name == name.lower() and not name.startswith("is_")
    assert target not in non_target

    def eval_guard(expr: str):
        return vllm_source._platform_test_truth(ast.parse(expr, mode="eval").body)

    for d in non_target:
        assert eval_guard(f"current_platform.is_{d}()") is False
        assert eval_guard(f'current_platform.device_type == "{d}"') is False
        assert eval_guard(f'"{d}" == current_platform.device_type') is False
        assert eval_guard(f'current_platform.device_type != "{d}"') is True
        assert eval_guard(f'current_platform.device_type in ("{d}",)') is False
        assert eval_guard(f'current_platform.device_type not in ("{d}",)') is True

    assert eval_guard(f"current_platform.is_{target}()") is True
    assert eval_guard(f"current_platform.is_{target}_alike()") is True
    assert eval_guard(f'current_platform.device_type == "{target}"') is True
    assert eval_guard(f'current_platform.device_type != "{target}"') is False
    assert eval_guard(f'current_platform.device_type in ("{target}", "xpu")') is True
    assert eval_guard(f'current_platform.device_type not in ("{target}", "xpu")') is False

    assert eval_guard("current_platform.is_out_of_tree()") is False

    assert eval_guard("current_platform.is_unknown()") is None
    assert eval_guard('current_platform.device_type == "unknown"') is None
    assert eval_guard('current_platform.device_type in ("rocm", "unknown")') is None

    assert eval_guard("current_platform.is_npu()") is None
    assert eval_guard('current_platform.device_type == "npu"') is None
    monkeypatch.setattr(
        vllm_source,
        "_NON_TARGET_DEVICE_TYPES",
        non_target | {"npu"},
    )
    assert eval_guard("current_platform.is_npu()") is False
    assert eval_guard('current_platform.device_type == "npu"') is False


def test_non_semantic_dirs_are_clean_segments_and_exclude_semantic_dirs():
    for name in NON_SEMANTIC_DIRS:
        assert name.isidentifier() and name == name.lower()
    semantic_dirs = {
        "ops",
        "models",
        "layers",
        "attention",
        "config",
        "nvidia",
        "common",
        vllm_source._TARGET_DEVICE,
    }
    assert NON_SEMANTIC_DIRS.isdisjoint(semantic_dirs)

    all_paths = frozenset(
        f"vllm/models/pkg/{d}/mod.py" for d in (NON_SEMANTIC_DIRS | semantic_dirs)
    )
    tree = VllmTree(commit="deadbeef", paths=all_paths)
    got = set(tree.module_files("vllm.models.pkg"))
    assert got == {f"vllm/models/pkg/{d}/mod.py" for d in semantic_dirs}
