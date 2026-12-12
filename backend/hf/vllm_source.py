"""vLLM's implementation of a model, as reference source for the spec agents.

The transformers modeling code is the primary source a spec is written and
reviewed against, but it does not cover everything a served model runs: an
MTP head is often absent from it entirely (transformers drops the layer on
load), and so are weights only a serving framework reads. vLLM implements
those parts, so the spec agents also read vLLM's model files for the
checkpoint's `architectures`.

Which files: vLLM's model registry (`vllm/model_executor/models/registry.py`)
maps an architecture to a module, either one file under
`vllm/model_executor/models/` or a package under `vllm/models/` (every file
in the package's semantic modeling scope is taken). The MTP draft model is the
architecture vLLM's
speculative config rewrites the checkpoint's `model_type` to
(`SpeculativeConfig.hf_config_override`), read here from that method's
source, plus the registry's `<module>_mtp` module of the model's own module
where vLLM keeps one (an override that imports its draft class by name
names no architecture); its module is taken the same way. Non-semantic
hardware backend and low-level kernel/DSL subtrees (`NON_SEMANTIC_DIRS`:
`amd/`, `xpu/`, `cpu/`, `specialized_decode/`, `cutedsl/`, `cute_dsl/`,
`kernels/`, `third_party/`) are left out — while semantic `ops/` files
imported by the model remain in scope (excluding nested `cute_dsl/` and
`third_party/` subtrees). When a package's `__init__.py` statically exports
all requested classes we follow its intra-package AST import closure within
that semantic scope so unreferenced subpackages are never fetched. A model
module that builds on another registered model module (a subclass of its
model, a layer it reuses) brings that module too, one import deep.

The files are read at vLLM main's tip over GitHub (the newest models need the
newest vLLM) and cached per commit; the commit travels with the files so a
run can say which vLLM it read. `VllmModelSource.for_config` returns one of
three explicit outcomes — `VllmModelSource` (`Resolved`), `NotInVllm`, or
`FetchFailed(reason)` — so callers can distinguish a model vLLM does not
implement from a failed fetch (never silently folded to `None`).
"""
from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import httpx

logger = logging.getLogger(__name__)

REPO = "vllm-project/vllm"
_API = f"https://api.github.com/repos/{REPO}"
_RAW = f"https://raw.githubusercontent.com/{REPO}"
REGISTRY_PATH = "vllm/model_executor/models/registry.py"
SPECULATIVE_PATH = "vllm/config/speculative.py"
_MODELS_DIR = "vllm/model_executor/models"
_CACHE_DIR = Path.home() / ".cache" / "huggingarch" / "vllm_source"
#: how long main's tip is reused before it is asked for again
_TIP_TTL_SEC = 3600
#: non-semantic hardware backend and low-level kernel/DSL subtrees excluded
#: from a `vllm/models/<pkg>/` package's semantic modeling scope.
NON_SEMANTIC_DIRS: frozenset[str] = frozenset({
    "amd",
    "xpu",
    "cpu",
    "specialized_decode",
    "cutedsl",
    "cute_dsl",
    "kernels",
    "third_party",
})
#: target platform device name and non-target upstream vLLM `current_platform.device_type`
#: vocabulary; platform predicate sets below are derived from these two sources.
_TARGET_DEVICE: str = "cuda"
_NON_TARGET_DEVICE_TYPES: frozenset[str] = frozenset({
    "rocm",
    "xpu",
    "cpu",
    "tpu",
    "hpu",
    "neuron",
})
#: `current_platform` predicates known to evaluate false on the target
#: (CUDA/NVIDIA) platform — branches guarded by these are pruned during AST
#: import closure analysis so XPU/CPU/ROCm/TPU stubs cannot pollute the closure.
_NON_TARGET_PLATFORM_METHODS: frozenset[str] = (
    frozenset(f"is_{d}" for d in _NON_TARGET_DEVICE_TYPES) | {"is_out_of_tree"}
)
_TARGET_PLATFORM_METHODS: frozenset[str] = frozenset({
    f"is_{_TARGET_DEVICE}",
    f"is_{_TARGET_DEVICE}_alike",
})
#: transient HTTP status codes retried by `_get`
_RETRYABLE_STATUSES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
#: backoff delays (seconds) between retry attempts in `_get`
_RETRY_BACKOFF: Tuple[float, ...] = (0.5, 1.5)
_FETCH_WORKERS = 6


@dataclass(frozen=True)
class VllmTree:
    """vLLM at one commit: its file list, and file text on demand (cached)."""

    commit: str
    paths: frozenset

    @classmethod
    def at_main(cls) -> "VllmTree":
        commit = _main_tip()
        listing = _cache_path(commit, "_tree.json")
        if listing.is_file():
            paths = json.loads(listing.read_text(encoding="utf-8"))
        else:
            r = _get(f"{_API}/git/trees/{commit}", params={"recursive": "1"})
            paths = [e["path"] for e in r.json()["tree"] if e.get("type") == "blob"]
            _write(listing, json.dumps(paths))
        return cls(commit=commit, paths=frozenset(paths))

    def read(self, path: str) -> str:
        cached = _cache_path(self.commit, path)
        if cached.is_file():
            return cached.read_text(encoding="utf-8")
        text = _get(f"{_RAW}/{self.commit}/{path}").text
        _write(cached, text)
        return text

    def read_many(self, paths: Sequence[str]) -> Dict[str, str]:
        """Read multiple repo paths, fetching uncached files concurrently on
        the real network-backed `VllmTree` while delegating sequentially to
        `self.read` for in-memory test subclasses."""
        unique = list(dict.fromkeys(paths))
        if not unique:
            return {}
        out: Dict[str, str] = {}
        if type(self) is VllmTree and len(unique) > 1:
            uncached = [p for p in unique if not _cache_path(self.commit, p).is_file()]
            if len(uncached) > 1:
                workers = min(_FETCH_WORKERS, len(uncached))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    texts = list(pool.map(self.read, uncached))
                out.update(zip(uncached, texts, strict=True))
        for p in unique:
            if p not in out:
                out[p] = self.read(p)
        return out

    def module_files(self, module: str) -> List[str]:
        """The repo paths of a registry module: `hy_v3` is
        `vllm/model_executor/models/hy_v3.py`; `vllm.models.hy_v4` is every
        semantic `.py` file of the package `vllm/models/hy_v4/` (excluding
        `NON_SEMANTIC_DIRS`)."""
        if "." not in module:
            path = f"{_MODELS_DIR}/{module}.py"
            return [path] if path in self.paths else []
        package = module.replace(".", "/")
        single = f"{package}.py"
        if single in self.paths:
            return [single]
        return sorted(p for p in self.paths
                      if p.startswith(package + "/") and p.endswith(".py")
                      and not (NON_SEMANTIC_DIRS
                               & set(p[len(package) + 1:].split("/")[:-1])))


@dataclass(frozen=True)
class NotInVllm:
    """vLLM's registry has none of the checkpoint's architectures."""

    architectures: tuple[str, ...] = ()


@dataclass(frozen=True)
class FetchFailed:
    """Reading vLLM's tree or model files failed (network, HTTP, or parse error)."""

    reason: str
    architectures: tuple[str, ...] = ()


@dataclass(frozen=True)
class VllmModelSource:
    """The vLLM files of one model: `files` is `[{path, text}]`, each `path`
    relative to the vLLM repo root (`vllm/models/hy_v4/nvidia/mtp.py`);
    `imported` names the ones only brought in by an import of another model
    module, the rest are the model's own."""

    commit: str
    architectures: tuple
    files: tuple
    imported: tuple = ()

    @classmethod
    def for_config(cls, config: dict, tree: Optional[VllmTree] = None) -> "VllmSourceResult":
        """vLLM's files for the config's architectures and their MTP draft
        model, `NotInVllm` when vLLM has none of them, or `FetchFailed(reason)`
        when reading vLLM fails."""
        archs = [a for a in (config.get("architectures") or []) if isinstance(a, str)]
        if not archs:
            return NotInVllm(architectures=())
        try:
            tree = tree or VllmTree.at_main()
            meta_texts = tree.read_many([REGISTRY_PATH, SPECULATIVE_PATH])
            entries = registry_entries(meta_texts[REGISTRY_PATH])
            registry = {a: mod for a, (mod, _cls) in entries.items()}
            drafts = mtp_architectures(meta_texts[SPECULATIVE_PATH],
                                       str(config.get("model_type") or ""), set(registry))
            own = {registry[a] for a in archs if a in registry}
            siblings = [a for a, m in registry.items() if m in {f"{o}_mtp" for o in own}]
            wanted = list(dict.fromkeys(a for a in [*archs, *drafts, *siblings] if a in registry))
            if not wanted:
                return NotInVllm(architectures=tuple(archs))
            cache: Dict[str, str] = {}
            paths: List[str] = []
            wanted_by_mod: Dict[str, List[str]] = {}
            for arch in wanted:
                mod, cls_name = entries[arch]
                names = wanted_by_mod.setdefault(mod, [])
                if cls_name not in names:
                    names.append(cls_name)
            for mod, cls_names in wanted_by_mod.items():
                mod_paths = _resolve_module_paths(tree, mod, cls_names, cache)
                paths += [p for p in mod_paths if p not in paths]
            if not paths:
                mods = ", ".join(wanted_by_mod)
                return FetchFailed(
                    reason=(f"registered architectures {wanted} resolved no "
                            f"semantic source files (modules: {mods})"),
                    architectures=tuple(archs),
                )
            own_paths = list(paths)
            own_mods = set(wanted_by_mod)
            model_files = {f for m in set(registry.values()) for f in tree.module_files(m)}
            missing_own = [p for p in own_paths if p not in cache]
            if missing_own:
                cache.update(tree.read_many(missing_own))
            imported_by_mod: Dict[str, List[str]] = {}
            for path in own_paths:
                for mod, sym in _imported_modules(cache[path], tree.paths):
                    if any(mod == m or mod.startswith(m + ".") for m in own_mods):
                        continue
                    syms = imported_by_mod.setdefault(mod, [])
                    if sym not in syms:
                        syms.append(sym)
            for mod, syms in imported_by_mod.items():
                if not (set(tree.module_files(mod)) & model_files):
                    continue
                mod_paths = _resolve_module_paths(tree, mod, syms, cache)
                paths += [f for f in mod_paths if f in model_files and f not in paths]
            missing = [p for p in paths if p not in cache]
            if missing:
                cache.update(tree.read_many(missing))
            files = tuple({"path": p, "text": cache[p]} for p in paths)
        except (httpx.HTTPError, OSError, ValueError, KeyError, SyntaxError) as exc:
            logger.warning("vLLM source for %s unavailable: %s", archs, exc)
            return FetchFailed(reason=f"{type(exc).__name__}: {exc}",
                               architectures=tuple(archs))
        return cls(commit=tree.commit, architectures=tuple(wanted), files=files,
                   imported=tuple(p for p in paths if p not in own_paths))


Resolved = VllmModelSource
VllmSourceResult = Union[VllmModelSource, NotInVllm, FetchFailed]


def _resolve_module_paths(tree: VllmTree, module: str, wanted_classes: Sequence[str],
                          cache: Dict[str, str]) -> List[str]:
    """Semantic repo paths for one registry module.

    Single-file modules resolve directly. For a package (`vllm.models.<pkg>`)
    whose `__init__.py` statically imports/defines every requested class within
    the semantic scope (`tree.module_files`), walk its intra-package AST import
    closure so unreferenced subpackages are never fetched. Otherwise fall back
    to the package's filtered `tree.module_files(module)`."""
    allowed = tree.module_files(module)
    if "." not in module or not allowed:
        return allowed
    package = module.replace(".", "/")
    init_path = f"{package}/__init__.py"
    if init_path not in allowed:
        return allowed
    allowed_set = set(allowed)
    if init_path not in cache:
        cache[init_path] = tree.read(init_path)
    init_tree = ast.parse(cache[init_path])
    if not _init_covers_classes(init_tree, init_path, package, wanted_classes, allowed_set):
        return allowed
    trees: Dict[str, ast.Module] = {init_path: init_tree}
    visited: Set[str] = {init_path}
    frontier: List[str] = [init_path]
    while frontier:
        missing = [p for p in frontier if p not in cache]
        if missing:
            cache.update(tree.read_many(missing))
        next_frontier: List[str] = []
        for cur in frontier:
            cur_tree = trees.get(cur)
            if cur_tree is None:
                cur_tree = ast.parse(cache[cur])
                trees[cur] = cur_tree
            if (cur != init_path and cur.endswith("/__init__.py")
                    and _has_dynamic_export(cur_tree)):
                return allowed
            for target in _intra_package_imports(cur_tree, cur, package, allowed_set):
                if target not in visited:
                    visited.add(target)
                    next_frontier.append(target)
        frontier = next_frontier
    if not _closure_resolves_classes(trees, init_path, package, wanted_classes, allowed_set):
        return allowed
    return sorted(visited)


def _is_current_platform(node: ast.AST) -> bool:
    return ((isinstance(node, ast.Name) and node.id == "current_platform")
            or (isinstance(node, ast.Attribute) and node.attr == "current_platform"))


def _is_device_type_attr(node: ast.AST) -> bool:
    return (isinstance(node, ast.Attribute) and node.attr == "device_type"
            and _is_current_platform(node.value))


def _str_collection(node: ast.AST) -> Optional[Set[str]]:
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        vals: Set[str] = set()
        for elt in node.elts:
            if not (isinstance(elt, ast.Constant) and isinstance(elt.value, str)):
                return None
            vals.add(elt.value)
        return vals
    return None


def _platform_test_truth(test: ast.AST) -> Optional[bool]:
    """Evaluate `current_platform` guards on the target (CUDA/NVIDIA) platform.
    Returns `True` / `False` when statically known, or `None` otherwise."""
    if (isinstance(test, ast.Call) and isinstance(test.func, ast.Attribute)
            and _is_current_platform(test.func.value)
            and not test.args and not test.keywords):
        if test.func.attr in _NON_TARGET_PLATFORM_METHODS:
            return False
        if test.func.attr in _TARGET_PLATFORM_METHODS:
            return True
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        inner = _platform_test_truth(test.operand)
        return None if inner is None else (not inner)
    if isinstance(test, ast.BoolOp):
        vals = [_platform_test_truth(v) for v in test.values]
        if isinstance(test.op, ast.And):
            if False in vals:
                return False
            if all(v is True for v in vals):
                return True
            return None
        if isinstance(test.op, ast.Or):
            if True in vals:
                return True
            if all(v is False for v in vals):
                return False
            return None
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        op = test.ops[0]
        left, right = test.left, test.comparators[0]
        if isinstance(op, (ast.Eq, ast.NotEq)):
            if _is_device_type_attr(left) and isinstance(right, ast.Constant) and isinstance(right.value, str):
                dev = right.value
            elif _is_device_type_attr(right) and isinstance(left, ast.Constant) and isinstance(left.value, str):
                dev = left.value
            else:
                dev = None
            if dev is not None:
                if dev == _TARGET_DEVICE:
                    return isinstance(op, ast.Eq)
                if dev in _NON_TARGET_DEVICE_TYPES:
                    return isinstance(op, ast.NotEq)
        elif isinstance(op, (ast.In, ast.NotIn)) and _is_device_type_attr(left):
            devs = _str_collection(right)
            if devs:
                if _TARGET_DEVICE in devs:
                    return isinstance(op, ast.In)
                if devs <= _NON_TARGET_DEVICE_TYPES:
                    return isinstance(op, ast.NotIn)
    return None


def _walk_semantic_ast(root: ast.AST):
    """Yield AST nodes reachable on the target (CUDA/NVIDIA) platform, pruning
    branches guarded by non-target `current_platform` checks."""
    stack: List[ast.AST] = [root]
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, ast.If):
            truth = _platform_test_truth(node.test)
            if truth is True:
                children: Sequence[ast.AST] = [node.test, *node.body]
            elif truth is False:
                children = [node.test, *node.orelse]
            else:
                children = [node.test, *node.body, *node.orelse]
        else:
            children = list(ast.iter_child_nodes(node))
        stack.extend(reversed(children))


_TRY_NODES = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)


def _semantic_module_stmts(stmts: Sequence[ast.stmt]):
    """Yield module-scope statements reachable on the target platform,
    descending into `If`/`Try`/`With` blocks without entering `def`/`class`."""
    for stmt in stmts:
        if isinstance(stmt, ast.If):
            truth = _platform_test_truth(stmt.test)
            if truth is True:
                yield from _semantic_module_stmts(stmt.body)
            elif truth is False:
                yield from _semantic_module_stmts(stmt.orelse)
            else:
                yield from _semantic_module_stmts(stmt.body)
                yield from _semantic_module_stmts(stmt.orelse)
        elif isinstance(stmt, _TRY_NODES):
            yield from _semantic_module_stmts(stmt.body)
            for handler in stmt.handlers:
                yield from _semantic_module_stmts(handler.body)
            yield from _semantic_module_stmts(stmt.orelse)
            yield from _semantic_module_stmts(stmt.finalbody)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            yield from _semantic_module_stmts(stmt.body)
        else:
            yield stmt


def _has_dynamic_export(tree: ast.Module) -> bool:
    """Whether a module defines module-level `__getattr__` or invokes dynamic
    import (`import_module` / `__import__`) on the target platform."""
    for stmt in _semantic_module_stmts(tree.body):
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == "__getattr__":
            return True
    dynamic_names: Set[str] = {"import_module", "__import__"}
    for node in _walk_semantic_ast(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "importlib":
            for alias in node.names:
                if alias.name == "import_module":
                    dynamic_names.add(alias.asname or alias.name)
    for node in _walk_semantic_ast(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id in dynamic_names:
            return True
        if isinstance(func, ast.Attribute) and func.attr == "import_module":
            return True
    return False


def _import_from_base_parts(node: ast.ImportFrom, cur_path: str) -> Optional[List[str]]:
    cur_pkg = cur_path[:-3].split("/")[:-1]
    if node.level > 0:
        up = node.level - 1
        if up > len(cur_pkg):
            return None
        base_parts = cur_pkg[:len(cur_pkg) - up]
        return base_parts + (node.module.split(".") if node.module else [])
    if not node.module:
        return None
    return node.module.split(".")


def _allowed_module_paths(parts: Sequence[str], package: str,
                          allowed_set: Set[str]) -> List[str]:
    if not parts:
        return []
    prefix = package + "/"
    stem = "/".join(parts)
    out: List[str] = []
    for path in (f"{stem}.py", f"{stem}/__init__.py"):
        if path.startswith(prefix) and path in allowed_set and path not in out:
            out.append(path)
    return out


def _module_bindings(
    tree: ast.AST, cur_path: str, package: str, allowed_set: Set[str],
) -> Tuple[Set[str], Dict[str, Set[str]], Dict[str, List[Tuple[str, Optional[str]]]]]:
    """Module-level static bindings on the target platform:
    `(local_defs, name_aliases, intra_package_reexports)`.

    Wildcard imports (`from .x import *`) never bind any requested class name."""
    local_defs: Set[str] = set()
    aliases: Dict[str, Set[str]] = {}
    reexports: Dict[str, List[Tuple[str, Optional[str]]]] = {}
    stmts = tree.body if isinstance(tree, ast.Module) else []
    for stmt in _semantic_module_stmts(stmts):
        if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            local_defs.add(stmt.name)
        elif isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Name):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    aliases.setdefault(target.id, set()).add(stmt.value.id)
        elif (isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
              and isinstance(stmt.value, ast.Name)):
            aliases.setdefault(stmt.target.id, set()).add(stmt.value.id)
        elif isinstance(stmt, ast.ImportFrom):
            mod_parts = _import_from_base_parts(stmt, cur_path)
            if mod_parts is None:
                continue
            base_targets = _allowed_module_paths(mod_parts, package, allowed_set)
            for alias in stmt.names:
                if alias.name == "*":
                    continue
                bound_name = alias.asname or alias.name
                sub_targets = _allowed_module_paths(
                    [*mod_parts, alias.name], package, allowed_set)
                entries = reexports.setdefault(bound_name, [])
                for path in sub_targets:
                    item = (path, None)
                    if item not in entries:
                        entries.append(item)
                for path in base_targets:
                    item = (path, alias.name)
                    if item not in entries:
                        entries.append(item)
                if not entries:
                    reexports.pop(bound_name, None)
    return local_defs, aliases, reexports


def _init_covers_classes(tree: ast.AST, init_path: str, package: str,
                         wanted_classes: Sequence[str], allowed_set: Set[str]) -> bool:
    """Whether `__init__.py` statically binds every requested class name on the
    target platform (defined locally or explicitly imported from an allowed
    intra-package module). Empty class names and wildcard imports never prove
    static coverage."""
    if not wanted_classes or any(not c for c in wanted_classes):
        return False
    needed = set(wanted_classes)
    local_defs, aliases, reexports = _module_bindings(tree, init_path, package, allowed_set)
    bound = set(local_defs) | set(reexports)
    changed = True
    while changed:
        changed = False
        for name, targets in aliases.items():
            if name not in bound and (targets & bound):
                bound.add(name)
                changed = True
    return needed.issubset(bound)


def _closure_resolves_classes(
    trees: Dict[str, ast.Module], init_path: str, package: str,
    wanted_classes: Sequence[str], allowed_set: Set[str],
) -> bool:
    """Verify every requested class in `wanted_classes` resolves through the
    BFS closure to a local static definition or a concrete non-dynamic module
    (never stopping at a subpackage `__init__.py` without a static re-export)."""
    bindings_cache: Dict[
        str,
        Tuple[Set[str], Dict[str, Set[str]], Dict[str, List[Tuple[str, Optional[str]]]]],
    ] = {}
    dynamic_cache: Dict[str, bool] = {}

    def _bindings(path: str):
        if path not in bindings_cache:
            bindings_cache[path] = _module_bindings(trees[path], path, package, allowed_set)
        return bindings_cache[path]

    def _is_dynamic(path: str) -> bool:
        if path not in dynamic_cache:
            dynamic_cache[path] = _has_dynamic_export(trees[path])
        return dynamic_cache[path]

    def _resolves(path: str, sym: str, seen: Set[Tuple[str, str]]) -> bool:
        if (path, sym) in seen or path not in trees:
            return False
        seen = seen | {(path, sym)}
        local_defs, aliases, reexports = _bindings(path)
        if sym in local_defs:
            return True
        for alias_target in aliases.get(sym, ()):
            if _resolves(path, alias_target, seen):
                return True
        for target_path, orig_name in reexports.get(sym, ()):
            if target_path not in trees:
                continue
            if orig_name is None:
                if target_path.endswith("/__init__.py") and _is_dynamic(target_path):
                    continue
                return True
            if target_path.endswith("/__init__.py"):
                if _is_dynamic(target_path):
                    continue
                if _resolves(target_path, orig_name, seen):
                    return True
            else:
                if not _is_dynamic(target_path) or _resolves(target_path, orig_name, seen):
                    return True
        return False

    return all(_resolves(init_path, cls_name, set()) for cls_name in wanted_classes)


def _intra_package_imports(tree: ast.AST, cur_path: str, package: str,
                           allowed_set: Set[str]) -> List[str]:
    """Allowed repo paths within `package` imported by `cur_path`."""
    out: List[str] = []
    for node in _walk_semantic_ast(tree):
        if isinstance(node, ast.ImportFrom):
            targets = _resolve_import_from(node, cur_path, package, allowed_set)
        elif isinstance(node, ast.Import):
            targets = _resolve_import(node, package, allowed_set)
        else:
            continue
        for t in targets:
            if t not in out:
                out.append(t)
    return out


def _resolve_import_from(node: ast.ImportFrom, cur_path: str, package: str,
                         allowed_set: Set[str]) -> List[str]:
    mod_parts = _import_from_base_parts(node, cur_path)
    if mod_parts is None:
        return []
    candidates: List[str] = []
    extras: List[List[str]] = [[]] + [
        [a.name] for a in node.names if a.name != "*"
    ]
    for extra in extras:
        for path in _allowed_module_paths(mod_parts + extra, package, allowed_set):
            if path not in candidates:
                candidates.append(path)
    return candidates


def _resolve_import(node: ast.Import, package: str, allowed_set: Set[str]) -> List[str]:
    prefix = package + "/"
    candidates: List[str] = []
    for alias in node.names:
        stem = alias.name.replace(".", "/")
        for path in (f"{stem}.py", f"{stem}/__init__.py"):
            if path.startswith(prefix) and path in allowed_set and path not in candidates:
                candidates.append(path)
    return candidates


def _imported_modules(source: str,
                      tree_paths: frozenset[str] = frozenset()) -> List[Tuple[str, str]]:
    """The `(module, symbol)` pairs a file imports from another vLLM model
    module (`vllm.model_executor.models.x` or `vllm.models.x...`), as
    registry-style module names plus imported symbol (`""` for wildcards or
    bare module imports so `_resolve_module_paths` falls back conservatively)."""
    out: List[Tuple[str, str]] = []
    prefix = "vllm.model_executor.models."
    for node in _walk_semantic_ast(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith(prefix):
                mod = node.module[len(prefix):]
                out.extend((mod, "" if alias.name == "*" else alias.name)
                           for alias in node.names)
            elif node.module == "vllm.model_executor.models":
                out.extend((alias.name, "")
                           for alias in node.names if alias.name != "*")
            elif node.module.startswith("vllm.models."):
                base_dir = node.module.replace(".", "/")
                for alias in node.names:
                    if alias.name == "*":
                        out.append((node.module, ""))
                    elif (f"{base_dir}/{alias.name}.py" in tree_paths
                          or f"{base_dir}/{alias.name}/__init__.py" in tree_paths):
                        out.append((f"{node.module}.{alias.name}", ""))
                    else:
                        out.append((node.module, alias.name))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(prefix):
                    out.append((alias.name[len(prefix):], ""))
                elif alias.name.startswith("vllm.models."):
                    out.append((alias.name, ""))
    return out


def registry_entries(registry_source: str) -> Dict[str, Tuple[str, str]]:
    """`{architecture: (module, class_name)}` from vLLM's registry module:
    every dict literal whose entries are `"Arch": ("module", "Class")`."""
    out: Dict[str, Tuple[str, str]] = {}
    for node in ast.walk(ast.parse(registry_source)):
        if not isinstance(node, ast.Dict):
            continue
        for key, value in zip(node.keys, node.values, strict=True):
            if (isinstance(key, ast.Constant) and isinstance(key.value, str)
                    and isinstance(value, ast.Tuple) and value.elts
                    and isinstance(value.elts[0], ast.Constant)
                    and isinstance(value.elts[0].value, str)):
                cls_name = (value.elts[1].value
                            if len(value.elts) >= 2
                            and isinstance(value.elts[1], ast.Constant)
                            and isinstance(value.elts[1].value, str)
                            else "")
                out.setdefault(key.value, (value.elts[0].value, cls_name))
    return out


def registry_modules(registry_source: str) -> Dict[str, str]:
    """`{architecture: module}` from vLLM's registry module: every dict
    literal whose entries are `"Arch": ("module", "Class")`."""
    return {arch: mod for arch, (mod, _cls) in registry_entries(registry_source).items()}


def mtp_architectures(speculative_source: str, model_type: str,
                      architectures: Set[str]) -> List[str]:
    """The draft architectures vLLM's `hf_config_override` assigns a
    checkpoint of `model_type`. The method is a sequence of
    `if hf_config.model_type == / in …:` blocks, each of which may rewrite
    `model_type` for the blocks after it (`deepseek_v3` → `deepseek_mtp` →
    `DeepSeekMTPModel`); a block that applies contributes every
    architecture name it writes."""
    method = next((n for n in ast.walk(ast.parse(speculative_source))
                   if isinstance(n, ast.FunctionDef) and n.name == "hf_config_override"),
                  None)
    if method is None or not model_type:
        return []
    types = {model_type}
    found: List[str] = []
    for stmt in method.body:
        if not isinstance(stmt, ast.If) or not (_tested_types(stmt.test) & types):
            continue
        for node in ast.walk(ast.Module(body=stmt.body, type_ignores=[])):
            if isinstance(node, ast.Assign) and _is_model_type(node.targets[0]) \
                    and isinstance(node.value, ast.Constant):
                types.add(str(node.value.value))
            if (isinstance(node, ast.Constant) and node.value in architectures
                    and node.value not in found):
                found.append(node.value)
    return found


def _is_model_type(node: ast.AST) -> bool:
    return isinstance(node, ast.Attribute) and node.attr == "model_type"


def _tested_types(test: ast.AST) -> Set[str]:
    """The model types an `if` compares `….model_type` against."""
    out: Set[str] = set()
    for node in ast.walk(test):
        if isinstance(node, ast.Compare) and _is_model_type(node.left):
            for comp in node.comparators:
                for c in ast.walk(comp):
                    if isinstance(c, ast.Constant) and isinstance(c.value, str):
                        out.add(c.value)
    return out


def _main_tip() -> str:
    marker = _CACHE_DIR / "_main.json"
    if marker.is_file():
        cached = json.loads(marker.read_text(encoding="utf-8"))
        if time.time() - cached.get("at", 0) < _TIP_TTL_SEC:
            return cached["commit"]
    commit = _get(f"{_API}/commits/main").json()["sha"]
    _write(marker, json.dumps({"commit": commit, "at": time.time()}))
    return commit


def _get(url: str, params: Optional[dict] = None) -> httpx.Response:
    headers = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token and url.startswith(_API):
        headers["Authorization"] = f"Bearer {token}"
    attempts = len(_RETRY_BACKOFF) + 1
    for attempt in range(attempts):
        try:
            r = httpx.get(url, params=params, headers=headers,
                          timeout=30.0, follow_redirects=True)
            r.raise_for_status()
            return r
        except httpx.HTTPStatusError as exc:
            if (exc.response.status_code not in _RETRYABLE_STATUSES
                    or attempt + 1 >= attempts):
                raise
        except httpx.TransportError:
            if attempt + 1 >= attempts:
                raise
        time.sleep(_RETRY_BACKOFF[attempt])
    raise AssertionError("unreachable")


def _cache_path(commit: str, path: str) -> Path:
    return _CACHE_DIR / commit / path


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
