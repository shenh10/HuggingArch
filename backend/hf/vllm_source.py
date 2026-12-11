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
`ops/`, `kernels/`, `third_party/`) are left out, and when a package's
`__init__.py` statically exports all requested classes we follow its
intra-package AST import closure within that semantic scope so unreferenced
subpackages are never fetched. A model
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
    "ops",
    "kernels",
    "third_party",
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
        if type(self) is VllmTree and len(unique) > 1:
            uncached = [p for p in unique if not _cache_path(self.commit, p).is_file()]
            if len(uncached) > 1:
                workers = min(_FETCH_WORKERS, len(uncached))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    list(pool.map(self.read, uncached))
        return {p: self.read(p) for p in unique}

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
                wanted_by_mod.setdefault(mod, [])
                if cls_name and cls_name not in wanted_by_mod[mod]:
                    wanted_by_mod[mod].append(cls_name)
            for mod, cls_names in wanted_by_mod.items():
                mod_paths = _resolve_module_paths(tree, mod, cls_names, cache)
                paths += [p for p in mod_paths if p not in paths]
            if not paths:
                return NotInVllm(architectures=tuple(archs))
            own_paths = list(paths)
            own_mods = set(wanted_by_mod)
            model_files = {f for m in set(registry.values()) for f in tree.module_files(m)}
            missing_own = [p for p in own_paths if p not in cache]
            if missing_own:
                cache.update(tree.read_many(missing_own))
            for path in own_paths:
                for module in _imported_modules(cache[path]):
                    if any(module == m or module.startswith(m + ".") for m in own_mods):
                        continue
                    paths += [f for f in tree.module_files(module)
                              if f in model_files and f not in paths]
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
    visited: Set[str] = {init_path}
    frontier: List[str] = [init_path]
    while frontier:
        missing = [p for p in frontier if p not in cache]
        if missing:
            cache.update(tree.read_many(missing))
        next_frontier: List[str] = []
        for cur in frontier:
            cur_tree = init_tree if cur == init_path else ast.parse(cache[cur])
            for target in _intra_package_imports(cur_tree, cur, package, allowed_set):
                if target not in visited:
                    visited.add(target)
                    next_frontier.append(target)
        frontier = next_frontier
    return sorted(visited)


def _init_covers_classes(tree: ast.AST, init_path: str, package: str,
                         wanted_classes: Sequence[str], allowed_set: Set[str]) -> bool:
    """Whether `__init__.py` statically binds every requested class name
    (defined locally or imported from an allowed intra-package module)."""
    needed = {c for c in wanted_classes if c}
    if not needed:
        return True
    bound: Set[str] = set()
    has_wildcard = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            bound.add(node.name)
        elif isinstance(node, ast.ImportFrom):
            targets = _resolve_import_from(node, init_path, package, allowed_set)
            if not targets:
                continue
            for alias in node.names:
                if alias.name == "*":
                    has_wildcard = True
                else:
                    bound.add(alias.asname or alias.name)
    return has_wildcard or needed.issubset(bound)


def _intra_package_imports(tree: ast.AST, cur_path: str, package: str,
                           allowed_set: Set[str]) -> List[str]:
    """Allowed repo paths within `package` imported by `cur_path`."""
    out: List[str] = []
    for node in ast.walk(tree):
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
    cur_pkg = cur_path[:-3].split("/")[:-1]
    if node.level > 0:
        up = node.level - 1
        if up > len(cur_pkg):
            return []
        base_parts = cur_pkg[:len(cur_pkg) - up]
        mod_parts = base_parts + (node.module.split(".") if node.module else [])
    else:
        if not node.module:
            return []
        mod_parts = node.module.split(".")
    prefix = package + "/"
    candidates: List[str] = []
    extras: List[List[str]] = [[]] + [
        [a.name] for a in node.names if a.name != "*"
    ]
    for extra in extras:
        parts = mod_parts + extra
        if not parts:
            continue
        stem = "/".join(parts)
        for path in (f"{stem}.py", f"{stem}/__init__.py"):
            if path.startswith(prefix) and path in allowed_set and path not in candidates:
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


def _imported_modules(source: str) -> List[str]:
    """The vLLM model modules a file imports from (`vllm.model_executor.models.x`,
    `vllm.models.x...`), as registry-style module names."""
    out = []
    prefix = "vllm.model_executor.models."
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith(prefix):
                out.append(node.module[len(prefix):])
            elif node.module.startswith("vllm.models."):
                out.append(node.module)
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
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
