"""A law keyed by op name has to say so, and say where its membership comes from.

`op_names` / `op_keyed` give the one gate on these tables both of its
directions: a name nobody registered, and a registered op the table omits
(`arch/op_names.verify_all`, asserted by `tests/backend/arch/test_op_names`).
That gate can only see tables that registered themselves, which left the
registration itself unstated — four of the thirteen tables in the backend had
not, including the two biggest (`layout.propagation._HANDLERS`, 98 ops, and
`layout.axis_use.AXIS_USE`, 53), and `layout.materializer`'s collective-row
builders were written INSIDE a function where nothing could have found them.

This is the check that closes that, and it is a SECOND ROUTE rather than
another reading of the same list: it does not ask the registry what has been
declared, it reads the SOURCE and finds the shape of the thing — a collection
literal, anywhere in `backend/`, whose strings are all op names.

The criterion is deliberately not a ratio ("mostly op names"): a collection
whose every string literal is a registered op, and there are at least two of
them, is a statement about a CLASS of ops, and nothing else looks like that. A
one-name condition (`self.op != "linear"`) is a statement about one op, where
there is no set to derive and nothing for a drift to happen to; it is out of
scope here on purpose.
"""
from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.ops import OP_REGISTRY

#: The two registrars. A literal inside a call to either is declared.
REGISTRARS = ("op_names", "op_keyed")

#: Everything that ships. `tests/` names ops as fixtures and expected values,
#: which is not a law keying itself by name.
SOURCE_DIRS = ("backend", "kernel_bench", "tools", "scripts")


def _literal_strings(node: ast.AST) -> List[str] | None:
    """Every string literal of a collection whose members are ALL literal
    strings, or None when the node is not such a collection.

    "All of them" matters: a dict mixing op names with computed keys, or a
    tuple of one op name and a variable, is not a table of op names, and
    calling it one would make this check cry wolf until someone turned it
    off.
    """
    if isinstance(node, ast.Dict):
        keys = node.keys
        lits = [k.value for k in keys
                if isinstance(k, ast.Constant) and isinstance(k.value, str)]
        return lits if len(lits) == len(keys) else None
    if isinstance(node, (ast.Set, ast.List, ast.Tuple)):
        lits = [e.value for e in node.elts
                if isinstance(e, ast.Constant) and isinstance(e.value, str)]
        return lits if len(lits) == len(node.elts) else None
    return None


def _source_files() -> List[Path]:
    return sorted(path for name in SOURCE_DIRS
                  for path in (PROJECT_ROOT / name).rglob("*.py"))


def unregistered_op_tables() -> List[Tuple[str, int, List[str]]]:
    """`(file, line, names)` for every op-name collection in shipped code
    that no registrar wraps."""
    known = frozenset(OP_REGISTRY)
    out: List[Tuple[str, int, List[str]]] = []
    for path in _source_files():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:  # pragma: no cover - a syntax error is its own test
            continue
        parent = {}

        def link(node: ast.AST) -> None:
            for child in ast.iter_child_nodes(node):
                parent[child] = node
                link(child)

        link(tree)

        def declared(node: ast.AST) -> bool:
            # Walk out to the enclosing call: `op_keyed({...}, covers=...)`
            # puts the literal a few levels in, and a `**{...}` spread
            # inside one is the same table.
            here = parent.get(node)
            while here is not None:
                if isinstance(here, ast.Call) \
                        and ast.unparse(here.func) in REGISTRARS:
                    return True
                here = parent.get(here)
            return False

        for node in ast.walk(tree):
            names = _literal_strings(node)
            if not names or len(names) < 2:
                continue
            if not all(name in known for name in names):
                continue
            if declared(node):
                continue
            out.append((str(path.relative_to(PROJECT_ROOT)), node.lineno,
                        sorted(set(names))))
    return out


class TestOpNameTablesRegister(unittest.TestCase):
    def test_every_op_name_table_in_shipped_code_is_registered(self):
        self.assertTrue(_source_files(), "scanned nothing — did a source "
                                         "directory move?")
        found = unregistered_op_tables()
        self.assertEqual(
            found, [],
            "these collections name only registered ops and did not go "
            "through `op_names` / `op_keyed`, so the one gate on op-name "
            "membership cannot see them: "
            + "; ".join(f"{f}:{line} {names}" for f, line, names in found)
            + ". Wrap them, and say with `covers=` the rule the membership "
              "comes from: `membership_is` when the declarations generate "
              "the set, `must_cover` when they only say what has to be in "
              "it, `may_only_cover` when they only say what may not.")

    def test_the_scan_finds_a_table_that_hides_itself(self):
        """The check's own judgement, on source it is handed rather than on
        the tree: a bare dict of op names is caught, a dict of anything else
        is not, and a registered one is let through.

        The last case is the one worth writing down: the gate's green run
        over the repo exercises only the ALLOW path (every shipped table is
        registered), so without a case here nothing would notice if
        `declared()` started returning True for everything — the gate would
        read green for the same reason a deleted gate does.
        """
        found = {}

        def scan(source: str) -> List[List[str]]:
            """The scan body, with the same allow path the repo walk uses."""
            tree = ast.parse(source)
            parent = {}

            def link(node: ast.AST) -> None:
                for child in ast.iter_child_nodes(node):
                    parent[child] = node
                    link(child)

            link(tree)

            def declared(node: ast.AST) -> bool:
                here = parent.get(node)
                while here is not None:
                    if isinstance(here, ast.Call) \
                            and ast.unparse(here.func) in REGISTRARS:
                        return True
                    here = parent.get(here)
                return False

            out = []
            for node in ast.walk(tree):
                names = _literal_strings(node)
                if names and len(names) >= 2 \
                        and all(n in OP_REGISTRY for n in names) \
                        and not declared(node):
                    out.append(sorted(names))
            return out

        found["bare"] = scan('X = {"linear": 1, "rmsnorm": 2}')
        found["not ops"] = scan('X = {"alpha": 1, "beta": 2}')
        found["mixed"] = scan('X = {"linear": 1, key: 2}')
        found["registered"] = scan(
            'X = op_keyed({"linear": 1, "rmsnorm": 2}, covers=RULE)')
        found["spread in a registered one"] = scan(
            'X = op_keyed({**{"linear": 1, "rmsnorm": 2}}, covers=RULE)')
        self.assertEqual(found["bare"], [["linear", "rmsnorm"]])
        self.assertEqual(found["not ops"], [])
        self.assertEqual(found["mixed"], [])
        self.assertEqual(found["registered"], [])
        self.assertEqual(found["spread in a registered one"], [])


if __name__ == "__main__":
    unittest.main()
