"""A restricted AST evaluator for pending op registrations.

The pending-op loader used to hand a proposal's `OP_REGISTRATIONS` string to
`exec`. This module replaces that with a recursive AST walk:
the only names the string can see are the ones the caller passes in,
attribute access refuses private names, and a `lambda` becomes a closure
over a runtime environment that excludes registration entry points rather
than a compiled code object. No `exec`, no `eval`, no `compile`.
"""
from __future__ import annotations

import ast
import operator
from types import ModuleType
from dataclasses import dataclass
from typing import Any, Callable, Mapping


_SAFE_BUILTINS: Mapping[str, Callable[..., object]] = {
    builtin.__name__: builtin
    for builtin in (
        abs, all, any, bool, divmod, enumerate, float, frozenset, int,
        len, list, map, max, min, range, reversed, set, sorted, str, sum,
        tuple, zip,
    )
}

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.BitAnd: operator.and_,
    ast.MatMult: operator.matmul,
}

_UNARYOPS = {
    ast.Not: operator.not_,
    ast.Invert: operator.invert,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_COMPAREOPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


def evaluate_registration(
    source: str,
    registration_environment: Mapping[str, Any],
    runtime_environment: Mapping[str, Any],
) -> Any:
    """Evaluate one pending registration expression.

    The source must be a single expression — usually
    `register_op(OpSpec(...))`. Anything else is a parse error, so a
    proposal cannot smuggle statements, imports, or assignments through
    the registration string.

    The two environments are deliberately separate. Registration can see
    `register_op`; a delayed lambda cannot, so a cost function called after
    the registration window cannot reopen that window and mutate the
    process registry outside rollback.
    """
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as exc:
        raise ValueError(
            f"pending op registration does not parse: {exc.msg}") from exc
    registration = {**_SAFE_BUILTINS, **registration_environment}
    runtime = {**_SAFE_BUILTINS, **runtime_environment}
    return _eval(tree.body, _Environment(registration, runtime))


class _Environment:
    """The registration view, with the lambda runtime kept beside it."""

    def __init__(self, registration: Mapping[str, Any],
                 runtime: Mapping[str, Any]) -> None:
        self.registration = registration
        self.runtime = runtime

    def __contains__(self, name: object) -> bool:
        return name in self.registration

    def __getitem__(self, name: str) -> Any:
        return self.registration[name]


def _eval(node: ast.AST, env: _Environment) -> Any:
    """Evaluate one AST node under `env`, refusing unsupported syntax."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValueError(f"unknown name {node.id!r} in registration")
        return env[node.id]
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        values = [_eval(item, env) for item in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(values)
        if isinstance(node, ast.List):
            return list(values)
        return set(values)
    if isinstance(node, ast.Dict):
        if any(key is None for key in node.keys):
            raise ValueError("dict unpacking is not allowed in a registration")
        return {
            _eval(key, env): _eval(value, env)
            for key, value in zip(node.keys, node.values, strict=True)
        }
    if isinstance(node, ast.UnaryOp):
        if node.op.__class__ not in _UNARYOPS:
            raise ValueError(f"unsupported unary operator {ast.unparse(node)}")
        return _UNARYOPS[node.op.__class__](_eval(node.operand, env))
    if isinstance(node, ast.BinOp):
        if node.op.__class__ not in _BINOPS:
            raise ValueError(f"unsupported binary operator {ast.unparse(node)}")
        return _BINOPS[node.op.__class__](
            _eval(node.left, env), _eval(node.right, env))
    if isinstance(node, ast.BoolOp):
        values = node.values
        if isinstance(node.op, ast.And):
            result: Any = True
            for value in values:
                result = _eval(value, env)
                if not result:
                    return result
            return result
        result = False
        for value in values:
            result = _eval(value, env)
            if result:
                return result
        return result
    if isinstance(node, ast.Compare):
        left = _eval(node.left, env)
        for op, comparator in zip(node.ops, node.comparators, strict=True):
            if op.__class__ not in _COMPAREOPS:
                raise ValueError(f"unsupported comparison {ast.unparse(node)}")
            right = _eval(comparator, env)
            if not _COMPAREOPS[op.__class__](left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        return (
            _eval(node.body, env) if _eval(node.test, env)
            else _eval(node.orelse, env))
    if isinstance(node, ast.Subscript):
        value = _eval(node.value, env)
        if isinstance(node.slice, ast.Slice):
            start = _eval(node.slice.lower, env) if node.slice.lower else None
            stop = _eval(node.slice.upper, env) if node.slice.upper else None
            step = _eval(node.slice.step, env) if node.slice.step else None
            return value[start:stop:step]
        return value[_eval(node.slice, env)]
    if isinstance(node, ast.Attribute):
        if node.attr.startswith("_"):
            raise ValueError(
                f"private attribute access is not allowed: {ast.unparse(node)}")
        value = _eval(node.value, env)
        if isinstance(value, ModuleType):
            raise ValueError(
                f"module attribute access is not allowed: {ast.unparse(node)}")
        return getattr(value, node.attr)
    if isinstance(node, ast.Call):
        func = _eval(node.func, env)
        if not callable(func):
            raise ValueError(
                f"registration calls a non-callable: {ast.unparse(node)}")
        if any(isinstance(arg, ast.Starred) for arg in node.args):
            raise ValueError("starred call arguments are not allowed")
        args = [_eval(arg, env) for arg in node.args]
        kwargs = {}
        for keyword in node.keywords:
            if keyword.arg is None:
                raise ValueError("keyword unpacking is not allowed")
            kwargs[keyword.arg] = _eval(keyword.value, env)
        return func(*args, **kwargs)
    if isinstance(node, ast.Lambda):
        return _Lambda(node, dict(env.runtime))
    raise ValueError(f"unsupported registration syntax: {ast.unparse(node)}")


@dataclass(frozen=True)
class _Lambda:
    """A `lambda` evaluated by the same restricted AST walk.

    Supports the forms op registrations use: positional parameters and
    defaults. It deliberately refuses `*args`, `**kwargs`, keyword-only
    parameters, and annotations — none of those appear in a proposal, and
    rejecting them keeps the closure's binding rules easy to audit.
    """

    node: ast.Lambda
    env: Mapping[str, Any]

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        params = self.node.args
        if (params.posonlyargs or params.kwonlyargs or params.vararg
                or params.kwarg or params.kw_defaults):
            raise ValueError(
                "only simple positional lambda parameters are allowed")
        names = [arg.arg for arg in params.args]
        if any(arg.annotation is not None for arg in params.args):
            raise ValueError("annotated lambda parameters are not allowed")
        defaults = list(params.defaults or ())
        if defaults and len(defaults) > len(names):
            raise ValueError("lambda has more defaults than parameters")
        offset = len(names) - len(defaults)
        local = dict(self.env)
        if len(args) > len(names):
            raise TypeError(
                f"lambda takes {len(names)} arguments, got {len(args)}")
        for index, name in enumerate(names):
            if index < len(args):
                if name in kwargs:
                    raise TypeError(
                        f"lambda got multiple values for argument {name!r}")
                local[name] = args[index]
                continue
            if name in kwargs:
                local[name] = kwargs.pop(name)
                continue
            default_index = index - offset
            if default_index < 0 or default_index >= len(defaults):
                raise TypeError(f"lambda missing required argument {name!r}")
            default_env = _Environment(self.env, self.env)
            local[name] = _eval(defaults[default_index], default_env)
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise TypeError(
                f"lambda got unexpected keyword argument(s) {unexpected}")
        # The body's names are the lambda's locals; its nested lambdas close
        # over those same locals. Both views are the same mapping here, while
        # the outer registration environment stays outside the closure.
        return _eval(self.node.body, _Environment(local, local))
