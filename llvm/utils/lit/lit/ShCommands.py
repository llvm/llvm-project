from __future__ import annotations

import glob
import os
import shlex
from typing import Iterable, Sequence, Tuple, Union

Arg = Union[str, "GlobItem"]
RedirectOp = Union[Tuple[str], Tuple[str, int]]
Redirect = Tuple[RedirectOp, Arg]
ShellCommand = Union["Pipeline", "Seq"]


def _quote_arg(arg: Arg) -> str:
    return arg.pattern if isinstance(arg, GlobItem) else shlex.quote(arg)


class Command:
    def __init__(self, args: Iterable[Arg], redirects: Iterable[Redirect]) -> None:
        self.args: list[Arg] = list(args)
        self.redirects: list[Redirect] = list(redirects)

    def __repr__(self) -> str:
        return "Command(%r, %r)" % (self.args, self.redirects)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Command):
            return False

        return (self.args, self.redirects) == (other.args, other.redirects)

    def to_shell(self) -> str:
        parts = [_quote_arg(arg) for arg in self.args]
        for op, target in self.redirects:
            redir = f"{op[1]}{op[0]}" if len(op) > 1 else op[0]
            target_str = _quote_arg(target)
            if op[0] in (">&", "<&"):
                parts.append(f"{redir}{target_str}")
            else:
                parts.append(f"{redir} {target_str}")
        return " ".join(parts)


class GlobItem:
    def __init__(self, pattern: str) -> None:
        self.pattern = pattern

    def __repr__(self) -> str:
        return self.pattern

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GlobItem):
            return False

        return self.pattern == other.pattern

    def resolve(self, cwd: str) -> list[str]:
        if os.path.isabs(self.pattern):
            abspath = self.pattern
        else:
            abspath = os.path.join(cwd, self.pattern)
        results = glob.glob(abspath)
        return [self.pattern] if len(results) == 0 else results


class Pipeline:
    def __init__(
        self,
        commands: Sequence[Command],
        negate: bool = False,
        pipe_err: bool = False,
    ) -> None:
        self.commands: list[Command] = list(commands)
        self.negate = negate
        self.pipe_err = pipe_err

    def __repr__(self) -> str:
        return "Pipeline(%r, %r, %r)" % (self.commands, self.negate, self.pipe_err)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Pipeline):
            return False

        return (self.commands, self.negate, self.pipe_err) == (
            other.commands,
            other.negate,
            other.pipe_err,
        )

    def to_shell(self) -> str:
        prefix = "! " if self.negate else ""
        return prefix + " | ".join(cmd.to_shell() for cmd in self.commands)


class Seq:
    def __init__(self, lhs: ShellCommand, op: str, rhs: ShellCommand) -> None:
        assert op in (";", "&", "||", "&&")
        self.op = op
        self.lhs = lhs
        self.rhs = rhs

    def __repr__(self) -> str:
        return "Seq(%r, %r, %r)" % (self.lhs, self.op, self.rhs)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Seq):
            return False

        return (self.lhs, self.op, self.rhs) == (other.lhs, other.op, other.rhs)

    def to_shell(self) -> str:
        return f"{self.lhs.to_shell()} {self.op} {self.rhs.to_shell()}"
