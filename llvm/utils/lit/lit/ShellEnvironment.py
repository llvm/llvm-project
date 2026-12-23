from __future__ import annotations

import io
import os
import platform
import subprocess
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import IO, TYPE_CHECKING, BinaryIO, Protocol, TextIO

import lit.util
from lit.ShCommands import Arg, Command, GlobItem

if TYPE_CHECKING:
    # What can be connected to a standard fd of a child process: a subprocess
    # sentinel such as PIPE, an open file, or nothing.
    RedirectTarget = int | IO[str] | IO[bytes] | None

kIsWindows = platform.system() == "Windows"

# Don't use close_fds on Windows.
kUseCloseFDs = not kIsWindows

# Use temporary files to replace /dev/null on Windows.
kAvoidDevNull = kIsWindows
kDevNull = "/dev/null"


class ShellCommandResult:
    """Captures the result of an individual command."""

    # TODO(prasoon054): Replace __slots__ with @dataclass(slots=True)
    # once the minimum Python version is bumped to 3.10.
    # https://github.com/llvm/llvm-project/issues/200531
    __slots__ = (
        "command",
        "stdout",
        "stderr",
        "exitCode",
        "timeoutReached",
        "outputFiles",
    )

    def __init__(
        self,
        command: Command,
        stdout: str,
        stderr: str,
        exitCode: int,
        timeoutReached: bool,
        outputFiles: Iterable[str] = [],
    ) -> None:
        self.command = command
        self.stdout = stdout
        self.stderr = stderr
        self.exitCode = exitCode
        self.timeoutReached = timeoutReached
        self.outputFiles = list(outputFiles)


class InternalShellError(Exception):
    def __init__(self, command: Command, message: str) -> None:
        self.command = command
        self.message = message


class ShellEnvironment:

    """Mutable shell environment containing things like CWD and env vars.

    Environment variables are not implemented, but cwd tracking is. In addition,
    we maintain a dir stack for pushd/popd.
    """

    # TODO(prasoon054): Replace __slots__ with @dataclass(slots=True)
    # once the minimum Python version is bumped to 3.10.
    # https://github.com/llvm/llvm-project/issues/200531
    __slots__ = ("cwd", "env", "umask", "dirStack", "ulimit", "normalize_slashes")

    def __init__(
        self,
        cwd: str,
        env: Mapping[str, str],
        umask: int = -1,
        ulimit: dict[str, int] | None = None,
        normalize_slashes: bool = False,
    ) -> None:
        self.cwd = cwd
        self.env = dict(env)
        self.umask = umask
        self.dirStack: list[str] = []
        self.ulimit = ulimit if ulimit else {}
        self.normalize_slashes = normalize_slashes

    def change_dir(self, newdir: str) -> None:
        if os.path.isabs(newdir):
            self.cwd = newdir
        else:
            self.cwd = lit.util.abs_path_preserve_drive(os.path.join(self.cwd, newdir))


# args are from 'export' or 'env' command.
# Skips the command, and parses its arguments.
# Modifies env accordingly.
# Returns copy of args without the command or its arguments.
def updateEnv(env: ShellEnvironment, args: list[str]) -> list[str]:
    arg_idx_next = len(args)
    unset_next_env_var = False
    for arg_idx, arg in enumerate(args[1:]):
        # Support for the -u flag (unsetting) for env command
        # e.g., env -u FOO -u BAR will remove both FOO and BAR
        # from the environment.
        if arg == "-u":
            unset_next_env_var = True
            continue
        # Support for the -i flag which clears the environment
        if arg == "-i":
            env.env = {}
            continue
        if unset_next_env_var:
            unset_next_env_var = False
            if arg in env.env:
                del env.env[arg]
            continue

        # Partition the string into KEY=VALUE.
        key, eq, val = arg.partition("=")
        # Stop if there was no equals.
        if eq == "":
            arg_idx_next = arg_idx + 1
            break
        env.env[key] = val
    return args[arg_idx_next:]


# TODO(prasoon054): Use @dataclass(slots=True) once the minimum Python version
# is bumped to 3.10. https://github.com/llvm/llvm-project/issues/200531
@dataclass
class FileRedirect:
    """A redirect of a standard stream to or from a file.

    fd is None until the file is opened. A redirect that is shared by stdout
    and stderr is opened only once. path is the path that was opened, or None
    if the file is not opened by path (for example a temporary file that
    replaces /dev/null).
    """

    filename: Arg
    mode: str
    fd: IO[str] | None = None
    path: str | None = None


def processRedirects(
    cmd: Command,
    stdin_source: RedirectTarget,
    cmd_shenv: ShellEnvironment,
    opened_files: list[FileRedirect],
) -> list[RedirectTarget]:
    """Return the standard fds for cmd after applying redirects

    Returns the three standard file descriptors for the new child process.  Each
    fd may be an open, writable file object or a sentinel value from the
    subprocess module.
    """

    # Apply the redirections. A plain int N stands for the default stream N
    # (0 for stdin, 1 for stdout and 2 for stderr). A FileRedirect stands for a
    # redirect to or from a file.
    redirects: list[int | FileRedirect] = [0, 1, 2]
    for op, filename in cmd.redirects:
        if op == (">", 2):
            redirects[2] = FileRedirect(filename, "w")
        elif op == (">>", 2):
            redirects[2] = FileRedirect(filename, "a")
        elif op == (">&", 2) and filename in "012":
            redirects[2] = redirects[int(filename)]
        elif op == (">&",) or op == ("&>",):
            redirects[1] = redirects[2] = FileRedirect(filename, "w")
        elif op == (">",):
            redirects[1] = FileRedirect(filename, "w")
        elif op == (">>",):
            redirects[1] = FileRedirect(filename, "a")
        elif op == ("<",):
            redirects[0] = FileRedirect(filename, "r")
        else:
            raise InternalShellError(
                cmd, "Unsupported redirect: %r" % ((op, filename),)
            )

    # Open file descriptors in a second pass.
    std_fds: list[RedirectTarget] = [None, None, None]
    for index, r in enumerate(redirects):
        # Handle the default streams up front.
        if isinstance(r, int):
            if r == 0:
                fd = stdin_source
            elif r == 1:
                if index == 0:
                    raise InternalShellError(cmd, "Unsupported redirect for stdin")
                elif index == 1:
                    fd = subprocess.PIPE
                else:
                    fd = subprocess.STDOUT
            elif r == 2:
                if index != 2:
                    raise InternalShellError(cmd, "Unsupported redirect on stdout")
                fd = subprocess.PIPE
            else:
                raise InternalShellError(cmd, "Bad redirect")
            std_fds[index] = fd
            continue

        # Check if we already have an open fd. This can happen if stdout and
        # stderr go to the same place.
        if r.fd is not None:
            std_fds[index] = r.fd
            continue

        redir_filename = None
        names = expand_glob(r.filename, cmd_shenv.cwd)
        if len(names) != 1:
            raise InternalShellError(
                cmd, "Unsupported: glob in " "redirect expanded to multiple files"
            )
        name = names[0]
        if kAvoidDevNull and name == kDevNull:
            fd = tempfile.TemporaryFile(mode=r.mode)
        elif kIsWindows and name == "/dev/tty":
            # Simulate /dev/tty on Windows.
            # "CON" is a special filename for the console.
            fd = open("CON", r.mode)
        else:
            # Make sure relative paths are relative to the cwd.
            redir_filename = os.path.join(cmd_shenv.cwd, name)
            redir_filename = lit.util.get_windows_extended_path(redir_filename)
            fd = open(redir_filename, r.mode, encoding="utf-8")
        # Workaround a Win32 and/or subprocess bug when appending.
        #
        # FIXME: Actually, this is probably an instance of PR6753.
        if r.mode == "a":
            fd.seek(0, 2)
        # Store the file in the redirect so that we can redirect stdout and
        # stderr to the same place without opening the file twice.
        r.fd = fd
        r.path = redir_filename
        opened_files.append(r)
        std_fds[index] = fd

    return std_fds


def as_binary_reader(stream: None | int | io.TextIOBase | BinaryIO) -> BinaryIO:
    """Adapts a builtin's stdin source into a binary, read()-able stream.

    Args:
        stream: Standard input source from pipeline dispatch. Supported types:
            - None or subprocess sentinel (PIPE, DEVNULL, STDOUT) for no input
            - Binary stream (BytesIO, temporary/spooled file, or 'rb' mode)
            - Text stream (text-mode '<' redirect or upstream universal_newlines pipe)

    Returns:
        A binary, read()-able stream. Text streams are unwrapped to their
        underlying buffer so an in-process builtin sees the same raw bytes a
        child process would.
    """
    if stream is None or isinstance(stream, int):
        # No real input to read.
        return io.BytesIO(b"")
    if isinstance(stream, io.TextIOBase):
        buffer = getattr(stream, "buffer", None)
        if buffer is not None:
            return buffer
        data = stream.read()
        return io.BytesIO(data.encode() if isinstance(data, str) else data)
    # Already a binary reader.
    assert hasattr(stream, "read"), f"expected a binary reader, got {type(stream)!r}"
    return stream


class BinaryFileWriter:
    """Writes bytes straight to a file descriptor, matching Popen's behavior.

    Writes directly to the underlying file descriptor with os.write, bypassing
    the wrapped file object's text-mode buffering and newline translation, so
    the exact bytes passed in reach the fd unchanged.
    """

    # TODO: Replace __slots__ with @dataclass(slots=True)
    # once the minimum Python version is bumped to 3.10
    # https://github.com/llvm/llvm-project/issues/200531
    __slots__ = ("fd",)

    def __init__(self, fileobj: TextIO) -> None:
        # Owned by opened_files, never closed here
        self.fd = fileobj.fileno()

    def write(self, data: bytes) -> int:
        return os.write(self.fd, data)


def binary_fd(fileobj: TextIO) -> BinaryFileWriter:
    """Wraps a redirect file object as a byte-exact writer for in-process builtins."""
    return BinaryFileWriter(fileobj)


class ByteWriter(Protocol):
    """Structural type for objects that support writing a bytes buffer."""

    def write(self, data: bytes) -> object:
        ...


def expand_glob(arg: Arg, cwd: str) -> list[str]:
    if isinstance(arg, GlobItem):
        return sorted(arg.resolve(cwd))
    return [arg]


def expand_glob_expressions(args: list[Arg], cwd: str) -> list[Arg]:
    result = [args[0]]
    for arg in args[1:]:
        result.extend(expand_glob(arg, cwd))
    return result


def quote_windows_command(seq: Iterable[str]) -> str:
    r"""
    Reimplement Python's private subprocess.list2cmdline for MSys compatibility

    Based on CPython implementation here:
      https://hg.python.org/cpython/file/849826a900d2/Lib/subprocess.py#l422

    Some core util distributions (MSys) don't tokenize command line arguments
    the same way that MSVC CRT does. Lit rolls its own quoting logic similar to
    the stock CPython logic to paper over these quoting and tokenization rule
    differences.

    We use the same algorithm from MSDN as CPython
    (http://msdn.microsoft.com/en-us/library/17w5ykft.aspx), but we treat more
    characters as needing quoting, such as double quotes themselves, and square
    brackets.

    For MSys based tools, this is very brittle though, because quoting an
    argument makes the MSys based tool unescape backslashes where it shouldn't
    (e.g. "a\b\\c\\\\d" becomes "a\b\c\\d" where it should stay as it was,
    according to regular win32 command line parsing rules).
    """
    result: list[str] = []
    needquote = False
    for arg in seq:
        bs_buf: list[str] = []

        # Add a space to separate this argument from the others
        if result:
            result.append(" ")

        # This logic differs from upstream list2cmdline.
        needquote = (
            (" " in arg)
            or ("\t" in arg)
            or ('"' in arg)
            or ("[" in arg)
            or (";" in arg)
            or not arg
        )
        if needquote:
            result.append('"')

        for c in arg:
            if c == "\\":
                # Don't know if we need to double yet.
                bs_buf.append(c)
            elif c == '"':
                # Double backslashes.
                result.append("\\" * len(bs_buf) * 2)
                bs_buf = []
                result.append('\\"')
            else:
                # Normal char
                if bs_buf:
                    result.extend(bs_buf)
                    bs_buf = []
                result.append(c)

        # Add remaining backslashes, if any.
        if bs_buf:
            result.extend(bs_buf)

        if needquote:
            result.extend(bs_buf)
            result.append('"')

    return "".join(result)
