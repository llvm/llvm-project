from __future__ import annotations

import inspect
import os
import enum
import platform
import sys
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

import lit.Test
import lit.formats
import lit.TestingConfig
import lit.util
from lit.DiffUpdater import diff_test_updater

if TYPE_CHECKING:
    import re

    # Only needed for annotations. Importing it at runtime would also load the
    # command line parser in every worker process.
    import lit.cl_arguments


# LitConfig must be a new style class for properties to work
class LitConfig:
    """LitConfig - Configuration data for a 'lit' test runner instance, shared
    across all tests.

    The LitConfig object is also used to communicate with client configuration
    files, it is always passed in as the global variable 'lit' so that
    configuration files can access common functionality and internal components
    easily.
    """

    def __init__(
        self,
        progname: str,
        path: Iterable[str],
        diagnostic_level: str,
        useValgrind: bool,
        valgrindLeakCheck: bool,
        valgrindArgs: Iterable[str],
        noExecute: bool,
        debug: bool,
        isWindows: bool,
        order: str | lit.cl_arguments.TestOrder,
        params: Mapping[str, str | Mapping[str, str]],
        config_prefix: str | None = None,
        pass_env: Iterable[str] = [],
        maxIndividualTestTime: int | None = None,
        maxRetriesPerTest: int | None = None,
        parallelism_groups: Mapping[str, int | None] = {},
        per_test_coverage: bool = False,
        gtest_sharding: bool = True,
        update_tests: bool = False,
        xfail: Iterable[str] = (),
        xfail_not: Iterable[str] = (),
        filter_out: re.Pattern[str] | None = None,
    ) -> None:
        # The name of the test runner.
        self.progname = progname
        # The items to add to the PATH environment variable.
        self.path = [str(p) for p in path]
        self.diagnostic_level = diagnostic_level
        self.useValgrind = bool(useValgrind)
        self.valgrindLeakCheck = bool(valgrindLeakCheck)
        self.valgrindUserArgs = list(valgrindArgs)
        self.noExecute = noExecute
        self.debug = debug
        self.isWindows = bool(isWindows)
        self.order = order
        self.params = dict(params)
        # Extra environment variables to pass through to the test environment,
        # in addition to the built-in allow-list (see TestingConfig).
        self.pass_env = list(pass_env)
        self.bashPath: str | None = None

        # Configuration files to look for when discovering test suites.
        self.config_prefix = config_prefix or "lit"
        self.suffixes = ["cfg.py", "cfg"]
        self.config_names = ["%s.%s" % (self.config_prefix, x) for x in self.suffixes]
        self.site_config_names = [
            "%s.site.%s" % (self.config_prefix, x) for x in self.suffixes
        ]
        self.local_config_names = [
            "%s.local.%s" % (self.config_prefix, x) for x in self.suffixes
        ]

        self.numErrors = 0
        self.numWarnings = 0

        self.valgrindArgs: list[str] = []
        if self.useValgrind:
            self.valgrindArgs = [
                "valgrind",
                "-q",
                "--run-libc-freeres=no",
                "--tool=memcheck",
                "--trace-children=yes",
                "--error-exitcode=123",
            ]
            if self.valgrindLeakCheck:
                self.valgrindArgs.append("--leak-check=full")
            else:
                # The default is 'summary'.
                self.valgrindArgs.append("--leak-check=no")
            self.valgrindArgs.extend(self.valgrindUserArgs)

        self.maxIndividualTestTime = maxIndividualTestTime
        self.maxRetriesPerTest = maxRetriesPerTest
        self.parallelism_groups = parallelism_groups
        self.per_test_coverage = per_test_coverage
        self.gtest_sharding = bool(gtest_sharding)
        self.xfail = frozenset(filter(None, xfail))
        self.xfail_not = frozenset(filter(None, xfail_not))
        self.filter_out = filter_out
        self.update_tests = update_tests
        self.test_updaters = [diff_test_updater]

    @property
    def maxIndividualTestTime(self) -> int | None:
        """
        Interface for getting maximum time to spend executing
        a single test
        """
        return self._maxIndividualTestTime

    @property
    def maxIndividualTestTimeIsSupported(self) -> tuple[bool, str]:
        """
        Returns a tuple (<supported> , <error message>)
        where
        `<supported>` is True if setting maxIndividualTestTime is supported
            on the current host, returns False otherwise.
        `<error message>` is an empty string if `<supported>` is True,
            otherwise is contains a string describing why setting
            maxIndividualTestTime is not supported.
        """
        return lit.util.killProcessAndChildrenIsSupported()

    @maxIndividualTestTime.setter
    def maxIndividualTestTime(self, value: int | None) -> None:
        """
        Interface for setting maximum time to spend executing
        a single test
        """
        if hasattr(self, "_maxIndividualTestTime"):
            raise AttributeError(
                "lit_config.maxIndividualTestTime is read-only. "
                "Use config.maxIndividualTestTime instead."
            )
        if value is None:
            self._maxIndividualTestTime = None
            return
        if not isinstance(value, int):
            self.fatal("maxIndividualTestTime must set to a value of type int.")
        self._maxIndividualTestTime = value
        if self.maxIndividualTestTime > 0:
            # The current implementation needs psutil on some platforms to set
            # a timeout per test. Check it's available.
            # See lit.util.killProcessAndChildren()
            supported, errormsg = self.maxIndividualTestTimeIsSupported
            if not supported:
                self.fatal("Setting a timeout per test not supported. " + errormsg)
        elif self.maxIndividualTestTime < 0:
            self.fatal("The timeout per test must be >= 0 seconds")

    @property
    def per_test_coverage(self) -> bool:
        """
        Interface for getting the per_test_coverage value
        """
        return self._per_test_coverage

    @per_test_coverage.setter
    def per_test_coverage(self, value: bool) -> None:
        """
        Interface for setting the per_test_coverage value
        """
        if not isinstance(value, bool):
            self.fatal("per_test_coverage must set to a value of type bool.")
        self._per_test_coverage = value

    def load_config(
        self, config: lit.TestingConfig.TestingConfig, path: str
    ) -> lit.TestingConfig.TestingConfig:
        """load_config(config, path) - Load a config object from an alternate
        path."""
        self.dbg("load_config from %r" % path)
        config.load_from_path(path, self)
        return config

    def getBashPath(self) -> str:
        """getBashPath - Get the path to 'bash'"""
        if self.bashPath is not None:
            return self.bashPath

        self.bashPath = lit.util.which("bash", os.pathsep.join(self.path))
        if self.bashPath is None:
            self.bashPath = lit.util.which("bash")

        if self.bashPath is None:
            self.bashPath = ""

        # Check whether the found version of bash is able to cope with paths in
        # the host path format. If not, don't return it as it can't be used to
        # run scripts. For example, WSL's bash.exe requires '/mnt/c/foo' rather
        # than 'C:\\foo' or 'C:/foo'.
        if self.isWindows and self.bashPath:
            command = [
                self.bashPath,
                "-c",
                '[[ -f "%s" ]]' % self.bashPath.replace("\\", "\\\\"),
            ]
            _, _, exitCode = lit.util.executeCommand(command)
            if exitCode:
                self.note(
                    "bash command failed: %s" % (" ".join('"%s"' % c for c in command))
                )
                self.bashPath = ""

        if not self.bashPath:
            self.warning("Unable to find a usable version of bash.")

        return self.bashPath

    def getToolsPath(
        self, dir: str | None, paths: str, tools: Iterable[str]
    ) -> str | None:
        if dir is not None and os.path.isabs(dir) and os.path.isdir(dir):
            if not lit.util.checkToolsPath(dir, tools):
                return None
        else:
            dir = lit.util.whichTools(tools, paths)

        # bash
        self.bashPath = lit.util.which("bash", dir)
        if self.bashPath is None:
            self.bashPath = ""

        return dir

    def _write_message(self, kind: str, message: str) -> None:
        if not self.diagnostic_level_enabled(kind):
            return
        # Get the file/line where this message was generated.
        f = inspect.currentframe()
        # Step out of _write_message, and then out of wrapper.
        f = f.f_back.f_back
        # getsourcefile() can return None when the source can't be located
        # (e.g. lit byte-compiled and packaged into an archive). Fall back to
        # getfile(), which returns the frame's co_filename and is always a str,
        # so os.path.abspath() below never raises TypeError.
        file = os.path.abspath(inspect.getsourcefile(f) or inspect.getfile(f))
        if lit.util.pythonize_bool(self.params.get("use_normalized_slashes")):
            file = file.replace("\\", "/")
        line = inspect.getlineno(f)
        sys.stderr.write(
            "%s: %s:%d: %s: %s\n" % (self.progname, file, line, kind, message)
        )
        if self.isWindows:
            # In a git bash terminal, the writes to sys.stderr aren't visible
            # on screen immediately. Flush them here to avoid broken/misoredered
            # output.
            sys.stderr.flush()

    def substitute(self, string: str) -> str:
        """substitute - Interpolate params into a string"""
        try:
            return string % self.params
        except KeyError as e:
            (key,) = e.args
            self.fatal(
                "unable to find %r parameter, use '--param=%s=VALUE'" % (key, key)
            )

    def diagnostic_level_enabled(self, kind: str) -> bool:
        if kind == "debug":
            return self.debug
        return DiagnosticLevel.create(self.diagnostic_level) >= DiagnosticLevel.create(
            kind
        )

    def dbg(self, message: str) -> None:
        self._write_message("debug", message)

    def note(self, message: str) -> None:
        self._write_message("note", message)

    def warning(self, message: str) -> None:
        self._write_message("warning", message)
        self.numWarnings += 1

    def error(self, message: str) -> None:
        self._write_message("error", message)
        self.numErrors += 1

    def fatal(self, message: str) -> None:
        self._write_message("fatal", message)
        sys.exit(2)

    def run_command_cached(
        self, cmd: list[str] | str, allow_failure: bool = False, **kwargs
    ) -> bytes | None:
        """
        Run a command with subprocess.run, with a cache global to this llvm-lit invocation
        If allow_failure is True, lit_config.fatal will be invoked if the command fails.
        All additional kwargs are passed to subprocess.run
        """
        if type(cmd) is list:
            cmd = tuple(cmd)
            return lit.util.runCommandCached(self, cmd, allow_failure, **kwargs)
        elif type(cmd) is str:
            return lit.util.runCommandCached(self, cmd, allow_failure, **kwargs)
        else:
            raise ValueError(
                f"runCommandCached expected list or str, got {type(cmd)}: {cmd}"
            )


@enum.unique
class DiagnosticLevel(enum.IntEnum):
    FATAL = 0
    ERROR = 1
    WARNING = 2
    NOTE = 3

    @classmethod
    def create(cls, value: str) -> DiagnosticLevel:
        if value == "fatal":
            return cls.FATAL
        if value == "error":
            return cls.ERROR
        if value == "warning":
            return cls.WARNING
        if value == "note":
            return cls.NOTE
        raise ValueError(
            f"invalid diagnostic level {repr(value)} of type {type(value)}"
        )
