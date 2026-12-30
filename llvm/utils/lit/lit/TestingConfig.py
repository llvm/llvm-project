from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterable, Mapping

import lit.formats
import lit.LitConfig
import lit.Test


class TestingConfig:
    """
    TestingConfig - Information on the tests inside a suite.
    """

    @staticmethod
    def fromdefaults(litConfig: lit.LitConfig.LitConfig) -> TestingConfig:
        """
        fromdefaults(litConfig) -> TestingConfig

        Create a TestingConfig object with default values.
        """
        # Set the environment based on the command line arguments.
        environment = {
            "PATH": os.pathsep.join(litConfig.path + [os.environ.get("PATH", "")]),
            "LLVM_DISABLE_CRASH_REPORT": "1",
        }

        pass_vars = [
            "LIBRARY_PATH",
            "LD_LIBRARY_PATH",
            "SYSTEMROOT",
            "TERM",
            "CLANG",
            "CLANG_TOOLCHAIN_PROGRAM_TIMEOUT",
            "LLDB",
            "LD_PRELOAD",
            "LLVM_SYMBOLIZER_PATH",
            "LLVM_PROFILE_FILE",
            "ASAN_SYMBOLIZER_PATH",
            "HWASAN_SYMBOLIZER_PATH",
            "LSAN_SYMBOLIZER_PATH",
            "MSAN_SYMBOLIZER_PATH",
            "TSAN_SYMBOLIZER_PATH",
            "UBSAN_SYMBOLIZER_PATH",
            "ASAN_OPTIONS",
            "LSAN_OPTIONS",
            "HWASAN_OPTIONS",
            "MSAN_OPTIONS",
            "RTSAN_OPTIONS",
            "TSAN_OPTIONS",
            "UBSAN_OPTIONS",
            "ADB",
            "ADB_SERVER_SOCKET",
            "ANDROID_SERIAL",
            "SSH_AUTH_SOCK",
            "SANITIZER_IGNORE_CVE_2016_2143",
            "TMPDIR",
            "TMP",
            "TEMP",
            "TEMPDIR",
            "AVRLIT_BOARD",
            "AVRLIT_PORT",
            "FILECHECK_OPTS",
            "VCINSTALLDIR",
            "VCToolsInstallDir",
            "VSINSTALLDIR",
            "WindowsSdkDir",
            "WindowsSDKLibVersion",
            "SOURCE_DATE_EPOCH",
            "GTEST_FILTER",
            "DFLTCC",
            "QEMU_LD_PREFIX",
            "QEMU_CPU",
            "HOME",
        ]

        # In nix closures glibc is patched to use the locale archive at the
        # path named by "LOCALE_ARCHIVE_<version>" or "LOCALE_ARCHIVE" before
        # trying fixed paths (https://nixos.org/manual/nixpkgs/stable/#locales).
        #
        # The test environment essentially "passes through" the global paths by
        # virtue of linking glibc already, so this just does the same for nix
        # closures.
        pass_vars += [
            k
            for k in os.environ.keys()
            if k == "LOCALE_ARCHIVE" or k.startswith("LOCALE_ARCHIVE_")
        ]

        # Pass through any additional environment variables requested via the
        # --pass-env command line option.
        pass_vars += litConfig.pass_env

        if sys.platform.startswith("aix"):
            pass_vars += ["LIBPATH"]
        elif sys.platform == "win32":
            pass_vars += [
                "COMSPEC",
                "INCLUDE",
                "LIB",
                "PATHEXT",
                "USERPROFILE",
            ]
            environment["PYTHONBUFFERED"] = "1"
            # Avoid Windows heuristics which try to detect potential installer
            # programs (which may need to run with elevated privileges) and ask
            # if the user wants to run them in that way. This heuristic may
            # match for executables containing the substrings "patch" (which is
            # a substring of "dispatch"), "update", "setup", etc. Set this
            # environment variable indicating that we want to execute them with
            # the current user.
            environment["__COMPAT_LAYER"] = "RunAsInvoker"

        if sys.platform == "zos":
            pass_vars.append("_BPXK_AUTOCVT")
            pass_vars.append("_CEE_RUNOPTS")
            pass_vars.append("_TAG_REDIR_ERR")
            pass_vars.append("_TAG_REDIR_IN")
            pass_vars.append("_TAG_REDIR_OUT")
            pass_vars.append("LIBPATH")

        for var in pass_vars:
            val = os.environ.get(var, "")
            # Check for empty string as some variables such as LD_PRELOAD cannot be empty
            # ('') for OS's such as OpenBSD.
            if val:
                environment[var] = val

        # Set the default available features based on the LitConfig.
        available_features: list[str] = []
        if litConfig.useValgrind:
            available_features.append("valgrind")
            if litConfig.valgrindLeakCheck:
                available_features.append("vg_leak")

        return TestingConfig(
            None,
            name="<unnamed>",
            suffixes=set(),
            test_format=None,
            environment=environment,
            substitutions=[],
            unsupported=False,
            test_exec_root=None,
            test_source_root=None,
            excludes=[],
            available_features=available_features,
            pipefail=True,
            standalone_tests=False,
            maxIndividualTestTime=litConfig.maxIndividualTestTime,
        )

    def load_from_path(self, path: str, litConfig: lit.LitConfig.LitConfig) -> None:
        """
        load_from_path(path, litConfig)

        Load the configuration module at the provided path into the given config
        object.
        """

        # Load the config script data.
        data = None
        try:
            with open(path) as f:
                data = f.read()
        except OSError:
            litConfig.fatal("unable to load config file: %r" % (path,))

        # Execute the config script to initialize the object.
        cfg_globals = dict(globals())
        cfg_globals["config"] = self
        cfg_globals["lit_config"] = litConfig
        cfg_globals["__file__"] = path
        try:
            exec(compile(data, path, "exec"), cfg_globals, None)
            litConfig.dbg("... loaded config %r" % path)
        except SystemExit:
            e = sys.exc_info()[1]
            # We allow normal system exit inside a config file to just
            # return control without error.
            if e.args:
                raise
        except:
            import traceback

            litConfig.fatal(
                "unable to parse config file %r, traceback: %s"
                % (path, traceback.format_exc())
            )
        self.finish(litConfig)

    def __init__(
        self,
        parent: TestingConfig | None,
        name: str,
        suffixes: Iterable[str],
        test_format: lit.formats.TestFormat | None,
        environment: Mapping[str, str],
        substitutions: Iterable[tuple[str, str | SubstituteCaptures]],
        unsupported: bool,
        test_exec_root: str | None,
        test_source_root: str | None,
        excludes: Iterable[str],
        available_features: Iterable[str],
        pipefail: bool,
        limit_to_features: Iterable[str] = [],
        is_early: bool = False,
        parallelism_group: str | Callable[[lit.Test.Test], str] | None = None,
        standalone_tests: bool = False,
        maxIndividualTestTime: int = 0,
    ) -> None:
        self.parent = parent
        self.name = str(name)
        self.suffixes = set(suffixes)
        self.test_format = test_format
        self.environment = dict(environment)
        self.substitutions = list(substitutions)
        self.unsupported = unsupported
        self.test_exec_root = test_exec_root
        self.test_source_root = test_source_root
        self.excludes = set(excludes)
        self.available_features = set(available_features)
        self.pipefail = pipefail
        self.standalone_tests = standalone_tests
        self.maxIndividualTestTime = maxIndividualTestTime or 0
        # This list is used by TestRunner.py to restrict running only tests that
        # require one of the features in this list if this list is non-empty.
        # Configurations can set this list to restrict the set of tests to run.
        self.limit_to_features = set(limit_to_features)
        self.parallelism_group = parallelism_group
        self._recursiveExpansionLimit: int | None = None

    @property
    def recursiveExpansionLimit(self) -> int | None:
        return self._recursiveExpansionLimit

    @recursiveExpansionLimit.setter
    def recursiveExpansionLimit(self, value: int | None) -> None:
        if value is not None and not isinstance(value, int):
            raise ValueError(
                "recursiveExpansionLimit must be either None or an integer (got <{}>)".format(
                    value
                )
            )
        if isinstance(value, int) and value < 0:
            raise ValueError(
                "recursiveExpansionLimit must be a non-negative integer (got <{}>)".format(
                    value
                )
            )
        self._recursiveExpansionLimit = value

    def finish(self, litConfig: lit.LitConfig.LitConfig) -> None:
        """finish() - Finish this config object, after loading is complete."""

        self.name = str(self.name)
        self.suffixes = set(self.suffixes)
        self.environment = dict(self.environment)
        self.substitutions = list(self.substitutions)
        if self.test_exec_root is not None:
            # FIXME: This should really only be suite in test suite config
            # files. Should we distinguish them?
            self.test_exec_root = str(self.test_exec_root)
        if self.test_source_root is not None:
            # FIXME: This should really only be suite in test suite config
            # files. Should we distinguish them?
            self.test_source_root = str(self.test_source_root)
        self.excludes = set(self.excludes)
        if (
            litConfig.maxRetriesPerTest is not None
            and getattr(self, "test_retry_attempts", None) is None
        ):
            self.test_retry_attempts = litConfig.maxRetriesPerTest
        # Global config is from LIT_OPTS and must override site-specific settings.
        if litConfig.maxIndividualTestTime is not None:
            suite_timeout = self.maxIndividualTestTime
            if suite_timeout > 0 and suite_timeout != litConfig.maxIndividualTestTime:
                litConfig.note(
                    (
                        "The test suite {0!r} configuration requested an individual"
                        " test timeout of {1} seconds but a timeout of {2} seconds was"
                        " requested on the command line. Forcing timeout to be {2}"
                        " seconds."
                    ).format(self.name, suite_timeout, litConfig.maxIndividualTestTime)
                )
            self.maxIndividualTestTime = litConfig.maxIndividualTestTime

    @property
    def root(self) -> TestingConfig:
        """root attribute - The root configuration for the test suite."""
        if self.parent is None:
            return self
        else:
            return self.parent.root


class SubstituteCaptures:
    """
    Helper class to indicate that the substitutions contains backreferences.

    This can be used as the following in lit.cfg to mark subsitutions as having
    back-references::

        config.substutions.append(('\b[^ ]*.cpp', SubstituteCaptures('\0.txt')))

    """

    def __init__(self, substitution: str) -> None:
        self.substitution = substitution

    def replace(self, pattern: str, replacement: str) -> str:
        return self.substitution

    def __str__(self) -> str:
        return self.substitution

    def __len__(self) -> int:
        return len(self.substitution)

    def __getitem__(self, item: int | slice) -> str:
        return self.substitution.__getitem__(item)
