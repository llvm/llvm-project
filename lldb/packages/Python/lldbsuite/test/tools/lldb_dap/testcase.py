import logging
import os
import uuid
from pathlib import Path
from typing import Any, Final, Optional, TypeVar, Union, cast

from lldbsuite.test.lldbtest import Base, LLDBTestCaseFactory, is_exe
import lldbgdbserverutils

from .session_helpers import DAPTestSession
from .types import AnyResponse, ErrorResponse, Response
from .utils import DebugAdapter, DebugAdapterOptions


def strtobool(val: str) -> bool:
    """Convert a string representation of truth to a bool following LLVM's CLI argument parsing."""

    val = val.lower()
    if val in {"false", "0", "no", "off"}:
        return False
    return True


T = TypeVar("T")


class DAPTestCaseBase(Base, metaclass=LLDBTestCaseFactory):
    """Base test case for DAP tests"""

    NO_DEBUG_INFO_TESTCASE = True
    DEFAULT_TIMEOUT: Final[float] = 500.0 if "ASAN_OPTIONS" in os.environ else 50.0

    USE_DEFAULT_DEBUG_ADAPTER: bool = True
    """Subclasses can set this to true to avoid creating a debug adapter is will not be used."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.run_as_server: bool = strtobool(os.getenv("LLDBDAP_RUN_AS_SERVER", "false"))

    @property
    def lldb_dap_exe(self) -> str:
        exe = self.lldbDAPExec
        self.assertTrue(
            is_exe(exe),
            f"lldb-dap must exist and be executable. path: {exe}",
        )
        return str(exe)

    def setUp(self):
        super().setUp()
        self.setUpBaseLogging()

        self._debug_adapter_count: int = 0
        if self.USE_DEFAULT_DEBUG_ADAPTER:
            self.__create_default_debug_adapter()

    def setUpBaseLogging(self):
        self.logger = logging.getLogger(f"lldb_dap.{__name__}")
        self.logger.propagate = False
        self.logger.setLevel(logging.DEBUG)

        log_path = f"{self.getLogBasenameForCurrentTest()}-testcase.log"
        self.log_files.append(log_path)
        handler = logging.FileHandler(log_path, mode="w")

        # The Log name gets quite long and becomes noise. use the last log scope.
        class _ShortNameFormatter(logging.Formatter):
            def format(self, record: logging.LogRecord) -> str:
                record.short_name = record.name.rsplit(".", 1)[-1]
                return super().format(record)

        handler.setFormatter(
            _ShortNameFormatter(
                "%(asctime)s.%(msecs)03d %(levelname)-5s (%(short_name)s) %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        self.logger.addHandler(handler)

        def close_log():
            self.logger.removeHandler(handler)
            handler.close()

        self.addTearDownHook(close_log)

    def __create_default_debug_adapter(self):
        self.assertFalse(hasattr(self, "_adapter"), "A default adapter already exists.")
        self._adapter = self.create_debug_adapter()

    def create_session(
        self,
        adapter: Optional[DebugAdapter] = None,
        disconnect_automatically: bool = True,
    ) -> DAPTestSession:
        if adapter is None:
            self.assertIsNotNone(self._adapter, "expected we already have an adapter.")
            adapter = self._adapter
        self.assertTrue(adapter.is_alive, "expected adapter process is alive.")

        build_dir = Path(self.getBuildDir())
        session = DAPTestSession(
            self,
            build_dir,
            adapter,
            message_timeout=self.DEFAULT_TIMEOUT,
            process_spawner=self.spawnSubprocess,  # type: ignore
            logger=self.logger,
        )

        def cleanup_session():
            if disconnect_automatically:
                self.logger.debug("Automatically disconnecting.")
                session.disconnect(terminateDebuggee=True)
            session.stop()

        session.start()
        self.addTearDownHook(cleanup_session)
        return session

    def build_for_attach(self) -> str:
        unique_name = str(uuid.uuid4())
        self.build(dictionary={"EXE": unique_name})
        return self.getBuildArtifact(unique_name)

    def build_and_create_session(
        self,
        adapter: Optional[DebugAdapter] = None,
        disconnect_automatically: bool = True,
    ) -> DAPTestSession:
        self.build()
        return self.create_session(adapter, disconnect_automatically)

    def __do_create_debug_adapter(
        self, adapter_options: DebugAdapterOptions
    ) -> DebugAdapter:
        lldb_dap_exe = self.lldb_dap_exe

        if adapter_options.log_file:
            log_file = adapter_options.log_file
        else:
            count = self._debug_adapter_count
            suffix = f"-{count}" if count else ""
            log_file = f"{self.getLogBasenameForCurrentTest()}-dap{suffix}.log"
            self.log_files.append(log_file)

        self._debug_adapter_count += 1
        cwd = adapter_options.cwd or self.getBuildDir()
        pre_init_commands = self.setUpCommands()
        pre_init_commands.extend(adapter_options.pre_init_commands or [])

        adapter_options = adapter_options.clone(
            log_file=log_file, cwd=cwd, pre_init_commands=pre_init_commands
        )
        adapter = DebugAdapter(executable=lldb_dap_exe, opts=adapter_options)
        self.assertTrue(adapter.is_alive, "adapter should be running after creation.")

        def cleanup_adapter():
            if adapter.is_alive:
                self.logger.info("Manually killing debug adapter.")
                adapter.kill()

            # The debug adapter may have a reason the test failed.
            stderr = adapter.process.stderr
            if stderr and not stderr.closed:
                if err_str := stderr.read().decode():
                    self.logger.debug("The adapter stderr: \n%s", err_str)

            stdout = adapter.process.stdout
            if stdout and not stdout.closed:
                if err_str := stdout.read().decode():
                    self.logger.debug("The adapter stdout: \n%s", err_str)

        self.addTearDownHook(cleanup_adapter)
        return adapter

    def create_debug_adapter(
        self, options: Optional[DebugAdapterOptions] = None
    ) -> DebugAdapter:
        """Create a debug adapter, picking either stdio or server depending
        on the LLDBDAP_RUN_AS_SERVER env flag."""
        if self.run_as_server:
            return self.create_server_debug_adapter(options)

        return self.create_stdio_debug_adapter(options)

    def create_stdio_debug_adapter(
        self, adapter_options: Optional[DebugAdapterOptions] = None
    ) -> DebugAdapter:
        """Forces the adapter to stdio mode. the DebugAdapter class handles the validation"""
        adapter_options = adapter_options or DebugAdapterOptions()
        self.assertIsNone(
            adapter_options.connection, "'connection' cannot be used with stdio mode."
        )

        adapter = self.__do_create_debug_adapter(adapter_options)
        self.assertFalse(adapter.is_server, "adapter should be using stdio.")
        return adapter

    def create_server_debug_adapter(
        self, adapter_options: Optional[DebugAdapterOptions] = None
    ) -> DebugAdapter:
        """Forces the adapter to server mode. the DebugAdapter class handles the validation."""
        adapter_options = adapter_options or DebugAdapterOptions()
        adapter_options = adapter_options.clone(
            connection=adapter_options.connection or "listen://localhost:0",
            connection_timeout=adapter_options.connection_timeout or 10,
        )
        adapter = self.__do_create_debug_adapter(adapter_options)
        self.assertTrue(adapter.is_server, "adapter should run as a server.")
        return adapter

    def get_debug_server_path(self) -> Optional[Path]:
        # Tries to find simulation/lldb-server/gdbserver tool path.
        platform = self.getPlatform()
        if platform == "windows":
            # TODO: Update this for windows as it now supports lldb-server.
            return None

        if self.platformIsDarwin():
            if platform != "macosx":
                return None
            server_exe = lldbgdbserverutils.get_debugserver_exe()
        else:
            server_exe = lldbgdbserverutils.get_lldb_server_exe()

        server_path = Path(server_exe)
        self.assertTrue(server_path.exists(), f"{server_path.stem!r} not found")
        return server_path

    def expect_not_none(self, value: Optional[T], msg: Any = None) -> T:
        """Convenience function to narrow fields that are optional, as most DAP types are."""
        self.assertIsNotNone(value, msg=msg)
        return cast(T, value)

    def expect_error(
        self, value: Union[Response, ErrorResponse], msg: Any = None
    ) -> ErrorResponse:
        """Convenience function for narrowing a response Union to `ErrorResponse`."""
        self.assertIsInstance(value, ErrorResponse, msg=msg)
        self.assertFalse(value.success)
        return cast(ErrorResponse, value)

    def expect_success(
        self, value: Union[AnyResponse, ErrorResponse], msg: Any = None
    ) -> AnyResponse:
        """Convenience function for narrowing a response Union to the success type."""
        self.assertNotIsInstance(value, ErrorResponse, msg=msg)
        self.assertTrue(value.success)
        return cast(AnyResponse, value)
