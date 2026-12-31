"""
Test lldb-dap's --quiet flag.
"""

from lldbsuite.test.tools.lldb_dap import DAPTestCaseBase
from lldbsuite.test.tools.lldb_dap.types import LaunchArgs
from lldbsuite.test.tools.lldb_dap.utils import DebugAdapterOptions


class TestDAP_launch_quiet(DAPTestCaseBase):
    """
    Tests that --quiet keeps lldb-dap's own messages out of the debug console,
    but still shows a command that fails.
    """

    USE_DEFAULT_DEBUG_ADAPTER = False

    def test(self):
        self.build()
        program = self.getBuildArtifact("a.out")
        options = DebugAdapterOptions(
            args=["--quiet"], pre_init_commands=["settings show tab-size"]
        )
        adapter = self.create_debug_adapter(options)
        session = self.create_session(adapter=adapter)

        visible_command = "settings show prompt"
        failing_command = "settings set foo bar"
        process_event = session.launch(
            LaunchArgs(
                program=program,
                initCommands=[visible_command],
                exitCommands=[visible_command, failing_command],
            )
        )
        session.verify_process_exited(after=process_event)

        console = session.get_console()
        self.assertNotIn("tab-size", console)
        self.assertNotIn("To get started", console)
        self.assertNotIn("Executable binary set to", console)
        self.assertNotIn("initCommands:", console)
        self.assertNotIn("exitCommands:", console)
        self.assertNotIn("prompt", console)
        self.assertNotIn(visible_command, console)
        self.assertIn(failing_command, console)
        self.assertIn("error:", console)
