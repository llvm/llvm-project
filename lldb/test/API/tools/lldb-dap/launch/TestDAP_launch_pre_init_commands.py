"""
Test the order of lldb-dap's pre-init commands and init files.
"""

import os
import tempfile

from lldbsuite.test.decorators import *
from lldbsuite.test.tools.lldb_dap.types import *
from lldbsuite.test.tools.lldb_dap import DAPTestCaseBase, DebugAdapterOptions


@requireNotWindows("The home directory on Windows doesn't follow HOME.")
class TestDAP_launch_pre_init_commands(DAPTestCaseBase):
    """
    Tests that the pre-init commands run before the `.lldbinit` files, so the
    init files can override them.
    """

    USE_DEFAULT_DEBUG_ADAPTER = False

    def setUp(self):
        super().setUp()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addTearDownHook(self.temp_dir.cleanup)

    def test(self):
        temp_home = self.temp_dir.name
        with open(os.path.join(temp_home, ".lldbinit"), "w") as f:
            f.write("settings set stop-disassembly-display always\n")

        self.build()
        program = self.getBuildArtifact("a.out")
        adapter = self.create_debug_adapter(
            DebugAdapterOptions(
                env={"HOME": temp_home},
                pre_init_commands=["settings set stop-disassembly-display never"],
            )
        )
        session = self.create_session(adapter=adapter)
        session.update_initialize_args(sourceInitFile=True)
        process_event = session.launch(
            LaunchArgs(
                program=program,
                initCommands=["settings show stop-disassembly-display"],
            )
        )
        session.verify_process_exited(after=process_event)
        console = session.get_console()
        self.assertIn("(lldb) settings set stop-disassembly-display never", console)
        self.assertIn("stop-disassembly-display (enum) = always", console)
