"""
Test lldb-dap launch request.
"""

import re

from lldbsuite.test.tools.lldb_dap.types import LaunchArgs
from lldbsuite.test.tools.lldb_dap import DAPTestCaseBase


class TestDAP_launch_sourceMap(DAPTestCaseBase):
    """
    Tests the "sourceMap" is appended to the target.source-map, keeping the
    entries that are already set.
    """

    def test(self):
        program = self.getBuildArtifact("a.out")
        # The replacement of a source map entry must exist.
        init_dir = self.getSourceDir()
        launch_dir = self.getBuildDir()
        session = self.build_and_create_session()
        process_event = session.launch(
            LaunchArgs(
                program=program,
                initCommands=[f'settings set target.source-map "/init" "{init_dir}"'],
                sourceMap=[("/launch", launch_dir)],
                stopOnEntry=True,
            )
        )
        session.verify_stopped_on_entry(after=process_event)

        response = session.run_command("settings show target.source-map")
        self.assertRegex(
            response.body.result,
            rf'\[0\] "/init" -> "{re.escape(init_dir)}"\s+'
            rf'\[1\] "/launch" -> "{re.escape(launch_dir)}"',
        )

        session.continue_to_exit()
