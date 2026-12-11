"""
Test lldb-dap start-debugging reverse requests.
"""

from typing import cast

from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test.tools.lldb_dap import DAPTestCaseBase
from lldbsuite.test.tools.lldb_dap.types import *


class TestDAP_startDebugging(DAPTestCaseBase):
    def test_startDebugging(self):
        """
        Tests the "startDebugging" reverse request. It makes sure that the IDE can
        start a child debug session.
        """
        program = self.getBuildArtifact("a.out")
        session = self.build_and_create_session()
        with session.configure(LaunchArgs(program)) as ctx:
            source = "main.c"
            breakpoint_line = line_number(source, "// breakpoint")
            [bp_id] = session.resolve_source_breakpoints(source, [breakpoint_line])

        session.verify_stopped_on_breakpoint(bp_id, after=ctx.process_event)
        session.evaluate(
            "`lldb-dap start-debugging attach '{\"pid\":321}'", context="repl"
        )
        session.continue_to_exit()

        args = self.start_debugging_args(session)
        self.assertIsInstance(args.configuration, AttachArgs)
        configuration = cast(AttachArgs, args.configuration)
        self.assertEqual(configuration.pid, 321)
        self.assertEqual(args.request, StartDebuggingRequestType.ATTACH)

    def start_debugging_args(self, session) -> StartDebuggingRequestArgs:
        request = session.last_reverse_request()
        self.assertIsInstance(request, StartDebuggingRequest)
        self.assertEqual(request.command, "startDebugging")
        return cast(StartDebuggingRequest, request).arguments
