"""
Test lldb-dap RestartRequest.
"""

import re

from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import line_number
from lldbsuite.test.tools.lldb_dap import DAPTestCaseBase
from lldbsuite.test.tools.lldb_dap.types import LaunchArgs, RestartArgs


class TestDAP_restart(DAPTestCaseBase):
    def test_basic_functionality(self):
        """
        Tests the basic restarting functionality: set two breakpoints in
        sequence, restart at the second, check that we hit the first one.
        """
        program = self.getBuildArtifact("a.out")
        session = self.build_and_create_session()
        line_A = line_number("main.c", "// breakpoint A")
        line_B = line_number("main.c", "// breakpoint B")

        with session.configure(LaunchArgs(program)) as ctx:
            [bp_A, bp_B] = session.resolve_source_breakpoints(
                "main.c", [line_A, line_B]
            )

        # Verify we hit A, then B.
        session.verify_stopped_on_breakpoint(bp_A, after=ctx.process_event)
        stop_event = session.continue_to_breakpoint(bp_B)

        # Make sure i has been modified from its initial value of 0.
        top_frame = session.top_frame_from(stop_event)
        i_val = top_frame.locals["i"]
        self.assertEqual(
            i_val.value_as_int, 1234, "i != 1234 after hitting breakpoint B"
        )

        # Restart then check we stop back at A and program state has been reset.
        last_event = session.last_event()
        session.restart()

        stop_event = session.verify_stopped_on_breakpoint(bp_A, after=last_event)
        top_frame = session.top_frame_from(stop_event)
        i_val = top_frame.locals["i"]
        self.assertEqual(
            i_val.value_as_int, 0, "i != 0 after hitting breakpoint A on restart"
        )

    def test_stopOnEntry(self):
        """
        Check that the stopOnEntry setting is still honored after a restart.
        """
        program = self.getBuildArtifact("a.out")
        session = self.build_and_create_session()
        with session.configure(LaunchArgs(program, stopOnEntry=True)) as ctx:
            [bp_main] = session.resolve_function_breakpoints(["main"])

        session.verify_stopped_on_entry(after=ctx.process_event)

        # Then, if we continue, we should hit the breakpoint at main.
        bp_stop_event = session.continue_to_breakpoint(bp_main)

        # Restart and check that we still get a stopped event before reaching
        # main.
        session.restart()
        session.verify_stopped_on_entry(after=bp_stop_event)

    def test_arguments(self):
        """
        Tests that lldb-dap will use updated launch arguments included
        with a restart request.
        """
        session = self.build_and_create_session()
        program = self.getBuildArtifact("a.out")
        line_A = line_number("main.c", "// breakpoint A")

        with session.configure(LaunchArgs(program)) as ctx:
            [bp_A] = session.resolve_source_breakpoints("main.c", [line_A])

        # Verify we hit A, then B.
        stop_event = session.verify_stopped_on_breakpoint(bp_A, after=ctx.process_event)

        top_frame = session.top_frame_from(stop_event)
        argc_val = top_frame.locals["argc"]
        # We don't set any arguments in the initial launch request, so argc
        # should be 1.
        self.assertEqual(argc_val.value_as_int, 1, "argc != 1 before restart")

        last_event = session.last_event()
        # Restart with some extra 'args' and check that the new argc reflects
        # the updated launch config.
        session.restart(LaunchArgs(program, args=["a", "b", "c", "d"]))

        stop_event = session.verify_stopped_on_breakpoint(bp_A, after=last_event)
        top_frame = session.top_frame_from(stop_event)
        argc_val = top_frame.locals["argc"]
        self.assertEqual(argc_val.value_as_int, 5, "argc != 5 after restart")

        session.continue_to_exit()

    def test_session_settings(self):
        """
        Tests that a restart keeps the settings that set up the session, like
        "sourceMap" and "initCommands", and refuses if a different "program" is used.
        """
        program = self.getBuildArtifact("a.out")
        launch_dir = self.getBuildDir()
        session = self.build_and_create_session()

        process_event = session.launch(
            LaunchArgs(
                program,
                initCommands=["lldb-dap repl-mode command"],
                sourceMap=[("launch", launch_dir)],
                stopOnEntry=True,
            )
        )

        # Verify restart does not affect session settings.
        def verify_session_settings():
            response = session.run_command("settings show target.source-map")
            result = response.body.result
            self.assertRegex(result, rf'"launch" -> "{re.escape(launch_dir)}"')

            self.assertEqual(result.count('"launch" ->'), 1, "duplicate source maps")
            response = session.run_command("lldb-dap repl-mode")
            self.assertIn("lldb-dap repl-mode command.", response.body.result)

        session.verify_stopped_on_entry(after=process_event)
        self.assertTrue(session.capabilities().supportsRestartRequest)
        verify_session_settings()

        last_event = session.last_event()
        session.restart(
            LaunchArgs(
                program,
                initCommands=["lldb-dap repl-mode variable"],
                sourceMap=[("restart", self.getSourceDir())],
                stopOnEntry=True,
            )
        )
        session.verify_stopped_on_entry(after=last_event)
        verify_session_settings()

        # Restarting with a different program should fail.
        restart_args = RestartArgs(LaunchArgs(self.getBuildArtifact("other")))
        error_response = session.send_request(restart_args).error()

        response_body = self.expect_not_none(error_response.body)
        error_msg = self.expect_not_none(response_body.error)
        self.assertIn("different 'program'", error_msg.format)

    def test_launch_commands(self):
        """
        Tests that a session launched with "launchCommands" can't be restarted.
        """
        program = self.getBuildArtifact("a.out")
        session = self.build_and_create_session()
        process_event = session.launch(
            LaunchArgs(
                program,
                launchCommands=[
                    f'target create "{program}"',
                    "process launch --stop-at-entry",
                ],
                stopOnEntry=True,
            )
        )
        session.verify_stopped_on_entry(after=process_event)
        self.assertFalse(session.capabilities().supportsRestartRequest)

        error_response = session.send_request(RestartArgs()).error()
        response_body = self.expect_not_none(error_response.body)
        error_msg = self.expect_not_none(response_body.error)
        self.assertIn("'launchCommands'", error_msg.format)
