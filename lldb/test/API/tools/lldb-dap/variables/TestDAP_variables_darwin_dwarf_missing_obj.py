"""
Test lldb-dap variables request when the debug info's object file is missing.
"""

import os
from typing import List, Optional

from lldbsuite.test.decorators import *
from lldbsuite.test.tools.lldb_dap.types import LaunchArgs, VariablesArgs
from lldbsuite.test.tools.lldb_dap import DAPTestCaseBase


@requireDarwin
class TestDAP_variables_darwin_dwarf_missing_obj(DAPTestCaseBase):
    # The tests delete main.o from their build.
    SHARED_BUILD_TESTCASE = False

    def darwin_dwarf_missing_obj(self, initCommands: Optional[List[str]]):
        self.build(debug_info="dwarf")
        program = self.getBuildArtifact("a.out")
        main_obj = self.getBuildArtifact("main.o")
        self.assertTrue(os.path.exists(main_obj))

        # Delete the main.o file that contains the debug info so we force an
        # error when we run to main and try to get variables.
        os.unlink(main_obj)
        self.assertTrue(os.path.exists(program), "executable must exist")

        session = self.create_session()
        with session.configure(
            LaunchArgs(program=program, initCommands=initCommands)
        ) as ctx:
            breakpoint_ids = session.resolve_function_breakpoints(["main"])
            self.assertEqual(len(breakpoint_ids), 1, "expect one breakpoint")

        stop_event = session.verify_stopped_on_breakpoint(
            breakpoint_ids, after=ctx.process_event
        )
        thread_id = self.expect_not_none(stop_event.body.threadId)
        frame = session.thread_context_from(thread_id).top_frame()

        var_args = VariablesArgs(variablesReference=frame.locals.variablesReference)
        error_response = session.send_request(var_args).error()
        error_body = self.expect_not_none(error_response.body)
        error_message = self.expect_not_none(error_body.error)
        self.assertEqual(
            f'debug map object file "{main_obj}" containing debug info does not exist, debug info will not be loaded',
            error_message.format,
        )
        self.assertTrue(error_message.showUser)

    @no_debug_info_test
    def test_darwin_dwarf_missing_obj(self):
        """
        Test that if we build a binary with DWARF in .o files and we remove
        the .o file for main.cpp, that we get a variable named "<error>"
        whose value matches the appropriate error. Errors when getting
        variables are returned in the LLDB API when the user should be
        notified of issues that can easily be solved by rebuilding or
        changing compiler options and are designed to give better feedback
        to the user.
        """
        self.darwin_dwarf_missing_obj(None)

    @no_debug_info_test
    def test_darwin_dwarf_missing_obj_with_symbol_ondemand_enabled(self):
        """
        Test that if we build a binary with DWARF in .o files and we remove
        the .o file for main.cpp, that we get a variable named "<error>"
        whose value matches the appropriate error. Test with symbol.load-on-demand enabled.
        """
        initCommands = ["settings set symbols.load-on-demand true"]
        self.darwin_dwarf_missing_obj(initCommands)
