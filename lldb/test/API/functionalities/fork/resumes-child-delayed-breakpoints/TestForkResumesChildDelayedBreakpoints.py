"""
Check that stepping over fork leaves no trap in the detached child.
"""

import lldb
import lldbsuite.test.lldbutil as lldbutil
from lldbsuite.test.lldbtest import *
from lldbsuite.test.decorators import *


@requireNotWasm("no fork() on WebAssembly")
class TestForkResumesChildDelayedBreakpoints(TestBase):
    NO_DEBUG_INFO_TESTCASE = True

    def _test_step_over_fork(self, use_delayed_breakpoints):
        self.build()
        self.runCmd("settings set target.process.follow-fork-mode parent")
        self.runCmd(
            f"settings set target.process.use-delayed-breakpoints {use_delayed_breakpoints}"
        )
        _, _, thread, _ = lldbutil.run_to_source_breakpoint(
            self, "// break here", lldb.SBFileSpec("main.cpp")
        )
        self.runCmd("next")
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonPlanComplete)
        self.expect("continue", substrs=["exited with status = 0"])

    @requirePOSIX
    def test_step_over_fork(self):
        self._test_step_over_fork("true")

    @requirePOSIX
    def test_step_over_fork_no_delayed_breakpoints(self):
        self._test_step_over_fork("false")
