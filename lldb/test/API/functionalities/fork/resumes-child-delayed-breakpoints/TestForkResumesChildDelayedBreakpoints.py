"""
Check that next completes in the followed process across fork.
"""

import lldb
import lldbsuite.test.lldbutil as lldbutil
from lldbsuite.test.lldbtest import *
from lldbsuite.test.decorators import *


@requireNotWasm("no fork() on WebAssembly")
class TestForkResumesChildDelayedBreakpoints(TestBase):
    NO_DEBUG_INFO_TESTCASE = True

    def _test_step_over_fork(self, use_delayed_breakpoints, follow="parent"):
        self.build()
        self.runCmd(f"settings set target.process.follow-fork-mode {follow}")
        self.runCmd(
            f"settings set target.process.use-delayed-breakpoints {use_delayed_breakpoints}"
        )
        _, process, thread, _ = lldbutil.run_to_source_breakpoint(
            self, "// break here", lldb.SBFileSpec("main.cpp")
        )
        parent_pid = process.GetProcessID()
        self.runCmd("next")
        if follow == "child":
            self.assertNotEqual(process.GetProcessID(), parent_pid)
            thread = process.GetSelectedThread()
            self.expect("frame variable fork_result", substrs=["fork_result = 0"])
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonPlanComplete)
        status = 47 if follow == "child" else 0
        self.expect("continue", substrs=[f"exited with status = {status}"])

    @requirePOSIX
    def test_step_over_fork(self):
        self._test_step_over_fork("true")

    @requirePOSIX
    def test_step_over_fork_no_delayed_breakpoints(self):
        self._test_step_over_fork("false")

    @skipUnlessPlatform(["linux"])
    def test_step_over_fork_follow_child(self):
        self._test_step_over_fork("true", "child")

    @skipUnlessPlatform(["linux"])
    def test_step_over_fork_follow_child_no_delayed_breakpoints(self):
        self._test_step_over_fork("false", "child")
