"""
Make sure that the fork child keeps running with delayed breakpoints.
"""

import lldb
import lldbsuite.test.lldbutil as lldbutil
from lldbsuite.test.lldbtest import *
from lldbsuite.test.decorators import *


@requireNotWasm("no fork() on WebAssembly")
class TestForkResumesChildDelayedBreakpoints(TestBase):
    NO_DEBUG_INFO_TESTCASE = True

    @requirePOSIX
    def test_step_over_fork(self):
        self.build()
        self.runCmd("settings set target.process.use-delayed-breakpoints true")
        lldbutil.run_to_source_breakpoint(
            self, "// break here", lldb.SBFileSpec("main.cpp")
        )
        self.runCmd("next")
        self.expect("continue", substrs=["exited with status = 0"])
