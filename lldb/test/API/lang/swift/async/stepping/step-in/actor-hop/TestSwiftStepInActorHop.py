import lldb
from lldbsuite.test.decorators import *
import lldbsuite.test.lldbtest as lldbtest
import lldbsuite.test.lldbutil as lldbutil


class TestCase(lldbtest.TestBase):
    def step_in_and_check(self, thread, callee):
        caller = thread.frames[0].GetFunctionName()
        thread.StepInto()
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonPlanComplete)
        self.assertEqual(thread.frames[0].name, callee)
        # The callee is called by the funclet that runs after the hop.
        self.assertNotEqual(thread.frames[1].GetFunctionName(), caller)

    @skipEmbeddedSwiftOnLinux
    @swiftTest
    @skipIf(oslist=["windows", "linux"])
    def test(self):
        """Test that step-in on a call that first hops to the callee's executor
        stops in the callee, not in the funclet that runs after the hop."""
        self.build()
        src = lldb.SBFileSpec("main.swift")
        _, process, thread, bkpt = lldbutil.run_to_source_breakpoint(
            self, "break actor", src
        )
        process.target.BreakpointDelete(bkpt.GetID())

        # Avoid stopping in the runtime when it has debug info (e.g. swift_release).
        self.runCmd(
            "settings set target.process.thread.step-avoid-libraries "
            "libswift_Concurrency.dylib libswiftCore.dylib"
        )

        self.step_in_and_check(thread, "a.Counter.bump() -> ()")

        # The breakpoint stops in the first iteration. The call in the second
        # iteration starts in another funclet.
        [thread] = lldbutil.continue_to_source_breakpoint(
            self, process, "break loop", src
        )
        loop_line = thread.frames[0].line_entry.line
        for _ in range(5):
            thread.StepOver()
            if thread.frames[0].line_entry.line == loop_line:
                break
        self.assertEqual(thread.frames[0].line_entry.line, loop_line)
        self.step_in_and_check(thread, "a.Counter.bump() -> ()")

        # In embedded Swift, the hop to the main actor first calls standard
        # library code that has debug info.
        if self.isEmbeddedSwift():
            return

        [thread] = lldbutil.continue_to_source_breakpoint(
            self, process, "break main actor", src
        )
        self.step_in_and_check(thread, "a.mainActorBump() -> ()")
