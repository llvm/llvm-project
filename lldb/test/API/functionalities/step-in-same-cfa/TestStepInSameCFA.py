import lldb
from lldbsuite.test import lldbutil
from lldbsuite.test.decorators import skipUnlessArch, skipUnlessPlatform
from lldbsuite.test.lldbtest import TestBase, line_number


@skipUnlessPlatform(["linux"])
@skipUnlessArch("x86_64")
class TestStepInSameCFA(TestBase):
    def run_to_call(self):
        self.build()
        _, _, thread, _ = lldbutil.run_to_source_breakpoint(
            self, "callq callee", lldb.SBFileSpec("main.c")
        )
        caller = thread.GetFrameAtIndex(0)
        self.assertEqual(caller.GetFunctionName(), "caller")
        self.assertEqual(caller.parent.GetFunctionName(), "main")
        self.assertNotEqual(caller.GetCFA(), lldb.LLDB_INVALID_ADDRESS)
        return thread, caller

    def assert_stopped_after_call(self, thread, caller):
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonPlanComplete)
        frame = thread.GetFrameAtIndex(0)
        self.assertEqual(frame, caller)
        self.assertEqual(frame.line_entry.line, line_number("main.c", "pushq"))

    def test_step_in_same_cfa(self):
        """Step into and return from a callee that shares its caller's CFA."""
        thread, caller = self.run_to_call()

        thread.StepInto()
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonPlanComplete)
        callee = thread.GetFrameAtIndex(0)
        self.assertEqual(callee.GetFunctionName(), "callee")
        self.assertEqual(callee.parent, caller)
        self.assertEqual(callee.GetCFA(), caller.GetCFA())
        self.assertEqual(callee.line_entry.line, line_number("main.c", "return arg"))
        self.assertEqual(callee.FindVariable("arg").GetValueAsSigned(), 1)

        thread.StepInto()
        self.assert_stopped_after_call(thread, caller)

    def test_step_over_same_cfa(self):
        """Step over a callee that shares its caller's CFA."""
        thread, caller = self.run_to_call()
        self.runCmd("settings set target.use-fast-stepping false")
        thread.StepOver()
        self.assert_stopped_after_call(thread, caller)
