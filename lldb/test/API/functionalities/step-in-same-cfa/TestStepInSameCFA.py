import lldb
from lldbsuite.test import lldbutil
from lldbsuite.test.decorators import skipUnlessArch, skipUnlessPlatform
from lldbsuite.test.lldbtest import TestBase, line_number


class TestStepInSameCFA(TestBase):
    @skipUnlessPlatform(["linux"])
    @skipUnlessArch("x86_64")
    def test_step_in_same_cfa(self):
        """Step into and return from a callee that shares its caller's CFA."""
        self.build()
        _, _, thread, _ = lldbutil.run_to_source_breakpoint(
            self, "callq callee", lldb.SBFileSpec("main.c")
        )
        caller = thread.GetFrameAtIndex(0)
        self.assertEqual(caller.GetFunctionName(), "caller")
        self.assertEqual(caller.parent.GetFunctionName(), "main")
        self.assertNotEqual(caller.GetCFA(), lldb.LLDB_INVALID_ADDRESS)

        thread.StepInto()
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonPlanComplete)
        callee = thread.GetFrameAtIndex(0)
        self.assertEqual(callee.GetFunctionName(), "callee")
        self.assertEqual(callee.parent, caller)
        self.assertEqual(callee.GetCFA(), caller.GetCFA())
        self.assertEqual(callee.line_entry.line, line_number("main.c", "return arg"))
        self.assertEqual(callee.FindVariable("arg").GetValueAsSigned(), 1)

        thread.StepInto()
        self.assertStopReason(thread.GetStopReason(), lldb.eStopReasonPlanComplete)
        frame = thread.GetFrameAtIndex(0)
        self.assertEqual(frame, caller)
        self.assertEqual(frame.line_entry.line, line_number("main.c", "pushq"))
