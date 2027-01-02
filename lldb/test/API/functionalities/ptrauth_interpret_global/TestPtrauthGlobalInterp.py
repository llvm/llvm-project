"""Test that the IRInterpreter can evaluate the address of a function on arm64e,
where Clang emits it as a signed pointer."""

import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbutil
from lldbsuite.test.lldbarm64e import Arm64eTestBase


class TestPtrauthGlobalInterp(Arm64eTestBase):
    NO_DEBUG_INFO_TESTCASE = True
    SHARED_BUILD_TESTCASE = False

    def test_ptrauth_global_interp(self):
        self.build()
        target = self.createTestTarget()

        # There is no process, so the expression can only be evaluated by the
        # IRInterpreter. Disable the JIT to make that explicit.
        options = lldb.SBExpressionOptions()
        options.SetAllowJIT(False)
        options.SetFetchDynamicValue(lldb.eDynamicDontRunTarget)

        main_addr = (
            target.FindFunctions("main")[0].GetFunction().GetStartAddress()
        ).GetFileAddress()
        value = target.EvaluateExpression("&main", options)
        self.assertSuccess(value.GetError())
        self.assertEqual(value.GetValueAsUnsigned(), main_addr)
