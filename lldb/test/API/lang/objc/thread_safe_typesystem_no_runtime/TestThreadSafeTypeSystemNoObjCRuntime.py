"""Test that the Objective-C runtime isn't loaded and an error is reported
while the TypeSystemClang thread safety setting is enabled, and that variables
can still be inspected and Objective-C expressions evaluated without
deadlocking."""

import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbutil


class ThreadSafeTypeSystemNoObjCRuntimeTestCase(TestBase):
    NO_DEBUG_INFO_TESTCASE = True

    @skipUnlessDarwin
    def test(self):
        self.build()
        self.runCmd(
            "settings set symbols.experimental.typesystem-clang-thread-safety true"
        )

        broadcaster = self.dbg.GetBroadcaster()
        listener = lldbutil.start_listening_from(
            broadcaster, lldb.SBDebugger.eBroadcastBitError
        )

        lldbutil.run_to_source_breakpoint(
            self, "// break here", lldb.SBFileSpec("main.m")
        )

        # The runtime must not have been loaded and the user is told why.
        self.expect(
            "language objc class-table dump",
            error=True,
            substrs=["current process has no Objective-C runtime loaded"],
        )
        event = lldbutil.fetch_next_event(self, listener, broadcaster)
        diagnostic = lldb.SBDebugger.GetDiagnosticFromEvent(event)
        self.assertIn(
            "the Objective-C runtime is disabled because "
            "'symbols.experimental.typesystem-clang-thread-safety' is enabled",
            diagnostic.GetValueForKey("message").GetStringValue(1024),
        )

        # Inspect variables and evaluate expressions to check nothing deadlocks.
        self.expect(
            "frame variable *counter",
            substrs=["(Counter) *counter", "_count = 10", "_step = 3"],
        )
        self.expect_var_path("counter->_count", type="int", value="10")
        self.expect_expr("counter.step", result_type="int", result_value="3")
        self.expect_expr("[counter increment]", result_type="int", result_value="13")
        self.expect_expr("[Counter answer]", result_type="int", result_value="42")
        self.expect_expr('@"hello"', result_type="NSString *")
