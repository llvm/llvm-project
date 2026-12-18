"""
Test that a second Python interpreter in the same process can import lldb.
"""

import os

import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class SecondInterpreterTestCase(TestBase):
    NO_DEBUG_INFO_TESTCASE = True

    # Older Pythons have no way to start a second interpreter from Python.
    @skipIf(py_version=["<", "3.13"])
    def test(self):
        try:
            import _interpreters
        except ImportError:
            self.skipTest("this Python cannot start a second interpreter")

        # The interpreters share a GIL, like the ones LLDB creates.
        interpreter = _interpreters.create("legacy")
        self.addTearDownHook(lambda: _interpreters.destroy(interpreter))

        lldb_path = os.path.dirname(os.path.dirname(lldb.__file__))
        script = "\n".join(
            [
                "import sys",
                f"sys.path.insert(0, {lldb_path!r})",
                "import lldb",
                "debugger = lldb.SBDebugger.Create()",
                "assert isinstance(debugger, lldb.SBDebugger)",
                # None converts to a null string.
                "assert isinstance(debugger.CreateTarget(None), lldb.SBTarget)",
                "lldb.SBDebugger.Destroy(debugger)",
            ]
        )
        error = _interpreters.exec(interpreter, script)
        self.assertIsNone(error, getattr(error, "formatted", error))

        # Objects made here still get this interpreter's classes.
        debugger = lldb.SBDebugger.Create()
        self.addTearDownHook(lambda: lldb.SBDebugger.Destroy(debugger))
        self.assertIsInstance(debugger, lldb.SBDebugger)
        self.assertIsInstance(debugger.CreateTarget(None), lldb.SBTarget)
