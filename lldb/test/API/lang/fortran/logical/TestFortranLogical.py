"""
Tests that the logical intrinsic type with different byte sizes works as expected.
"""

import lldbsuite.test.lldbutil as lldbutil
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *

import lldb


@requiresFortranCompiler
@skipIfWindows
class FortranTestLogicals(TestBase):
    """Skip temporarily, split dwarf breaks lldb-arm-ubuntu buildbot."""

    @skipIf(debug_info=["dwo"])
    def test_fortran_logicals(self):
        """Tests if logicals return the correct name, kind and value."""
        self.build()
        self.main_source_file = lldb.SBFileSpec("logical.f90")
        target, process, thread, bkpt = lldbutil.run_to_source_breakpoint(
            self, "! Breakpoint here", self.main_source_file
        )

        frame = thread.GetFrameAtIndex(0)

        checks = [
            ("bool_one", "LOGICAL(KIND=1)", 1, ".TRUE."),
            ("bool_two", "LOGICAL(KIND=2)", 2, ".FALSE."),
            ("bool_four", "LOGICAL(KIND=4)", 4, ".TRUE."),
            ("bool_eight", "LOGICAL(KIND=8)", 8, ".FALSE."),
        ]

        for name, type_name, size, value in checks:
            var = frame.FindVariable(name)
            self.assertSuccess(var.GetError(), "Failed to fetch bool_one")
            self.assertEqual(var.GetTypeName(), type_name)
            self.assertEqual(var.GetByteSize(), size)
            self.assertEqual(var.GetValue(), value)
