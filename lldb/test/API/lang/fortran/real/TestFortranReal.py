"""
Tests that the real intrinsic type with different byte sizes works as expected.
"""

import lldbsuite.test.lldbutil as lldbutil
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *

import lldb


@requiresFortranCompiler
@skipIfWindows
class FortranTestReal(TestBase):
    """Skip temporarily, split dwarf breaks lldb-arm-ubuntu buildbot."""

    @skipIf(debug_info=["dwo"])
    def test_fortran_real(self):
        """Tests if Real type return the correct name, kind and value."""
        self.build()
        self.main_source_file = lldb.SBFileSpec("real.f90")
        target, process, thread, bkpt = lldbutil.run_to_source_breakpoint(
            self, "! Breakpoint here", self.main_source_file
        )

        frame = thread.GetFrameAtIndex(0)

        float_four = frame.FindVariable("float_four")
        self.assertSuccess(float_four.GetError(), "Failed to fetch float_four")
        self.assertEqual(float_four.GetTypeName(), "REAL(KIND=4)")
        self.assertEqual(float_four.GetByteSize(), 4)
        self.assertEqual(float_four.GetValue(), "3.5")

        float_eight = frame.FindVariable("float_eight")
        self.assertSuccess(float_eight.GetError(), "Failed to fetch float_eight")
        self.assertEqual(float_eight.GetTypeName(), "REAL(KIND=8)")
        self.assertEqual(float_eight.GetByteSize(), 8)
        self.assertEqual(float_eight.GetValue(), "5000000.25")
