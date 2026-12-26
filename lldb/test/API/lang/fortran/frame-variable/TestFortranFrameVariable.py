"""
Tests that the frame variable command works.
"""

import lldbsuite.test.lldbutil as lldbutil
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *

import lldb


@requiresFortranCompiler
@skipIfWindows
class FortranTestFrameVariable(TestBase):
    """Skip temporarily, split dwarf breaks lldb-arm-ubuntu buildbot."""

    @skipIf(debug_info=["dwo"])
    def test_fortran_frame_variable(self):
        """Tests if frame variable outputs the expected results."""
        self.build()
        self.main_source_file = lldb.SBFileSpec("frame.f90")
        target, process, thread, bkpt = lldbutil.run_to_source_breakpoint(
            self, "! Breakpoint here", self.main_source_file
        )

        self.expect(
            "frame variable num_int", substrs=["(INTEGER(KIND=2)) num_int = 152"]
        )

        self.expect(
            "frame variable num_real", substrs=["(REAL(KIND=4)) num_real = 2.75"]
        )

        self.expect(
            "frame variable num_logical",
            substrs=["(LOGICAL(KIND=1)) num_logical = .TRUE."],
        )

        self.expect(
            "frame variable num_complex",
            substrs=["(COMPLEX(KIND=8)) num_complex = (1.3, 2.25)"],
        )
