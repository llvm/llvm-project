"""
Test DIL operator alignof().
"""

import lldb
from lldbsuite.test.lldbtest import *
from lldbsuite.test.decorators import *
from lldbsuite.test import lldbutil


class TestFrameVarDILExprAlignOf(TestBase):
    NO_DEBUG_INFO_TESTCASE = True

    def test_alignof(self):
        self.build()
        target, process, thread, bkpt = lldbutil.run_to_source_breakpoint(
            self, "Set a breakpoint here", lldb.SBFileSpec("main.cpp")
        )
        frame = thread.GetFrameAtIndex(0)

        # Expected values are computed by the compiler in main.cpp.
        def variable(name):
            return frame.GetValueForVariablePath(name).GetValue()

        int8_align = variable("int8_align")
        int16_align = variable("int16_align")
        int32_align = variable("int32_align")
        int64_align = variable("int64_align")
        double_align = variable("double_align")
        ptr_align = variable("ptr_align")
        natural_align = variable("natural_align")

        # Check builtin types
        self.expect_var_path("alignof(int8_t)", value=int8_align, type="__size_t")
        self.expect_var_path("alignof(int16_t)", value=int16_align)
        self.expect_var_path("alignof(int32_t)", value=int32_align)
        self.expect_var_path("alignof(int64_t)", value=int64_align)
        self.expect_var_path("alignof(uint64_t)", value=int64_align)
        self.expect_var_path("alignof(double)", value=double_align)

        # Check pointers and references
        self.expect_var_path("alignof(int32_t*)", value=ptr_align)
        self.expect_var_path("alignof(int8_t**)", value=ptr_align)
        self.expect_var_path("alignof(int32_t&)", value=int32_align)
        self.expect_var_path("alignof(int8_t&)", value=int8_align)
        self.expect_var_path("alignof(int16_t*&)", value=ptr_align)

        # Check records
        self.expect_var_path("alignof(Natural)", value=natural_align)
        self.expect_var_path("alignof(Natural*)", value=ptr_align)
        self.expect_var_path("alignof(Natural&)", value=natural_align)
        self.expect_var_path("alignof(CacheLine)", value=variable("cache_line_align"))
        self.expect_var_path("alignof(Empty16)", value=variable("empty16_align"))
        self.expect_var_path(
            "alignof(DerivedFromCacheLine)", value=variable("derived_align")
        )
        self.expect_var_path(
            "alignof(PragmaPacked)", value=variable("pragma_packed_align")
        )
        self.expect_var_path(
            "alignof(MemberAligned)", value=variable("member_aligned_align")
        )
        self.expect_var_path(
            "alignof(PackedWithAligned)", value=variable("packed_with_aligned_align")
        )

        # Check enum type
        self.expect_var_path("alignof(Enum16)", value=variable("enum_align"))

        # Check that only types are accepted
        self.expect(
            "frame var -- 'alignof(enum_align)'",
            error=True,
            substrs=["expected a type in 'alignof'"],
        )
        self.expect(
            "frame var -- 'alignof(doesnt_exist)'",
            error=True,
            substrs=["expected a type in 'alignof'"],
        )

        # Check invalid type declarators
        self.expect(
            "frame var -- 'alignof(int32_t&*)'",
            error=True,
            substrs=["declared as a pointer to a reference"],
        )

        # Check that `alignof` variable is not shadowed
        self.expect_var_path("alignof + 1", value="7")

    # LLVM only emits DW_AT_alignment on typedefs since DWARF 5.
    @skipIf(dwarf_version=["<", "5"])
    def test_alignof_typedef(self):
        self.build()
        target, process, thread, bkpt = lldbutil.run_to_source_breakpoint(
            self, "Set a breakpoint here", lldb.SBFileSpec("main.cpp")
        )
        frame = thread.GetFrameAtIndex(0)

        # Expected values are computed by the compiler in main.cpp.
        def variable(name):
            return frame.GetValueForVariablePath(name).GetValue()

        # Check typedefs that change the alignment
        self.expect_var_path(
            "alignof(Int32Align16)", value=variable("int32_align16_align")
        )
        self.expect_var_path(
            "alignof(DoubleAlign1)", value=variable("double_align1_align")
        )
