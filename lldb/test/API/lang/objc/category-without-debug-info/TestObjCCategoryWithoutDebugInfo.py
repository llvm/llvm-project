"""
Test that methods from a category without debug info can be called from
expressions, even though the debug info describes the complete @interface of
the class.
"""

import lldb
from lldbsuite.test.lldbtest import *
from lldbsuite.test.decorators import *
import lldbsuite.test.lldbutil as lldbutil


class TestCase(TestBase):
    SHARED_BUILD_TESTCASE = False

    @skipUnlessDarwin
    def test(self):
        self.build_and_run()

        self.expect_expr("foo.debugInfoProperty", result_summary='@"debug info"')
        # The runtime only provides an "id" return type, so these rely on the
        # dynamic type to produce a summary.
        options = lldb.SBExpressionOptions()
        options.SetAutoApplyFixIts(False)
        options.SetIgnoreBreakpoints(True)
        options.SetFetchDynamicValue(lldb.eDynamicDontRunTarget)
        self.expect_expr(
            "foo.categoryProperty", result_summary='@"category"', options=options
        )
        self.expect_expr(
            "[foo categoryProperty]", result_summary='@"category"', options=options
        )

    @skipUnlessDarwin
    def test_no_category_merging(self):
        """The runtime attaches the category at load time instead of the linker
        merging it into the class. Not much we can do but we shouldn't crash
        either."""

        self.build(
            dictionary={
                "LD_EXTRAS": "-framework Foundation -Xlinker -no_objc_category_merging"
            }
        )
        lldbutil.run_to_source_breakpoint(
            self, "break here", lldb.SBFileSpec("main.m")
        )

        self.expect_expr("foo.debugInfoProperty", result_summary='@"debug info"')
        self.expect(
            "expression -- foo.categoryProperty",
            error=True,
            substrs=["property 'categoryProperty' not found on object of type 'Foo *'"],
        )
        self.expect(
            "expression -- [foo categoryProperty]",
            error=True,
            substrs=["no known method '-categoryProperty'"],
        )
