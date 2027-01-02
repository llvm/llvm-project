"""
Test we can understand both legacy linear and tree layouts of libc++'s std::variant.
"""

import functools
import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbutil


class LibcxxVariantDataFormatterSimulatorTestCase(TestBase):
    SHARED_BUILD_TESTCASE = False
    NO_DEBUG_INFO_TESTCASE = True

    def _run_test(self, defines):
        cxxflags_extras = " ".join(f"-D{d}" for d in defines)
        self.build(dictionary=dict(CXXFLAGS_EXTRAS=cxxflags_extras))
        lldbutil.run_to_source_breakpoint(
            self, "Break here", lldb.SBFileSpec("main.cpp")
        )

        scalar_cases = [
            ("v3", "char", "'Z'"),
            ("v8", "char", "'Q'"),
            ("v9_0", "int", "10"),
            ("v9_1", "double", "2.5"),
            ("v9_7", "char", "'K'"),
            ("v9_8", "short", "42"),
        ]
        for name, active_type, value in scalar_cases:
            self.expect_var_path(
                name,
                summary=f" Active Type = {active_type} ",
                children=[ValueCheck(name="Value", value=value)],
            )

        self.expect_expr(
            "v9_8",
            result_summary=" Active Type = short ",
            result_children=[ValueCheck(name="Value", value="42")],
        )

        self.expect("frame variable v9_valueless", substrs=["v9_valueless =  No Value"])
        self.expect("frame variable v9_oob", matching=False, substrs=["Active Type ="])

        for idx in (0, 8, 9, 35, 69):
            self.expect_var_path(
                f"v70_{idx}",
                summary=f" Active Type = Tag<{idx}> ",
                children=[
                    ValueCheck(
                        name="Value",
                        children=[ValueCheck(name="x", value=str(100 + idx))],
                    )
                ],
            )

        for name, idx, val in (("v9_nsl_8", 8, 208), ("v70_nsl_69", 69, 269)):
            self.expect_var_path(
                name,
                summary=f" Active Type = NonStdLayout<{idx}> ",
                children=[
                    ValueCheck(
                        name="Value",
                        children=[
                            ValueCheck(name="a", value=str(val)),
                            ValueCheck(name="b", value=str(val + 1)),
                        ],
                    )
                ],
            )


for r in range(2):
    for small_index in (False, True):
        suffix = "_small_index" if small_index else ""
        name = f"test_r{r}{suffix}"
        defines = [f"REVISION={r}"] + (["SMALL_INDEX"] if small_index else [])

        # LibCxxVariant relies on template argument AST info not populated by
        # NativePDB; NO_DEBUG_INFO_TESTCASE prevents skipIf(debug_info="pdb").
        @skipIfWindows
        @functools.wraps(LibcxxVariantDataFormatterSimulatorTestCase._run_test)
        def test_method(self, defines=defines):
            LibcxxVariantDataFormatterSimulatorTestCase._run_test(self, defines)

        setattr(LibcxxVariantDataFormatterSimulatorTestCase, name, test_method)
