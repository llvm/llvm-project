import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestGModulesSubmodule(TestBase):
    SHARED_BUILD_TESTCASE = False

    @add_test_categories(["gmodules"])
    def test(self):
        self.build_and_run()

        self.expect_var_path(
            "right",
            type="ReferencesLeftSubmodule",
            children=[
                ValueCheck(
                    name="left",
                    type="FromLeftSubmodule",
                    children=[ValueCheck(name="l", value="1")],
                ),
                ValueCheck(name="r", value="2"),
            ],
        )
        self.expect_var_path(
            "left", type="FromLeftSubmodule", children=[ValueCheck(name="l", value="3")]
        )

        self.expect_expr("right.left.l + left.l", result_type="int", result_value="4")
        self.assertEqual(
            self.target().FindFirstType("ReferencesLeftSubmodule").GetByteSize(), 8
        )
