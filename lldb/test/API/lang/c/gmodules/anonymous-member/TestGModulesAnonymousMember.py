import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestGModulesAnonymousMember(TestBase):
    SHARED_BUILD_TESTCASE = False

    @add_test_categories(["gmodules"])
    def test(self):
        self.build_and_run()

        self.expect_var_path(
            "with_anon",
            type="StructWithAnonMembers",
            children=[
                ValueCheck(name="kind", value="1"),
                ValueCheck(
                    children=[ValueCheck(name="i", value="2"), ValueCheck(name="f")]
                ),
                ValueCheck(
                    children=[
                        ValueCheck(name="x", value="3"),
                        ValueCheck(name="y", value="4"),
                    ]
                ),
            ],
        )
        self.expect_var_path("with_anon.i", value="2")
        self.expect_var_path("with_anon.y", value="4")

        self.expect_expr(
            "with_anon.x + with_anon.i", result_type="int", result_value="5"
        )
