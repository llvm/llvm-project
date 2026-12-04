import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestGModulesFunction(TestBase):
    SHARED_BUILD_TESTCASE = False

    @add_test_categories(["gmodules"])
    def test(self):
        self.build_and_run()

        self.expect_var_path(
            "simple",
            type="SimpleStruct",
            children=[ValueCheck(value="1"), ValueCheck(value="2")],
        )
        self.expect_var_path("func_ptrs.takes_struct_ptr", type="TakesStructFn")

        returns_struct_ptr_type = (
            self.frame()
            .FindVariable("func_ptrs")
            .GetChildMemberWithName("returns_struct_ptr")
            .GetType()
        )
        self.assertEqual(
            returns_struct_ptr_type.GetPointeeType().GetFunctionReturnType().GetName(),
            "SimpleStruct",
        )

        self.expect_expr("takes_struct(simple)", result_type="int", result_value="3")
        self.expect_expr(
            "returns_struct(3, 4)",
            result_type="SimpleStruct",
            result_children=[ValueCheck(value="3"), ValueCheck(value="4")],
        )
        self.expect_expr(
            "func_ptrs.takes_struct_ptr(simple)", result_type="int", result_value="3"
        )
        self.expect_expr(
            "func_ptrs.returns_struct_ptr(5, 6).y", result_type="int", result_value="6"
        )
