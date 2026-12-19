import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestGModulesClass(TestBase):
    SHARED_BUILD_TESTCASE = False

    def member_function_names(self, sbtype):
        return [
            sbtype.GetMemberFunctionAtIndex(i).GetName()
            for i in range(sbtype.GetNumberOfMemberFunctions())
        ]

    @add_test_categories(["gmodules"])
    def test(self):
        self.build_and_run()

        # Only reachable through the debug info of the module.
        inner = self.frame().GetValueForVariablePath("*local.outer->inner")
        self.assertTrue(inner.GetType().IsTypeComplete())
        self.assertEqual(self.member_function_names(inner.GetType()), ["twice"])
        self.expect_var_path("local.outer->inner->q", value="21")

        self.expect_var_path(
            "object",
            type="ClassWithMethods",
            children=[ValueCheck(name="m_value", value="6")],
        )
        self.expect_var_path(
            "ref",
            type="ClassWithMethods &",
            children=[ValueCheck(name="m_value", value="6")],
        )
        self.assertEqual(
            self.member_function_names(self.frame().FindVariable("object").GetType()),
            ["ClassWithMethods", "get", "add"],
        )

        self.expect_expr("object.get()", result_type="int", result_value="6")
        self.expect_expr(
            "ClassWithMethods::s_static_member", result_type="int", result_value="1"
        )
        self.expect_expr(
            "ClassWithMethods(7).get()", result_type="int", result_value="7"
        )
        self.expect_expr("ref.add(2)", result_type="int", result_value="8")

    @add_test_categories(["gmodules"])
    def test_out_of_line_member_function(self):
        self.build_and_run(comment="// break in method")

        self.expect_var_path(
            "*this",
            type="ClassWithMethods",
            children=[ValueCheck(name="m_value", value="6")],
        )
        self.expect_expr("m_value + amount", result_type="int", result_value="7")
        self.expect_expr("this->get()", result_type="int", result_value="6")
        self.expect_expr("s_static_member", result_type="int", result_value="1")
