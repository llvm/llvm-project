import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestGModulesNamespace(TestBase):
    SHARED_BUILD_TESTCASE = False

    @add_test_categories(["gmodules"])
    def test(self):
        self.build_and_run()

        self.expect_var_path(
            "global_struct",
            type="SameNameStruct",
            children=[ValueCheck(name="value", value="'g'")],
        )
        self.expect_var_path(
            "outer_struct",
            type="outer::SameNameStruct",
            children=[ValueCheck(name="value", value="1")],
        )
        self.expect_var_path(
            "inner_struct",
            type="outer::inner::SameNameStruct",
            children=[ValueCheck(name="value", value="2")],
        )
        self.expect_var_path(
            "in_inline_namespace",
            type="outer::InInlineNamespace",
            children=[ValueCheck(name="member", value="3")],
        )
        self.expect_var_path(
            "in_anon_namespace",
            type="InAnonNamespace",
            children=[ValueCheck(name="member", value="4")],
        )

        frame = self.frame()
        self.assertEqual(
            frame.FindVariable("in_inline_namespace").GetType().GetName(),
            "outer::v1::InInlineNamespace",
        )
        self.assertEqual(
            frame.FindVariable("in_anon_namespace").GetType().GetName(),
            "(anonymous namespace)::InAnonNamespace",
        )

        self.expect_expr(
            "outer_struct.value + inner_struct.value",
            result_type="long",
            result_value="3",
        )
        self.expect_expr("sizeof(outer::inner::SameNameStruct)", result_value="8")
        self.expect_expr("sizeof(::SameNameStruct)", result_value="1")
