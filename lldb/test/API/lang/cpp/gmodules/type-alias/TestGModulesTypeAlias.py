import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestGModulesTypeAlias(TestBase):
    SHARED_BUILD_TESTCASE = False

    @add_test_categories(["gmodules"])
    def test(self):
        self.build_and_run()

        self.expect_var_path(
            "alias_to_struct",
            type="AliasToStruct",
            children=[ValueCheck(name="value", value="1")],
        )
        self.expect_var_path(
            "alias_to_instance",
            type="AliasToTemplateInstance",
            children=[ValueCheck(name="value", value="2")],
        )
        self.expect_var_path(
            "alias_template_instance",
            type="AliasTemplate<char>",
            children=[ValueCheck(name="value", value="'c'")],
        )
        self.expect_var_path(
            "alias_to_unnamed",
            type="ns::AliasToUnnamedStruct",
            children=[ValueCheck(name="a", value="3")],
        )

        frame = self.frame()
        for name, canonical in [
            ("alias_to_struct", "SimpleStruct"),
            ("alias_to_instance", "ClassTemplate<int>"),
            ("alias_template_instance", "ClassTemplate<char>"),
        ]:
            self.assertEqual(
                frame.FindVariable(name).GetType().GetCanonicalType().GetName(),
                canonical,
            )
        self.assertTrue(
            frame.FindVariable("alias_to_unnamed").GetType().IsTypeComplete()
        )

        self.expect_expr(
            "alias_to_struct.value + alias_to_instance.value",
            result_type="int",
            result_value="3",
        )
        self.expect_expr(
            "alias_template_instance.value", result_type="char", result_value="'c'"
        )
        self.expect_expr("alias_to_unnamed.a", result_type="int", result_value="3")
        self.expect_expr("sizeof(AliasToTemplateInstance)", result_value="4")
