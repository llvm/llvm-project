import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestGModulesTemplateSpecialization(TestBase):
    SHARED_BUILD_TESTCASE = False

    @add_test_categories(["gmodules"])
    def test(self):
        self.build_and_run()

        self.expect_var_path(
            "int_instance",
            type="ClassTemplate<int>",
            children=[ValueCheck(name="value", value="1")],
        )
        self.expect_var_path(
            "uses_templates",
            type="UsesTemplates",
            children=[
                ValueCheck(
                    name="long_instance",
                    type="ClassTemplate<long>",
                    children=[ValueCheck(name="value", value="3")],
                ),
                ValueCheck(
                    name="short_instance", type="TemplateWithNonTypeParam<short, 2>"
                ),
            ],
        )
        self.expect_var_path("uses_templates.short_instance.elements[1]", value="5")
        self.expect_var_path("char_instance", type="TemplateWithNonTypeParam<char, 3>")

        frame = self.frame()
        int_instance = frame.FindVariable("int_instance").GetType()
        self.assertEqual(int_instance.GetNumberOfTemplateArguments(), 1)
        self.assertEqual(int_instance.GetTemplateArgumentType(0).GetName(), "int")
        long_instance = frame.GetValueForVariablePath(
            "uses_templates.long_instance"
        ).GetType()
        self.assertEqual(long_instance.GetTemplateArgumentType(0).GetName(), "long")
        self.assertEqual(
            frame.FindVariable("char_instance")
            .GetType()
            .GetNumberOfTemplateArguments(),
            2,
        )

        self.expect_expr("int_instance.get()", result_type="int", result_value="1")
        self.expect_expr(
            "uses_templates.long_instance.value", result_type="long", result_value="3"
        )
        self.expect_expr(
            "uses_templates.short_instance.elements[1]",
            result_type="short",
            result_value="5",
        )

    # The object file names the declaration of an explicit specialization with a
    # simple template name ("ClassTemplate"), while the module's debug info uses the full
    # name ("ClassTemplate<bool>"), so the definition isn't found in the module.
    @expectedFailureAll(
        bugnumber="gmodules: explicit specialization not found in the module"
    )
    @add_test_categories(["gmodules"])
    def test_explicit_specialization(self):
        self.build_and_run()

        self.expect_var_path(
            "bool_specialization",
            type="ClassTemplate<bool>",
            children=[ValueCheck(name="specialized_member", value="2")],
        )
        self.assertTrue(
            self.frame().FindVariable("bool_specialization").GetType().IsTypeComplete()
        )
