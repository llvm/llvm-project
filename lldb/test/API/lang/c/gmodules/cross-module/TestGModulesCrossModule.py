import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestGModulesCrossModule(TestBase):
    SHARED_BUILD_TESTCASE = False

    @add_test_categories(["gmodules"])
    def test(self):
        self.build_and_run()

        self.expect_var_path(
            "a",
            type="ReferencesOtherModule",
            children=[
                ValueCheck(name="b", children=[ValueCheck(name="x", value="1")]),
                ValueCheck(name="pb"),
                ValueCheck(name="e", value="OtherModuleEnumB"),
                ValueCheck(
                    name="alias",
                    type="TypedefFromOtherModule",
                    children=[ValueCheck(name="x", value="2")],
                ),
            ],
        )
        self.expect_var_path(
            "*a.pb", type="FromOtherModule", children=[ValueCheck(name="x", value="9")]
        )
        self.expect_var_path(
            "other", type="FromOtherModule", children=[ValueCheck(name="x", value="9")]
        )

        self.expect_expr(
            "a.e", result_type="EnumFromOtherModule", result_value="OtherModuleEnumB"
        )
        self.expect_expr("a.alias.x + a.pb->x", result_type="int", result_value="11")

        from_other_module_type = (
            self.target()
            .FindFirstType("ReferencesOtherModule")
            .GetFieldAtIndex(0)
            .GetType()
        )
        self.assertTrue(from_other_module_type.IsTypeComplete())
        self.assertEqual(from_other_module_type.GetByteSize(), 4)
