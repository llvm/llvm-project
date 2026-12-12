import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestGModulesInheritance(TestBase):
    SHARED_BUILD_TESTCASE = False

    @add_test_categories(["gmodules"])
    def test(self):
        self.build_and_run()

        self.expect_var_path(
            "derived",
            type="Derived",
            children=[
                ValueCheck(
                    name="Base", children=[ValueCheck(name="base_value", value="1")]
                ),
                ValueCheck(name="derived_value", value="2"),
            ],
        )
        self.expect_var_path(
            "diamond",
            type="Diamond",
            children=[
                ValueCheck(
                    name="Left",
                    children=[
                        ValueCheck(name="VirtualBase"),
                        ValueCheck(name="left", value="8"),
                    ],
                ),
                ValueCheck(
                    name="Right",
                    children=[
                        ValueCheck(name="VirtualBase"),
                        ValueCheck(name="right", value="9"),
                    ],
                ),
                ValueCheck(name="diamond", value="10"),
            ],
        )

        polymorphic_base_ptr = (
            self.frame()
            .FindVariable("polymorphic_base_ptr")
            .GetDynamicValue(lldb.eDynamicCanRunTarget)
        )
        self.assertEqual(polymorphic_base_ptr.GetTypeName(), "PolymorphicDerived *")
        self.assertEqual(
            polymorphic_base_ptr.Dereference()
            .GetChildMemberWithName("derived_member")
            .GetValueAsSigned(),
            3,
        )

        self.expect_expr("derived.base_value", result_type="int", result_value="1")
        self.expect_expr(
            "polymorphic_base_ptr->virtual_func()", result_type="int", result_value="9"
        )
        self.expect_expr(
            "diamond.vbase_value + diamond.right", result_type="int", result_value="16"
        )
