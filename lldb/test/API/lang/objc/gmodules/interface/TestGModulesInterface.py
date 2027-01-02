import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestGModulesInterface(TestBase):
    SHARED_BUILD_TESTCASE = False

    @add_test_categories(["gmodules"])
    def test(self):
        self.build_and_run()

        self.expect_var_path(
            "*derived",
            type="DerivedClass",
            children=[
                ValueCheck(
                    name="BaseClass",
                    children=[
                        ValueCheck(name="NSObject"),
                        ValueCheck(name="_baseIvar", value="4"),
                        ValueCheck(name="_stringProperty", summary='@"string"'),
                    ],
                ),
                ValueCheck(name="_derivedProperty", value="3"),
            ],
        )
        self.expect_var_path(
            "*elsewhere",
            type="ImplementedElsewhere",
            children=[
                ValueCheck(name="NSObject"),
                ValueCheck(name="_value", value="11"),
            ],
        )

        base = (
            self.frame().FindVariable("base").GetDynamicValue(lldb.eDynamicCanRunTarget)
        )
        self.assertEqual(base.GetTypeName(), "DerivedClass *")

        self.expect_expr(
            "[base overriddenMethod]", result_type="int", result_value="12"
        )
        self.expect_expr("derived.derivedProperty", result_type="int", result_value="3")
        self.expect_expr("derived->_baseIvar", result_type="int", result_value="4")
        self.expect_expr("elsewhere.value", result_type="int", result_value="11")
        self.expect_expr("derived.stringProperty", result_summary='@"string"')
