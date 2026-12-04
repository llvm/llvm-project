import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestGModulesNestedType(TestBase):
    SHARED_BUILD_TESTCASE = False

    @add_test_categories(["gmodules"])
    def test(self):
        self.build_and_run()

        self.expect_var_path(
            "with_nested",
            type="StructWithNestedTypes",
            children=[
                ValueCheck(
                    name="nested_struct",
                    type="StructWithNestedTypes::NestedStruct",
                    children=[ValueCheck(name="value", value="1")],
                ),
                ValueCheck(
                    name="nested_enum",
                    type="StructWithNestedTypes::NestedEnum",
                    value="NestedEnumB",
                ),
                ValueCheck(
                    name="nested_typedef",
                    type="StructWithNestedTypes::NestedTypedef",
                    value="3",
                ),
            ],
        )
        self.expect_var_path(
            "nested_struct",
            type="StructWithNestedTypes::NestedStruct",
            children=[ValueCheck(name="value", value="4")],
        )
        self.expect_var_path(
            "nested_enum", type="StructWithNestedTypes::NestedEnum", value="NestedEnumA"
        )
        self.expect_var_path(
            "nested_typedef", type="StructWithNestedTypes::NestedTypedef", value="5"
        )

        self.expect_expr(
            "with_nested.nested_struct.value + nested_struct.value",
            result_type="int",
            result_value="5",
        )
        self.expect_expr(
            "sizeof(StructWithNestedTypes::NestedStruct)", result_value="4"
        )
        self.expect_expr(
            "(StructWithNestedTypes::NestedTypedef)7",
            result_type="StructWithNestedTypes::NestedTypedef",
            result_value="7",
        )
