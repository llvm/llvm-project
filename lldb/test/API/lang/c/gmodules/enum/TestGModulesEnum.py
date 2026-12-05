import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestGModulesEnum(TestBase):
    SHARED_BUILD_TESTCASE = False

    @add_test_categories(["gmodules"])
    def test(self):
        self.build_and_run()

        self.expect_var_path("simple_enum", type="SimpleEnum", value="SimpleB")
        self.expect_var_path(
            "negative_enum", type="EnumWithNegativeValue", value="NegativeValue"
        )
        self.expect_var_path("flag_enum", type="FlagEnum", value="FlagA | FlagC")
        self.expect_var_path("packed_enum", type="PackedEnum", value="PackedB")
        self.expect_var_path("struct_with_enums.simple_enum", value="SimpleC")
        self.expect_var_path("struct_with_enums.packed_enum", value="PackedA")

        self.expect_expr(
            "simple_enum", result_type="SimpleEnum", result_value="SimpleB"
        )
        self.expect_expr("(int)negative_enum", result_type="int", result_value="-5")
        self.expect_expr("sizeof(packed_enum)", result_value="1")
        self.expect_expr(
            "struct_with_enums.packed_enum",
            result_type="PackedEnum",
            result_value="PackedA",
        )

        negative_enum_type = self.target().FindFirstType("EnumWithNegativeValue")
        self.assertEqual(
            {
                e.GetName(): e.GetValueAsSigned()
                for e in negative_enum_type.GetEnumMembers()
            },
            {"NegativeValue": -5, "PositiveValue": 5},
        )
