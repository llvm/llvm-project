import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestGModulesScopedEnum(TestBase):
    SHARED_BUILD_TESTCASE = False

    @add_test_categories(["gmodules"])
    def test(self):
        self.build_and_run()

        self.expect_var_path("char_enum", type="ScopedCharEnum", value="C")
        self.expect_var_path(
            "long_long_enum", type="ns::ScopedLongLongEnum", value="Min"
        )
        self.expect_var_path(
            "with_nested_enum.nested_enum",
            type="StructWithScopedEnum::NestedScopedEnum",
            value="On",
        )
        self.expect_var_path(
            "nested_enum", type="StructWithScopedEnum::NestedScopedEnum", value="Off"
        )

        self.expect_expr("char_enum", result_type="ScopedCharEnum", result_value="C")
        self.expect_expr(
            "long_long_enum", result_type="ns::ScopedLongLongEnum", result_value="Min"
        )
        self.expect_expr("sizeof(char_enum)", result_value="1")
        self.expect_expr("(int)ScopedCharEnum::B", result_type="int", result_value="1")

        long_long_enum_type = self.target().FindFirstType("ns::ScopedLongLongEnum")
        self.assertEqual(
            {
                e.GetName(): e.GetValueAsSigned()
                for e in long_long_enum_type.GetEnumMembers()
            },
            {"Min": -9000000000, "Max": 9000000000},
        )
