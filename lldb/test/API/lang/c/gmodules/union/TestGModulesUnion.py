import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestCase(TestBase):
    SHARED_BUILD_TESTCASE = False

    @add_test_categories(["gmodules"])
    def test(self):
        self.build_and_run()

        self.expect_var_path("simple_union.i", value="16909060")
        self.expect_var_path("struct_with_union.value.f", value="2.5")
        self.expect_var_path(
            "union_with_struct.parts",
            children=[
                ValueCheck(name="lo", value="1"),
                ValueCheck(name="hi", value="2"),
            ],
        )
        # The value of 'whole' depends on endianness.
        self.expect_var_path("union_with_struct.whole")

        self.expect_expr(
            "struct_with_union.value.f", result_type="float", result_value="2.5"
        )
        self.expect_expr(
            "union_with_struct.parts.hi", result_type="short", result_value="2"
        )
        self.expect_expr("sizeof(union SimpleUnion)", result_value="4")

        simple_union_type = self.target().FindFirstType("SimpleUnion")
        self.assertTrue(simple_union_type.IsTypeComplete())
        self.assertEqual(simple_union_type.GetNumberOfFields(), 3)
