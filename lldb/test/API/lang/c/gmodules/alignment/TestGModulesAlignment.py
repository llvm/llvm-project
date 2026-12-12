import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestGModulesAlignment(TestBase):
    SHARED_BUILD_TESTCASE = False

    @add_test_categories(["gmodules"])
    def test(self):
        self.build_and_run()

        self.expect_var_path("container.aligned.c", value="'b'")
        self.expect_var_path("packed.i", value="5")

        self.expect_expr("sizeof(container)", result_value="32")
        self.expect_expr(
            "(char *)&container.aligned - (char *)&container", result_value="16"
        )
        self.expect_expr("sizeof(packed)", result_value="5")

        self.assertEqual(
            self.target().FindFirstType("AlignedStruct").GetByteAlign(), 16
        )
        self.assertEqual(self.target().FindFirstType("PackedStruct").GetByteSize(), 5)
