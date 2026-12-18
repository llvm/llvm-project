import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestCase(TestBase):
    SHARED_BUILD_TESTCASE = False

    @add_test_categories(["gmodules"])
    def test(self):
        self.build_and_run()

        self.expect_var_path(
            "bits",
            type="StructWithBitfields",
            children=[
                ValueCheck(name="a", value="1"),
                ValueCheck(name="b", value="5"),
                ValueCheck(name="c", value="-3"),
                # The value of 'wide' and the layout from it on are
                # platform-dependent.
                ValueCheck(name="wide"),
                ValueCheck(name="tail", value="'z'"),
            ],
        )

        self.expect_expr("bits.c", result_type="int", result_value="-3")

        bits_type = self.frame().FindVariable("bits").GetType()
        self.assertEqual(
            [
                (f.GetName(), f.GetBitfieldSizeInBits(), f.GetOffsetInBits())
                for f in bits_type.fields[:3]
            ],
            [("a", 1, 0), ("b", 3, 1), ("c", 4, 4)],
        )
