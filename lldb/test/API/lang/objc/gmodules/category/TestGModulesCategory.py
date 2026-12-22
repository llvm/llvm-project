import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestGModulesCategory(TestBase):
    SHARED_BUILD_TESTCASE = False

    @add_test_categories(["gmodules"])
    def test(self):
        self.build_and_run()

        self.expect_var_path(
            "*object",
            type="ClassWithCategory",
            children=[
                ValueCheck(name="NSObject"),
                ValueCheck(name="_extensionIvar", value="6"),
                ValueCheck(name="_mainProperty", value="100"),
                ValueCheck(name="_extensionProperty", value="5"),
            ],
        )

        self.expect_expr(
            "[object categoryMethod]", result_type="int", result_value="101"
        )
        self.expect_expr(
            "object.extensionProperty", result_type="int", result_value="5"
        )
        self.expect_expr("object->_extensionIvar", result_type="int", result_value="6")
        self.expect_expr(
            "(NSString *)[string categoryMethodOnNSString]", result_summary='@"HELLO"'
        )
