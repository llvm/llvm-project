import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestGModulesProtocol(TestBase):
    SHARED_BUILD_TESTCASE = False

    @add_test_categories(["gmodules"])
    def test(self):
        self.build_and_run()

        self.expect_var_path(
            "*object",
            type="ConformsToProtocol",
            children=[
                ValueCheck(name="NSObject"),
                ValueCheck(name="_intProperty", value="5"),
            ],
        )

        frame = self.frame()
        for name in ["as_id", "as_nsobject"]:
            value = frame.FindVariable(name).GetDynamicValue(lldb.eDynamicCanRunTarget)
            self.assertEqual(value.GetTypeName(), "ConformsToProtocol *")

        self.expect_expr("object.intProperty", result_type="int", result_value="5")
        self.expect_expr(
            "(int)[as_id optionalMethod]", result_type="int", result_value="5"
        )
        self.expect_expr(
            "(NSString *)[as_id requiredMethod]", result_summary='@"required"'
        )
        self.expect_expr(
            "(NSString *)[as_nsobject requiredMethod]", result_summary='@"required"'
        )
