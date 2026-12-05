import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestGModulesOpaque(TestBase):
    SHARED_BUILD_TESTCASE = False

    @add_test_categories(["gmodules"])
    def test(self):
        self.build_and_run()

        self.expect_var_path(
            "never_defined", type="NeverDefined *", value="0x0000000000000000"
        )
        self.expect_var_path(
            "*defined_in_main",
            type="DefinedInMain",
            children=[ValueCheck(name="secret", value="5")],
        )

        frame = self.frame()
        self.assertFalse(
            frame.FindVariable("never_defined")
            .GetType()
            .GetPointeeType()
            .IsTypeComplete()
        )
        self.assertTrue(
            frame.FindVariable("defined_in_main")
            .GetType()
            .GetPointeeType()
            .IsTypeComplete()
        )

        self.expect_expr("defined_in_main->secret", result_type="int", result_value="5")
        self.expect(
            "expression *never_defined",
            error=True,
            substrs=["incomplete type 'NeverDefined'"],
        )
