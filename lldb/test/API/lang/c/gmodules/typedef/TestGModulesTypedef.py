import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestGModulesTypedef(TestBase):
    SHARED_BUILD_TESTCASE = False

    @add_test_categories(["gmodules"])
    def test(self):
        self.build_and_run()

        simple_children = [ValueCheck(name="x"), ValueCheck(name="y")]
        self.expect_var_path(
            "to_struct", type="TypedefToStruct", children=simple_children
        )
        self.expect_var_path(
            "to_typedef", type="TypedefToTypedef", children=simple_children
        )
        self.expect_var_path("to_pointer", type="TypedefToPointer")
        self.expect_var_path(
            "*to_pointer", type="SimpleStruct", children=simple_children
        )
        self.expect_var_path("to_int", type="TypedefToInt", value="5")
        self.expect_var_path(
            "unnamed_struct",
            type="UnnamedStruct",
            children=[
                ValueCheck(name="a", value="6"),
                ValueCheck(name="b", value="1.5"),
            ],
        )
        self.expect_var_path("unnamed_union.i", value="7")
        self.expect_var_path("unnamed_enum", type="UnnamedEnum", value="UnnamedEnumB")
        self.expect_var_path("local", type="LocalTypedef", children=simple_children)

        frame = self.frame()
        for name, canonical in [
            ("to_struct", "SimpleStruct"),
            ("to_typedef", "SimpleStruct"),
            ("to_pointer", "SimpleStruct *"),
            ("to_int", "int"),
            ("func_ptr", "int (*)(int, int)"),
            ("local", "SimpleStruct"),
        ]:
            self.assertEqual(
                frame.FindVariable(name).GetType().GetCanonicalType().GetName(),
                canonical,
            )
        for name in ["unnamed_struct", "unnamed_union", "unnamed_enum"]:
            self.assertTrue(frame.FindVariable(name).GetType().IsTypeComplete())

        self.expect_expr("to_typedef.y", result_type="int", result_value="4")
        self.expect_expr("unnamed_struct.b", result_type="float", result_value="1.5")
        self.expect_expr("sizeof(unnamed_struct)", result_value="8")
        self.expect_expr(
            "unnamed_enum", result_type="UnnamedEnum", result_value="UnnamedEnumB"
        )
        self.expect_expr("func_ptr(2, 3)", result_type="int", result_value="5")
