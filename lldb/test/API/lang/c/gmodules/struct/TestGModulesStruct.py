import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *


class TestCase(TestBase):
    SHARED_BUILD_TESTCASE = False

    @add_test_categories(["gmodules"])
    def test(self):
        self.build_and_run()

        # Only reachable through the debug info of the module.
        self.expect_var_path(
            "*local.outer->inner",
            type="PointeeStruct",
            children=[ValueCheck(name="q", value="42")],
        )
        self.expect_var_path("local.outer->k", value="7")

        simple_children = [ValueCheck(name="x"), ValueCheck(name="y")]
        self.expect_var_path(
            "nested",
            type="StructWithStructMembers",
            children=[
                ValueCheck(
                    name="member_a",
                    children=[ValueCheck(value="3"), ValueCheck(value="4")],
                ),
                ValueCheck(
                    name="member_b",
                    children=[ValueCheck(value="5"), ValueCheck(value="6")],
                ),
            ],
        )
        self.expect_var_path("array[1]", type="SimpleStruct", children=simple_children)
        self.expect_var_path("array[1].y", value="10")
        self.expect_var_path(
            "const_struct", type="const SimpleStruct", children=simple_children
        )
        self.expect_var_path("first.next->value", value="2")
        next_next = self.expect_var_path("first.next->next")
        self.assertEqual(next_next.GetValueAsUnsigned(), 0)
        self.expect_var_path("g_struct.y", value="2")

        self.expect_expr(
            "nested.member_b.y + array[1].x", result_type="int", result_value="15"
        )
        self.expect_expr("sizeof(struct StructWithStructMembers)", result_value="16")
        self.expect_expr("first.next->value", result_type="int", result_value="2")
        self.expect_expr(
            "*local.outer->inner",
            result_type="PointeeStruct",
            result_children=[ValueCheck(name="q", value="42")],
        )

        outer = (
            self.frame().EvaluateExpression("&local.outer").Dereference().Dereference()
        )
        self.assertSuccess(outer.GetError())
        inner = outer.GetChildMemberWithName("inner").Dereference()
        self.assertTrue(inner.GetType().IsTypeComplete())
        self.assertEqual(inner.GetChildMemberWithName("q").GetValueAsSigned(), 42)

        simple_type = self.target().FindFirstType("SimpleStruct")
        self.assertTrue(simple_type.IsTypeComplete())
        self.assertEqual(simple_type.GetByteSize(), 8)
        self.assertEqual(simple_type.GetNumberOfFields(), 2)
