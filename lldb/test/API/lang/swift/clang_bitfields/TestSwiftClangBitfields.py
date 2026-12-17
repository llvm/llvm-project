import lldb
from lldbsuite.test.lldbtest import *
from lldbsuite.test.decorators import *
import lldbsuite.test.lldbutil as lldbutil


class TestSwiftClangBitfields(TestBase):
    """Imported Clang records with bitfields must have correct field values
    and must not report their bitfield storage as spare bits."""

    NO_DEBUG_INFO_TESTCASE = True

    def check_fields(self, record, **expected):
        self.assertTrue(record.IsValid())
        for name, value in expected.items():
            field = record.GetChildMemberWithName(name)
            self.assertTrue(field.IsValid(), name)
            if isinstance(value, bool):
                self.assertEqual(field.GetSummary(), str(value).lower(), name)
            elif value < 0:
                self.assertEqual(field.GetValueAsSigned(), value, name)
            else:
                self.assertEqual(field.GetValueAsUnsigned(), value, name)

    def check_enum(self, var, case, **expected):
        lldbutil.check_variable(self, var, False, value=case)
        self.check_fields(var.GetChildMemberWithName(case), **expected)

    @swiftClangImporterTest
    @skipEmbeddedSwiftOnWindows
    def test(self):
        self.build()
        self.runCmd("settings set symbols.swift-enable-ast-context false")
        target, process, thread, bkpt = lldbutil.run_to_source_breakpoint(
            self, "break here", lldb.SBFileSpec("main.swift")
        )
        frame = thread.frames[0]

        self.check_fields(frame.FindVariable("s"), flags=5, count=6, value=30)
        self.expect(
            "frame variable s", substrs=["flags = 5", "count = 6", "value = 30"]
        )
        self.check_fields(frame.FindVariable("more"), neg=-3, top=7, no=False, yes=True)
        self.expect(
            "frame variable more",
            substrs=["neg = -3", "top = 7", "no = false", "yes = true"],
        )

        # The bitfield storage has no spare bits.
        self.check_enum(frame.FindVariable("ea"), "a", flags=1, count=2, value=10)
        self.check_enum(frame.FindVariable("eb"), "b", flags=3, count=4, value=20)
        # The padding has spare bits.
        self.check_enum(frame.FindVariable("pa"), "a", bits=1, c=2, value=40)
        self.check_enum(frame.FindVariable("pb"), "b", bits=3, c=4, value=50)
        # The union has no spare bits.
        self.check_enum(frame.FindVariable("ua"), "a", raw=1)
        self.check_enum(frame.FindVariable("ub"), "b", raw=2)
