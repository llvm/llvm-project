"""
Test DIL type lookups.
"""

import lldb
from lldbsuite.test.lldbtest import *
from lldbsuite.test.decorators import *
from lldbsuite.test import lldbutil


class TestTypeLookup(TestBase):
    # PDB doesn't support `using` directives.
    @skipIf(debug_info=["pdb"])
    # dsymutil's parallel linker moves function-local
    # DW_TAG_imported_module out of the subprogram.
    @expectedFailureAll(debug_info=["dsym"])
    def test_typelookup(self):
        self.build()
        (target, process, thread, bkpt) = lldbutil.run_to_source_breakpoint(
            self, "Set a breakpoint here", lldb.SBFileSpec("main.cpp")
        )

        # Check that fully qualified types still resolve.
        self.expect_var_path("(A::X::Foo *) &axfoo", type="A::X::Foo *")
        self.expect_var_path("(A::Y::Bar *) &aybar", type="A::Y::Bar *")
        self.expect_var_path("(B::Y::Bar *) &bybar", type="B::Y::Bar *")

        # Check that partially qualified types resolve to declarations in `A`.
        self.expect_var_path("(X::Foo::Int) 1", type="A::X::Foo::Int")
        self.expect_var_path("(X::Foo *) &axfoo", type="A::X::Foo *")
        self.expect_var_path("(TD *) &atd", type="A::TD *")
        self.expect_var_path("(Bar *) &abar", type="A::Bar *")
        self.expect_var_path("Enum::eZero", type="A::Enum")
        self.expect_var_path("(Float) 1", type="A::Float")

        # Check ambiguous names between `A` and `B`.
        self.expect(
            "frame variable '(Y::Bar *) &bybar'",
            error=True,
            substrs=["Reference to 'Y' is ambiguous"],
        )
        self.expect(
            "frame variable '(Int) 1'",
            error=True,
            substrs=["Reference to 'Int' is ambiguous"],
        )

        # Check that functions and variables are not considered types.
        self.expect(
            "frame variable '(X::Var) 1'",
            error=True,
            substrs=["expected 'eof', got: <'1'"],
        )
        self.expect(
            "frame variable '(X::Func) 1'",
            error=True,
            substrs=["expected 'eof', got: <'1'"],
        )

        # Check that identifiers followed by a left parenthesis are not
        # treated as types and the parser marks them as variables.
        self.expect(
            "frame variable '(S + 1)'",
            error=True,
            substrs=["use of undeclared identifier 'S'"],
        )
        self.expect(
            "frame variable 'sizeof(S + 1)'",
            error=True,
            substrs=["use of undeclared identifier 'S'"],
        )
        # Check that builtin types are always looked up, so the parser
        # expects the closing parenthesis.
        self.expect(
            "frame variable 'sizeof(int + 1)'",
            error=True,
            substrs=["expected 'r_paren', got: <'+' (plus)>"],
        )

        # Check that member field field X doesn't interfere interfere
        # with the lookup of the same name.
        lldbutil.continue_to_source_breakpoint(
            self, process, "'field' breakpoint", lldb.SBFileSpec("main.cpp")
        )
        self.expect_var_path("(Z::Foo *) &czfoo", type="C::Z::Foo *")
