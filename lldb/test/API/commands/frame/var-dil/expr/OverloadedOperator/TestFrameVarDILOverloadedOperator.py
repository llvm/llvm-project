"""
Test that DIL declines an operator on a class or an enum when the program has
an operator function that can take it, and keeps the built-in operator in a C
frame.
"""

import lldb
from lldbsuite.test.lldbtest import *
from lldbsuite.test.decorators import *
from lldbsuite.test import lldbutil


class TestFrameVarDILOverloadedOperator(TestBase):
    def test_overloaded_operator(self):
        self.build()
        lldbutil.run_to_source_breakpoint(
            self, "Set a breakpoint here", lldb.SBFileSpec("main.cpp")
        )

        self.expect(
            "frame variable 'w1+w2'",
            error=True,
            substrs=["operator+ may be overloaded for 'Weekday' and 'Weekday'"],
        )
        # The flag applies the built-in operator anyway.
        self.expect(
            "frame variable --ignore-operator-overloading 'w1+w2'",
            substrs=["(int) result = 8"],
        )
        self.expect(
            "frame variable --ignore-operator-overloading -- '-w1'",
            substrs=["(int) result = -5"],
        )
        # --ignore-operator-overloading is a frame-only option.
        self.expect(
            "target variable --ignore-operator-overloading g_k1",
            error=True,
        )

        # Each unary operator asks with the operand type before promotion.
        for op in ["-", "+", "~", "!"]:
            self.expect(
                f"frame variable -- '{op}w1'",
                error=True,
                substrs=[f"operator{op} may be overloaded for 'Weekday'"],
            )

        # Reference operands are dereferenced before checking the enum type.
        self.expect(
            "frame variable 'wref+w2'",
            error=True,
            substrs=["operator+ may be overloaded for 'Weekday' and 'Weekday'"],
        )
        for op in ["-", "+", "~", "!"]:
            self.expect(
                f"frame variable -- '{op}wref'",
                error=True,
                substrs=[f"operator{op} may be overloaded for 'Weekday'"],
            )

        # Scoped enum comparisons check for overloads too.
        self.expect(
            "frame variable 'r1 < r2'",
            error=True,
            substrs=["operator< may be overloaded for 'Rank' and 'Rank'"],
        )
        self.expect_var_path("r1 == r2", type="bool", value="false")

        # A declined compound assignment does not write its left operand.
        i = self.frame().FindVariable("i").GetValueAsSigned()
        self.expect(
            "frame variable 'i += w2'",
            error=True,
            substrs=["operator+= may be overloaded for 'int' and 'Weekday'"],
        )
        self.expect_var_path("i", value=str(i))
        # The flag allows the built-in compound assignment to proceed.
        self.expect(
            "frame variable --ignore-operator-overloading 'j += w2'",
            substrs=["(int) j = 4"],
        )
        self.expect_var_path("j", value="4")

        # The program has no operator*, so DIL keeps the built-in operator.
        self.expect_var_path("w1*w2", type="int", value="15")

    def test_logical_operator(self):
        """An overloaded && or || takes both operands, without a short circuit."""
        self.build()
        lldbutil.run_to_source_breakpoint(
            self, "Set a breakpoint here", lldb.SBFileSpec("main.cpp")
        )

        self.expect(
            "frame variable 'w1 && w2'",
            error=True,
            substrs=["operator&& may be overloaded for 'Weekday' and 'Weekday'"],
        )
        # C++ calls operator&&(bool, Weekday), although the left operand alone
        # decides the built-in result.
        self.expect(
            "frame variable 'false && w1'",
            error=True,
            substrs=["operator&& may be overloaded for 'bool' and 'Weekday'"],
        )
        # A right operand that DIL cannot evaluate keeps the short circuit.
        self.expect_var_path("w0 && __doesnt_exist", type="bool", value="false")
        # The program has no operator||, so DIL keeps the built-in operator.
        self.expect_var_path("w1 || w2", type="bool", value="true")
        self.expect(
            "frame variable --ignore-operator-overloading 'w1 && w2'",
            substrs=["(bool) result = true"],
        )

    def test_candidate_parameters(self):
        """A function counts only if it takes an enum operand's type."""
        self.build()
        lldbutil.run_to_source_breakpoint(
            self, "Set a breakpoint here", lldb.SBFileSpec("main.cpp")
        )

        # operator==(const Point &, const Point &) takes no Weekday.
        self.expect_var_path("w1 == w2", type="bool", value="false")
        # Box::operator+(Shade) is a member function, not a non-member candidate.
        self.expect_var_path("+g_s1", type="int", value="0")
        # operator-(Shade) is unary, so binary `-` stays built-in.
        self.expect_var_path("g_s2 - g_s1", type="int", value="1")
        # operator%(int, const Shade &) takes the Shade on the right only.
        self.expect(
            "frame variable '10 % g_s2'",
            error=True,
            substrs=["operator% may be overloaded for 'int' and 'Shade'"],
        )
        self.expect_var_path("g_s2 % 2", type="int", value="1")

        # Overload checks run before value-dependent UB checks (0 divisor,
        # out-of-range shift, nullptr offset).
        self.expect(
            "frame variable '10 % g_s1'",
            error=True,
            substrs=["operator% may be overloaded for 'int' and 'Shade'"],
        )
        self.expect(
            "frame variable '10 / g_s1'",
            error=True,
            substrs=["operator/ may be overloaded for 'int' and 'Shade'"],
        )
        self.expect(
            "frame variable '1 << g_big'",
            error=True,
            substrs=["operator<< may be overloaded for 'int' and 'Shade'"],
        )
        self.expect(
            "frame variable 'g_null + g_s2'",
            error=True,
            substrs=["operator+ may be overloaded for 'int *' and 'Shade'"],
        )

    # SymbolFileNativePDB::FindFunctions ignores include_inlines.
    @skipIf(debug_info=["pdb"])
    def test_inlined_candidate(self):
        self.build()
        lldbutil.run_to_source_breakpoint(
            self, "Set a breakpoint here", lldb.SBFileSpec("main.cpp")
        )

        # Inlined operator!=(const Point &, const Point &) takes no Weekday.
        self.expect_var_path("w1 != w2", type="bool", value="true")
        # Inlined Point::operator+(Shade) is a member function, not a candidate.
        self.expect_var_path("+g_s1", type="int", value="0")
        # Inlined free operator^(Shade, Shade) matches Shade.
        self.expect(
            "frame variable 'g_s1 ^ g_s2'",
            error=True,
            substrs=["operator^ may be overloaded for 'Shade' and 'Shade'"],
        )

    def test_before_type_checks(self):
        """The type system answers before DIL's own type checks."""
        self.build()
        lldbutil.run_to_source_breakpoint(
            self, "Set a breakpoint here", lldb.SBFileSpec("main.cpp")
        )

        # Member operators of the left operand's class.
        self.expect(
            "frame variable 'm + 1'",
            error=True,
            substrs=["operator+ may be overloaded for 'Meter' and 'int'"],
        )
        self.expect(
            "frame variable -- '-m'",
            error=True,
            substrs=["operator- may be overloaded for 'Meter'"],
        )
        # Meter::operator-() is unary, so binary `-` gets DIL's own error.
        self.expect(
            "frame variable 'm - 1'",
            error=True,
            substrs=["invalid operands to binary expression ('Meter' and 'int')"],
        )
        # A non-member operator that takes the class.
        self.expect(
            "frame variable 'in1 - in2'",
            error=True,
            substrs=["operator- may be overloaded for 'Inch' and 'Inch'"],
        )
        self.expect(
            "frame variable 'in1 + in2'",
            error=True,
            substrs=["invalid operands to binary expression ('Inch' and 'Inch')"],
        )
        # DIL rejects `+` on a scoped enum, but C++ calls operator+(Rank, Rank).
        self.expect(
            "frame variable 'r1 + r2'",
            error=True,
            substrs=["operator+ may be overloaded for 'Rank' and 'Rank'"],
        )
        # DIL rejects `f` as an operand of `&&`, but C++ calls
        # operator&&(bool, Flag).
        self.expect(
            "frame variable 'true && f'",
            error=True,
            substrs=["operator&& may be overloaded for 'bool' and 'Flag'"],
        )
        self.expect(
            "frame variable 'f && __doesnt_exist'",
            error=True,
            substrs=["value of type 'Flag' is not contextually convertible to 'bool'"],
        )
        # `a %= b` asks about `%=` only: C++ never calls operator%(int, Shade)
        # for it.
        self.expect("frame variable 'j %= g_s2'", substrs=["(int) j = 0"])

    @requireExpressionEvaluation
    def test_breakpoint_condition_fallback(self):
        """A dwim breakpoint condition falls back to the expression evaluator."""
        self.build()
        exe = self.getBuildArtifact("a.out")
        target = self.dbg.CreateTarget(exe)
        self.assertTrue(target, VALID_TARGET)

        self.runCmd("settings set target.breakpoints-condition-mode dwim")
        bkpt = target.BreakpointCreateBySourceRegex(
            "Set a breakpoint here", lldb.SBFileSpec("main.cpp")
        )
        self.assertGreater(bkpt.GetNumLocations(), 0)
        # C++ operator+(Sat, Thu) is (5 + 3) % 7 == 1; built-in is 8.
        bkpt.SetCondition("w1+w2 == 1")

        lldbutil.run_to_breakpoint_do_run(self, target, bkpt)

    def test_c_frame(self):
        """C has no operator overloading, so a C frame keeps the built-in `+`."""
        self.build()
        lldbutil.run_to_source_breakpoint(
            self, "Set a breakpoint in C here", lldb.SBFileSpec("c_frame.c")
        )
        self.expect_var_path("a+b", type="int", value="3")
        # The globals have the C++ code's type, which has an operator+.
        self.expect_var_path("g_k1+g_k2", type="int", value="3")

        # The C++ caller sees the operator+ that C++ gives the same enum.
        self.runCmd("frame select 1")
        self.expect(
            "frame variable 'k1+k2'",
            error=True,
            substrs=["operator+ may be overloaded for 'Color' and 'Color'"],
        )
