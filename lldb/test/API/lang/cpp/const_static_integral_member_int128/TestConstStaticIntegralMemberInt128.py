"""
Tests const static data members as specified by C++11 [class.static.data]p3
with (u)int128_t types.
"""

import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
from lldbsuite.test import lldbutil


@requireExpressionEvaluation
class TestCase(TestBase):
    # int128 is not available on 32-bit ARM.
    @skipIf(archs=["arm$"])
    def test_int128(self):
        self.build()
        lldbutil.run_to_source_breakpoint(
            self, "// break here", lldb.SBFileSpec("main.cpp")
        )

        self.expect(
            "expr A::int128_max",
            substrs=["$0 = 170141183460469231731687303715884105727"],
        )
        self.expect(
            "expr A::uint128_max",
            substrs=["$1 = 340282366920938463463374607431768211455"],
        )
        self.expect(
            "expr A::int128_min",
            substrs=["$2 = -170141183460469231731687303715884105728"],
        )
        self.expect("expr A::uint128_min", substrs=["$3 = 0"])
