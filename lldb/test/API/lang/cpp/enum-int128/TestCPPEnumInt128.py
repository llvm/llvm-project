"""Check that enums with a 128bit integer type are supported."""

import lldb
from lldbsuite.test.decorators import *
from lldbsuite.test.lldbtest import *
import lldbsuite.test.lldbutil as lldbutil


class CPPEnumInt128TestCase(TestBase):
    SHARED_BUILD_TESTCASE = False

    def _expect_var_and_expr(self, path: str, value: str):
        self.expect_var_path(path, value=value)
        self.expect_expr(path, result_value=value)

    def test(self):
        self.build_and_run()

        self._expect_var_and_expr("fi", "S_Whatever")
        self._expect_var_and_expr("f_mess", "-604462909807314587353089")
        self._expect_var_and_expr("si", "Something")
        self._expect_var_and_expr("s_mess", "1267650600228229401496703206610")
        self._expect_var_and_expr("flags", "F_Bit60 | F_Bit61 | F_Bit128 | 0xabcd")

        self._expect_var_and_expr("bf.pad", "-1")
        self._expect_var_and_expr("bf.s_match", "S_Bit80")
        self._expect_var_and_expr("bf.s_neg", "-36893488147419103233")
        self._expect_var_and_expr("bf.u_match", "Something")
        self._expect_var_and_expr("bf.u_mess", "1267650600228229401496703206610")
        self._expect_var_and_expr("bf.f_msb", "F_Bit60 | F_Bit80")
        self._expect_var_and_expr("bf.f_rem", "F_Bit61 | F_Bit80 | 0x42")
        self._expect_var_and_expr("bf.f_zero", "0x0")
