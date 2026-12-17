"""
Make sure 'frame var' using DIL parser/evaluator works for C-Style casts.
"""

import lldb
from lldbsuite.test.lldbtest import *
from lldbsuite.test.decorators import *
from lldbsuite.test import lldbutil

import os
import shutil
import time


class TestFrameVarDILCast(TestBase):
    @expectedFailureAll(debug_info=["pdb"], bugnumber="llvm.org/pr149498")
    def test_type_cast(self):
        self.build()
        (target, process, thread, bkpt) = lldbutil.run_to_source_breakpoint(
            self, "Set a breakpoint here", lldb.SBFileSpec("main.cpp")
        )

        Is32Bit = False
        if self.target().GetAddressByteSize() == 4:
            Is32Bit = True

        # TestCastBUiltins

        self.expect_var_path("(int)1", value="1", type="int")
        self.expect_var_path("(long long)1", value="1", type="long long")
        self.expect_var_path("(unsigned long)1", value="1", type="unsigned long")
        if Is32Bit:
            self.expect_var_path("(char*)1", value="0x00000001", type="char *")
            self.expect_var_path(
                "(long long**)1", value="0x00000001", type="long long **"
            )
        else:
            self.expect_var_path("(char*)1", value="0x0000000000000001", type="char *")
            self.expect_var_path(
                "(long long**)1", value="0x0000000000000001", type="long long **"
            )

        self.expect(
            "frame variable '(long&*)1'",
            error=True,
            substrs=[
                "'type name' declared as a pointer to a reference of type 'long &'"
            ],
        )

        self.expect(
            "frame variable '(long& &)1'",
            error=True,
            substrs=["type name declared as a reference to a reference"],
        )

        self.expect(
            "frame variable '(long 1)1'",
            error=True,
            substrs=["expected 'r_paren', got: <'1' (integer_constant)>"],
        )

        # TestCastBasicType

        # Test with integer literals.
        self.expect_var_path("(char)1", type="char", value="'\\x01'")
        self.expect_var_path("(long long)1", type="long long", value="1")
        self.expect_var_path("(short)65534", type="short", value="-2")
        self.expect_var_path(
            "(unsigned short)100000", type="unsigned short", value="34464"
        )
        self.expect_var_path("(int)false", type="int", value="0")
        self.expect_var_path("(int)true", type="int", value="1")
        self.expect_var_path("(float)1", type="float", value="1")
        self.expect_var_path("(float)1.1", type="float", value="1.10000002")
        self.expect_var_path("(float)1.1f", type="float", value="1.10000002")
        self.expect_var_path("(float)false", type="float", value="0")
        self.expect_var_path("(float)true", type="float", value="1")
        self.expect_var_path("(double)1", type="double", value="1")
        self.expect_var_path("(double)1.1", type="double", value="1.1000000000000001")
        self.expect_var_path("(double)1.1f", type="double", value="1.1000000238418579")
        self.expect_var_path("(double)false", type="double", value="0")
        self.expect_var_path("(double)true", type="double", value="1")
        self.expect_var_path("(int)1.1", type="int", value="1")
        self.expect_var_path("(int)1.1f", type="int", value="1")
        self.expect_var_path("(long)1.1", type="long", value="1")
        self.expect_var_path("(bool)0", type="bool", value="false")
        self.expect_var_path("(bool)0.0", type="bool", value="false")
        self.expect_var_path("(bool)0.0f", type="bool", value="false")
        self.expect_var_path("(bool)3", type="bool", value="true")

        self.expect(
            "frame variable '&(int)1'",
            error=True,
            substrs=["'result' doesn't have a valid address"],
        )

        # Test with variables.
        self.expect_var_path("(char)a", type="char", value="'\\x01'")
        self.expect_var_path("(unsigned char)na", type="unsigned char", value="'\\xff'")
        self.expect_var_path("(short)na", type="short", value="-1")
        self.expect_var_path("(long long)a", type="long long", value="1")
        self.expect_var_path("(float)a", type="float", value="1")
        self.expect_var_path("(float)f", type="float", value="1.10000002")
        self.expect_var_path("(double)f", type="double", value="1.1000000238418579")
        self.expect_var_path("(int)f", type="int", value="1")
        self.expect_var_path("(long)f", type="long", value="1")
        self.expect_var_path("(bool)finf", type="bool", value="true")
        self.expect_var_path("(bool)fnan", type="bool", value="true")
        self.expect_var_path("(bool)fsnan", type="bool", value="true")
        self.expect_var_path("(bool)fmax", type="bool", value="true")
        self.expect_var_path("(bool)fdenorm", type="bool", value="true")
        self.expect(
            "frame variable '(int)ns_foo_'",
            error=True,
            substrs=["cannot convert 'ns::Foo' to 'int'"],
        )

        # Test with typedefs and namespaces.
        self.expect_var_path("(myint)1", type="myint", value="1")
        self.expect_var_path("(myint)1LL", type="myint", value="1")
        self.expect_var_path("(ns::myint)1", type="ns::myint", value="1")
        self.expect_var_path("(::ns::myint)1", type="ns::myint", value="1")
        self.expect_var_path("(::ns::myint)myint_", type="ns::myint", value="1")

        self.expect_var_path("(int)myint_", type="int", value="1")
        self.expect_var_path("(int)ns_myint_", type="int", value="2")
        self.expect_var_path("(long long)myint_", type="long long", value="1")
        self.expect_var_path("(long long)ns_myint_", type="long long", value="2")
        self.expect_var_path("(::ns::myint)myint_", type="ns::myint", value="1")

        self.expect_var_path(
            "(ns::inner::mydouble)1", type="ns::inner::mydouble", value="1"
        )
        self.expect_var_path(
            "(::ns::inner::mydouble)1.2", type="ns::inner::mydouble", value="1.2"
        )
        self.expect_var_path(
            "(ns::inner::mydouble)myint_", type="ns::inner::mydouble", value="1"
        )
        self.expect_var_path(
            "(::ns::inner::mydouble)ns_inner_mydouble_",
            type="ns::inner::mydouble",
            value="1.2",
        )
        self.expect_var_path("(myint)ns_inner_mydouble_", type="myint", value="1")

        # Test with pointers and arrays.
        self.expect_var_path("(long long)ap", type="long long")
        self.expect_var_path("(unsigned long long)vp", type="unsigned long long")
        self.expect_var_path("(long long)arr", type="long long")
        self.expect_var_path("(bool)ap", type="bool", value="true")
        self.expect_var_path("(bool)(int*)0x00000000", type="bool", value="false")
        self.expect_var_path("(bool)std_nullptr_t", value="false")
        self.expect_var_path("(bool)arr", type="bool", value="true")
        self.expect(
            "frame variable '(char)ap'",
            error=True,
            substrs=["cast from pointer to smaller type 'char' loses information"],
        )

        if Is32Bit:
            self.expect_var_path("(int)arr", type="int")
        else:
            self.expect(
                "frame variable '(int)arr'",
                error=True,
                substrs=["cast from pointer to smaller type 'int' loses information"],
            )

        self.expect(
            "frame variable '(float)ap'",
            error=True,
            substrs=["Cast from 'int *' to 'float' is not allowed"],
        )
        self.expect(
            "frame variable '(float)arr'",
            error=True,
            substrs=["Cast from 'int *' to 'float' is not allowed"],
        )

        # TestCastPointer
        self.expect_var_path("(void*)&a", type="void *")
        self.expect_var_path("(void*)ap", type="void *")
        self.expect_var_path("(long long*)vp", type="long long *")
        self.expect_var_path("(short int*)vp", type="short *")
        self.expect_var_path("(unsigned long long*)vp", type="unsigned long long *")
        self.expect_var_path("(unsigned short int*)vp", type="unsigned short *")

        if Is32Bit:
            self.expect_var_path("(void*)0", type="void *", value="0x00000000")
            self.expect_var_path("(void*)1", type="void *", value="0x00000001")
            self.expect_var_path("(void*)a", type="void *", value="0x00000001")
            self.expect_var_path("(void*)na", type="void *", value="0xffffffff")
        else:
            self.expect_var_path("(void*)0", type="void *", value="0x0000000000000000")
            self.expect_var_path("(void*)1", type="void *", value="0x0000000000000001")
            self.expect_var_path("(void*)a", type="void *", value="0x0000000000000001")
            self.expect_var_path("(void*)na", type="void *", value="0xffffffffffffffff")

        self.expect(
            "frame variable '(char*) 1.0'",
            error=True,
            substrs=["cannot cast from type 'double' to pointer type 'char *'"],
        )
        self.expect_var_path("(ns::Foo*)ns_inner_foo_ptr_", type="ns::Foo *")
        self.expect_var_path("(ns::inner::Foo*)ns_foo_ptr_", type="ns::inner::Foo *")

        # A cast between a base and a derived class adjusts the pointer.
        frame = thread.GetFrameAtIndex(0)

        def address(expr):
            value = frame.GetValueForVariablePath(expr)
            self.assertSuccess(value.GetError(), expr)
            return value.GetValueAsUnsigned()

        self.assertEqual(address("(BaseB *)derived_ptr"), address("base_b_ptr"))
        self.assertEqual(address("(Derived *)base_b_ptr"), address("derived_ptr"))
        self.assertEqual(address("(BaseA *)base_b_ptr"), address("base_b_ptr"))
        self.assertEqual(address("(BaseB *)derived_null"), 0)
        self.assertEqual(address("(Derived *)base_b_null"), 0)
        self.assertEqual(address("(BaseB *)(Derived *)0"), 0)
        self.expect_var_path("((BaseB *)&derived)->b", value="2")
        self.expect_var_path("((Derived *)base_b_ptr)->d", value="3")
        self.expect_var_path("((BaseB *)derived_arr)->b", value="2")
        self.expect_var_path("((BaseB *)more_derived_ptr)->b", value="2")
        self.expect_var_path("((MoreDerived *)(BaseB *)more_derived_ptr)->e", value="4")
        self.expect(
            "frame variable '(VirtualBase *)virtual_derived_ptr'",
            error=True,
            substrs=[
                "unsupported cast from 'VirtualDerived *' to 'VirtualBase *' via "
                "virtual base 'VirtualBase'"
            ],
        )
        self.expect(
            "frame variable '(VirtualDerived *)virtual_base_ptr'",
            error=True,
            substrs=[
                "cannot cast 'VirtualBase *' to 'VirtualDerived *' via virtual "
                "base 'VirtualBase'"
            ],
        )
        self.expect(
            "frame variable '(BaseB *)diamond_ptr'",
            error=True,
            substrs=[
                "ambiguous conversion from derived class 'Diamond' to base class "
                "'BaseB'"
            ],
        )
        self.expect(
            "frame variable '(Diamond *)base_b_ptr'",
            error=True,
            substrs=["ambiguous cast from base 'BaseB' to derived 'Diamond'"],
        )
        self.expect(
            "frame variable '(BaseB *)(Diamond *)0'",
            error=True,
            substrs=[
                "ambiguous conversion from derived class 'Diamond' to base class "
                "'BaseB'"
            ],
        )
        self.expect(
            "frame variable '(VirtualDerived *)(VirtualBase *)0'",
            error=True,
            substrs=[
                "cannot cast 'VirtualBase *' to 'VirtualDerived *' via virtual "
                "base 'VirtualBase'"
            ],
        )
        self.assertEqual(address("(BaseBMP)derived_mp"), address("base_mp"))

        self.expect_var_path("*(int*)(void*)ap", type="int", value="1")

        self.expect(
            "frame variable '(int& &)ap'",
            error=True,
            substrs=["type name declared as a reference to a reference"],
        )
        self.expect(
            "frame variable '(int&*)ap'",
            error=True,
            substrs=[
                "'type name' declared as a pointer to a reference of type 'int &'"
            ],
        )

        if Is32Bit:
            self.expect_var_path("(void *)0", type="void *", value="0x00000000")
        else:
            self.expect_var_path("(void *)0", type="void *", value="0x0000000000000000")

            self.expect(
                "frame variable '(int)std_nullptr_t'",
                error=True,
                substrs=["cast from pointer to smaller type 'int' loses information"],
            )

        if Is32Bit:
            self.expect_var_path(
                "(void*)std_nullptr_t", type="void *", value="0x00000000"
            )
            self.expect_var_path(
                "(char*)std_nullptr_t", type="char *", value="0x00000000"
            )
        else:
            self.expect_var_path(
                "(void*)std_nullptr_t", type="void *", value="0x0000000000000000"
            )
            self.expect_var_path(
                "(char*)std_nullptr_t", type="char *", value="0x0000000000000000"
            )

        # TestCastArray
        self.expect_var_path("(int*)arr_1d", type="int *")
        self.expect_var_path("(char*)arr_1d", type="char *")
        self.expect_var_path("((char*)arr_1d)[0]", type="char", value="'\\x01'")
        self.expect_var_path("((char*)arr_1d)[1]", type="char", value="'\\0'")

        # 2D arrays.
        self.expect_var_path("(int*)arr_2d", type="int *")
        self.expect_var_path("((int*)arr_2d)[1]", type="int", value="2")
        self.expect_var_path("((int*)arr_2d)[2]", type="int", value="3")
        self.expect_var_path("((int*)arr_2d[1])[1]", type="int", value="5")

        # Test casting to user-defined type with same name as variable.

        self.expect_var_path("myStruct", type="myName")
        self.expect_var_path("myName", type="int", value="37")

        self.expect_var_path("secondStruct", type="myGlobalName")
        self.expect_var_path("myGlobalName", type="bool", value="true")

        # Here 'myName' is treated as a variable, not a type, so '(myName)'
        # is parsed as a variable expression and 'InnerFoo' is unexpected,
        # and a type cast is not attempted.
        self.expect(
            "frame variable '(myName)InnerFoo'",
            error=True,
            substrs=["expected 'eof', got: <'InnerFoo' (identifier)>"],
        )

        # Here 'myGlobalName' is treated as a (global) variable, not a type,
        # so '(myGlobalName)' is parsed as a variable expression and 'InnerFoo'
        # is unexpected, and a type cast is not attempted.
        self.expect(
            "frame variable '(myGlobalName)InnerFoo'",
            error=True,
            substrs=["expected 'eof', got: <'InnerFoo' (identifier)>"],
        )

        # cv-qualifiers in a cast must be consumed by the parser.
        self.expect_var_path("(const int)1", value="1", type="int")
        self.expect_var_path("(volatile int)1", value="1", type="int")
        self.expect_var_path("(const volatile int)1", value="1", type="int")
        self.expect(
            "frame variable '(const)1'",
            error=True,
            substrs=["expected 'eof', got: <'1' (integer_constant)>"],
        )
        self.expect(
            "frame variable '(volatile)1'",
            error=True,
            substrs=["expected 'eof', got: <'1' (integer_constant)>"],
        )

        # Check that casts are not allowed in both simple and legacy modes
        frame = thread.GetFrameAtIndex(0)
        simple = frame.GetValueForVariablePathWithMode("(char)a", lldb.eDILModeSimple)
        legacy = frame.GetValueForVariablePathWithMode("(char)a", lldb.eDILModeLegacy)
        self.assertFailure(simple.GetError())
        self.assertFailure(legacy.GetError())

        # Check enum casting
        self.expect_var_path("(UnscopedEnum) 0", value="kZero")
        self.expect_var_path("(UnscopedEnum) ((char) 1)", value="kOne")
        self.expect_var_path("(UnscopedEnum) 1.5", value="kOne")
        self.expect_var_path("(UnscopedEnum) enum_one8", value="kOne")
        self.expect_var_path("(UnscopedEnumInt8) 1ULL", value="kOne8")
        self.expect_var_path("(UnscopedEnumInt8) -1.5", value="kMinusOne8")
        self.expect_var_path("(UnscopedEnumInt8) 1.5", value="kOne8")
        self.expect_var_path("(UnscopedEnumInt8) enum_one", value="kOne8")
        self.expect(
            "frame variable '(UnscopedEnum) ifoo'",
            error=True,
            substrs=["Cast from 'InnerFoo' to 'UnscopedEnum' is not allowed"],
        )

        # Check that failed casts output errors with diagnostics
        self.expect(
            "script lldb.frame.GetValueForVariablePath('+(bool) *((float *) 0)')",
            substrs=["<user expression>:1:2: cannot get value as APFloat"],
        )
        self.expect(
            "script lldb.frame.GetValueForVariablePath('+(int) *((int *) 0)')",
            substrs=["<user expression>:1:2: cannot get value as APSInt"],
        )
        self.expect(
            "script lldb.frame.GetValueForVariablePath('+(int) finf')",
            substrs=["<user expression>:1:2: invalid cast from float to integer"],
        )
        self.expect(
            "script lldb.frame.GetValueForVariablePath('+(int) *((float *) 0)')",
            substrs=["<user expression>:1:2: cannot get value as APFloat"],
        )
        self.expect(
            "script lldb.frame.GetValueForVariablePath('+(float) *((int *) 0)')",
            substrs=["<user expression>:1:2: cannot get value as APSInt"],
        )
        self.expect(
            "script lldb.frame.GetValueForVariablePath('+(float) *((float *) 0)')",
            substrs=["<user expression>:1:2: cannot get value as APFloat"],
        )
        self.expect(
            "script lldb.frame.GetValueForVariablePath('+(UnscopedEnum) finf')",
            substrs=["<user expression>:1:2: invalid cast from float to integer"],
        )
        self.expect(
            "script lldb.frame.GetValueForVariablePath('+(UnscopedEnum) *((float *) 0)')",
            substrs=["<user expression>:1:2: cannot get value as APFloat"],
        )
        self.expect(
            "script lldb.frame.GetValueForVariablePath('+(UnscopedEnum) *((int *) 0)')",
            substrs=["<user expression>:1:2: cannot get value as APSInt"],
        )
