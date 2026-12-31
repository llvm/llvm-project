// RUN: %clang_cc1 -emit-pch -DNUM=42 -DMY_FLAG= "-DFUNC(x)=((x)+1)" -UMSG -DX=4 -DKEEP=1 -o %t.pch %s
// RUN: %clang_cc1 -include-pch %t.pch -DNUM=42 -DMY_FLAG= "-DFUNC(x)=((x)+1)" -UMSG -DX=4 -DKEEP=1 -fsyntax-only -verify %s
// RUN: %clang_cc1 -include-pch %t.pch -DNUM=42 -DMY_FLAG= "-DFUNC(x)=((x)+1)" -UMSG -DX=4 -DKEEP=1 -fno-validate-pch -fsyntax-only -verify %s
// RUN: %clang_cc1 -include-pch %t.pch -DNUM=42 -DMY_FLAG= "-DFUNC(x)=((x)+1)" -UMSG -DX=5 -UKEEP -DEXTRA=7 -DOVERRIDE -fno-validate-pch -Wno-macro-redefined -fsyntax-only -verify %s

// expected-no-diagnostics

#ifndef HEADER
#define HEADER

#undef NUM

#undef MY_FLAG
#define MY_FLAG 2

#undef FUNC

#ifndef MSG
#define MSG 123
#endif

#else

#ifdef NUM
#error NUM was re-defined by command-line macro matching the PCH
#endif

#if MY_FLAG != 2
#error MY_FLAG was overridden by command-line macro matching the PCH
#endif

#ifdef FUNC
#error FUNC was re-defined by command-line macro matching the PCH
#endif

#if !defined(MSG) || MSG != 123
#error MSG was undefined by command-line macro matching the PCH
#endif

#ifndef OVERRIDE

#if X != 4
#error X does not match PCH value
#endif

#if KEEP != 1
#error KEEP does not match PCH value
#endif

#else

#if X != 5
#error X was not overridden by differing command-line macro
#endif

#if EXTRA != 7
#error EXTRA was not added from command-line macro
#endif

#ifdef KEEP
#error KEEP was not undefined by differing command-line macro
#endif

#endif

#endif
