// Under the Microsoft C++ ABI, the catchable type of a thrown class names the
// copy constructor the runtime calls to copy the exception object. Sema picks
// that constructor at the throw; check that it survives a PCH, both when the
// throw is in the same PCH as the class and when it is in a chained PCH.

// RUN: rm -rf %t && split-file %s %t

// Without a PCH.
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++17 -fcxx-exceptions -fexceptions \
// RUN:   -include %t/thrown.h -include %t/raise.h -emit-llvm -o - %t/use.cpp | FileCheck %s

// The class and the throw in one PCH.
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++17 -fcxx-exceptions -fexceptions \
// RUN:   -x c++-header -emit-pch -o %t/both.pch %t/both.h
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++17 -fcxx-exceptions -fexceptions \
// RUN:   -include-pch %t/both.pch -emit-llvm -o - %t/use.cpp | FileCheck %s

// The class in one PCH, the throw in a PCH chained onto it.
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++17 -fcxx-exceptions -fexceptions \
// RUN:   -x c++-header -emit-pch -o %t/thrown.pch %t/thrown.h
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++17 -fcxx-exceptions -fexceptions \
// RUN:   -include-pch %t/thrown.pch -x c++-header -emit-pch -o %t/raise.pch %t/raise.h
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++17 -fcxx-exceptions -fexceptions \
// RUN:   -include-pch %t/raise.pch -emit-llvm -o - %t/use.cpp | FileCheck %s

// CHECK: @"_CT??_R0?AUThrown@@@8??0Thrown@@QEAA@AEBU0@@Z8" = linkonce_odr unnamed_addr constant %eh.CatchableType
// CHECK-SAME: ptr @"??0Thrown@@QEAA@AEBU0@@Z" to i64
// CHECK: @"_CT??_R0?AUBase@@@8??0Base@@QEAA@AEBU0@@Z8" = linkonce_odr unnamed_addr constant %eh.CatchableType
// CHECK-SAME: ptr @"??0Base@@QEAA@AEBU0@@Z" to i64
// CHECK: define linkonce_odr dso_local noundef ptr @"??0Thrown@@QEAA@AEBU0@@Z"(

//--- thrown.h
#pragma once
struct Base {
  Base();
  Base(const Base &);
  virtual ~Base();
};
struct Thrown : Base {
  Thrown();
  Thrown(const Thrown &) = default;
};

//--- raise.h
#pragma once
[[noreturn]] inline void raise_thrown() { throw Thrown(); }

//--- both.h
#include "thrown.h"
#include "raise.h"

//--- use.cpp
void use() { raise_thrown(); }
