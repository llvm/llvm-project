// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: split-file %s %t
//
// RUN: %clang_cc1 -std=c++20 -triple x86_64-pc-windows-msvc -emit-module-interface -o %t/mini.pcm %t/mini.cppm
// RUN: %clang_cc1 -std=c++20 -triple x86_64-pc-windows-msvc -fmodule-file=mini=%t/mini.pcm -emit-llvm -o - %t/tu.cpp | FileCheck %s

// `mini::Base` is attached to the global module in both the module's GMF and
// the textual include in `tu.cpp`. The PCM stores a body-bearing specialization
// of `mini::Base::operator unsigned long long` via `force()`. In `tu.cpp`,
// converting `mini::Base` inspects the local visible conversion functions
// without first performing a member lookup in the module, so Sema creates a
// local specialization whose `noexcept` substitution completes the
// redeclaration chain and synchronously replays the PCM specialization to
// CodeGen while the local specialization is still being initialized.
// The Microsoft ABI mangler resolves `getFirstDecl()` (the local declaration)
// and must observe a public, non-virtual function class ('Q'); before the fix
// it observed AS_none (assertion failure in assertions builds or wrong
// function class 'E' in release builds).
// CHECK: ??$?B_K@Base@mini@@QEBA_KXZ

//--- mini.h
namespace mini {
class Base {
public:
  template <class T>
  explicit operator T() const noexcept { return static_cast<T>(0); }
};
} // namespace mini

//--- mini.cppm
module;
#include "mini.h"
export module mini;
export namespace mini {
using mini::Base;
}
namespace {
inline unsigned long long force() {
  return static_cast<unsigned long long>(mini::Base{});
}
}

//--- tu.cpp
#include "mini.h"
import mini;
unsigned long long use() {
  return static_cast<unsigned long long>(mini::Base{});
}
