// RUN: %clang_cpp -target x86_64-unknown-linux-gnu %s -o %t.ii
// RUN: not %clang -fsyntax-only -target x86_64-unknown-linux-gnu -DFAIL %s
// RUN: %python -c "import os, sys; res, it, ms = sys.argv[1:]; assert os.path.isdir(res) and it and '%%' not in it and ms and '%%' not in ms, sys.argv[1:]" %resource_dir %itanium_abi_triple %ms_abi_triple
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu %std_cxx20- -emit-llvm %s -o - | FileCheck %s --check-prefix=CXX20

#include <stddef.h>

#ifdef FAIL
#error expected failure
#endif

consteval int answer() { return 42; }

size_t foo() {
  return answer();
}
