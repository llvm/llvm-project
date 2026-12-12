// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu %s -emit-llvm -fodr-type-check -o - | FileCheck --check-prefix=TYPE %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu %s -emit-llvm -fodr-check -o - | FileCheck --check-prefix=FULL %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu %s -emit-llvm -o - | FileCheck --check-prefix=DEFAULT %s

struct Foo {
  int a;
  double b;
  static int static_member;
  int method() const { return a; }
};

int Foo::static_member = 0;

Foo foo() {
  Foo f;
  return f;
}

static int bar(void) {
  return 1;
}

extern int dar(void);

namespace {
struct LocalType {
  int value;
};

enum LocalEnum { LocalValue };
} // namespace

// TYPE-NOT: _GLOBAL__N_1
// TYPE-NOT: !{!"_Z3foov"
// TYPE: !{{[0-9]+}} = !{!"_ZTS3Foo", !"{{[^"]+}}", i32 5, i32 {{-?[0-9]+}}, !""}
// TYPE-NOT: _GLOBAL__N_1
// TYPE-NOT: !{!"_Z3foov"
// DEFAULT-NOT: !llvm.odrtab
// FULL-NOT: _GLOBAL__N_1
// FULL: !llvm.odrtab.full
// FULL-NOT: _GLOBAL__N_1
