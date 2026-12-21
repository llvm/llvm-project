// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu %s -emit-llvm -fodr-type-check -o - \
// RUN:   | FileCheck %s --check-prefix=TYPE --implicit-check-not=_GLOBAL__N_1 \
// RUN:       --implicit-check-not='!{!"_Z3foov"'
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu %s -emit-llvm -fodr-check -o - \
// RUN:   | FileCheck %s --check-prefix=FULL --implicit-check-not=_GLOBAL__N_1
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu %s -emit-llvm -o - | FileCheck %s --check-prefix=DEFAULT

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

// TYPE: !llvm.odrtab = !{![[FOO:[0-9]+]]}
// TYPE: ![[FOO]] = !{!"_ZTS3Foo", !"{{[^"]+}}", i32 [[#@LINE-29]], i32 {{-?[0-9]+}}, !""}
// FULL: !llvm.odrtab.full = !{!{{[0-9]+}}, !{{[0-9]+}}}
// FULL-DAG: !{{[0-9]+}} = !{!"_ZTS3Foo",
// FULL-DAG: !{{[0-9]+}} = !{!"_Z3foov",
// DEFAULT-NOT: !llvm.odrtab
