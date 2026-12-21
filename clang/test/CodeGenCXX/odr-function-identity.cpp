// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu %s -emit-llvm -fodr-check -o - | FileCheck %s --check-prefix=FULL --implicit-check-not='!{!"c_name",' --implicit-check-not='!{!"_Z9versionedi.sse4.2",'
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu %s -emit-llvm -fodr-type-check -o - | FileCheck %s --check-prefix=TYPE

// Checker identities use the AST ABI mangling entry point, matching the remote
// implementation. They need not match CodeGen's final IR symbol names.
int normal(int x) { return x; }
extern "C" int c_name(int x) { return x; }
int renamed(int) __asm__("api_entry");
int renamed(int x) { return x; }
__attribute__((target("default"))) int versioned(int x) { return x; }
__attribute__((target("sse4.2"))) int versioned(int x) { return x + 1; }

// Both IR variants exist, but they share one checker identity and retain the
// first definition's record.
// FULL-DAG: define {{.*}} @_Z6normali(
// FULL-DAG: define {{.*}} @c_name(
// FULL-DAG: define {{.*}} @api_entry(
// FULL-DAG: define {{.*}} @_Z9versionedi.sse4.2(
// FULL: !llvm.odrtab.full = !{!{{[0-9]+}}, !{{[0-9]+}}, !{{[0-9]+}}, !{{[0-9]+}}}
// FULL-DAG: !{{[0-9]+}} = !{!"_Z6normali", {{.*}}, !"_Z6normali"}
// FULL-DAG: !{{[0-9]+}} = !{!"_Z6c_name", {{.*}}, !"c_name"}
// FULL-DAG: !{{[0-9]+}} = !{!"api_entry", {{.*}}, !"api_entry"}
// FULL-DAG: !{{[0-9]+}} = !{!"_Z9versionedi", {{.*}}, !"_Z9versionedi"}
// TYPE-NOT: !llvm.odrtab
