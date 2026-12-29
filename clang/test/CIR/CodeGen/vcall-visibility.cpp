// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -flto -flto-unit -fwhole-program-vtables -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefixes=CIR,CIR-NOVFE --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -flto -flto-unit -fwhole-program-vtables -fvirtual-function-elimination -fclangir -emit-cir %s -o %t-vfe.cir
// RUN: FileCheck --check-prefixes=CIR,CIR-VFE --input-file=%t-vfe.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -flto -flto-unit -fwhole-program-vtables -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -flto -flto-unit -fwhole-program-vtables -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -flto -flto-unit -fclangir -emit-cir %s -o %t-nowpv.cir
// RUN: FileCheck --check-prefix=NOWPV --input-file=%t-nowpv.cir %s

// CIR-NOVFE: module {{.*}}#cir.module_flag<error, "Virtual Function Elim", 0 : i32>
// CIR-VFE: module {{.*}}#cir.module_flag<error, "Virtual Function Elim", 1 : i32>
// NOWPV-NOT: vcall_visibility
// NOWPV-NOT: Virtual Function Elim

struct Public {
  virtual int f();
};
int Public::f() { return 0; }

struct __attribute__((visibility("hidden"))) Hidden {
  virtual int f();
};
int Hidden::f() { return 1; }

namespace {
struct Local {
  virtual int f();
};
int Local::f() { return 2; }
} // namespace

struct __attribute__((visibility("hidden"))) HiddenFromLocal : Local {
  int f() override;
};
int HiddenFromLocal::f() { return 3; }

void *use() { return new Local; }

// CIR: cir.global {{.*}} @_ZTV6Public = {{.*}} vcall_visibility<public>
// CIR: cir.global {{.*}} @_ZTV6Hidden = {{.*}} vcall_visibility<linkage_unit>
// CIR: cir.global {{.*}} @_ZTV15HiddenFromLocal = {{.*}} vcall_visibility<linkage_unit>
// CIR: cir.global {{.*}} @_ZTVN12_GLOBAL__N_15LocalE = {{.*}} vcall_visibility<translation_unit>

// LLVM: @_ZTV6Public = {{.*}}, !type !{{[0-9]+}}, !type !{{[0-9]+}}, !guid
// LLVM: @_ZTV6Hidden = {{.*}}, !vcall_visibility ![[LU:[0-9]+]]
// LLVM: @_ZTV15HiddenFromLocal = {{.*}}, !vcall_visibility ![[LU]]
// LLVM: @_ZTVN12_GLOBAL__N_15LocalE = {{.*}}, !vcall_visibility ![[TU:[0-9]+]]
// LLVM-DAG: ![[LU]] = !{i64 1}
// LLVM-DAG: ![[TU]] = !{i64 2}
// LLVM-DAG: !{i32 1, !"Virtual Function Elim", i32 0}
