// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++17 \
// RUN:   -fcxx-exceptions -fexceptions -fclangir -fno-clangir-call-conv-lowering \
// RUN:   -emit-cir %s -o %t.cir
// RUN: cir-opt %t.cir -cir-flatten-cfg -cir-call-conv-lowering=target=x86_64 \
// RUN:   -o %t.lowered.cir
// RUN: FileCheck %s --check-prefix=CIR --input-file=%t.lowered.cir
// RUN: cir-translate -cir-to-llvmir %t.lowered.cir | FileCheck %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -std=c++17 \
// RUN:   -fcxx-exceptions -fexceptions -fclangir -fno-clangir-call-conv-lowering \
// RUN:   -emit-cir %s -o %t.arm.cir
// RUN: cir-opt %t.arm.cir -cir-flatten-cfg -cir-call-conv-lowering=target=aarch64 \
// RUN:   -o %t.arm.lowered.cir
// RUN: FileCheck %s --check-prefix=CIR --input-file=%t.arm.lowered.cir
// RUN: cir-translate -cir-to-llvmir %t.arm.lowered.cir | FileCheck %s --check-prefix=LLVM

struct Result {
  unsigned long a, b, c;
  explicit Result(int);
  Result(const Result &) = delete;
  ~Result();
};

Result make(int);

int use_indirect_result(int mode) {
  try {
    Result result = make(mode);
    return result.a + result.c;
  } catch (int n) {
    return n;
  }
}

// CIR-LABEL: cir.func {{.*}}@_Z19use_indirect_resulti(
// CIR: %[[SLOT:[^ ]+]] = cir.alloca "result"
// CIR: cir.try_call @_Z4makei(%[[SLOT]], %{{[^)]+}})
// CIR-SAME: ^[[OK:bb[0-9]+]], ^[[UNWIND:bb[0-9]+]]
// CIR-SAME: llvm.sret = !rec_Result
// CIR: ^[[OK]]:
// CIR-NOT: cir.store
// CIR: cir.get_member %[[SLOT]]
// CIR: ^[[UNWIND]]:
// CIR-NOT: cir.load
// CIR: cir.eh.initiate

// LLVM-LABEL: define {{.*}}@_Z19use_indirect_resulti(
// LLVM: invoke void @_Z4makei(
// LLVM-SAME: ptr {{.*}}sret(%struct.Result) align 8 %[[SLOT:[^,]+]],
// LLVM-NEXT: to label %[[OK:[^ ]+]] unwind label %[[UNWIND:[^ ]+]]
// LLVM: [[OK]]:
// LLVM: call void @_ZN6ResultD1Ev(ptr {{.*}}%[[SLOT]])
// LLVM: [[UNWIND]]:
// LLVM: landingpad

struct Pair {
  int first, second;
};

int use_register_result(Pair (*fn)(int), int mode) {
  try {
    return fn(mode).second;
  } catch (int n) {
    return n;
  }
}

// CIR-LABEL: cir.func {{.*}}@_Z19use_register_result
// CIR: %[[VALUE:[^ ]+]] = cir.try_call %{{[^ (]+}}(%{{[^)]+}})
// CIR-SAME: ^[[OK:bb[0-9]+]], ^[[UNWIND:bb[0-9]+]] {{.*}} -> !u64i
// CIR: ^[[OK]]:
// CIR-NEXT: cir.store %[[VALUE]],
// CIR-NEXT: %{{[^ ]+}} = cir.cast bitcast
// CIR-NEXT: cir.copy
// CIR: ^[[UNWIND]]:
// CIR-NEXT: %{{[^ ]+}} = cir.eh.initiate

// LLVM-LABEL: define {{.*}}@_Z19use_register_result
// LLVM: %[[VALUE:[^ ]+]] = invoke i64 %{{[^ (]+}}(
// LLVM-NEXT: to label %[[OK:[^ ]+]] unwind label %[[UNWIND:[^ ]+]]
// LLVM: [[OK]]:
// LLVM-NEXT: store i64 %[[VALUE]],
// LLVM: [[UNWIND]]:
// LLVM: landingpad
