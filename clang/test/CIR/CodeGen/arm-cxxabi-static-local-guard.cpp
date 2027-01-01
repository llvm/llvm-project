// The ARM guard variable ABI is used by the generic ARM, iOS, WatchOS and Apple
// ARM64 C++ ABIs (as well as generic AArch64 and WebAssembly): the guard is the
// size of a size_t, and only bit 0 of its first byte says whether the variable
// is initialized. The generic Itanium ABI has a 64-bit guard whose entire first
// byte is checked. Both the CIR and classic codegen outputs share all checks.
//
// RUN: %clang_cc1 -std=c++17 -triple armv7-unknown-linux-gnueabi -fclangir -emit-llvm %s -o %t-arm-cir.ll
// RUN: FileCheck --input-file=%t-arm-cir.ll %s --check-prefixes=LLVM,ARMGUARD,GUARD32
// RUN: %clang_cc1 -std=c++17 -triple armv7-unknown-linux-gnueabi -emit-llvm %s -o %t-arm.ll
// RUN: FileCheck --input-file=%t-arm.ll %s --check-prefixes=LLVM,ARMGUARD,GUARD32
// RUN: %clang_cc1 -std=c++17 -triple arm64-apple-ios -fclangir -emit-llvm %s -o %t-arm64-cir.ll
// RUN: FileCheck --input-file=%t-arm64-cir.ll %s --check-prefixes=LLVM,ARMGUARD,GUARD64
// RUN: %clang_cc1 -std=c++17 -triple arm64-apple-ios -emit-llvm %s -o %t-arm64.ll
// RUN: FileCheck --input-file=%t-arm64.ll %s --check-prefixes=LLVM,ARMGUARD,GUARD64
// RUN: %clang_cc1 -std=c++17 -triple aarch64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-aarch64-cir.ll
// RUN: FileCheck --input-file=%t-aarch64-cir.ll %s --check-prefixes=LLVM,ARMGUARD,GUARD64
// RUN: %clang_cc1 -std=c++17 -triple aarch64-unknown-linux-gnu -emit-llvm %s -o %t-aarch64.ll
// RUN: FileCheck --input-file=%t-aarch64.ll %s --check-prefixes=LLVM,ARMGUARD,GUARD64
// RUN: %clang_cc1 -std=c++17 -triple wasm32-unknown-unknown -fclangir -emit-llvm %s -o %t-wasm32-cir.ll
// RUN: FileCheck --input-file=%t-wasm32-cir.ll %s --check-prefixes=LLVM,ARMGUARD,GUARD32
// RUN: %clang_cc1 -std=c++17 -triple wasm32-unknown-unknown -emit-llvm %s -o %t-wasm32.ll
// RUN: FileCheck --input-file=%t-wasm32.ll %s --check-prefixes=LLVM,ARMGUARD,GUARD32
// RUN: %clang_cc1 -std=c++17 -triple wasm64-unknown-unknown -fclangir -emit-llvm %s -o %t-wasm64-cir.ll
// RUN: FileCheck --input-file=%t-wasm64-cir.ll %s --check-prefixes=LLVM,ARMGUARD,GUARD64
// RUN: %clang_cc1 -std=c++17 -triple wasm64-unknown-unknown -emit-llvm %s -o %t-wasm64.ll
// RUN: FileCheck --input-file=%t-wasm64.ll %s --check-prefixes=LLVM,ARMGUARD,GUARD64
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-x86-cir.ll
// RUN: FileCheck --input-file=%t-x86-cir.ll %s --check-prefixes=LLVM,ITANIUMGUARD,GUARD64
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t-x86.ll
// RUN: FileCheck --input-file=%t-x86.ll %s --check-prefixes=LLVM,ITANIUMGUARD,GUARD64
//
// The guard variable is also checked in the CIR. Until LoweringPrepare the
// static local only says that it needs a guard (CIR-BEFORE); LoweringPrepare
// then decides on the guard's type and on how it is tested (CIR).
// RUN: %clang_cc1 -std=c++17 -triple armv7-unknown-linux-gnueabi -fclangir -emit-cir -mmlir -mlir-print-ir-before=cir-lowering-prepare %s -o %t-arm.cir 2> %t-arm-before.cir
// RUN: FileCheck --input-file=%t-arm-before.cir %s --check-prefixes=CIR-BEFORE
// RUN: FileCheck --input-file=%t-arm.cir %s --check-prefixes=CIR,CIR-ARMGUARD,CIR-GUARD32
// RUN: %clang_cc1 -std=c++17 -triple arm64-apple-ios -fclangir -emit-cir -mmlir -mlir-print-ir-before=cir-lowering-prepare %s -o %t-arm64.cir 2> %t-arm64-before.cir
// RUN: FileCheck --input-file=%t-arm64-before.cir %s --check-prefixes=CIR-BEFORE
// RUN: FileCheck --input-file=%t-arm64.cir %s --check-prefixes=CIR,CIR-ARMGUARD,CIR-GUARD64
// RUN: %clang_cc1 -std=c++17 -triple aarch64-unknown-linux-gnu -fclangir -emit-cir -mmlir -mlir-print-ir-before=cir-lowering-prepare %s -o %t-aarch64.cir 2> %t-aarch64-before.cir
// RUN: FileCheck --input-file=%t-aarch64-before.cir %s --check-prefixes=CIR-BEFORE
// RUN: FileCheck --input-file=%t-aarch64.cir %s --check-prefixes=CIR,CIR-ARMGUARD,CIR-GUARD64
// RUN: %clang_cc1 -std=c++17 -triple wasm32-unknown-unknown -fclangir -emit-cir -mmlir -mlir-print-ir-before=cir-lowering-prepare %s -o %t-wasm32.cir 2> %t-wasm32-before.cir
// RUN: FileCheck --input-file=%t-wasm32-before.cir %s --check-prefixes=CIR-BEFORE
// RUN: FileCheck --input-file=%t-wasm32.cir %s --check-prefixes=CIR,CIR-ARMGUARD,CIR-GUARD32
// RUN: %clang_cc1 -std=c++17 -triple wasm64-unknown-unknown -fclangir -emit-cir -mmlir -mlir-print-ir-before=cir-lowering-prepare %s -o %t-wasm64.cir 2> %t-wasm64-before.cir
// RUN: FileCheck --input-file=%t-wasm64-before.cir %s --check-prefixes=CIR-BEFORE
// RUN: FileCheck --input-file=%t-wasm64.cir %s --check-prefixes=CIR,CIR-ARMGUARD,CIR-GUARD64
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir -mmlir -mlir-print-ir-before=cir-lowering-prepare %s -o %t-x86.cir 2> %t-x86-before.cir
// RUN: FileCheck --input-file=%t-x86-before.cir %s --check-prefixes=CIR-BEFORE
// RUN: FileCheck --input-file=%t-x86.cir %s --check-prefixes=CIR,CIR-ITANIUMGUARD,CIR-GUARD64

int bar();

int f() {
  static int x = bar();
  return x;
}

// The guard variable is a size_t wide in the ARM ABI, and always 64 bits in
// the Itanium one. The variable itself is unaffected.
// GUARD32-DAG: @_ZGVZ1fvE1x = internal global i32 0, align 4
// GUARD64-DAG: @_ZGVZ1fvE1x = internal global i64 0, align 8
// LLVM-DAG:    @_ZZ1fvE1x = internal global i32 0, align 4

// The guard's first byte is loaded with acquire semantics. In the ARM ABI only
// its bit 0 says whether the variable is initialized, so the byte is masked
// with 1 before it is compared with 0; the Itanium ABI compares the whole byte.
// The variable is initialized, with the guard acquired, only if the guard was
// not already set: __cxa_guard_acquire returns non-zero if the caller has to
// run the initializer, which is then followed by __cxa_guard_release. The
// variable is read after all of that.

// LLVM-LABEL: define {{.*}}i32 @_Z1fv(
// LLVM:         %[[GUARD:.*]] = load atomic i8, ptr @_ZGVZ1fvE1x acquire, align {{4|8}}
// ARMGUARD-NEXT:     %[[BIT:.*]] = and i8 %[[GUARD]], 1
// ARMGUARD-NEXT:     %[[UNINIT:.*]] = icmp eq i8 %[[BIT]], 0
// ITANIUMGUARD-NEXT: %[[UNINIT:.*]] = icmp eq i8 %[[GUARD]], 0
// LLVM-NOT:     and i8
// LLVM:         br i1 %[[UNINIT]], label %[[CHECK:[^,]+]], label %[[END:[^,]+]]
// LLVM:         %[[ACQUIRED:.*]] = call i32 @__cxa_guard_acquire(ptr @_ZGVZ1fvE1x)
// LLVM-NEXT:    %[[RUN_INIT:.*]] = icmp ne i32 %[[ACQUIRED]], 0
// LLVM-NEXT:    br i1 %[[RUN_INIT]], label %[[INIT:[^,]+]], label %{{.*}}
// LLVM:         %[[INITIAL:.*]] = call {{.*}}i32 @_Z3barv()
// LLVM-NEXT:    store i32 %[[INITIAL]], ptr @_ZZ1fvE1x, align 4
// LLVM-NEXT:    call void @__cxa_guard_release(ptr @_ZGVZ1fvE1x)
// LLVM:         %[[VALUE:.*]] = load i32, ptr @_ZZ1fvE1x, align 4
// LLVM-NEXT:    ret i32 %[[VALUE]]

// Before LoweringPrepare the static local only knows that it is guarded, and
// by which name: it has no guard variable, and nothing that tests one.
// CIR-BEFORE:       cir.global "private" internal dso_local dynamic_init_guard<"_ZGVZ1fvE1x"> @_ZZ1fvE1x = #cir.int<0> : !s32i align(4)
// CIR-BEFORE-LABEL: cir.func {{.*}}@_Z1fv()
// CIR-BEFORE-NOT:   @_ZGVZ1fvE1x
// CIR-BEFORE-NOT:   cir.and
// CIR-BEFORE-NOT:   __cxa_guard_acquire

// LoweringPrepare creates the guard variable, whose type is the size of the
// ABI's guard, and tests its first byte.
// CIR-GUARD32-DAG:  cir.global "private" internal dso_local @_ZGVZ1fvE1x = #cir.int<0> : !s32i align(4)
// CIR-GUARD64-DAG:  cir.global "private" internal dso_local @_ZGVZ1fvE1x = #cir.int<0> : !s64i align(8)
// CIR-DAG:          cir.global "private" internal dso_local dynamic_init_guard<"_ZGVZ1fvE1x"> @_ZZ1fvE1x = #cir.int<0> : !s32i align(4)

// CIR-LABEL: cir.func {{.*}}@_Z1fv()
// CIR:         %[[STATIC:.*]] = cir.get_global static_local @_ZZ1fvE1x
// CIR-NEXT:    %[[GUARD:.*]] = cir.get_global @_ZGVZ1fvE1x
// CIR-NEXT:    %[[BYTE:.*]] = cir.cast bitcast %[[GUARD]]
// CIR-NEXT:    %[[LOAD:.*]] = cir.load {{.*}}atomic(acquire) %[[BYTE]] : !cir.ptr<!s8i>, !s8i
// CIR-ARMGUARD-NEXT:     %[[ONE:.*]] = cir.const #cir.int<1> : !s8i
// CIR-ARMGUARD-NEXT:     %[[BIT:.*]] = cir.and %[[LOAD]], %[[ONE]] : !s8i
// CIR-ARMGUARD-NEXT:     %[[ZERO:.*]] = cir.const #cir.int<0> : !s8i
// CIR-ARMGUARD-NEXT:     %[[UNINIT:.*]] = cir.cmp eq %[[BIT]], %[[ZERO]] : !s8i
// CIR-ITANIUMGUARD-NEXT: %[[ZERO:.*]] = cir.const #cir.int<0> : !s8i
// CIR-ITANIUMGUARD-NEXT: %[[UNINIT:.*]] = cir.cmp eq %[[LOAD]], %[[ZERO]] : !s8i
// CIR-NOT:     cir.and
// CIR-NEXT:    cir.if %[[UNINIT]] {
// CIR-NEXT:      %[[ACQUIRED:.*]] = cir.call @__cxa_guard_acquire(%[[GUARD]])
// CIR-NEXT:      %[[ZERO_INT:.*]] = cir.const #cir.int<0> : !s32i
// CIR-NEXT:      %[[RUN_INIT:.*]] = cir.cmp ne %[[ACQUIRED]], %[[ZERO_INT]] : !s32i
// CIR-NEXT:      cir.if %[[RUN_INIT]] {
// CIR-NEXT:        %[[INIT_STATIC:.*]] = cir.get_global static_local @_ZZ1fvE1x
// CIR-NEXT:        %[[INITIAL:.*]] = cir.call @_Z3barv()
// CIR-NEXT:        cir.store align(4) %[[INITIAL]], %[[INIT_STATIC]]
// CIR-NEXT:        cir.call @__cxa_guard_release(%[[GUARD]])
// CIR:         cir.load align(4) %[[STATIC]] : !cir.ptr<!s32i>, !s32i
