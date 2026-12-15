// The ARM member function pointer ABI is used by the generic ARM, iOS, WatchOS
// and Apple ARM64 C++ ABIs (as well as generic AArch64): a member function
// pointer is {ptr, adj}, where the low bit of `adj` (not of `ptr`) says that it
// is virtual and the `this` adjustment is shifted left by one. In the generic
// Itanium ABI the virtual bit is in `ptr`, and `adj` is not shifted.
// Both the CIR and classic codegen outputs share all checks.
//
// RUN: %clang_cc1 -std=c++17 -triple armv7-unknown-linux-gnueabi -fclangir -emit-llvm %s -o %t-arm-cir.ll
// RUN: FileCheck --input-file=%t-arm-cir.ll %s --check-prefixes=LLVM,ARM,ARM32
// RUN: %clang_cc1 -std=c++17 -triple armv7-unknown-linux-gnueabi -emit-llvm %s -o %t-arm.ll
// RUN: FileCheck --input-file=%t-arm.ll %s --check-prefixes=LLVM,ARM,ARM32
// RUN: %clang_cc1 -std=c++17 -triple thumbv7-apple-ios6.0 -fclangir -emit-llvm %s -o %t-ios-cir.ll
// RUN: FileCheck --input-file=%t-ios-cir.ll %s --check-prefixes=LLVM,ARM,ARM32
// RUN: %clang_cc1 -std=c++17 -triple thumbv7-apple-ios6.0 -emit-llvm %s -o %t-ios.ll
// RUN: FileCheck --input-file=%t-ios.ll %s --check-prefixes=LLVM,ARM,ARM32
// RUN: %clang_cc1 -std=c++17 -triple arm64-apple-ios -fclangir -emit-llvm %s -o %t-arm64-cir.ll
// RUN: FileCheck --input-file=%t-arm64-cir.ll %s --check-prefixes=LLVM,ARM,ARM64
// RUN: %clang_cc1 -std=c++17 -triple arm64-apple-ios -emit-llvm %s -o %t-arm64.ll
// RUN: FileCheck --input-file=%t-arm64.ll %s --check-prefixes=LLVM,ARM,ARM64
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-x86-cir.ll
// RUN: FileCheck --input-file=%t-x86-cir.ll %s --check-prefixes=LLVM,ITANIUM
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t-x86.ll
// RUN: FileCheck --input-file=%t-x86.ll %s --check-prefixes=LLVM,ITANIUM
//
// The CIR is ABI-neutral until CXXABILowering, which lowers the member pointer
// operations to the ABI's representation: CIR-BEFORE checks the former and CIR
// the latter.
// RUN: %clang_cc1 -std=c++17 -triple armv7-unknown-linux-gnueabi -fclangir -emit-cir -mmlir -mlir-print-ir-before=cir-cxxabi-lowering %s -o %t-arm.cir 2> %t-arm-before.cir
// RUN: FileCheck --input-file=%t-arm-before.cir %s --check-prefixes=CIR-BEFORE,CIR-BEFORE-ARM32
// RUN: FileCheck --input-file=%t-arm.cir %s --check-prefixes=CIR,CIR-ARM,CIR-ARM32
// RUN: %clang_cc1 -std=c++17 -triple arm64-apple-ios -fclangir -emit-cir -mmlir -mlir-print-ir-before=cir-cxxabi-lowering %s -o %t-arm64.cir 2> %t-arm64-before.cir
// RUN: FileCheck --input-file=%t-arm64-before.cir %s --check-prefixes=CIR-BEFORE,CIR-BEFORE-ARM64
// RUN: FileCheck --input-file=%t-arm64.cir %s --check-prefixes=CIR,CIR-ARM,CIR-ARM64
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir -mmlir -mlir-print-ir-before=cir-cxxabi-lowering %s -o %t-x86.cir 2> %t-x86-before.cir
// RUN: FileCheck --input-file=%t-x86-before.cir %s --check-prefixes=CIR-BEFORE,CIR-BEFORE-ITANIUM
// RUN: FileCheck --input-file=%t-x86.cir %s --check-prefixes=CIR,CIR-ITANIUM

struct P {
  virtual void pv();
  int p;
};
struct Q {
  virtual void v();
  void m();
  int d;
};
struct R : P, Q {};

// The constants: a virtual member function pointer holds the vtable offset in
// `ptr` and has the virtual bit set in `adj`; a non-virtual one holds the
// function and a zero `adj`.
void (Q::*virt)() = &Q::v;
void (Q::*nonvirt)() = &Q::m;

// ARM32-DAG: @virt = global { i32, i32 } { i32 0, i32 1 }
// ARM64-DAG: @virt = global { i64, i64 } { i64 0, i64 1 }
// ITANIUM-DAG: @virt = global { i64, i64 } { i64 1, i64 0 }
// ARM32-DAG: @nonvirt = global { i32, i32 } { i32 ptrtoint (ptr @_ZN1Q1mEv to i32), i32 0 }
// ARM64-DAG: @nonvirt = global { i64, i64 } { i64 ptrtoint (ptr @_ZN1Q1mEv to i64), i64 0 }
// ITANIUM-DAG: @nonvirt = global { i64, i64 } { i64 ptrtoint (ptr @_ZN1Q1mEv to i64), i64 0 }

// Calling: `adj` is shifted back to adjust `this`, and its low bit picks
// between a virtual call through the vtable, and a direct call.
void call(Q *q, void (Q::*mp)()) { (q->*mp)(); }

// LLVM-LABEL: define {{.*}}void @_Z4callP1QMS_FvvE(
// ARM32:        %[[ADJ:.*]] = extractvalue { i32, i32 } %{{.*}}, 1
// ARM32-NEXT:   %[[SHIFTED:.*]] = ashr i32 %[[ADJ]], 1
// ARM32-NEXT:   %[[THIS:.*]] = getelementptr inbounds i8, ptr %{{.*}}, i32 %[[SHIFTED]]
// ARM32-NEXT:   %[[PTR:.*]] = extractvalue { i32, i32 } %{{.*}}, 0
// ARM32-NEXT:   %[[BIT:.*]] = and i32 %[[ADJ]], 1
// ARM32-NEXT:   %[[ISVIRT:.*]] = icmp {{eq|ne}} i32 %[[BIT]], {{[01]}}
// ARM32-NEXT:   br i1 %[[ISVIRT]],
// ARM32:        getelementptr i8, ptr %{{.*}}, i32 %[[PTR]]
// ARM32:        inttoptr i32 %[[PTR]] to ptr
// ARM64:        %[[ADJ:.*]] = extractvalue { i64, i64 } %{{.*}}, 1
// ARM64-NEXT:   %[[SHIFTED:.*]] = ashr i64 %[[ADJ]], 1
// ARM64-NEXT:   %[[THIS:.*]] = getelementptr inbounds i8, ptr %{{.*}}, i64 %[[SHIFTED]]
// ARM64-NEXT:   %[[PTR:.*]] = extractvalue { i64, i64 } %{{.*}}, 0
// ARM64-NEXT:   %[[BIT:.*]] = and i64 %[[ADJ]], 1
// ARM64-NEXT:   %[[ISVIRT:.*]] = icmp {{eq|ne}} i64 %[[BIT]], {{[01]}}
// ARM64-NEXT:   br i1 %[[ISVIRT]],
// The Apple ARM64 ABI truncates the vtable offset to 32 bits.
// ARM64:        %[[TRUNC:.*]] = trunc i64 %[[PTR]] to i32
// ARM64-NEXT:   %[[ZEXT:.*]] = zext i32 %[[TRUNC]] to i64
// ARM64-NEXT:   getelementptr i8, ptr %{{.*}}, i64 %[[ZEXT]]
// ARM64:        inttoptr i64 %[[PTR]] to ptr
// ITANIUM:      %[[ADJ:.*]] = extractvalue { i64, i64 } %{{.*}}, 1
// ITANIUM-NEXT: %[[THIS:.*]] = getelementptr inbounds i8, ptr %{{.*}}, i64 %[[ADJ]]
// ITANIUM-NEXT: %[[PTR:.*]] = extractvalue { i64, i64 } %{{.*}}, 0
// ITANIUM-NEXT: %[[BIT:.*]] = and i64 %[[PTR]], 1
// LLVM:         call void %{{.*}}(ptr {{.*}}%[[THIS]])

// Null: a member function pointer is null if `ptr` is null and `adj` does not
// have the virtual bit set; in the Itanium ABI it is only if `ptr` is null.
bool is_set(void (Q::*mp)()) { return mp; }

// LLVM-LABEL: define {{.*}}i1 @_Z6is_setM1QFvvE(
// ARM32:        %[[PTR:.*]] = extractvalue { i32, i32 } %{{.*}}, 0
// ARM32-NEXT:   %[[NONNULL:.*]] = icmp ne i32 %[[PTR]], 0
// ARM32-NEXT:   %[[ADJ:.*]] = extractvalue { i32, i32 } %{{.*}}, 1
// ARM32-NEXT:   %[[BIT:.*]] = and i32 %[[ADJ]], 1
// ARM32-NEXT:   %[[ISVIRT:.*]] = icmp ne i32 %[[BIT]], 0
// ARM32-NEXT:   %[[SET:.*]] = or i1 %[[NONNULL]], %[[ISVIRT]]
// ARM64:        %[[PTR:.*]] = extractvalue { i64, i64 } %{{.*}}, 0
// ARM64-NEXT:   %[[NONNULL:.*]] = icmp ne i64 %[[PTR]], 0
// ARM64-NEXT:   %[[ADJ:.*]] = extractvalue { i64, i64 } %{{.*}}, 1
// ARM64-NEXT:   %[[BIT:.*]] = and i64 %[[ADJ]], 1
// ARM64-NEXT:   %[[ISVIRT:.*]] = icmp ne i64 %[[BIT]], 0
// ARM64-NEXT:   %[[SET:.*]] = or i1 %[[NONNULL]], %[[ISVIRT]]
// ITANIUM:      %[[PTR:.*]] = extractvalue { i64, i64 } %{{.*}}, 0
// ITANIUM-NEXT: %[[SET:.*]] = icmp ne i64 %[[PTR]], 0
// LLVM:         ret i1 %[[SET]]

// Equality: two null pointers are equal whatever their `adj` (apart from the
// virtual bit in the ARM ABI), otherwise the `ptr` and `adj` have to match.
bool same(void (Q::*a)(), void (Q::*b)()) { return a == b; }

// LLVM-LABEL: define {{.*}}i1 @_Z4sameM1QFvvES1_(
// ARM32:        %[[LPTR:.*]] = extractvalue { i32, i32 } %{{.*}}, 0
// ARM32-NEXT:   %[[RPTR:.*]] = extractvalue { i32, i32 } %{{.*}}, 0
// ARM32-NEXT:   %[[PTR_EQ:.*]] = icmp eq i32 %[[LPTR]], %[[RPTR]]
// ARM32-NEXT:   %[[LNULL:.*]] = icmp eq i32 %[[LPTR]], 0
// ARM32-NEXT:   %[[LADJ:.*]] = extractvalue { i32, i32 } %{{.*}}, 1
// ARM32-NEXT:   %[[RADJ:.*]] = extractvalue { i32, i32 } %{{.*}}, 1
// ARM32-NEXT:   %[[ADJ_EQ:.*]] = icmp eq i32 %[[LADJ]], %[[RADJ]]
// ARM32-NEXT:   %[[OR_ADJ:.*]] = or i32 %[[LADJ]], %[[RADJ]]
// ARM32-NEXT:   %[[OR_BIT:.*]] = and i32 %[[OR_ADJ]], 1
// ARM32-NEXT:   %[[NO_VIRT:.*]] = icmp eq i32 %[[OR_BIT]], 0
// ARM64:        %[[LPTR:.*]] = extractvalue { i64, i64 } %{{.*}}, 0
// ARM64-NEXT:   %[[RPTR:.*]] = extractvalue { i64, i64 } %{{.*}}, 0
// ARM64-NEXT:   %[[PTR_EQ:.*]] = icmp eq i64 %[[LPTR]], %[[RPTR]]
// ARM64-NEXT:   %[[LNULL:.*]] = icmp eq i64 %[[LPTR]], 0
// ARM64-NEXT:   %[[LADJ:.*]] = extractvalue { i64, i64 } %{{.*}}, 1
// ARM64-NEXT:   %[[RADJ:.*]] = extractvalue { i64, i64 } %{{.*}}, 1
// ARM64-NEXT:   %[[ADJ_EQ:.*]] = icmp eq i64 %[[LADJ]], %[[RADJ]]
// ARM64-NEXT:   %[[OR_ADJ:.*]] = or i64 %[[LADJ]], %[[RADJ]]
// ARM64-NEXT:   %[[OR_BIT:.*]] = and i64 %[[OR_ADJ]], 1
// ARM64-NEXT:   %[[NO_VIRT:.*]] = icmp eq i64 %[[OR_BIT]], 0
// ARM:          %[[BOTH_NULL:.*]] = and i1 %[[LNULL]], %[[NO_VIRT]]
// ARM-NEXT:     %[[ADJ_OK:.*]] = or i1 %[[BOTH_NULL]], %[[ADJ_EQ]]
// ARM-NEXT:     %[[EQ:.*]] = and i1 %[[PTR_EQ]], %[[ADJ_OK]]
// ITANIUM:      %[[PTR_EQ:.*]] = icmp eq i64 %{{.*}}, %{{.*}}
// ITANIUM:      %[[LNULL:.*]] = icmp eq i64 %{{.*}}, 0
// ITANIUM:      %[[ADJ_EQ:.*]] = icmp eq i64 %{{.*}}, %{{.*}}
// ITANIUM:      %[[ADJ_OK:.*]] = or i1 %[[LNULL]], %[[ADJ_EQ]]
// ITANIUM-NEXT: %[[EQ:.*]] = and i1 %[[PTR_EQ]], %[[ADJ_OK]]
// LLVM:         ret i1 %[[EQ]]

// Converting a pointer to a base's member to a derived's one adds the (shifted,
// on ARM) offset of the base to `adj`.
void (R::*derived)();
void convert(void (Q::*mp)()) { derived = mp; }

// LLVM-LABEL: define {{.*}}void @_Z7convertM1QFvvE(
// ARM32:        %[[ADJ:.*]] = extractvalue { i32, i32 } %{{.*}}, 1
// ARM32-NEXT:   %[[NEW_ADJ:.*]] = add {{(nsw )?}}i32 %[[ADJ]], 16
// ARM32-NEXT:   insertvalue { i32, i32 } %{{.*}}, i32 %[[NEW_ADJ]], 1
// ARM64:        %[[ADJ:.*]] = extractvalue { i64, i64 } %{{.*}}, 1
// ARM64-NEXT:   %[[NEW_ADJ:.*]] = add {{(nsw )?}}i64 %[[ADJ]], 32
// ARM64-NEXT:   insertvalue { i64, i64 } %{{.*}}, i64 %[[NEW_ADJ]], 1
// ITANIUM:      %[[ADJ:.*]] = extractvalue { i64, i64 } %{{.*}}, 1
// ITANIUM-NEXT: %[[NEW_ADJ:.*]] = add {{(nsw )?}}i64 %[[ADJ]], 16
// ITANIUM-NEXT: insertvalue { i64, i64 } %{{.*}}, i64 %[[NEW_ADJ]], 1

// CIR-BEFORE-DAG: cir.global external @virt = #cir.method<vtable_index = 0>
// CIR-BEFORE-DAG: cir.global external @nonvirt = #cir.method<@_ZN1Q1mEv>
// CIR-BEFORE-LABEL: cir.func {{.*}}@_Z4callP1QMS_FvvE(
// CIR-BEFORE:         cir.get_method %{{.*}}, %{{.*}} :
// CIR-BEFORE-LABEL: cir.func {{.*}}@_Z6is_setM1QFvvE(
// CIR-BEFORE:         cir.cast member_ptr_to_bool %{{.*}} :
// CIR-BEFORE-LABEL: cir.func {{.*}}@_Z4sameM1QFvvES1_(
// CIR-BEFORE:         cir.cmp eq %{{.*}}, %{{.*}} : !cir.method<
// The offset of the base is in bytes; the ABI shifts it when lowering.
// CIR-BEFORE-LABEL: cir.func {{.*}}@_Z7convertM1QFvvE(
// CIR-BEFORE-ARM32:   cir.derived_method %{{.*}}[8] :
// CIR-BEFORE-ARM64:   cir.derived_method %{{.*}}[16] :
// CIR-BEFORE-ITANIUM: cir.derived_method %{{.*}}[16] :

// CIR-ARM32-DAG: cir.global external @virt = #cir.const_record<{#cir.int<0> : !s32i, #cir.int<1> : !s32i}>
// CIR-ARM64-DAG: cir.global external @virt = #cir.const_record<{#cir.int<0> : !s64i, #cir.int<1> : !s64i}>
// CIR-ITANIUM-DAG: cir.global external @virt = #cir.const_record<{#cir.int<1> : !s64i, #cir.int<0> : !s64i}>
// CIR-ARM32-DAG: cir.global external @nonvirt = #cir.const_record<{#cir.global_view<@_ZN1Q1mEv> : !s32i, #cir.int<0> : !s32i}>
// CIR-ARM64-DAG: cir.global external @nonvirt = #cir.const_record<{#cir.global_view<@_ZN1Q1mEv> : !s64i, #cir.int<0> : !s64i}>
// CIR-ITANIUM-DAG: cir.global external @nonvirt = #cir.const_record<{#cir.global_view<@_ZN1Q1mEv> : !s64i, #cir.int<0> : !s64i}>

// CIR-LABEL: cir.func {{.*}}@_Z4callP1QMS_FvvE(
// CIR-ARM:           %[[ONE:.*]] = cir.const #cir.int<1> : !s{{32|64}}i
// CIR-ARM-NEXT:      %[[ADJ:.*]] = cir.extract_member %{{.*}}[1]
// CIR-ARM-NEXT:      cir.shift(right, %[[ADJ]] : !s{{32|64}}i, %[[ONE]] : !s{{32|64}}i)
// CIR-ARM:           %[[PTR:.*]] = cir.extract_member %{{.*}}[0]
// CIR-ARM-NEXT:      cir.and %[[ADJ]], %[[ONE]]
// CIR-ARM:           cir.ternary(
// The Apple ARM64 ABI truncates the vtable offset to 32 bits.
// CIR-ARM64:           cir.cast integral %[[PTR]] : !s64i -> !u32i
// CIR-ARM64-NEXT:      cir.cast integral %{{.*}} : !u32i -> !s64i
// CIR-ARM:             cir.vtable.get_virtual_fn_by_offset
// CIR-ITANIUM:       %[[ONE:.*]] = cir.const #cir.int<1> : !s64i
// CIR-ITANIUM:       %[[PTR:.*]] = cir.extract_member %{{.*}}[0]
// CIR-ITANIUM-NEXT:  cir.and %[[PTR]], %[[ONE]]
// CIR-ITANIUM:       cir.sub %[[PTR]], %[[ONE]]
// CIR-ITANIUM:       cir.vtable.get_virtual_fn_by_offset

// CIR-LABEL: cir.func {{.*}}@_Z6is_setM1QFvvE(
// CIR-ARM:           %[[ZERO:.*]] = cir.const #cir.int<0> : !s{{32|64}}i
// CIR-ARM-NEXT:      %[[PTR:.*]] = cir.extract_member %{{.*}}[0]
// CIR-ARM-NEXT:      %[[NONNULL:.*]] = cir.cmp ne %[[PTR]], %[[ZERO]]
// CIR-ARM-NEXT:      %[[ONE:.*]] = cir.const #cir.int<1> : !s{{32|64}}i
// CIR-ARM-NEXT:      %[[ADJ:.*]] = cir.extract_member %{{.*}}[1]
// CIR-ARM-NEXT:      %[[VBIT:.*]] = cir.and %[[ADJ]], %[[ONE]]
// CIR-ARM-NEXT:      %[[ISVIRT:.*]] = cir.cmp ne %[[VBIT]], %[[ZERO]]
// CIR-ARM-NEXT:      cir.or %[[NONNULL]], %[[ISVIRT]]
// CIR-ITANIUM:       %[[ZERO:.*]] = cir.const #cir.int<0> : !s64i
// CIR-ITANIUM-NEXT:  %[[PTR:.*]] = cir.extract_member %{{.*}}[0]
// CIR-ITANIUM-NEXT:  cir.cmp ne %[[PTR]], %[[ZERO]]
// CIR-ITANIUM-NOT:   cir.and

// CIR-LABEL: cir.func {{.*}}@_Z4sameM1QFvvES1_(
// CIR:               %[[LPTR:.*]] = cir.extract_member %{{.*}}[0]
// CIR-NEXT:          %[[RPTR:.*]] = cir.extract_member %{{.*}}[0]
// CIR-NEXT:          %[[PTR_EQ:.*]] = cir.cmp eq %[[LPTR]], %[[RPTR]]
// CIR-NEXT:          %[[LNULL:.*]] = cir.cmp eq %[[LPTR]], %{{.*}}
// CIR-NEXT:          %[[LADJ:.*]] = cir.extract_member %{{.*}}[1]
// CIR-NEXT:          %[[RADJ:.*]] = cir.extract_member %{{.*}}[1]
// CIR-NEXT:          %[[ADJ_EQ:.*]] = cir.cmp eq %[[LADJ]], %[[RADJ]]
// The virtual bit of either `adj` makes the pointers non-null in the ARM ABI.
// CIR-ARM-NEXT:      %[[ONE:.*]] = cir.const #cir.int<1> : !s{{32|64}}i
// CIR-ARM-NEXT:      %[[OR_ADJ:.*]] = cir.or %[[LADJ]], %[[RADJ]]
// CIR-ARM-NEXT:      %[[OR_BIT:.*]] = cir.and %[[OR_ADJ]], %[[ONE]]
// CIR-ARM-NEXT:      %[[NO_VIRT:.*]] = cir.cmp eq %[[OR_BIT]], %{{.*}}
// CIR-ARM-NEXT:      %[[BOTH_NULL:.*]] = cir.and %[[LNULL]], %[[NO_VIRT]]
// CIR-ARM-NEXT:      %[[ADJ_OK:.*]] = cir.or %[[BOTH_NULL]], %[[ADJ_EQ]]
// CIR-ITANIUM-NEXT:  %[[ADJ_OK:.*]] = cir.or %[[LNULL]], %[[ADJ_EQ]]
// CIR-NEXT:          cir.and %[[PTR_EQ]], %[[ADJ_OK]]

// The offset of the base is shifted by the ARM ABI.
// CIR-LABEL: cir.func {{.*}}@_Z7convertM1QFvvE(
// CIR:               %[[ADJ:.*]] = cir.extract_member %{{.*}}[1]
// CIR-ARM32-NEXT:    %[[OFFSET:.*]] = cir.const #cir.int<16> : !s32i
// CIR-ARM64-NEXT:    %[[OFFSET:.*]] = cir.const #cir.int<32> : !s64i
// CIR-ITANIUM-NEXT:  %[[OFFSET:.*]] = cir.const #cir.int<16> : !s64i
// CIR-NEXT:          %[[NEW_ADJ:.*]] = cir.add nsw %[[ADJ]], %[[OFFSET]]
// CIR-NEXT:          cir.insert_member %{{.*}}[1], %[[NEW_ADJ]]
