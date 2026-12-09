// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fwrapv-pointer -fclangir -emit-cir %s -o %t-wrapv.cir
// RUN: FileCheck --check-prefix=WRAPV-CIR --input-file=%t-wrapv.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fwrapv-pointer -fclangir -emit-llvm %s -o %t-wrapv-cir.ll
// RUN: FileCheck --check-prefix=WRAPV-LLVM --input-file=%t-wrapv-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fwrapv-pointer -emit-llvm %s -o %t-wrapv.ll
// RUN: FileCheck --check-prefix=WRAPV-LLVM --input-file=%t-wrapv.ll %s

int subscript_signed(int *p, int i) { return p[i]; }

// CIR-LABEL: cir.func {{.*}} @subscript_signed(
// CIR:         cir.ptr_stride inbounds %{{.*}}, %{{.*}} : (!cir.ptr<!s32i>, !s64i) -> !cir.ptr<!s32i>

// LLVM-LABEL: define dso_local i32 @subscript_signed(
// LLVM:         getelementptr inbounds [4 x i8], ptr %{{.*}}, i64 %{{.*}}

// WRAPV-CIR-LABEL: cir.func {{.*}} @subscript_signed(
// WRAPV-CIR:         cir.ptr_stride %{{.*}}, %{{.*}} : (!cir.ptr<!s32i>, !s64i) -> !cir.ptr<!s32i>

// WRAPV-LLVM-LABEL: define dso_local i32 @subscript_signed(
// WRAPV-LLVM:         getelementptr [4 x i8], ptr %{{.*}}, i64 %{{.*}}

int subscript_unsigned(int *p, unsigned u) { return p[u]; }

// CIR-LABEL: cir.func {{.*}} @subscript_unsigned(
// CIR:         cir.ptr_stride inbounds nuw %{{.*}}, %{{.*}} : (!cir.ptr<!s32i>, !u64i) -> !cir.ptr<!s32i>

// LLVM-LABEL: define dso_local i32 @subscript_unsigned(
// LLVM:         getelementptr inbounds nuw [4 x i8], ptr %{{.*}}, i64 %{{.*}}

// WRAPV-CIR-LABEL: cir.func {{.*}} @subscript_unsigned(
// WRAPV-CIR:         cir.ptr_stride %{{.*}}, %{{.*}} : (!cir.ptr<!s32i>, !u64i) -> !cir.ptr<!s32i>

// WRAPV-LLVM-LABEL: define dso_local i32 @subscript_unsigned(
// WRAPV-LLVM:         getelementptr [4 x i8], ptr %{{.*}}, i64 %{{.*}}

int *add_signed(int *p, int i) { return p + i; }

// CIR-LABEL: cir.func {{.*}} @add_signed(
// CIR:         cir.ptr_stride inbounds %{{.*}}, %{{.*}} : (!cir.ptr<!s32i>, !s32i) -> !cir.ptr<!s32i>

// LLVM-LABEL: define dso_local ptr @add_signed(
// LLVM:         getelementptr inbounds [4 x i8], ptr %{{.*}}, i64 %{{.*}}

// WRAPV-CIR-LABEL: cir.func {{.*}} @add_signed(
// WRAPV-CIR:         cir.ptr_stride %{{.*}}, %{{.*}} : (!cir.ptr<!s32i>, !s32i) -> !cir.ptr<!s32i>

// WRAPV-LLVM-LABEL: define dso_local ptr @add_signed(
// WRAPV-LLVM:         getelementptr [4 x i8], ptr %{{.*}}, i64 %{{.*}}

int *add_unsigned(int *p, unsigned u) { return p + u; }

// CIR-LABEL: cir.func {{.*}} @add_unsigned(
// CIR:         cir.ptr_stride inbounds nuw %{{.*}}, %{{.*}} : (!cir.ptr<!s32i>, !u32i) -> !cir.ptr<!s32i>

// LLVM-LABEL: define dso_local ptr @add_unsigned(
// LLVM:         getelementptr inbounds nuw [4 x i8], ptr %{{.*}}, i64 %{{.*}}

// WRAPV-CIR-LABEL: cir.func {{.*}} @add_unsigned(
// WRAPV-CIR:         cir.ptr_stride %{{.*}}, %{{.*}} : (!cir.ptr<!s32i>, !u32i) -> !cir.ptr<!s32i>

// WRAPV-LLVM-LABEL: define dso_local ptr @add_unsigned(
// WRAPV-LLVM:         getelementptr [4 x i8], ptr %{{.*}}, i64 %{{.*}}

int *sub_unsigned(int *p, unsigned u) { return p - u; }

// CIR-LABEL: cir.func {{.*}} @sub_unsigned(
// CIR:         cir.ptr_stride inbounds %{{.*}}, %{{.*}} : (!cir.ptr<!s32i>, !s64i) -> !cir.ptr<!s32i>

// LLVM-LABEL: define dso_local ptr @sub_unsigned(
// LLVM:         %[[EXT:.*]] = zext i32 %{{.*}} to i64
// LLVM:         %[[NEG:.*]] = sub i64 0, %[[EXT]]
// LLVM:         getelementptr inbounds [4 x i8], ptr %{{.*}}, i64 %[[NEG]]

// WRAPV-CIR-LABEL: cir.func {{.*}} @sub_unsigned(
// WRAPV-CIR:         cir.ptr_stride %{{.*}}, %{{.*}} : (!cir.ptr<!s32i>, !s64i) -> !cir.ptr<!s32i>

// WRAPV-LLVM-LABEL: define dso_local ptr @sub_unsigned(
// WRAPV-LLVM:         getelementptr [4 x i8], ptr %{{.*}}, i64 %{{.*}}

int *add_negated_unsigned(int *p, unsigned u) { return p + (-u); }

// CIR-LABEL: cir.func {{.*}} @add_negated_unsigned(
// CIR:         %[[U:.*]] = cir.load{{.*}} : !cir.ptr<!u32i>, !u32i
// CIR-NEXT:    %[[NEG:.*]] = cir.minus %[[U]] : !u32i
// CIR-NEXT:    cir.ptr_stride inbounds nuw %{{.*}}, %[[NEG]] : (!cir.ptr<!s32i>, !u32i) -> !cir.ptr<!s32i>

// LLVM-LABEL: define dso_local ptr @add_negated_unsigned(
// LLVM:         %[[NEG:.*]] = sub i32 0, %{{.*}}
// LLVM:         %[[EXT:.*]] = zext i32 %[[NEG]] to i64
// LLVM:         getelementptr inbounds nuw [4 x i8], ptr %{{.*}}, i64 %[[EXT]]

typedef int int_as270 __attribute__((address_space(270)));
int_as270 *sub_as270(int_as270 *p, unsigned long u) { return p - u; }

// CIR-LABEL: cir.func {{.*}} @sub_as270(
// CIR:         %[[U:.*]] = cir.load{{.*}} : !cir.ptr<!u64i>, !u64i
// CIR-NEXT:    %[[INDEX:.*]] = cir.cast integral %[[U]] : !u64i -> !s32i
// CIR-NEXT:    %[[NEG:.*]] = cir.minus %[[INDEX]] : !s32i
// CIR-NEXT:    cir.ptr_stride inbounds %{{.*}}, %[[NEG]] : (!cir.ptr<!s32i, target_address_space(270)>, !s32i) -> !cir.ptr<!s32i, target_address_space(270)>

// LLVM-LABEL: define dso_local ptr addrspace(270) @sub_as270(
// LLVM:         %[[U:.*]] = load i64, ptr
// LLVM-NEXT:    %[[INDEX:.*]] = trunc i64 %[[U]] to i32
// LLVM-NEXT:    %[[NEG:.*]] = sub i32 0, %[[INDEX]]
// LLVM:         getelementptr inbounds [4 x i8], ptr addrspace(270) %{{.*}}, i32 %[[NEG]]

int *pre_inc(int *p) { return ++p; }

// CIR-LABEL: cir.func {{.*}} @pre_inc(
// CIR:         cir.ptr_stride inbounds nuw %{{.*}}, %{{.*}} : (!cir.ptr<!s32i>, !s32i) -> !cir.ptr<!s32i>

// LLVM-LABEL: define dso_local ptr @pre_inc(
// LLVM:         getelementptr inbounds nuw i8, ptr %{{.*}}, i{{32|64}} 4

// WRAPV-CIR-LABEL: cir.func {{.*}} @pre_inc(
// WRAPV-CIR:         cir.ptr_stride %{{.*}}, %{{.*}} : (!cir.ptr<!s32i>, !s32i) -> !cir.ptr<!s32i>

// WRAPV-LLVM-LABEL: define dso_local ptr @pre_inc(
// WRAPV-LLVM:         getelementptr i8, ptr %{{.*}}, i{{32|64}} 4

int *pre_dec(int *p) { return --p; }

// CIR-LABEL: cir.func {{.*}} @pre_dec(
// CIR:         cir.ptr_stride inbounds %{{.*}}, %{{.*}} : (!cir.ptr<!s32i>, !s32i) -> !cir.ptr<!s32i>

// LLVM-LABEL: define dso_local ptr @pre_dec(
// LLVM:         getelementptr inbounds i8, ptr %{{.*}}, i{{32|64}} -4

// WRAPV-CIR-LABEL: cir.func {{.*}} @pre_dec(
// WRAPV-CIR:         cir.ptr_stride %{{.*}}, %{{.*}} : (!cir.ptr<!s32i>, !s32i) -> !cir.ptr<!s32i>

// WRAPV-LLVM-LABEL: define dso_local ptr @pre_dec(
// WRAPV-LLVM:         getelementptr i8, ptr %{{.*}}, i{{32|64}} -4

void *void_add(void *p, unsigned long n) { return p + n; }

// CIR-LABEL: cir.func {{.*}} @void_add(
// CIR:         cir.ptr_stride inbounds nuw %{{.*}}, %{{.*}} : (!cir.ptr<!void>, !u64i) -> !cir.ptr<!void>

// LLVM-LABEL: define dso_local ptr @void_add(
// LLVM:         getelementptr inbounds nuw i8, ptr %{{.*}}, i64 %{{.*}}

// WRAPV-CIR-LABEL: cir.func {{.*}} @void_add(
// WRAPV-CIR:         cir.ptr_stride %{{.*}}, %{{.*}} : (!cir.ptr<!void>, !u64i) -> !cir.ptr<!void>

// WRAPV-LLVM-LABEL: define dso_local ptr @void_add(
// WRAPV-LLVM:         getelementptr i8, ptr %{{.*}}, i64 %{{.*}}

int *vla_add(int n, int (*p)[n], int i) { return *(p + i); }

// CIR-LABEL: cir.func {{.*}} @vla_add(
// CIR:         cir.ptr_stride inbounds %{{.*}}, %{{.*}} : (!cir.ptr<!s32i>, !u64i) -> !cir.ptr<!s32i>

// LLVM-LABEL: define dso_local ptr @vla_add(
// LLVM:         getelementptr inbounds [4 x i8], ptr %{{.*}}, i64 %{{.*}}

// WRAPV-CIR-LABEL: cir.func {{.*}} @vla_add(
// WRAPV-CIR:         cir.ptr_stride %{{.*}}, %{{.*}} : (!cir.ptr<!s32i>, !u64i) -> !cir.ptr<!s32i>

// WRAPV-LLVM-LABEL: define dso_local ptr @vla_add(
// WRAPV-LLVM:         getelementptr [4 x i8], ptr %{{.*}}, i64 %{{.*}}
