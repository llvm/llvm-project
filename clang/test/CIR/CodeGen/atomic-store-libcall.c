// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM

struct Big {
  int x[6];
};

struct __attribute__((packed)) Packed {
  char c;
  _Atomic(int) i;
};

void store_aggregate(_Atomic(struct Big) *dest, struct Big *val) {
  // CIR-LABEL: @store_aggregate
  // LLVM-LABEL: @store_aggregate

  *dest = *val;
  // CIR:     %[[VALUE:.+]] = cir.alloca "agg.tmp.ensured" align(4) : !cir.ptr<!rec_Big>
  // CIR:     %[[DEST:.+]] = cir.load {{.*}} : !cir.ptr<!cir.ptr<!rec_Big>>, !cir.ptr<!rec_Big>
  // CIR:     cir.copy %{{.+}} to %[[VALUE]]
  // CIR-DAG: %[[SIZE:.+]] = cir.const #cir.int<24> : !u64i
  // CIR-DAG: %[[DEST_VOIDPTR:.+]] = cir.cast bitcast %[[DEST]] : !cir.ptr<!rec_Big> -> !cir.ptr<!void>
  // CIR-DAG: %[[VALUE_VOIDPTR:.+]] = cir.cast bitcast %[[VALUE]] : !cir.ptr<!rec_Big> -> !cir.ptr<!void>
  // CIR-DAG: %[[ORDER:.+]] = cir.const #cir.int<5> : !s32i
  // CIR:     cir.call @__atomic_store(%[[SIZE]], %[[DEST_VOIDPTR]], %[[VALUE_VOIDPTR]], %[[ORDER]]) : (!u64i {llvm.noundef}, !cir.ptr<!void> {llvm.noundef}, !cir.ptr<!void> {llvm.noundef}, !s32i {llvm.noundef}) -> ()

  // LLVM:      %[[VALUE:.+]] = alloca %struct.Big
  // LLVM:      %[[DEST:.+]] = load ptr, ptr %{{.+}}, align 8
  // LLVM:      call void @llvm.memcpy.p0.p0.i64(ptr {{.*}}%[[VALUE]], ptr {{.*}}, i64 24, i1 false)
  // LLVM-NEXT: call void @__atomic_store(i64 noundef 24, ptr noundef %[[DEST]], ptr noundef %[[VALUE]], i32 noundef 5)
}

void store_underaligned_int(struct Packed *dest, int val) {
  // CIR-LABEL: @store_underaligned_int
  // LLVM-LABEL: @store_underaligned_int

  dest->i = val;
  // CIR:     %[[TEMP:.+]] = cir.alloca "atomic-temp" align(4) : !cir.ptr<!s32i>
  // CIR:     %[[DEST:.+]] = cir.get_member %{{.+}}[1] {name = "i"} : !cir.ptr<!rec_Packed> -> !cir.ptr<!s32i>
  // CIR:     cir.store {{.*}}%{{.+}}, %[[TEMP]] : !s32i, !cir.ptr<!s32i>
  // CIR-DAG: %[[SIZE:.+]] = cir.const #cir.int<4> : !u64i
  // CIR-DAG: %[[DEST_VOIDPTR:.+]] = cir.cast bitcast %[[DEST]] : !cir.ptr<!s32i> -> !cir.ptr<!void>
  // CIR-DAG: %[[TEMP_VOIDPTR:.+]] = cir.cast bitcast %[[TEMP]] : !cir.ptr<!s32i> -> !cir.ptr<!void>
  // CIR-DAG: %[[ORDER:.+]] = cir.const #cir.int<5> : !s32i
  // CIR:     cir.call @__atomic_store(%[[SIZE]], %[[DEST_VOIDPTR]], %[[TEMP_VOIDPTR]], %[[ORDER]])

  // LLVM:      %{{.+}} = alloca i32, align 4
  // LLVM-NEXT: %[[TEMP:.+]] = alloca i32, align 4
  // LLVM:      %[[DEST:.+]] = getelementptr inbounds nuw i8, ptr %{{.+}}, i64 1
  // LLVM-NEXT: store i32 %{{.+}}, ptr %[[TEMP]], align 4
  // LLVM-NEXT: call void @__atomic_store(i64 noundef 4, ptr noundef %[[DEST]], ptr noundef %[[TEMP]], i32 noundef 5)
}
