// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -emit-cir \
// RUN:   -fclangir %s -o - | FileCheck %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=45 \
// RUN:   -emit-cir -fclangir %s -o - | FileCheck %s --check-prefix=CIR45
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fclangir -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefixes=LLVM,LLVM-CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefixes=LLVM,LLVM-OGCG

void during(int);

void for_static() {
#pragma omp for schedule(static)
  for (int i = 0; i < 10; i++)
    during(i);
}

// CIR-LABEL: cir.func{{.*}}@for_static()
// CIR:         omp.wsloop schedule(static) private(

// LLVM-LABEL: define{{.*}} void @for_static()
// LLVM:         call void @__kmpc_for_static_init_4{{u?}}(ptr {{.*}}, i32 34,

void for_static_chunk() {
#pragma omp for schedule(static, 4)
  for (int i = 0; i < 10; i++)
    during(i);
}

// CIR-LABEL: cir.func{{.*}}@for_static_chunk()
// CIR:         %[[CHUNK:.*]] = cir.const #cir.int<4> : !s32i
// CIR-NEXT:    %[[CHUNK_I32:.*]] = cir.builtin_int_cast %[[CHUNK]] : !s32i -> i32
// CIR:         omp.wsloop schedule(static = %[[CHUNK_I32]] : i32) private(

// LLVM-LABEL: define{{.*}} void @for_static_chunk()
// LLVM:         call void @__kmpc_for_static_init_4{{u?}}(ptr {{.*}}, i32 33, {{.*}}, i32 1, i32 4)

void for_dynamic() {
#pragma omp for schedule(dynamic)
  for (int i = 0; i < 10; i++)
    during(i);
}

// CIR-LABEL: cir.func{{.*}}@for_dynamic()
// CIR:         omp.wsloop schedule(dynamic) private(

// Before OpenMP 5.0, dynamic is monotonic.
// CIR45-LABEL: cir.func{{.*}}@for_dynamic()
// CIR45:         omp.wsloop schedule(dynamic, monotonic) private(

// Without a modifier, dynamic is nonmonotonic (1 << 30 | 35).
// LLVM-LABEL: define{{.*}} void @for_dynamic()
// LLVM:         call void @__kmpc_dispatch_init_4{{u?}}(ptr {{.*}}, i32 1073741859, {{.*}}, i32 1, i32 1)

void for_modifiers() {
#pragma omp for schedule(monotonic: guided)
  for (int i = 0; i < 10; i++)
    during(i);
#pragma omp for schedule(nonmonotonic: dynamic)
  for (int i = 0; i < 10; i++)
    during(i);
#pragma omp for schedule(simd: runtime)
  for (int i = 0; i < 10; i++)
    during(i);
#pragma omp for schedule(auto)
  for (int i = 0; i < 10; i++)
    during(i);
}

// CIR-LABEL: cir.func{{.*}}@for_modifiers()
// CIR:         omp.wsloop schedule(guided, monotonic) private(
// CIR:         omp.wsloop schedule(dynamic, nonmonotonic) private(
// CIR:         omp.wsloop schedule(runtime, simd) private(
// CIR:         omp.wsloop schedule(auto) private(

// LLVM-LABEL: define{{.*}} void @for_modifiers()
// LLVM:         call void @__kmpc_dispatch_init_4{{u?}}(ptr {{.*}}, i32 536870948,
// LLVM:         call void @__kmpc_dispatch_init_4{{u?}}(ptr {{.*}}, i32 1073741859,
// LLVM-CIR:     call void @__kmpc_dispatch_init_4u(ptr {{.*}}, i32 1073741871,
// LLVM-OGCG:    call void @__kmpc_dispatch_init_4(ptr {{.*}}, i32 1073741861,
// LLVM:         call void @__kmpc_dispatch_init_4{{u?}}(ptr {{.*}}, i32 1073741862,

// The chunk of a combined construct is captured inside the parallel region.
void parallel_for_chunk_var(int n) {
#pragma omp parallel for schedule(guided, n)
  for (int i = 0; i < 10; i++)
    during(i);
}

// CIR-LABEL: cir.func{{.*}}@parallel_for_chunk_var(
// CIR:         %[[N:.*]] = cir.alloca "n"
// CIR:         omp.parallel {
// CIR:           %[[CAPTURE:.*]] = cir.alloca ".capture_expr."
// CIR:           %[[N_VAL:.*]] = cir.load align(4) %[[N]]
// CIR-NEXT:      cir.store align(4) %[[N_VAL]], %[[CAPTURE]]
// CIR-NEXT:      %[[CHUNK:.*]] = cir.load align(4) %[[CAPTURE]]
// CIR-NEXT:      %[[CHUNK_I32:.*]] = cir.builtin_int_cast %[[CHUNK]] : !s32i -> i32
// CIR:           omp.wsloop schedule(guided = %[[CHUNK_I32]] : i32) private(

// LLVM-LABEL: define{{.*}} void @parallel_for_chunk_var(
// LLVM:         call void @__kmpc_dispatch_init_4{{u?}}(ptr {{.*}}, i32 1073741860, {{.*}}, i32 1, i32 %{{.*}})

// The chunk is converted to the iteration variable type, zero-extending an
// unsigned chunk.
void for_chunk_conversion(unsigned char c) {
#pragma omp for schedule(dynamic, c)
  for (long i = 0; i < 1000; i++)
    during(i);
}

// CIR-LABEL: cir.func{{.*}}@for_chunk_conversion(
// CIR:         %[[C:.*]] = cir.load align(1) %{{.*}} : !cir.ptr<!u8i>, !u8i
// CIR-NEXT:    %[[C_IV:.*]] = cir.cast integral %[[C]] : !u8i -> !s64i
// CIR-NEXT:    %[[CHUNK:.*]] = cir.builtin_int_cast %[[C_IV]] : !s64i -> i64
// CIR:         omp.wsloop schedule(dynamic = %[[CHUNK]] : i64) private(

// LLVM-LABEL: define{{.*}} void @for_chunk_conversion(
// LLVM:         %[[CHUNK:.*]] = zext i8 %{{.*}} to i64
// LLVM:         call void @__kmpc_dispatch_init_8{{u?}}(ptr {{.*}}, i32 1073741859, {{.*}}, i64 1, i64 %[[CHUNK]])
