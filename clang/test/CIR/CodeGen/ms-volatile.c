// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -target-feature +cx16 -fms-volatile -DTEST_PADDED_VECTOR -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR %s < %t.cir
// RUN: cir-opt %t.cir -o /dev/null
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -target-feature +cx16 -fms-volatile -emit-llvm %s -o %t.ogcg.ll
// RUN: FileCheck --check-prefix=OGCG %s < %t.ogcg.ll
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -target-feature +cx16 -fclangir -emit-cir %s -o %t.no-ms-vol.cir
// RUN: FileCheck --check-prefix=CIR-NO-MS-VOL %s < %t.no-ms-vol.cir
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -target-feature +cx16 -fms-volatile -DTEST_AGGREGATE -DTEST_PADDED_VECTOR -fclangir -emit-llvm %s -o %t.cir.ll
// RUN: FileCheck --check-prefixes=LLVM,LLVM-AGG %s < %t.cir.ll
// RUN: %clang_cc1 -triple i686-pc-windows-msvc -fms-volatile -fclangir -emit-cir %s -o %t.i686.cir
// RUN: FileCheck --check-prefix=CIR-I686 %s < %t.i686.cir
// RUN: cir-opt %t.i686.cir -o /dev/null
// RUN: %clang_cc1 -triple i686-pc-windows-msvc -fms-volatile -emit-llvm %s -o %t.i686.ogcg.ll
// RUN: FileCheck --check-prefix=OGCG-I686 %s < %t.i686.ogcg.ll
// RUN: %clang_cc1 -triple i686-pc-windows-msvc -DTEST_EXPLICIT_ATOMIC_BOOL -fclangir -emit-cir %s -o %t.c11-atomic.cir
// RUN: FileCheck --check-prefix=CIR-C11-ATOMIC %s < %t.c11-atomic.cir
// RUN: cir-opt %t.c11-atomic.cir -o /dev/null
// RUN: %clang_cc1 -triple i686-pc-windows-msvc -DTEST_EXPLICIT_ATOMIC_BOOL -fclangir -emit-llvm %s -o %t.c11-atomic.cir.ll
// RUN: FileCheck --check-prefix=LLVM-C11-ATOMIC %s < %t.c11-atomic.cir.ll
// RUN: %clang_cc1 -triple i686-pc-windows-msvc -DTEST_EXPLICIT_ATOMIC_BOOL -emit-llvm %s -o %t.c11-atomic.ogcg.ll
// RUN: FileCheck --check-prefix=OGCG-C11-ATOMIC %s < %t.c11-atomic.ogcg.ll

typedef volatile int __attribute__((aligned(1))) unaligned_vint;
typedef _Complex float __attribute__((aligned(8))) aligned_cf;
typedef int v2i32 __attribute__((vector_size(8)));
typedef _Bool b4 __attribute__((ext_vector_type(4)));

int load_i32(volatile int *p) {
  return *p;
}

// CIR-LABEL: cir.func {{.*}} @load_i32
// CIR:   cir.load volatile align(4) atomic(acquire)
// CIR-I686-LABEL: cir.func {{.*}} @load_i32
// CIR-I686:   cir.load volatile align(4) atomic(acquire)
// CIR-NO-MS-VOL-LABEL: cir.func {{.*}} @load_i32
// CIR-NO-MS-VOL:   cir.load volatile align(4) %{{.*}} : !cir.ptr<!s32i>, !s32i
// LLVM-LABEL: define dso_local i32 @load_i32
// LLVM:   load atomic volatile i32, ptr %{{.*}} acquire, align 4
// OGCG-LABEL: define dso_local i32 @load_i32
// OGCG:   load atomic volatile i32, ptr %{{.*}} acquire, align 4
// OGCG-I686-LABEL: define dso_local i32 @load_i32
// OGCG-I686:   load atomic volatile i32, ptr %{{.*}} acquire, align 4

void store_i32(volatile int *p, int v) {
  *p = v;
}

// CIR-LABEL: cir.func {{.*}} @store_i32
// CIR:   cir.store volatile align(4) atomic(release)
// CIR-I686-LABEL: cir.func {{.*}} @store_i32
// CIR-I686:   cir.store volatile align(4) atomic(release)
// CIR-NO-MS-VOL-LABEL: cir.func {{.*}} @store_i32
// CIR-NO-MS-VOL:   cir.store volatile align(4) %{{.*}}, %{{.*}} : !s32i, !cir.ptr<!s32i>
// LLVM-LABEL: define dso_local void @store_i32
// LLVM:   store atomic volatile i32 %{{.*}}, ptr %{{.*}} release, align 4
// OGCG-LABEL: define dso_local void @store_i32
// OGCG:   store atomic volatile i32 %{{.*}}, ptr %{{.*}} release, align 4
// OGCG-I686-LABEL: define dso_local void @store_i32
// OGCG-I686:   store atomic volatile i32 %{{.*}}, ptr %{{.*}} release, align 4

_Bool load_bool(volatile _Bool *p) {
  return *p;
}

// CIR-LABEL: cir.func {{.*}} @load_bool
// CIR:   cir.cast bitcast %{{.*}} : !cir.ptr<!cir.bool> -> !cir.ptr<!u8i>
// CIR:   cir.load volatile align(1) atomic(acquire) %{{.*}} : !cir.ptr<!u8i>, !u8i
// CIR:   cir.cast int_to_bool %{{.*}} : !u8i -> !cir.bool
// CIR-I686-LABEL: cir.func {{.*}} @load_bool
// CIR-I686:   cir.cast bitcast %{{.*}} : !cir.ptr<!cir.bool> -> !cir.ptr<!u8i>
// CIR-I686:   cir.load volatile align(1) atomic(acquire) %{{.*}} : !cir.ptr<!u8i>, !u8i
// CIR-I686:   cir.cast int_to_bool %{{.*}} : !u8i -> !cir.bool
// CIR-NO-MS-VOL-LABEL: cir.func {{.*}} @load_bool
// CIR-NO-MS-VOL:   cir.load volatile align(1) %{{.*}} : !cir.ptr<!cir.bool>, !cir.bool
// LLVM-LABEL: define dso_local zeroext i1 @load_bool
// LLVM:   %[[VAL:.*]] = load atomic volatile i8, ptr %{{.*}} acquire, align 1
// LLVM:   icmp ne i8 %[[VAL]], 0
// OGCG-LABEL: define dso_local zeroext i1 @load_bool
// OGCG:   %[[VAL:.*]] = load atomic volatile i8, ptr %{{.*}} acquire, align 1
// OGCG:   icmp ne i8 %[[VAL]], 0
// OGCG-I686-LABEL: define dso_local zeroext i1 @load_bool
// OGCG-I686:   %[[VAL:.*]] = load atomic volatile i8, ptr %{{.*}} acquire, align 1
// OGCG-I686:   icmp ne i8 %[[VAL]], 0

void store_bool(volatile _Bool *p, _Bool v) {
  *p = v;
}

// CIR-LABEL: cir.func {{.*}} @store_bool
// CIR:   cir.cast bool_to_int %{{.*}} : !cir.bool -> !u8i
// CIR:   cir.cast bitcast %{{.*}} : !cir.ptr<!cir.bool> -> !cir.ptr<!u8i>
// CIR:   cir.store volatile align(1) atomic(release) %{{.*}}, %{{.*}} : !u8i, !cir.ptr<!u8i>
// CIR-I686-LABEL: cir.func {{.*}} @store_bool
// CIR-I686:   cir.cast bool_to_int %{{.*}} : !cir.bool -> !u8i
// CIR-I686:   cir.cast bitcast %{{.*}} : !cir.ptr<!cir.bool> -> !cir.ptr<!u8i>
// CIR-I686:   cir.store volatile align(1) atomic(release) %{{.*}}, %{{.*}} : !u8i, !cir.ptr<!u8i>
// CIR-NO-MS-VOL-LABEL: cir.func {{.*}} @store_bool
// CIR-NO-MS-VOL:   cir.store volatile align(1) %{{.*}}, %{{.*}} : !cir.bool, !cir.ptr<!cir.bool>
// LLVM-LABEL: define dso_local void @store_bool
// LLVM:   store atomic volatile i8 %{{.*}}, ptr %{{.*}} release, align 1
// OGCG-LABEL: define dso_local void @store_bool
// OGCG:   store atomic volatile i8 %{{.*}}, ptr %{{.*}} release, align 1
// OGCG-I686-LABEL: define dso_local void @store_bool
// OGCG-I686:   store atomic volatile i8 %{{.*}}, ptr %{{.*}} release, align 1

v2i32 load_vec(volatile v2i32 *p) {
  return *p;
}

// CIR-LABEL: cir.func {{.*}} @load_vec
// CIR:   cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !s32i>> -> !cir.ptr<!u64i>
// CIR:   cir.load volatile align(8) atomic(acquire) %{{.*}} : !cir.ptr<!u64i>, !u64i
// CIR:   cir.cast bitcast %{{.*}} : !u64i -> !cir.vector<2 x !s32i>
// CIR-I686-LABEL: cir.func {{.*}} @load_vec
// CIR-I686:   cir.load volatile align(8) %{{.*}} : !cir.ptr<!cir.vector<2 x !s32i>>, !cir.vector<2 x !s32i>
// CIR-NO-MS-VOL-LABEL: cir.func {{.*}} @load_vec
// CIR-NO-MS-VOL:   cir.load volatile align(8) %{{.*}} : !cir.ptr<!cir.vector<2 x !s32i>>, !cir.vector<2 x !s32i>
// LLVM-LABEL: define dso_local double @load_vec
// LLVM:   %[[VAL:.*]] = load atomic volatile i64, ptr %{{.*}} acquire, align 8
// LLVM:   bitcast i64 %[[VAL]] to <2 x i32>
// OGCG-LABEL: define dso_local <2 x i32> @load_vec
// OGCG:   %[[VAL:.*]] = load atomic volatile i64, ptr %{{.*}} acquire, align 8
// OGCG:   bitcast i64 %[[VAL]] to <2 x i32>
// OGCG-I686-LABEL: define dso_local <2 x i32> @load_vec
// OGCG-I686:   load volatile <2 x i32>, ptr %{{.*}}, align 8

#ifdef TEST_PADDED_VECTOR
typedef unsigned char v5u8 __attribute__((ext_vector_type(5)));

void load_padded_vec(v5u8 *dst, volatile v5u8 *src) {
  *dst = *src;
}

// CIR-LABEL: cir.func {{.*}} @load_padded_vec
// CIR:   %[[TEMP:.*]] = cir.alloca "atomic-temp" align(8) : !cir.ptr<!cir.vector<5 x !u8i>>
// CIR:   cir.load volatile align(8) atomic(acquire) %{{.*}} : !cir.ptr<!u64i>, !u64i
// CIR:   cir.load align(8) %[[TEMP]] : !cir.ptr<!cir.vector<5 x !u8i>>, !cir.vector<5 x !u8i>
// LLVM-LABEL: define dso_local void @load_padded_vec
// LLVM:      %[[TEMP:.*]] = alloca <5 x i8>, align 8
// LLVM:      %[[VAL:.*]] = load atomic volatile i64, ptr %{{.*}} acquire, align 8
// LLVM-NEXT: store i64 %[[VAL]], ptr %[[TEMP]], align 8
// LLVM-NEXT: load <5 x i8>, ptr %[[TEMP]], align 8
#endif

void store_vec(volatile v2i32 *p, v2i32 v) {
  *p = v;
}

// CIR-LABEL: cir.func {{.*}} @store_vec
// CIR:   cir.cast bitcast %{{.*}} : !cir.vector<2 x !s32i> -> !u64i
// CIR:   cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !s32i>> -> !cir.ptr<!u64i>
// CIR:   cir.store volatile align(8) atomic(release) %{{.*}}, %{{.*}} : !u64i, !cir.ptr<!u64i>
// CIR-I686-LABEL: cir.func {{.*}} @store_vec
// CIR-I686:   cir.store volatile align(8) %{{.*}}, %{{.*}} : !cir.vector<2 x !s32i>, !cir.ptr<!cir.vector<2 x !s32i>>
// CIR-NO-MS-VOL-LABEL: cir.func {{.*}} @store_vec
// CIR-NO-MS-VOL:   cir.store volatile align(8) %{{.*}}, %{{.*}} : !cir.vector<2 x !s32i>, !cir.ptr<!cir.vector<2 x !s32i>>
// LLVM-LABEL: define dso_local void @store_vec
// LLVM:   %[[VAL:.*]] = bitcast <2 x i32> %{{.*}} to i64
// LLVM:   store atomic volatile i64 %[[VAL]], ptr %{{.*}} release, align 8
// OGCG-LABEL: define dso_local void @store_vec
// OGCG:   %[[VAL:.*]] = bitcast <2 x i32> %{{.*}} to i64
// OGCG:   store atomic volatile i64 %[[VAL]], ptr %{{.*}} release, align 8
// OGCG-I686-LABEL: define dso_local void @store_vec
// OGCG-I686:   store volatile <2 x i32> %{{.*}}, ptr %{{.*}}, align 8

long long load_i64(volatile long long *p) {
  return *p;
}

// CIR-LABEL: cir.func {{.*}} @load_i64
// CIR:   cir.load volatile align(8) atomic(acquire)
// CIR-I686-LABEL: cir.func {{.*}} @load_i64
// CIR-I686:   cir.load volatile align(8) %{{.*}} : !cir.ptr<!s64i>, !s64i
// LLVM-LABEL: define dso_local i64 @load_i64
// LLVM:   load atomic volatile i64, ptr %{{.*}} acquire, align 8
// OGCG-LABEL: define dso_local i64 @load_i64
// OGCG:   load atomic volatile i64, ptr %{{.*}} acquire, align 8
// OGCG-I686-LABEL: define dso_local i64 @load_i64
// OGCG-I686:   load volatile i64, ptr %{{.*}}, align 8

void store_i64(volatile long long *p, long long v) {
  *p = v;
}

// CIR-LABEL: cir.func {{.*}} @store_i64
// CIR:   cir.store volatile align(8) atomic(release)
// CIR-I686-LABEL: cir.func {{.*}} @store_i64
// CIR-I686:   cir.store volatile align(8) %{{.*}}, %{{.*}} : !s64i, !cir.ptr<!s64i>
// LLVM-LABEL: define dso_local void @store_i64
// LLVM:   store atomic volatile i64 %{{.*}}, ptr %{{.*}} release, align 8
// OGCG-LABEL: define dso_local void @store_i64
// OGCG:   store atomic volatile i64 %{{.*}}, ptr %{{.*}} release, align 8
// OGCG-I686-LABEL: define dso_local void @store_i64
// OGCG-I686:   store volatile i64 %{{.*}}, ptr %{{.*}}, align 8

double load_f64(volatile double *p) {
  return *p;
}

// CIR-LABEL: cir.func {{.*}} @load_f64
// CIR:   cir.load volatile align(8) atomic(acquire)
// CIR-I686-LABEL: cir.func {{.*}} @load_f64
// CIR-I686:   cir.load volatile align(8) %{{.*}} : !cir.ptr<!cir.double>, !cir.double
// LLVM-LABEL: define dso_local double @load_f64
// LLVM:   load atomic volatile double, ptr %{{.*}} acquire, align 8
// OGCG-LABEL: define dso_local double @load_f64
// OGCG:   load atomic volatile double, ptr %{{.*}} acquire, align 8
// OGCG-I686-LABEL: define dso_local double @load_f64
// OGCG-I686:   load volatile double, ptr %{{.*}}, align 8

void store_f64(volatile double *p, double v) {
  *p = v;
}

// CIR-LABEL: cir.func {{.*}} @store_f64
// CIR:   cir.store volatile align(8) atomic(release)
// CIR-I686-LABEL: cir.func {{.*}} @store_f64
// CIR-I686:   cir.store volatile align(8) %{{.*}}, %{{.*}} : !cir.double, !cir.ptr<!cir.double>
// LLVM-LABEL: define dso_local void @store_f64
// LLVM:   store atomic volatile double %{{.*}}, ptr %{{.*}} release, align 8
// OGCG-LABEL: define dso_local void @store_f64
// OGCG:   store atomic volatile double %{{.*}}, ptr %{{.*}} release, align 8
// OGCG-I686-LABEL: define dso_local void @store_f64
// OGCG-I686:   store volatile double %{{.*}}, ptr %{{.*}}, align 8

int load_nonvolatile(int *p) {
  return *p;
}

// CIR-LABEL: cir.func {{.*}} @load_nonvolatile
// CIR:   cir.load align(4) %{{.*}} : !cir.ptr<!s32i>, !s32i
// CIR-I686-LABEL: cir.func {{.*}} @load_nonvolatile
// CIR-I686:   cir.load align(4) %{{.*}} : !cir.ptr<!s32i>, !s32i
// LLVM-LABEL: define dso_local i32 @load_nonvolatile
// LLVM:   load i32, ptr %{{.*}}, align 4
// OGCG-LABEL: define dso_local i32 @load_nonvolatile
// OGCG:   load i32, ptr %{{.*}}, align 4
// OGCG-I686-LABEL: define dso_local i32 @load_nonvolatile
// OGCG-I686:   load i32, ptr %{{.*}}, align 4

void store_nonvolatile(int *p, int v) {
  *p = v;
}

// CIR-LABEL: cir.func {{.*}} @store_nonvolatile
// CIR:   cir.store align(4) %{{.*}}, %{{.*}} : !s32i, !cir.ptr<!s32i>
// CIR-I686-LABEL: cir.func {{.*}} @store_nonvolatile
// CIR-I686:   cir.store align(4) %{{.*}}, %{{.*}} : !s32i, !cir.ptr<!s32i>
// LLVM-LABEL: define dso_local void @store_nonvolatile
// LLVM:   store i32 %{{.*}}, ptr %{{.*}}, align 4
// OGCG-LABEL: define dso_local void @store_nonvolatile
// OGCG:   store i32 %{{.*}}, ptr %{{.*}}, align 4
// OGCG-I686-LABEL: define dso_local void @store_nonvolatile
// OGCG-I686:   store i32 %{{.*}}, ptr %{{.*}}, align 4

int load_unaligned(unaligned_vint *p) {
  return *p;
}

// CIR-LABEL: cir.func {{.*}} @load_unaligned
// CIR:   cir.load volatile align(1) %{{.*}} : !cir.ptr<!s32i>, !s32i
// CIR-I686-LABEL: cir.func {{.*}} @load_unaligned
// CIR-I686:   cir.load volatile align(1) %{{.*}} : !cir.ptr<!s32i>, !s32i
// LLVM-LABEL: define dso_local i32 @load_unaligned
// LLVM:   load volatile i32, ptr %{{.*}}, align 1
// OGCG-LABEL: define dso_local i32 @load_unaligned
// OGCG:   load volatile i32, ptr %{{.*}}, align 1
// OGCG-I686-LABEL: define dso_local i32 @load_unaligned
// OGCG-I686:   load volatile i32, ptr %{{.*}}, align 1

void store_unaligned(unaligned_vint *p, int v) {
  *p = v;
}

// CIR-LABEL: cir.func {{.*}} @store_unaligned
// CIR:   cir.store volatile align(1) %{{.*}}, %{{.*}} : !s32i, !cir.ptr<!s32i>
// CIR-I686-LABEL: cir.func {{.*}} @store_unaligned
// CIR-I686:   cir.store volatile align(1) %{{.*}}, %{{.*}} : !s32i, !cir.ptr<!s32i>
// LLVM-LABEL: define dso_local void @store_unaligned
// LLVM:   store volatile i32 %{{.*}}, ptr %{{.*}}, align 1
// OGCG-LABEL: define dso_local void @store_unaligned
// OGCG:   store volatile i32 %{{.*}}, ptr %{{.*}}, align 1
// OGCG-I686-LABEL: define dso_local void @store_unaligned
// OGCG-I686:   store volatile i32 %{{.*}}, ptr %{{.*}}, align 1

#ifdef __SIZEOF_INT128__
__int128 load_i128(volatile __int128 *p) {
  return *p;
}

// CIR-LABEL: cir.func {{.*}} @load_i128
// CIR:   cir.load volatile align(16) %{{.*}} : !cir.ptr<!s128i>, !s128i
// LLVM-LABEL: define dso_local i128 @load_i128
// LLVM:   load volatile i128, ptr %{{.*}}, align 16
// OGCG-LABEL: define dso_local <2 x i64> @load_i128
// OGCG:   load volatile i128, ptr %{{.*}}, align 16

void store_i128(volatile __int128 *p, __int128 v) {
  *p = v;
}

// CIR-LABEL: cir.func {{.*}} @store_i128
// CIR:   cir.store volatile align(16) %{{.*}}, %{{.*}} : !s128i, !cir.ptr<!s128i>
// LLVM-LABEL: define dso_local void @store_i128
// LLVM:   store volatile i128 %{{.*}}, ptr %{{.*}}, align 16
// OGCG-LABEL: define dso_local void @store_i128
// OGCG:   store volatile i128 %{{.*}}, ptr %{{.*}}, align 16
#endif

void store_complex_aligned(volatile aligned_cf *p, aligned_cf *q) {
  *p = *q;
}

// CIR-LABEL: cir.func {{.*}} @store_complex_aligned
// CIR:       %[[TEMP:.*]] = cir.alloca "atomic-temp" align(8) : !cir.ptr<!cir.complex<!cir.float>>
// CIR:       cir.store volatile align(8) %{{.*}}, %[[TEMP]] : !cir.complex<!cir.float>, !cir.ptr<!cir.complex<!cir.float>>
// CIR-NOT:   cir.store volatile
// CIR:       cir.store volatile align(8) atomic(release) %{{.*}}, %{{.*}} : !u64i, !cir.ptr<!u64i>
// CIR-NOT:   cir.store volatile
// CIR-I686-LABEL: cir.func {{.*}} @store_complex_aligned
// CIR-I686:   cir.store volatile align(8) %{{.*}}, %{{.*}} : !cir.complex<!cir.float>, !cir.ptr<!cir.complex<!cir.float>>
// LLVM-LABEL: define dso_local void @store_complex_aligned
// LLVM:       %[[TEMP:.*]] = alloca { float, float }, align 8
// LLVM:       store volatile { float, float } %{{.*}}, ptr %[[TEMP]], align 8
// LLVM-NOT:   store volatile
// LLVM:       store atomic volatile i64 %{{.*}}, ptr %{{.*}} release, align 8
// LLVM-NOT:   store volatile
// OGCG-LABEL: define dso_local void @store_complex_aligned
// OGCG:   store volatile float %{{.*}}, ptr %atomic-temp.realp, align 8
// OGCG:   store volatile float %{{.*}}, ptr %atomic-temp.imagp, align 4
// OGCG:   store atomic volatile i64 %{{.*}}, ptr %{{.*}} release, align 8
// OGCG-I686-LABEL: define dso_local void @store_complex_aligned
// OGCG-I686:   store volatile float %{{.*}}, ptr %{{.*}}, align 8

void copy_packed_bool_vec(volatile b4 *dst, volatile b4 *src) {
  *dst = *src;
}

// CIR-LABEL: cir.func {{.*}} @copy_packed_bool_vec
// CIR-NOT:   cir.load volatile {{.*}}atomic
// CIR:       cir.load volatile align(1) %{{.*}} : !cir.ptr<!cir.vector<4 x !cir.bool>>, !cir.vector<4 x !cir.bool>
// CIR-NOT:   cir.store volatile
// CIR:       cir.store volatile align(1) %{{.*}}, %{{.*}} : !cir.vector<4 x !cir.bool>, !cir.ptr<!cir.vector<4 x !cir.bool>>
// CIR-NOT:   cir.store volatile
// CIR:       cir.store volatile align(1) atomic(release) %{{.*}}, %{{.*}} : !u8i, !cir.ptr<!u8i>
// CIR-NOT:   cir.store volatile
// CIR-I686-LABEL: cir.func {{.*}} @copy_packed_bool_vec
// CIR-I686-NOT:   cir.load volatile {{.*}}atomic
// CIR-I686:       cir.load volatile align(1) %{{.*}} : !cir.ptr<!cir.vector<4 x !cir.bool>>, !cir.vector<4 x !cir.bool>
// CIR-I686-NOT:   cir.store volatile
// CIR-I686:       cir.store volatile align(1) %{{.*}}, %{{.*}} : !cir.vector<4 x !cir.bool>, !cir.ptr<!cir.vector<4 x !cir.bool>>
// CIR-I686-NOT:   cir.store volatile
// CIR-I686:       cir.store volatile align(1) atomic(release) %{{.*}}, %{{.*}} : !u8i, !cir.ptr<!u8i>
// CIR-I686-NOT:   cir.store volatile
// LLVM-LABEL: define dso_local void @copy_packed_bool_vec
// LLVM-NOT:   load atomic volatile
// LLVM:       load volatile i8, ptr %{{.*}}, align 1
// LLVM-NOT:   store volatile
// LLVM:       store volatile i8 %{{.*}}, ptr %{{.*}}, align 1
// LLVM-NOT:   store volatile
// LLVM:       store atomic volatile i8 %{{.*}}, ptr %{{.*}} release, align 1
// LLVM-NOT:   store volatile
// OGCG-LABEL: define dso_local void @copy_packed_bool_vec
// OGCG-NOT:   load atomic volatile
// OGCG:       load volatile i8, ptr %{{.*}}, align 1
// OGCG-NOT:   store volatile
// OGCG:       store atomic volatile i8 %{{.*}}, ptr %{{.*}} release, align 1
// OGCG-NOT:   store volatile
// OGCG-I686-LABEL: define dso_local void @copy_packed_bool_vec
// OGCG-I686-NOT:   load atomic volatile
// OGCG-I686:       load volatile i8, ptr %{{.*}}, align 1
// OGCG-I686-NOT:   store volatile
// OGCG-I686:       store atomic volatile i8 %{{.*}}, ptr %{{.*}} release, align 1
// OGCG-I686-NOT:   store volatile

void store_complex_unaligned(volatile _Complex float *p, _Complex float *q) {
  *p = *q;
}

// CIR-LABEL: cir.func {{.*}} @store_complex_unaligned
// CIR:   cir.store volatile align(4) %{{.*}}, %{{.*}} : !cir.complex<!cir.float>, !cir.ptr<!cir.complex<!cir.float>>
// CIR-I686-LABEL: cir.func {{.*}} @store_complex_unaligned
// CIR-I686:   cir.store volatile align(4) %{{.*}}, %{{.*}} : !cir.complex<!cir.float>, !cir.ptr<!cir.complex<!cir.float>>
// LLVM-LABEL: define dso_local void @store_complex_unaligned
// LLVM:   store volatile { float, float } %{{.*}}, ptr %{{.*}}, align 4
// OGCG-LABEL: define dso_local void @store_complex_unaligned
// OGCG:   store volatile float %{{.*}}, ptr %{{.*}}, align 4
// OGCG-I686-LABEL: define dso_local void @store_complex_unaligned
// OGCG-I686:   store volatile float %{{.*}}, ptr %{{.*}}, align 4

#ifdef TEST_AGGREGATE
struct VolatileMember {
  volatile int x;
};

void copy_volatile_member(struct VolatileMember *dst,
                          struct VolatileMember *src) {
  *dst = *src;
}

// LLVM-AGG-LABEL: define dso_local void @copy_volatile_member
// LLVM-AGG:   load atomic volatile i32, ptr %{{.*}} acquire, align 4
// LLVM-AGG:   store atomic volatile i32 %{{.*}}, ptr %{{.*}} release, align 4
#endif

#ifdef TEST_EXPLICIT_ATOMIC_BOOL
volatile _Atomic(_Bool) global_atomic_bool;
_Bool load_global_atomic_bool(void) {
  return global_atomic_bool;
}

// CIR-C11-ATOMIC-LABEL: cir.func {{.*}} @load_global_atomic_bool
// CIR-C11-ATOMIC:   %[[VAL:.*]] = cir.load volatile align(1) atomic(seq_cst) %{{.*}} : !cir.ptr<!u8i>, !u8i
// CIR-C11-ATOMIC:   cir.cast int_to_bool %[[VAL]] : !u8i -> !cir.bool
// LLVM-C11-ATOMIC-LABEL: define dso_local i1 @load_global_atomic_bool
// LLVM-C11-ATOMIC:   %[[VAL:.*]] = load atomic volatile i8, ptr @global_atomic_bool seq_cst, align 1
// LLVM-C11-ATOMIC:   icmp ne i8 %[[VAL]], 0
// OGCG-C11-ATOMIC-LABEL: define dso_local zeroext i1 @load_global_atomic_bool
// OGCG-C11-ATOMIC:   %[[VAL:.*]] = load atomic volatile i8, ptr @global_atomic_bool seq_cst, align 1
// OGCG-C11-ATOMIC:   icmp ne i8 %[[VAL]], 0

void store_global_atomic_bool(_Bool v) {
  global_atomic_bool = v;
}

// CIR-C11-ATOMIC-LABEL: cir.func {{.*}} @store_global_atomic_bool
// CIR-C11-ATOMIC:   %[[VAL:.*]] = cir.cast bool_to_int %{{.*}} : !cir.bool -> !u8i
// CIR-C11-ATOMIC:   cir.store volatile align(1) atomic(seq_cst) %[[VAL]], %{{.*}} : !u8i, !cir.ptr<!u8i>
// LLVM-C11-ATOMIC-LABEL: define dso_local void @store_global_atomic_bool
// LLVM-C11-ATOMIC:   store atomic volatile i8 %{{.*}}, ptr @global_atomic_bool seq_cst, align 1
// OGCG-C11-ATOMIC-LABEL: define dso_local void @store_global_atomic_bool
// OGCG-C11-ATOMIC:   store atomic volatile i8 %{{.*}}, ptr @global_atomic_bool seq_cst, align 1
#endif
