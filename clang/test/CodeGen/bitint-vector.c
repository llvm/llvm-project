// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,X64,LE
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,AARCH64,LE
// RUN: %clang_cc1 -triple riscv64-unknown-linux-gnu -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,RV64,LE
// RUN: %clang_cc1 -triple x86_64-windows-msvc -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,WIN64,LE
// RUN: %clang_cc1 -triple s390x-unknown-linux-gnu -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,BE

typedef unsigned _BitInt(3) u3;
typedef _BitInt(3) i3;
typedef unsigned _BitInt(4) u4;

typedef u3 v10u3 __attribute__((ext_vector_type(10)));
typedef u3 v3u3 __attribute__((ext_vector_type(3)));
typedef u3 v2u3 __attribute__((ext_vector_type(2)));
typedef i3 v10i3 __attribute__((ext_vector_type(10)));
typedef u3 v24u3 __attribute__((ext_vector_type(24)));
typedef u3 v64u3 __attribute__((ext_vector_type(64)));
typedef u4 v8u4 __attribute__((ext_vector_type(8)));
typedef u4 v16u4 __attribute__((ext_vector_type(16)));

// LE: @g_u10 = {{.*}}global i32 287267025, align 4
// BE: @g_u10 = {{.*}}global i32 175304202, align 4
v10u3 g_u10 = {1, 2, 3, 4, 5, 6, 7, 0, 1, 2};

// LE: @g_u24 = {{.*}}global i128 1746937885674054534792, align 16
// BE: @g_u24 = {{.*}}global i128 96374544705885771642, align 16
v24u3 g_u24 = {0, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 0, 2, 4, 6, 1, 3, 5, 7, 2};

// X64-LABEL: define dso_local i32 @add_v10u3(i32 noundef %a.coerce, i32 noundef %b.coerce)
// AARCH64-LABEL: define dso_local i32 @add_v10u3(i32 noundef %a.coerce, i32 noundef %b.coerce)
// RV64-LABEL: define dso_local i32 @add_v10u3(i32 noundef %a.coerce, i32 noundef %b.coerce)
// WIN64-LABEL: define dso_local i32 @add_v10u3(i32 noundef %a.coerce, i32 noundef %b.coerce)
v10u3 add_v10u3(v10u3 a, v10u3 b) {
  // CHECK: add <10 x i3>
  return a + b;
}

// X64-LABEL: define dso_local double @add_v16u4(double noundef %a.coerce, double noundef %b.coerce)
// AARCH64-LABEL: define dso_local <2 x i32> @add_v16u4(<2 x i32> noundef %a.coerce, <2 x i32> noundef %b.coerce)
// RV64-LABEL: define dso_local i64 @add_v16u4(i64 noundef %a.coerce, i64 noundef %b.coerce)
// WIN64-LABEL: define dso_local i64 @add_v16u4(i64 noundef %a.coerce, i64 noundef %b.coerce)
v16u4 add_v16u4(v16u4 a, v16u4 b) {
  // CHECK: add <16 x i4>
  return a + b;
}

// X64-LABEL: define dso_local <2 x i64> @add_v24u3(<2 x i64> noundef %a.coerce, <2 x i64> noundef %b.coerce)
// AARCH64-LABEL: define dso_local <4 x i32> @add_v24u3(<4 x i32> noundef %a.coerce, <4 x i32> noundef %b.coerce)
// RV64-LABEL: define dso_local i128 @add_v24u3(i128 noundef %a.coerce, i128 noundef %b.coerce)
// WIN64-LABEL: define dso_local <2 x i64> @add_v24u3(<2 x i64> noundef %a.coerce, <2 x i64> noundef %b.coerce)
v24u3 add_v24u3(v24u3 a, v24u3 b) {
  // CHECK: add <24 x i3>
  return a + b;
}

// X64-LABEL: define dso_local void @add_v64u3(ptr dead_on_unwind noalias writable sret(i256) align 32 %agg.result, ptr noundef byval(i256) align 32 %0, ptr noundef byval(i256) align 32 %1)
// AARCH64-LABEL: define dso_local void @add_v64u3(ptr dead_on_unwind noalias writable sret(i256) align 16 %agg.result,
// RV64-LABEL: define dso_local void @add_v64u3(ptr dead_on_unwind noalias writable sret(i256) align 32 %agg.result,
// WIN64-LABEL: define dso_local <4 x i64> @add_v64u3(<4 x i64> noundef %a.coerce, <4 x i64> noundef %b.coerce)
v64u3 add_v64u3(v64u3 a, v64u3 b) {
  // CHECK: add <64 x i3>
  return a + b;
}

// CHECK-LABEL: define dso_local {{.*}}@swizzle_ops(
v3u3 swizzle_ops(v10u3 a, v10u3 b, int idx, u3 val) {
  // CHECK: shufflevector <10 x i3> {{.*}}, <3 x i32> <i32 0, i32 2, i32 3>
  v3u3 r = (a + b).xzw;
  // CHECK: extractelement <3 x i32> <i32 2, i32 0, i32 1>, i64
  // CHECK: insertelement <3 x i3> {{.*}}, i3 %{{.*}}, i32 %vec.swizzle.idx
  r.zxy[idx] = val;
  r.xy = (v2u3){7, 3};
  return r;
}

// CHECK-LABEL: define dso_local {{.*}}@subscript_ops(
v10u3 subscript_ops(v10u3 a, int idx, u3 val) {
  // CHECK: extractelement <10 x i3>
  // CHECK: insertelement <10 x i3>
  a[idx] += val;
  return a;
}

// CHECK-LABEL: define dso_local {{.*}}@cmp_v10i3(
v10i3 cmp_v10i3(v10i3 a, v10i3 b) {
  // CHECK: icmp slt <10 x i3>
  // CHECK: sext <10 x i1> %{{.*}} to <10 x i3>
  return a < b;
}

// CHECK-LABEL: define dso_local {{.*}}@bitcast_v8u4(
v8u4 bitcast_v8u4(unsigned int x) {
  // CHECK: bitcast i32 %{{.*}} to <8 x i4>
  v8u4 v = __builtin_bit_cast(v8u4, x);
  return v;
}

// CHECK-LABEL: define {{.*}}@nt_load_v10u3(
v10u3 nt_load_v10u3(v10u3 *p) {
  // CHECK: load i32, ptr %{{.*}}, !nontemporal
  return __builtin_nontemporal_load(p);
}

// CHECK-LABEL: define dso_local void @clear_pad_v10u3(
void clear_pad_v10u3(v10u3 *p) {
  // LE: getelementptr i8, ptr %{{.*}}, i32 3
  // LE: and i8 %{{.*}}, 63
  // LE-NEXT: store i8
  // BE: getelementptr i8, ptr %{{.*}}, i32 0
  // BE: and i8 %{{.*}}, 63
  // BE-NEXT: store i8
  __builtin_clear_padding(p);
}

// CHECK-LABEL: define dso_local void @clear_pad_v24u3(
void clear_pad_v24u3(v24u3 *p) {
  // LE: getelementptr i8, ptr %{{.*}}, i32 9
  // LE-NEXT: store i8 0
  // LE: getelementptr i8, ptr %{{.*}}, i32 15
  // LE-NEXT: store i8 0
  // BE: getelementptr i8, ptr %{{.*}}, i32 0
  // BE-NEXT: store i8 0
  // BE: getelementptr i8, ptr %{{.*}}, i32 6
  // BE-NEXT: store i8 0
  __builtin_clear_padding(p);
}
