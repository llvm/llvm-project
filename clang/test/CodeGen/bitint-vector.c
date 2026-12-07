// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,X64,LE
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fexperimental-abi-lowering -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,X64,LE
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,AARCH64,LE
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -fexperimental-abi-lowering -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,AARCH64,LE
// RUN: %clang_cc1 -triple riscv64-unknown-linux-gnu -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,RV64,LE
// RUN: %clang_cc1 -triple x86_64-windows-msvc -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,WIN64,LE
// RUN: %clang_cc1 -triple s390x-unknown-linux-gnu -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,BE
// RUN: %clang_cc1 -triple s390x-unknown-linux-gnu -target-feature +vector -emit-llvm -o - %s | FileCheck %s --check-prefix=S390XVEC
// RUN: %clang_cc1 -triple powerpc64le-unknown-linux-gnu -emit-llvm -o - %s | FileCheck %s --check-prefix=PPC64LE
// RUN: %clang_cc1 -triple powerpc64-unknown-linux-gnu -target-feature +altivec -emit-llvm -o - %s | FileCheck %s --check-prefix=PPC64BE
// RUN: %clang_cc1 -triple wasm32-unknown-unknown -emit-llvm -o - %s | FileCheck %s --check-prefix=WASM32
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -emit-llvm -o - %s | FileCheck %s --check-prefix=AMDGCN
// RUN: %clang_cc1 -triple spirv-unknown-vulkan1.3-compute -std=c23 -emit-llvm -o - %s | FileCheck %s --check-prefix=SPIRV
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -x cl -O0 -emit-llvm -o - %s | FileCheck %s --check-prefix=OPENCL

#ifdef __OPENCL_C_VERSION__
typedef unsigned _BitInt(3) u3;
typedef u3 v3u3 __attribute__((ext_vector_type(3)));
typedef u3 v10u3 __attribute__((ext_vector_type(10)));

// OPENCL-LABEL: define dso_local i32 @astype_v10u3_to_u32(i32 %v.coerce)
// OPENCL: trunc i32 %{{.*}} to i30
// OPENCL: bitcast i30 %{{.*}} to <10 x i3>
// OPENCL: bitcast <10 x i3> %{{.*}} to i30
// OPENCL: zext i30 %{{.*}} to i32
unsigned astype_v10u3_to_u32(v10u3 v) { return __builtin_astype(v, unsigned); }

// OPENCL-LABEL: define dso_local i32 @astype_u32_to_v10u3(i32 noundef %x)
// OPENCL: trunc i32 %{{.*}} to i30
// OPENCL: bitcast i30 %{{.*}} to <10 x i3>
v10u3 astype_u32_to_v10u3(unsigned x) { return __builtin_astype(x, v10u3); }

// OPENCL-LABEL: define dso_local i16 @astype_v3u3_to_u16(i16 %v.coerce)
unsigned short astype_v3u3_to_u16(v3u3 v) { return __builtin_astype(v, unsigned short); }

// OPENCL-LABEL: define dso_local i16 @astype_u16_to_v3u3(i16 noundef %x)
v3u3 astype_u16_to_v3u3(unsigned short x) { return __builtin_astype(x, v3u3); }
#elif defined(__SPIRV__)
typedef unsigned _BitInt(3) u3;
typedef u3 v8u3 __attribute__((ext_vector_type(8)));
typedef unsigned _BitInt(12) u12;
typedef u12 v2u12 __attribute__((ext_vector_type(2)));

// SPIRV-LABEL: define spir_func <8 x i3> @spirv_constexpr_local()
// SPIRV: alloca [3 x i8], align 1
// SPIRV: store i24 2054353, ptr %l, align 1
// SPIRV: ret <8 x i3> <i3 1, i3 2, i3 3, i3 -4, i3 -3, i3 -2, i3 -1, i3 0>
v8u3 spirv_constexpr_local(void) {
  constexpr v8u3 l = {1, 2, 3, 4, 5, 6, 7, 0};
  return l;
}

// SPIRV-LABEL: define spir_func <2 x i12> @spirv_v2u12(
v2u12 spirv_v2u12(v2u12 a, v2u12 b) { return a + b; }
#elif defined(__powerpc64__)
typedef unsigned _BitInt(3) u3;
typedef unsigned _BitInt(12) u12;
typedef unsigned _BitInt(33) u33;
typedef u3 v40u3 __attribute__((ext_vector_type(40)));
typedef u12 v2u12 __attribute__((ext_vector_type(2)));
typedef u33 v2u33 __attribute__((ext_vector_type(2)));
struct S_v2u33 { v2u33 a, b; };
struct S_v2u12 { v2u12 x; };
struct S_v40u3 { v40u3 x; };

// PPC64LE-LABEL: define dso_local void @ppc_not_hva(ptr dead_on_unwind noalias writable sret(%struct.S_v2u33) align 16 %agg.result, [2 x i128] %s.coerce)
struct S_v2u33 ppc_not_hva(struct S_v2u33 s) { return s; }

// PPC64BE-LABEL: define dso_local void @ppc_wrap_v40u3(ptr dead_on_unwind noalias writable sret(%struct.S_v40u3) align 16 %agg.result, [1 x i128] %s.coerce)
// PPC64BE-NOT: store <40 x i3>
// PPC64BE-NOT: load <40 x i3>
struct S_v40u3 ppc_wrap_v40u3(struct S_v40u3 s) { return s; }

// PPC64BE-LABEL: define dso_local void @ppc_wrap_v2u12(ptr dead_on_unwind noalias writable sret(%struct.S_v2u12) align 4 %agg.result, i32 %s.coerce)
// PPC64BE-NOT: store <2 x i12>
// PPC64BE-NOT: load <2 x i12>
struct S_v2u12 ppc_wrap_v2u12(struct S_v2u12 s) { return s; }
#else
typedef unsigned _BitInt(3) u3;
typedef _BitInt(3) i3;
typedef unsigned _BitInt(4) u4;
typedef unsigned _BitInt(12) u12;
typedef unsigned _BitInt(24) u24;
typedef unsigned _BitInt(33) u33;

typedef u3 v10u3 __attribute__((ext_vector_type(10)));
typedef u3 v3u3 __attribute__((ext_vector_type(3)));
typedef u3 v2u3 __attribute__((ext_vector_type(2)));
typedef i3 v10i3 __attribute__((ext_vector_type(10)));
typedef u3 v24u3 __attribute__((ext_vector_type(24)));
typedef u3 v40u3 __attribute__((ext_vector_type(40)));
typedef u3 v64u3 __attribute__((ext_vector_type(64)));
typedef u4 v8u4 __attribute__((ext_vector_type(8)));
typedef u4 v16u4 __attribute__((ext_vector_type(16)));
typedef u12 v2u12 __attribute__((ext_vector_type(2)));
typedef u3 v8u3_gnu __attribute__((vector_size(3)));
typedef u4 v16u4_gnu __attribute__((vector_size(8)));
typedef u33 v2u33 __attribute__((ext_vector_type(2)));

// LE: @g_u10 = {{.*}}global i32 287267025, align 4
// BE: @g_u10 = {{.*}}global i32 175304202, align 4
v10u3 g_u10 = {1, 2, 3, 4, 5, 6, 7, 0, 1, 2};

// LE: @g_u24 = {{.*}}global i128 1746937885674054534792, align 16
// BE: @g_u24 = {{.*}}global i128 96374544705885771642, align 16
v24u3 g_u24 = {0, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 0, 2, 4, 6, 1, 3, 5, 7, 2};

// X64-LABEL: define dso_local i32 @add_v10u3(i32 %a.coerce, i32 %b.coerce)
// AARCH64-LABEL: define dso_local i32 @add_v10u3(i32 %a.coerce, i32 %b.coerce)
// RV64-LABEL: define dso_local i32 @add_v10u3(i32 %a.coerce, i32 %b.coerce)
// WIN64-LABEL: define dso_local i32 @add_v10u3(i32 %a.coerce, i32 %b.coerce)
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

// X64-LABEL: define dso_local <2 x i64> @add_v24u3(<2 x i64> %a.coerce, <2 x i64> %b.coerce)
// AARCH64-LABEL: define dso_local <4 x i32> @add_v24u3(<4 x i32> %a.coerce, <4 x i32> %b.coerce)
// RV64-LABEL: define dso_local i128 @add_v24u3(i128 %a.coerce, i128 %b.coerce)
// WIN64-LABEL: define dso_local <2 x i64> @add_v24u3(<2 x i64> %a.coerce, <2 x i64> %b.coerce)
v24u3 add_v24u3(v24u3 a, v24u3 b) {
  // CHECK: add <24 x i3>
  return a + b;
}

// X64-LABEL: define dso_local void @add_v64u3(ptr dead_on_unwind noalias writable sret(i256) align 32 %agg.result, ptr noundef byval(i256) align 32 %0, ptr noundef byval(i256) align 32 %1)
// AARCH64-LABEL: define dso_local void @add_v64u3(ptr dead_on_unwind noalias writable sret(i256) align 16 %agg.result,
// RV64-LABEL: define dso_local void @add_v64u3(ptr dead_on_unwind noalias writable sret(i256) align 32 %agg.result,
// WIN64-LABEL: define dso_local <4 x i64> @add_v64u3(<4 x i64> %a.coerce, <4 x i64> %b.coerce)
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

// CHECK-LABEL: define dso_local {{.*}}@gnu_cast_v8u3_u24(
u24 gnu_cast_v8u3_u24(v8u3_gnu a) {
  // CHECK: bitcast <8 x i3> %{{.*}} to i24
  return (u24)a;
}

// CHECK-LABEL: define dso_local {{.*}}@gnu_cast_v16u4_u64(
unsigned long long gnu_cast_v16u4_u64(v16u4_gnu a) {
  // CHECK: bitcast <16 x i4> %{{.*}} to i64
  return (unsigned long long)a;
}

struct Wrap12 { v2u12 v; };
struct Wrap16 { v16u4 v; };
struct Wrap24 { v24u3 v; };
struct Wrap40 { v40u3 v; };
struct Pair16 { v16u4 a, b; };
struct Pair33 { v2u33 a, b; };
union U24 { v24u3 v; long a[2]; };

// S390XVEC-LABEL: define dso_local void @wrap12(ptr dead_on_unwind noalias writable sret(%struct.Wrap12) align 4 %agg.result, i32 noext %s.coerce)
// WASM32-LABEL: define i32 @wrap12(i32 %s.coerce)
// AMDGCN-LABEL: define dso_local i32 @wrap12(i32 %s.coerce)
struct Wrap12 wrap12(struct Wrap12 s) { return s; }

// S390XVEC-LABEL: define dso_local void @wrap40(ptr dead_on_unwind noalias writable sret(%struct.Wrap40) align 8 %agg.result, ptr nofreeobj noundef align 8 dead_on_return dereferenceable(16) %s)
// WASM32-LABEL: define i128 @wrap40(i128 %s.coerce)
// AMDGCN-LABEL: define dso_local i128 @wrap40(i128 %s.coerce)
struct Wrap40 wrap40(struct Wrap40 s) { return s; }

// AARCH64-LABEL: define dso_local i64 @not_hva_wrap16(i64 %s.coerce)
struct Wrap16 not_hva_wrap16(struct Wrap16 s) { return s; }

// AARCH64-LABEL: define dso_local i128 @not_hva_wrap24(i128 %s.coerce)
struct Wrap24 not_hva_wrap24(struct Wrap24 s) { return s; }

// AARCH64-LABEL: define dso_local [2 x i64] @not_hva_pair16([2 x i64] %s.coerce)
struct Pair16 not_hva_pair16(struct Pair16 s) { return s; }

// AARCH64-LABEL: define dso_local void @not_hva_pair33(ptr dead_on_unwind noalias writable sret(%struct.Pair33) align 16 %agg.result, ptr nofreeobj noundef align 16 dead_on_return dereferenceable(32) %s)
struct Pair33 not_hva_pair33(struct Pair33 s) { return s; }

// X64-LABEL: define dso_local i128 @union_v24u3(i128 %u.coerce)
union U24 union_v24u3(union U24 u) { return u; }

#ifdef _WIN64
// WIN64-LABEL: define dso_local x86_vectorcallcc void @"\01win_vec_pair33@@32"(ptr dead_on_unwind noalias writable sret(%struct.Pair33) align 16 %agg.result, ptr nofreeobj noundef align 16 dead_on_return dereferenceable(32) %s)
struct Pair33 __vectorcall win_vec_pair33(struct Pair33 s) { return s; }

// WIN64-LABEL: define dso_local x86_vectorcallcc <2 x i64> @"\01win_vec_v2u33@@32"(<2 x i64> %a.coerce, <2 x i64> %b.coerce)
v2u33 __vectorcall win_vec_v2u33(v2u33 a, v2u33 b) { return a + b; }
#endif
#endif
