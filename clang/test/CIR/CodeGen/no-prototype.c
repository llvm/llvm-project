// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c11 -fclangir -clangir-disable-passes \
// RUN:   -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c11 -fclangir -fclangir-call-conv-lowering \
// RUN:   -emit-llvm %s -o - | FileCheck --check-prefix=LLVM %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c11 -emit-llvm %s -o - | FileCheck --check-prefix=LLVM %s
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -std=c11 -fclangir -emit-llvm -DTEST_ZERO %s -o - | FileCheck --check-prefix=FIXED %s
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c11 -fclangir -clangir-disable-passes -emit-cir -DTEST_ZERO %s -o - | FileCheck --check-prefix=WIN %s

#ifndef TEST_ZERO

//===----------------------------------------------------------------------===//
// DEFINED BEHAVIOUR
//===----------------------------------------------------------------------===//

// No-proto definition followed by a correct call through its address.
int noProto0(x) int x; { return x; }
// CHECK: cir.func {{.*}} no_proto {{.*}} @noProto0(%arg0: !s32i {{.+}}) -> !s32i
int test0(int x) {
  // CHECK-LABEL: cir.func {{.*}} @test0(
  // CHECK-NOT: cir.get_global @noProto0
  // CHECK: cir.call @noProto0(%{{.+}}) : (!s32i {llvm.noundef})
  return (&noProto0)(x);
}

// Declaration without prototype followed by its definition, then a correct call.
//
// Prototyped definition overrides no-proto declaration before any call is made,
// only allowing calls with proper arguments. This is the only case where the
// definition is not marked as no-proto.
int noProto1();
int noProto1(int x) { return x; }
// CHECK: cir.func {{.*}} @noProto1(%arg0: !s32i {{.+}}) -> !s32i
int test1(int x) {
  // CHECK: cir.func {{.*}} @test1
  return noProto1(x);
  // CHECK: %{{.+}} = cir.call @noProto1(%{{[0-9]+}}) : (!s32i {{.*}}) -> !s32i
}

// Declaration without prototype followed by a correct call, then its definition.
//
// A matching definition allows CIR to use a direct call.
int noProto2();
int test2(int x) {
  // CHECK-LABEL: cir.func {{.*}} @test2(
  // CHECK-NOT: cir.get_global @noProto2
  // CHECK: cir.call @noProto2(%{{.+}}) : (!s32i {llvm.noundef})
  return ((int (*)())noProto2)(x);
}
int noProto2(int x) { return x; }
// CHECK: cir.func {{.*}} no_proto {{.*}} @noProto2(%arg0: !s32i {{.+}}) -> !s32i

// A later zero-parameter definition also permits a direct call.
int noProtoLateZero();
int testLateZero(void) {
  // CHECK-LABEL: cir.func {{.*}} @testLateZero(
  // CHECK-NOT: cir.get_global @noProtoLateZero
  // CHECK: cir.call @noProtoLateZero() : () -> !s32i
  return noProtoLateZero();
}
int noProtoLateZero(void) { return 0; }

// No-proto declaration without definition (any call here is "correct").
//
// The call signature includes the promoted arguments and the ellipsis.
int noProto3();
int test3(short x, float y) {
  // CHECK-LABEL: cir.func {{.*}} @test3(
  // CHECK: [[GGO:%.*]] = cir.get_global @noProto3 : !cir.ptr<!cir.func<(...) -> !s32i>>
  // CHECK: [[CAST:%.*]] = cir.cast bitcast [[GGO]] : !cir.ptr<!cir.func<(...) -> !s32i>> -> !cir.ptr<!cir.func<(!s32i, !cir.double, ...) -> !s32i>>
  // CHECK: cir.call [[CAST]](%{{[0-9]+}}, %{{[0-9]+}}) : (!cir.ptr<!cir.func<(!s32i, !cir.double, ...) -> !s32i>>
  // LLVM-LABEL: define{{.*}} @test3(
  // LLVM: call i32 (i32, double, ...) @noProto3(i32{{.*}}, double{{.*}})
  return noProto3(x, y);
}

// SysV passes this wide record in memory and keeps the call variadic.
struct Wide {
  long a, b, c;
};

int noProtoRecord();
int testRecord(struct Wide x) {
  // LLVM-LABEL: define{{.*}} @testRecord(
  // LLVM: call i32 (ptr, ...) @noProtoRecord(ptr {{.*}}byval(%struct.Wide) align 8
  return noProtoRecord(x);
}

//===----------------------------------------------------------------------===//
// UNDEFINED BEHAVIOUR
//
// No-proto definitions followed by incorrect calls.
//===----------------------------------------------------------------------===//

// Recover a direct call through a variadic cast to a deferred fixed definition.
static __attribute__((always_inline)) int variadic_cast_target(x) int x; {
  return x + 4;
}

int testMatchingVariadicCallee(int x) {
  // CHECK-LABEL: cir.func {{.*}} @testMatchingVariadicCallee(
  // CHECK-NOT: cir.get_global @variadic_cast_target
  // CHECK-NOT: cir.cast bitcast
  // CHECK: cir.call @variadic_cast_target(%{{.+}}) : (!s32i {llvm.noundef})
  // LLVM-LABEL: define{{.*}} @testMatchingVariadicCallee(
  // LLVM-NOT: call
  // LLVM: add nsw i32 {{.*}}, 4
  // LLVM: ret i32
  return ((int (*)(int, ...))variadic_cast_target)(x);
}

// No-proto definition followed by an incorrect call due to extra args.
int noProto4() { return 0; }
// cir.func {{.*}} no_proto {{.*}} @noProto4() -> !s32i
int test4(int x) {
  return noProto4(x); // Even if we know the definition, this should compile.
  // CHECK:  [[GGO:%.*]] = cir.get_global @noProto4 : !cir.ptr<!cir.func<() -> !s32i>>
  // CHECK:  [[CAST:%.*]] = cir.cast bitcast [[GGO]] : !cir.ptr<!cir.func<() -> !s32i>> -> !cir.ptr<!cir.func<(!s32i, ...) -> !s32i>>
  // CHECK:  {{%.*}} = cir.call [[CAST]]({{%.*}}) : (!cir.ptr<!cir.func<(!s32i, ...) -> !s32i>>, !s32i {{.*}}) -> !s32i
}

// No-proto declaration and call with too few arguments for the later definition.
int noProto5();
int test5(int x) {
  // LLVM-LABEL: define{{.*}} @test5(
  // LLVM: call i32 (...) @noProto5()
  return noProto5();
  // CHECK:  [[GGO:%.*]] = cir.get_global @noProto5 : !cir.ptr<!cir.func<(!s32i) -> !s32i>>
  // CHECK:  [[CAST:%.*]] = cir.cast bitcast [[GGO]] : !cir.ptr<!cir.func<(!s32i) -> !s32i>> -> !cir.ptr<!cir.func<(...) -> !s32i>>
  // CHECK:  {{%.*}} = cir.call [[CAST]]() : (!cir.ptr<!cir.func<(...) -> !s32i>>) -> !s32i
}
int noProto5(int x) { return x; }
// CHECK: cir.func {{.*}} no_proto {{.*}} @noProto5(%arg0: !s32i {{.+}}) -> !s32i

// Both integer types lower to !s64i on x86-64, but they are incompatible in C.
int noProtoIncompatible();
int testIncompatible(long long x) {
  // CHECK-LABEL: cir.func {{.*}} @testIncompatible(
  // CHECK: cir.call %{{[0-9]+}}(%{{[0-9]+}}) : (!cir.ptr<!cir.func<(!s64i, ...) -> !s32i>>, !s64i {llvm.noundef}) -> !s32i
  return noProtoIncompatible(x);
}
int noProtoIncompatible(long x) { return 0; }

int testIncompatibleKnown(long long x) {
  // CHECK-LABEL: cir.func {{.*}} @testIncompatibleKnown(
  // CHECK: cir.call %{{[0-9]+}}(%{{[0-9]+}}) : (!cir.ptr<!cir.func<(!s64i, ...) -> !s32i>>, !s64i {llvm.noundef}) -> !s32i
  return ((int (*)())(int (*)())noProtoIncompatible)(x);
}

// A compatible definition permits a direct call and inlining at -O0.
static __attribute__((always_inline)) int inline_before(x) int x; {
  return x + 1;
}

int test_inline_before(int x) {
  // LLVM-LABEL: define{{.*}} @test_inline_before(
  // LLVM-NOT: call
  // LLVM: add nsw i32 {{.*}}, 1
  // LLVM: ret i32
  return inline_before(x);
}

static __attribute__((always_inline)) int inline_after();

// Nested pointer casts can still name a function with a matching definition.
int test_inline_after(int x) {
  // CHECK-LABEL: cir.func {{.*}} @test_inline_after(
  // CHECK-NOT: cir.get_global @inline_after
  // CHECK: cir.call @inline_after(%{{.+}}) : (!s32i {llvm.noundef})
  // LLVM-LABEL: define{{.*}} @test_inline_after(
  // LLVM-NOT: call
  // LLVM: add nsw i32 {{.*}}, 2
  // LLVM: ret i32
  return ((int (*)())(int (*)())inline_after)(x);
}

static int inline_after(x) int x; { return x + 2; }

// Recover the direct call by symbol so the GNU extern inline definition
// supplies the body without introducing an external reference.
extern int inline_redirect() __asm__("inline_redirect_impl");

int test_inline_redirect(int x) {
  // CHECK-LABEL: cir.func {{.*}} @test_inline_redirect(
  // CHECK-NOT: cir.get_global @inline_redirect_impl
  // CHECK: cir.call @inline_redirect_impl(%{{.+}}) : (!s32i {llvm.noundef})
  // LLVM-LABEL: define{{.*}} @test_inline_redirect(
  // LLVM-NOT: call
  // LLVM: add nsw i32 {{.*}}, 5
  // LLVM: ret i32
  return inline_redirect(x);
}

extern __inline __attribute__((gnu_inline, always_inline))
int inline_redirect_impl(x) int x; { return x + 5; }

// Calls on both sides of the definition use the same asm-labeled symbol.
extern int inline_redirect_before() __asm__("inline_redirect_before_impl");
int test_inline_redirect_before(int x) {
  // CHECK-LABEL: cir.func {{.*}} @test_inline_redirect_before(
  // CHECK-NOT: cir.get_global @inline_redirect_before_impl
  // CHECK: cir.call @inline_redirect_before_impl(%{{.+}}) : (!s32i {llvm.noundef})
  // LLVM-LABEL: define{{.*}} @test_inline_redirect_before(
  // LLVM-NOT: call
  // LLVM: add nsw i32 {{.*}}, 7
  // LLVM: ret i32
  return inline_redirect_before(x);
}

__attribute__((always_inline))
int inline_redirect_before_impl(x) int x; { return x + 7; }

int test_inline_redirect_after(int x) {
  // CHECK-LABEL: cir.func {{.*}} @test_inline_redirect_after(
  // CHECK-NOT: cir.get_global @inline_redirect_before_impl
  // CHECK: cir.call @inline_redirect_before_impl(%{{.+}}) : (!s32i {llvm.noundef})
  // LLVM-LABEL: define{{.*}} @test_inline_redirect_after(
  // LLVM-NOT: call
  // LLVM: add nsw i32 {{.*}}, 7
  // LLVM: ret i32
  return inline_redirect_before(x);
}

// On x86-64, this enum is compatible with unsigned int.
enum InlineResult { InlineOne = 1 };
static __attribute__((always_inline)) enum InlineResult inline_enum();

enum InlineResult test_inline_enum(int x) {
  // CHECK-LABEL: cir.func {{.*}} @test_inline_enum(
  // CHECK-NOT: cir.get_global @inline_enum
  // CHECK: cir.call @inline_enum(%{{.+}}) : (!s32i {llvm.noundef}) -> !u32i
  // LLVM-LABEL: define{{.*}} @test_inline_enum(
  // LLVM-NOT: call
  // LLVM: add nsw i32 {{.*}}, 6
  // LLVM: ret i32
  return inline_enum(x);
}

static unsigned inline_enum(x) int x; { return x + 6; }

// The positive signed argument can be passed to the corresponding unsigned
// parameter of the old-style definition.
static __attribute__((always_inline)) unsigned inline_unsigned();

unsigned test_inline_unsigned(void) {
  // LLVM-LABEL: define{{.*}} @test_inline_unsigned(
  // LLVM-NOT: call
  // LLVM: add i32 {{.*}}, 3
  // LLVM: ret i32
  return inline_unsigned(1);
}

static unsigned inline_unsigned(x) unsigned x; { return x + 3; }

__attribute__((target("avx"))) int test_local_avx_scalar(int (*fn)(), double x) {
  // LLVM-LABEL: define{{.*}} @test_local_avx_scalar(
  // LLVM: call i32 (double, ...) %{{[0-9]+}}(double
  return fn(x);
}

// The no-prototype call remains variadic with caller-local AVX alone.
typedef float v8f __attribute__((vector_size(32)));

__attribute__((target("avx"))) int test_local_avx_vector(int (*fn)(), v8f x) {
  // LLVM-LABEL: define{{.*}} @test_local_avx_vector(
  // LLVM: call i32 (<8 x float>, ...) %{{[0-9]+}}(<8 x float>
  return fn(x);
}

#endif // TEST_ZERO

// No prototype or definition is available at a call with no arguments.
int noProtoZero();
int testZero(void) {
  // LLVM-LABEL: define{{.*}} @testZero(
  // LLVM: call i32 (...) @noProtoZero()
  // FIXED-LABEL: define{{.*}} @testZero(
  // FIXED: call i32 @noProtoZero()
  // WIN-LABEL: cir.func {{.*}} @testZero(
  // WIN: cir.call %{{[0-9]+}}() : (!cir.ptr<!cir.func<() -> !s32i>>) -> !s32i
  return noProtoZero();
}
