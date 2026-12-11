// RUN: %clang_cc1 -triple aarch64-linux-gnu -target-feature +sve \
// RUN:   -mvscale-min=2 -mvscale-max=2 -fclangir -emit-llvm -o - %s | \
// RUN:   FileCheck %s
// RUN: %clang_cc1 -triple aarch64-linux-gnu -target-feature +sve \
// RUN:   -mvscale-min=4 -mvscale-max=4 -fclangir -emit-llvm -o - %s | \
// RUN:   FileCheck %s
// RUN: %clang_cc1 -triple aarch64_be-linux-gnu -target-feature +sve \
// RUN:   -mvscale-min=2 -mvscale-max=2 -fclangir -emit-llvm -o - %s | \
// RUN:   FileCheck %s
// RUN: %clang_cc1 -triple arm64-apple-ios7.0 -target-abi darwinpcs \
// RUN:   -target-feature +sve -mvscale-min=2 -mvscale-max=2 -fclangir \
// RUN:   -emit-llvm -o - %s | FileCheck %s

// REQUIRES: aarch64-registered-target

// SVE data and predicate vectors are passed and returned in their own
// registers without coercion.

void arg_svint8(__SVInt8_t v) {}
// CHECK-LABEL: define{{.*}} void @arg_svint8(
// CHECK-SAME:  <vscale x 16 x i8> %{{[^)]+}})

void arg_svint32(__SVInt32_t v) {}
// CHECK-LABEL: define{{.*}} void @arg_svint32(
// CHECK-SAME:  <vscale x 4 x i32> %{{[^)]+}})

void arg_svfloat64(__SVFloat64_t v) {}
// CHECK-LABEL: define{{.*}} void @arg_svfloat64(
// CHECK-SAME:  <vscale x 2 x double> %{{[^)]+}})

void arg_svbool(__SVBool_t p) {}
// CHECK-LABEL: define{{.*}} void @arg_svbool(
// CHECK-SAME:  <vscale x 16 x i1> %{{[^)]+}})

void arg_svcount(__SVCount_t c) {}
// CHECK-LABEL: define{{.*}} void @arg_svcount(
// CHECK-SAME:  target("aarch64.svcount") %{{[^)]+}})

void arg_svmfloat8(__SVMfloat8_t v) {}
// CHECK-LABEL: define{{.*}} void @arg_svmfloat8(
// CHECK-SAME:  <vscale x 16 x i8> %{{[^)]+}})

__SVMfloat8_t ret_svmfloat8(__SVMfloat8_t v) { return v; }
// CHECK-LABEL: define{{.*}} <vscale x 16 x i8> @ret_svmfloat8(
// CHECK-SAME:  <vscale x 16 x i8> %{{[^)]+}})

__SVInt32_t ret_svint32(__SVInt32_t v) { return v; }
// CHECK-LABEL: define{{.*}} <vscale x 4 x i32> @ret_svint32(
// CHECK-SAME:  <vscale x 4 x i32> %{{[^)]+}})

__SVBool_t ret_svbool(__SVBool_t p) { return p; }
// CHECK-LABEL: define{{.*}} <vscale x 16 x i1> @ret_svbool(
// CHECK-SAME:  <vscale x 16 x i1> %{{[^)]+}})

__SVCount_t ret_svcount(__SVCount_t c) { return c; }
// CHECK-LABEL: define{{.*}} target("aarch64.svcount") @ret_svcount(
// CHECK-SAME:  target("aarch64.svcount") %{{[^)]+}})

// Sizeless types can be mixed with each other and with scalars in one
// signature.

void arg_mixed_sizeless(__SVInt32_t a, __SVBool_t p, int i,
                        __SVFloat64_t d) {}
// CHECK-LABEL: define{{.*}} void @arg_mixed_sizeless(
// CHECK-SAME:  <vscale x 4 x i32> %{{[^,]+}},
// CHECK-SAME:  <vscale x 16 x i1> %{{[^,]+}},
// CHECK-SAME:  i32 noundef %{{[^,]+}},
// CHECK-SAME:  <vscale x 2 x double> %{{[^)]+}})

// Arguments beyond Z0-Z7 and P0-P3 remain scalable vectors in LLVM IR. The
// backend passes the excess arguments indirectly.

void arg_many_sizeless(
    __SVBool_t p0, __SVInt32_t z0, int i, __SVFloat32_t z1,
    __SVInt32_t z2, __SVInt32_t z3, __SVInt32_t z4, __SVInt32_t z5,
    __SVInt32_t z6, __SVInt32_t z7, __SVInt32_t z8, __SVBool_t p1,
    __SVBool_t p2, __SVBool_t p3, __SVBool_t p4) {}
// CHECK-LABEL: define{{.*}} void @arg_many_sizeless(
// CHECK-SAME:  <vscale x 16 x i1> %{{[^,]+}},
// CHECK-SAME:  <vscale x 4 x i32> %{{[^,]+}},
// CHECK-SAME:  i32 noundef %{{[^,]+}},
// CHECK-SAME:  <vscale x 4 x float> %{{[^,]+}},
// CHECK-SAME:  <vscale x 4 x i32> %{{[^,]+}},
// CHECK-SAME:  <vscale x 4 x i32> %{{[^,]+}},
// CHECK-SAME:  <vscale x 4 x i32> %{{[^,]+}},
// CHECK-SAME:  <vscale x 4 x i32> %{{[^,]+}},
// CHECK-SAME:  <vscale x 4 x i32> %{{[^,]+}},
// CHECK-SAME:  <vscale x 4 x i32> %{{[^,]+}},
// CHECK-SAME:  <vscale x 4 x i32> %{{[^,]+}},
// CHECK-SAME:  <vscale x 16 x i1> %{{[^,]+}},
// CHECK-SAME:  <vscale x 16 x i1> %{{[^,]+}},
// CHECK-SAME:  <vscale x 16 x i1> %{{[^,]+}},
// CHECK-SAME:  <vscale x 16 x i1> %{{[^)]+}})
