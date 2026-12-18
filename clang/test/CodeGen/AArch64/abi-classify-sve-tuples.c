// RUN: %clang_cc1 -triple aarch64-linux-gnu -target-feature +sve -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,AAPCS
// RUN: %clang_cc1 -triple aarch64-linux-gnu -target-feature +sve -fexperimental-abi-lowering -emit-llvm -o - %s 2>&1 | FileCheck %s --check-prefixes=CHECK,AAPCS --implicit-check-not="not yet implemented"
// RUN: %if cir-enabled %{ %clang_cc1 -triple aarch64-linux-gnu -target-feature +sve -fclangir -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,AAPCS %}
// RUN: %clang_cc1 -triple arm64-apple-ios7.0 -target-abi darwinpcs -target-feature +sve -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,DIRECT
// RUN: %clang_cc1 -triple arm64-apple-ios7.0 -target-abi darwinpcs -target-feature +sve -fexperimental-abi-lowering -emit-llvm -o - %s 2>&1 | FileCheck %s --check-prefixes=CHECK,DIRECT --implicit-check-not="not yet implemented"
// RUN: %if cir-enabled %{ %clang_cc1 -triple arm64-apple-ios7.0 -target-abi darwinpcs -target-feature +sve -fclangir -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,DIRECT %}
// RUN: %clang_cc1 -triple aarch64-pc-windows-msvc -target-feature +sve -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,DIRECT
// RUN: %clang_cc1 -triple aarch64-pc-windows-msvc -target-feature +sve -fexperimental-abi-lowering -emit-llvm -o - %s 2>&1 | FileCheck %s --check-prefixes=CHECK,DIRECT --implicit-check-not="not yet implemented"
// RUN: %clang_cc1 -triple aarch64-linux-gnu -target-feature -fp-armv8 -target-abi aapcs-soft -target-feature +sve -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,DIRECT
// RUN: %clang_cc1 -triple aarch64-linux-gnu -target-feature -fp-armv8 -target-abi aapcs-soft -target-feature +sve -fexperimental-abi-lowering -emit-llvm -o - %s 2>&1 | FileCheck %s --check-prefixes=CHECK,DIRECT --implicit-check-not="not yet implemented"
// RUN: %if cir-enabled %{ %clang_cc1 -triple aarch64-linux-gnu -target-feature -fp-armv8 -target-abi aapcs-soft -target-feature +sve -fclangir -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,DIRECT %}

// This test is verifying that the LLVM ABI library and ClangIR classify
// AArch64 SVE tuples in the same way that Clang does without the library.

// An SVE tuple is expanded to one scalable vector argument per member, and a
// returned tuple is a struct of those vectors. The callee rebuilds the tuple
// from its arguments, and the caller extracts the arguments from the tuple.
// Under AAPCS, a tuple that does not fit in the remaining registers, or that
// is passed through an ellipsis, is passed indirectly. DarwinPCS, Win64, and
// the soft-float ABI always pass an SVE tuple directly.

void arg_svint32x2(__clang_svint32x2_t v) {}
// CHECK: define{{.*}} void @arg_svint32x2(<vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}})

void arg_svint32x3(__clang_svint32x3_t v) {}
// CHECK: define{{.*}} void @arg_svint32x3(<vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}})

void arg_svint32x4(__clang_svint32x4_t v) {}
// CHECK: define{{.*}} void @arg_svint32x4(<vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}})

void arg_svboolx2(__clang_svboolx2_t p) {}
// CHECK: define{{.*}} void @arg_svboolx2(<vscale x 16 x i1> %{{.*}}, <vscale x 16 x i1> %{{.*}})

void arg_svboolx4(__clang_svboolx4_t p) {}
// CHECK: define{{.*}} void @arg_svboolx4(<vscale x 16 x i1> %{{.*}}, <vscale x 16 x i1> %{{.*}}, <vscale x 16 x i1> %{{.*}}, <vscale x 16 x i1> %{{.*}})

__clang_svint32x2_t ret_svint32x2(__clang_svint32x2_t v) { return v; }
// CHECK: define{{.*}} { <vscale x 4 x i32>, <vscale x 4 x i32> } @ret_svint32x2(<vscale x 4 x i32> %[[V0:[^,]+]], <vscale x 4 x i32> %[[V1:[^)]+]])
// CHECK:   %[[INS0:.*]] = insertvalue { <vscale x 4 x i32>, <vscale x 4 x i32> } poison, <vscale x 4 x i32> %[[V0]], 0
// CHECK:   insertvalue { <vscale x 4 x i32>, <vscale x 4 x i32> } %[[INS0]], <vscale x 4 x i32> %[[V1]], 1

__clang_svint32x3_t ret_svint32x3(__clang_svint32x3_t v) { return v; }
// CHECK: define{{.*}} { <vscale x 4 x i32>, <vscale x 4 x i32>, <vscale x 4 x i32> } @ret_svint32x3(<vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}})

__clang_svint32x4_t ret_svint32x4(__clang_svint32x4_t v) { return v; }
// CHECK: define{{.*}} { <vscale x 4 x i32>, <vscale x 4 x i32>, <vscale x 4 x i32>, <vscale x 4 x i32> } @ret_svint32x4(<vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}})

__clang_svboolx2_t ret_svboolx2(__clang_svboolx2_t p) { return p; }
// CHECK: define{{.*}} { <vscale x 16 x i1>, <vscale x 16 x i1> } @ret_svboolx2(<vscale x 16 x i1> %[[P0:[^,]+]], <vscale x 16 x i1> %[[P1:[^)]+]])
// CHECK:   %[[INS0:.*]] = insertvalue { <vscale x 16 x i1>, <vscale x 16 x i1> } poison, <vscale x 16 x i1> %[[P0]], 0
// CHECK:   insertvalue { <vscale x 16 x i1>, <vscale x 16 x i1> } %[[INS0]], <vscale x 16 x i1> %[[P1]], 1

__clang_svboolx4_t ret_svboolx4(__clang_svboolx4_t p) { return p; }
// CHECK: define{{.*}} { <vscale x 16 x i1>, <vscale x 16 x i1>, <vscale x 16 x i1>, <vscale x 16 x i1> } @ret_svboolx4(<vscale x 16 x i1> %{{.*}}, <vscale x 16 x i1> %{{.*}}, <vscale x 16 x i1> %{{.*}}, <vscale x 16 x i1> %{{.*}})

__clang_svint32x2_t call_svint32x2(__clang_svint32x2_t *p) {
  return ret_svint32x2(*p);
}
// CHECK: define{{.*}} @call_svint32x2(
// CHECK:   %[[E0:.*]] = extractvalue { <vscale x 4 x i32>, <vscale x 4 x i32> } %[[T:.*]], 0
// CHECK:   %[[E1:.*]] = extractvalue { <vscale x 4 x i32>, <vscale x 4 x i32> } %[[T]], 1
// CHECK:   call { <vscale x 4 x i32>, <vscale x 4 x i32> } @ret_svint32x2(<vscale x 4 x i32> %[[E0]], <vscale x 4 x i32> %[[E1]])

// The two four-vector tuples fill the eight Z argument registers.

void many(__clang_svint32x4_t a, __clang_svint32x4_t b,
          __clang_svint32x2_t c) {}
// AAPCS:  define{{.*}} void @many(<vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, ptr nofreeobj noundef align 16 dead_on_return %{{.*}})
// DIRECT: define{{.*}} void @many(<vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}})

void call_many(__clang_svint32x4_t *a, __clang_svint32x2_t *c) {
  many(*a, *a, *c);
}
// CHECK:  define{{.*}} void @call_many(
// AAPCS:    call void @many(<vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, ptr nofreeobj noundef align 16 dead_on_return %{{.*}})
// DIRECT:   call void @many(<vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}})

void vfn(int n, ...);

void call_variadic(__clang_svint32x2_t *p) { vfn(1, *p); }
// CHECK:  define{{.*}} void @call_variadic(
// AAPCS:    call void (i32, ...) @vfn(i32 noundef 1, ptr nofreeobj noundef align 16 dead_on_return %{{.*}})
// DIRECT:   call void (i32, ...) @vfn(i32 noundef 1, <vscale x 4 x i32> %{{.*}}, <vscale x 4 x i32> %{{.*}})
