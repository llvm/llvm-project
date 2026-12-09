// RUN: %clang_cc1 -triple powerpc-unknown-linux-gnu -msoft-float \
// RUN:   -mfloat-abi soft -emit-llvm -o - %s | FileCheck %s

// With soft float, a long double takes four GPRs, or goes on the stack if
// fewer are left. Then every later argument goes on the stack too, so a
// _Complex value after it needs no padding to soak up GPRs.

// CHECK-LABEL: define{{.*}} void @ld_then_complex(i32 noundef %i0, i32 noundef %i1, i32 noundef %i2, i32 noundef %i3, i32 noundef %i4, ppc_fp128 noundef %ld, [4 x i32] noundef %z.coerce)
void ld_then_complex(int i0, int i1, int i2, int i3, int i4, long double ld,
                     _Complex double z) {}

// CHECK-LABEL: define{{.*}} void @ld_ptr_complex(i32 noundef %i0, i32 noundef %i1, i32 noundef %i2, i32 noundef %i3, i32 noundef %i4, ppc_fp128 noundef %ld, ptr noundef %p, [4 x i32] noundef %z.coerce)
void ld_ptr_complex(int i0, int i1, int i2, int i3, int i4, long double ld,
                    int *p, _Complex double z) {}

// The long double fits in r7-r10.
// CHECK-LABEL: define{{.*}} void @ld_fits(i32 noundef %i0, i32 noundef %i1, i32 noundef %i2, i32 noundef %i3, ppc_fp128 noundef %ld, [4 x i32] noundef %z.coerce)
void ld_fits(int i0, int i1, int i2, int i3, long double ld,
             _Complex double z) {}
