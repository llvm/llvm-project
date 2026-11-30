// RUN: %clang_cc1 -triple amdgpu7.00-amd-amdhsa -cl-std=CL2.0 -O0 -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-unknown -cl-std=CL2.0 -O1 -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=X86 --implicit-check-not='load i32, ptr' \
// RUN:     --implicit-check-not='!invariant.load'

#ifdef __AMDGCN__

kernel void constant_load(global int *out, constant int *in) {
  out[0] = in[0];
}

// CHECK-LABEL: define{{.*}}@constant_load(
// CHECK: load i32, ptr addrspace(4) %{{.*}}, align 4, !invariant.load [[INVARIANT:![0-9]+]]

kernel void global_const_load(global int *out, global const int *in) {
  out[0] = in[0];
}

// CHECK-LABEL: define{{.*}}@global_const_load(
// CHECK: load i32, ptr addrspace(1) %{{.*}}, align 4{{$}}

struct S {
  int x;
  int a[4];
};

kernel void constant_member_array_load(global int *out, constant struct S *in,
                                       int i) {
  out[0] = in->a[i];
}

// CHECK-LABEL: define{{.*}}@constant_member_array_load(
// CHECK: load i32, ptr addrspace(4) %arrayidx, align 4, !invariant.load [[INVARIANT]]

// CHECK: [[INVARIANT]] = !{}

#else

void clobber(void);

int reload(constant int *c, global const int *g, int i) {
  int before_constant = *(c + i);
  int before_global = *(g + i);
  clobber();
  return before_constant + *(c + i) + before_global + *(g + i);
}

// X86-LABEL: define{{.*}} @reload(
// X86-SAME: ptr {{[^%]*}}[[C:%[^, ]+]], ptr {{[^%]*}}[[G:%[^, ]+]],
// X86: [[CP:%.*]] = getelementptr {{.*}}, ptr [[C]],
// X86: load i32, ptr [[CP]], {{.*}}!invariant.load
// X86: [[GP:%.*]] = getelementptr {{.*}}, ptr [[G]],
// X86: load i32, ptr [[GP]],
// X86: call void @clobber()
// X86: load i32, ptr [[GP]],

#endif
