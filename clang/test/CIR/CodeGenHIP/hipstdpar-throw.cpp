// RUN: %clang_cc1 -triple amdgpu9-amd-amdhsa \
// RUN:   -aux-triple x86_64-unknown-linux-gnu --hipstdpar -x hip \
// RUN:   -fcuda-is-device -fcxx-exceptions -fexceptions \
// RUN:   -fclangir -emit-cir %s -o - | FileCheck %s

void throw_int() {
  throw 1;
}

// CHECK-LABEL: cir.func {{.*}} @_Z9throw_intv
// CHECK: cir.throw %{{.*}} : !cir.ptr<!s32i>

struct NonTrivial {
  NonTrivial();
  NonTrivial(const NonTrivial &);
  ~NonTrivial();
};

void throw_nontrivial() {
  throw NonTrivial();
}

// CHECK-LABEL: cir.func {{.*}} @_Z16throw_nontrivialv
// CHECK: cir.throw %{{.*}} : !cir.ptr<!rec_NonTrivial> dtor @_ZN10NonTrivialD1Ev
