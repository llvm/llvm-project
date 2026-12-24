// RUN: %clang_cc1 -fopenmp -x c++ -std=c++20 -triple x86_64-unknown-linux -fopenmp-targets=nvptx64-nvidia-cuda -emit-llvm-bc %s -o %t-host.bc
// RUN: %clang_cc1 -verify -fopenmp -x c++ -std=c++20 -triple nvptx64-unknown-unknown -aux-triple x86_64-unknown-linux -fopenmp-targets=nvptx64-nvidia-cuda %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-host.bc -fsyntax-only

// Functions used only in constant evaluation are not diagnosed.

constexpr int cf(bool b) {
  if (b) {
    long double ld = 1;
    return (int)ld;
  }
  return 1;
}

constexpr int cr(bool b) {
  if (b) {
    long double ld = 2; // expected-note {{'ld' defined here}}
    return (int)ld; // expected-error {{'ld' requires 128 bit size 'long double' type support}}
  }
  return 2;
}

// Functions referenced by compile-time values can still be called at run time.
constexpr int cp(bool b) {
  if (b) {
    long double ld = 3; // expected-note {{'ld' defined here}}
    return (int)ld; // expected-error {{'ld' requires 128 bit size 'long double' type support}}
  }
  return 3;
}
// The walk also records consteval functions as callers.
consteval auto get_cp() { return &cp; } // expected-note {{called by 'get_cp'}}
constexpr auto global_cp = &cp;
struct HoldsPointer {
  int (*fp)(bool);
};
constexpr int (*table[])(bool) = {&cr, &cp};
constexpr HoldsPointer holder{&cp};
constexpr const HoldsPointer *holder_ptr = &holder;
union PointerUnion {
  int (*fp)(bool);
  int i;
};
// Only referenced by an unused constexpr pointer, so not diagnosed.
constexpr int cu(bool b) {
  if (b) {
    long double ld = 6;
    return (int)ld;
  }
  return 6;
}
struct WithMember {
  constexpr int mf(bool b) const {
    if (b) {
      long double ld = 4; // expected-note {{'ld' defined here}}
      return (int)ld; // expected-error {{'ld' requires 128 bit size 'long double' type support}}
    }
    return 4;
  }
};

int backing;
constexpr int vb(bool b) {
  if (b) {
    long double ld = 5; // expected-note {{'ld' defined here}}
    return (int)ld; // expected-error {{'ld' requires 128 bit size 'long double' type support}}
  }
  return 5;
}
void vla_bound(bool b) { // expected-note {{declared here}}
  // The bound is still walked, so vb's diagnostic is issued.
  // expected-error@+4 {{variable length arrays are not supported for the current target}}
  // expected-warning@+3 {{variable length arrays in C++ are a Clang extension}}
  // expected-note@+2 {{function parameter 'b' with unknown value cannot be used in a constant expression}}
  // expected-note@+1 {{called by 'vla_bound'}}
  int &ref = backing, arr[vb(b)];
  (void)ref;
  (void)arr;
}

void constexpr_var_init(bool b, int &x) {
#pragma omp target map(tofrom: x)
  {
    constexpr int v = cf(false);
    x = v;
  }
}
void case_label(bool b, int &x) {
#pragma omp target map(tofrom: x)
  {
    switch (x) {
    case cf(false):
      x = 0;
    }
  }
}
void runtime_call(bool b, int &x) {
#pragma omp target map(tofrom: x)
  {
    x = cr(b); // expected-note {{called by 'runtime_call'}}
  }
}
void constexpr_pointer(bool b, int &x) {
#pragma omp target map(tofrom: x)
  {
    constexpr auto fp = &cp;
    x = fp(b); // expected-note {{called by 'constexpr_pointer'}}
  }
}
void consteval_pointer(bool b, int &x) {
#pragma omp target map(tofrom: x)
  {
    x = get_cp()(b); // expected-note {{called by 'consteval_pointer'}}
  }
}
void global_constexpr_pointer(bool b, int &x) {
#pragma omp target map(tofrom: x)
  {
    x = global_cp(b); // expected-note {{called by 'global_constexpr_pointer'}}
  }
}
void pointer_in_struct(bool b, int &x) {
#pragma omp target map(tofrom: x)
  {
    constexpr HoldsPointer h{&cp};
    x = h.fp(b); // expected-note {{called by 'pointer_in_struct'}}
  }
}
void pointer_in_array(bool b, int &x) {
#pragma omp target map(tofrom: x)
  {
    x = table[1](b); // expected-note 2 {{called by 'pointer_in_array'}}
  }
}
void pointer_to_constant_var(bool b, int &x) {
#pragma omp target map(tofrom: x)
  {
    x = holder_ptr->fp(b); // expected-note {{called by 'pointer_to_constant_var'}}
  }
}
void pointer_in_union(bool b, int &x) {
#pragma omp target map(tofrom: x)
  {
    constexpr PointerUnion u{&cp};
    x = u.fp(b); // expected-note {{called by 'pointer_in_union'}}
  }
}
void unused_pointer(bool b, int &x) {
#pragma omp target map(tofrom: x)
  {
    constexpr auto fp = &cu;
    x = 0;
  }
}
void member_pointer(bool b, int &x) {
#pragma omp target map(tofrom: x)
  {
    constexpr auto mp = &WithMember::mf;
    x = (WithMember{}.*mp)(b); // expected-note {{called by 'member_pointer'}}
  }
}
void vla_bound_call(bool b, int &x) {
#pragma omp target map(tofrom: x)
  {
    // expected-note@+1 {{called by 'vla_bound_call'}} expected-note@+1 {{which is called by 'vla_bound_call'}}
    vla_bound(b);
  }
}
