// RUN: %clang_cc1 -triple spir64-unknown-unknown -aux-triple x86_64-unknown-linux-gnu -std=c++20 -fsycl-is-device -fsyntax-only -verify %s

// Functions used only in constant evaluation are not diagnosed.

int vfn(int, ...);

constexpr int cf(bool b) {
  if (b)
    return vfn(1, 2);
  return 1;
}
consteval int ce(bool b) {
  if (b)
    return vfn(1, 2);
  return 2;
}
template <int N> struct S { static constexpr int value = N; };

[[clang::sycl_external]] int constexpr_var_init() {
  constexpr int v = cf(false);
  return v;
}
[[clang::sycl_external]] int const_var_init() {
  const int v = cf(false);
  return v;
}
[[clang::sycl_external]] int immediate_invocation() { return ce(false); }
[[clang::sycl_external]] int case_label(int x) {
  switch (x) {
  case cf(false):
    return 1;
  }
  return 0;
}
[[clang::sycl_external]] int template_arg() { return S<cf(false)>::value; }

constexpr int cr(bool b) {
  if (b)
    return vfn(1, 2); // expected-error {{SYCL device code does not support variadic functions}}
  return 3;
}
[[clang::sycl_external]] int runtime_call(bool b) {
  return cr(b); // expected-note {{called by 'runtime_call'}}
}

// Functions referenced by compile-time values can still be called at run time.
constexpr int cp(bool b) {
  if (b)
    return vfn(1, 2); // expected-error {{SYCL device code does not support variadic functions}}
  return 4;
}
consteval auto get_cp() { return &cp; }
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

[[clang::sycl_external]] int constexpr_pointer(bool b) {
  constexpr auto fp = &cp;
  return fp(b); // expected-note {{called by 'constexpr_pointer'}}
}
[[clang::sycl_external]] int consteval_pointer(bool b) {
  return get_cp()(b); // expected-note {{called by 'consteval_pointer'}}
}
[[clang::sycl_external]] int global_constexpr_pointer(bool b) {
  return global_cp(b); // expected-note {{called by 'global_constexpr_pointer'}}
}
[[clang::sycl_external]] int pointer_in_struct(bool b) {
  constexpr HoldsPointer h{&cp};
  return h.fp(b); // expected-note {{called by 'pointer_in_struct'}}
}
[[clang::sycl_external]] int pointer_in_array(bool b) {
  return table[1](b); // expected-note 2 {{called by 'pointer_in_array'}}
}
[[clang::sycl_external]] int pointer_to_constant_var(bool b) {
  return holder_ptr->fp(b); // expected-note {{called by 'pointer_to_constant_var'}}
}
[[clang::sycl_external]] int pointer_in_union(bool b) {
  constexpr PointerUnion u{&cp};
  return u.fp(b); // expected-note {{called by 'pointer_in_union'}}
}
[[clang::sycl_external]] int unused_pointer() {
  constexpr auto fp = &cp;
  return 0;
}

struct WithMember {
  constexpr int mf(bool b) const {
    if (b)
      return vfn(1, 2); // expected-error {{SYCL device code does not support variadic functions}}
    return 5;
  }
};
[[clang::sycl_external]] int member_pointer(bool b) {
  constexpr auto mp = &WithMember::mf;
  return (WithMember{}.*mp)(b); // expected-note {{called by 'member_pointer'}}
}

// Array bounds are visited in a declaration that also declares a constant.
int backing;
constexpr int vb(bool b) {
  if (b)
    return vfn(1, 2); // expected-error {{SYCL device code does not support variadic functions}}
  return 6;
}
[[clang::sycl_external]] void vla_bound(bool b) { // expected-note {{declared here}}
  // The bound is still walked, so vb's diagnostic is issued.
  // expected-error@+4 {{variable length arrays are not supported for the current target}}
  // expected-warning@+3 {{variable length arrays in C++ are a Clang extension}}
  // expected-note@+2 {{function parameter 'b' with unknown value cannot be used in a constant expression}}
  // expected-note@+1 {{called by 'vla_bound'}}
  int &ref = backing, arr[vb(b)];
  (void)ref;
  (void)arr;
}
