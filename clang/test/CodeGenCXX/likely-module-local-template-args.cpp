// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: %clang_cc1 -triple arm64-apple-macosx14.0.0 -std=c++20 -emit-llvm -o - %t/main.cpp | FileCheck %s
// RUN: %clang_cc1 -triple arm64-apple-macosx14.0.0 -std=c++20 -emit-llvm -fno-module-local-hints -o - %t/main.cpp | FileCheck %s --check-prefix=NOHINTS

//--- hdr.h
struct HdrStruct {};
enum class HdrEnum { X };
template <class T> int hdr_size(T) { return sizeof(T); }
template <class T> int hdr_ty() { return 1; }
template <class F> int hdr_call(F f) { return f(); }
template <int (*F)()> int hdr_callp() { return F(); }
template <int *P> int hdr_varp() { return *P; }
template <template <class> class C> int hdr_tt() { return sizeof(C<int>); }
template <class... Ts> int hdr_pack(Ts...) { return sizeof...(Ts); }
template <class T> int hdr_inner(T) {
  return [] { return (int)sizeof(T); }();
}
template <class T> struct HdrBox {
  T t;
  int get() { return sizeof(t); }
  struct Inner {
    int f() { return sizeof(T); }
  };
};
template <class T> struct HdrWrap {};
struct HdrDeclared; // forward declare
int hdr_declared_fn(); // forward declare

//--- main.cpp
#include "hdr.h"

struct Local {};
enum class LocalEnum { A };
template <class T> struct LocalBox { T t; };

// A plain function, never marked.
int local_fn() { return 1; }
// CHECK: define {{.*}} @_Z8local_fnv() #[[OFF:[0-9]+]]

// === (1) defined in main.cpp ===

// An inline function defined in main.cpp is marked.
inline int main_inline() { return 1; }
int test_inline() { return main_inline(); }
// CHECK-DAG: define linkonce_odr {{.*}} @_Z11main_inlinev() #[[ON:[0-9]+]]

// === (2) defined in hdr.h, instantiated with an entity from main.cpp ===

// A lambda closure type (in an inline function, otherwise it's already internal linkage).
inline int with_lambda() { return hdr_call([] { return 2; }); }
int test_lambda() { return with_lambda(); }
// CHECK-DAG: define linkonce_odr {{.*}} @_Z8hdr_callIZ11with_lambdavEUlvE_EiT_({{.*}}) #[[ON]]

// A class type.
int test_class() { return hdr_size(Local()) + hdr_size(HdrStruct()); }
// CHECK-DAG: define linkonce_odr {{.*}} @_Z8hdr_sizeI5LocalEiT_({{.*}}) #[[ON]]
// CHECK-DAG: define linkonce_odr {{.*}} @_Z8hdr_sizeI9HdrStructEiT_({{.*}}) #[[OFF]]

// A pointer to a class.
int test_pointer() { return hdr_size((Local *)nullptr); }
// CHECK-DAG: define linkonce_odr {{.*}} @_Z8hdr_sizeIP5LocalEiT_({{.*}}) #[[ON]]

// A header class template specialized with a main.cpp class.
int test_hdr_specialization() { return hdr_size(HdrBox<Local>()); }
// CHECK-DAG: define linkonce_odr {{.*}} @_Z8hdr_sizeI6HdrBoxI5LocalEEiT_({{.*}}) #[[ON]]

// A function as a non-type argument.
int test_function() { return hdr_callp<local_fn>(); }
// CHECK-DAG: define linkonce_odr {{.*}} @_Z9hdr_callpIXadL_Z8local_fnvEEEiv() #[[ON]]

// A class template as a template template argument.
int test_template() { return hdr_tt<LocalBox>(); }
// CHECK-DAG: define linkonce_odr {{.*}} @_Z6hdr_ttI8LocalBoxEiv() #[[ON]]

// A pack element.
int test_pack() { return hdr_pack(1, Local()); }
// CHECK-DAG: define linkonce_odr {{.*}} @_Z8hdr_packIJi5LocalEEiDpT_({{.*}}) #[[ON]]

// A member function of a header class template specialization.
int test_member() { return HdrBox<Local>().get() + HdrBox<int>().get(); }
// CHECK-DAG: define linkonce_odr {{.*}} @_ZN6HdrBoxI5LocalE3getEv({{.*}}) #[[ON]]
// CHECK-DAG: define linkonce_odr {{.*}} @_ZN6HdrBoxIiE3getEv({{.*}}) #[[OFF]]

// An enum.
int test_enum() { return hdr_ty<LocalEnum>() + hdr_ty<HdrEnum>(); }
// CHECK-DAG: define linkonce_odr {{.*}} @_Z6hdr_tyI9LocalEnumEiv() #[[ON]]
// CHECK-DAG: define linkonce_odr {{.*}} @_Z6hdr_tyI7HdrEnumEiv() #[[OFF]]

// An array element type.
int test_array() { return hdr_ty<Local[2]>(); }
// CHECK-DAG: define linkonce_odr {{.*}} @_Z6hdr_tyIA2_5LocalEiv() #[[ON]]

// A reference.
int test_reference() { return hdr_ty<Local &>(); }
// CHECK-DAG: define linkonce_odr {{.*}} @_Z6hdr_tyIR5LocalEiv() #[[ON]]

// A function type's parameter.
int test_function_type() { return hdr_ty<int(Local)>(); }
// CHECK-DAG: define linkonce_odr {{.*}} @_Z6hdr_tyIFi5LocalEEiv() #[[ON]]

// A member pointer's class.
int test_member_pointer_class() {
  return hdr_ty<int Local::*>() + hdr_ty<int HdrStruct::*>();
}
// CHECK-DAG: define linkonce_odr {{.*}} @_Z6hdr_tyIM5LocaliEiv() #[[ON]]
// CHECK-DAG: define linkonce_odr {{.*}} @_Z6hdr_tyIM9HdrStructiEiv() #[[OFF]]

// A member pointer's pointee type.
int test_member_pointer_pointee() { return hdr_ty<Local HdrStruct::*>(); }
// CHECK-DAG: define linkonce_odr {{.*}} @_Z6hdr_tyIM9HdrStruct5LocalEiv() #[[ON]]

// Nested class template specializations.
int test_nested_specialization() {
  return hdr_ty<HdrWrap<HdrBox<Local>>>() + hdr_ty<HdrWrap<HdrBox<int>>>();
}
// CHECK-DAG: define linkonce_odr {{.*}} @_Z6hdr_tyI7HdrWrapI6HdrBoxI5LocalEEEiv() #[[ON]]
// CHECK-DAG: define linkonce_odr {{.*}} @_Z6hdr_tyI7HdrWrapI6HdrBoxIiEEEiv() #[[OFF]]

// A lambda inside a header function template.
int test_inner_lambda() { return hdr_inner(Local()) + hdr_inner(HdrStruct()); }
// CHECK-DAG: define linkonce_odr {{.*}} @_ZZ9hdr_innerI5LocalEiT_ENKUlvE_clEv({{.*}}) #[[ON]]
// CHECK-DAG: define linkonce_odr {{.*}} @_ZZ9hdr_innerI9HdrStructEiT_ENKUlvE_clEv({{.*}}) #[[OFF]]

// A member function of a class nested in a header class template.
int test_nested_class() {
  return HdrBox<Local>::Inner().f() + HdrBox<int>::Inner().f();
}
// CHECK-DAG: define linkonce_odr {{.*}} @_ZN6HdrBoxI5LocalE5Inner1fEv({{.*}}) #[[ON]]
// CHECK-DAG: define linkonce_odr {{.*}} @_ZN6HdrBoxIiE5Inner1fEv({{.*}}) #[[OFF]]

// === (3) forward-declared in hdr.h ===

// Declared but not defined in main.cpp -> no hint.
struct Fwd;
int fwd_fn();
int test_fwd() { return hdr_ty<Fwd *>() + hdr_callp<fwd_fn>(); }
// CHECK-DAG: define linkonce_odr {{.*}} @_Z6hdr_tyIP3FwdEiv() #[[OFF]]
// CHECK-DAG: define linkonce_odr {{.*}} @_Z9hdr_callpIXadL_Z6fwd_fnvEEEiv() #[[OFF]]

// Declared in hdr.h, defined in main.cpp -> hint.
struct HdrDeclared {}; // forward declaration from hdr.h
int hdr_declared_fn() { return 3; } // forward declaration from hdr.h
int test_hdr_declared() {
  return hdr_ty<HdrDeclared>() + hdr_callp<hdr_declared_fn>();
}
// CHECK-DAG: define linkonce_odr {{.*}} @_Z6hdr_tyI11HdrDeclaredEiv() #[[ON]]
// CHECK-DAG: define linkonce_odr {{.*}} @_Z9hdr_callpIXadL_Z15hdr_declared_fnvEEEiv() #[[ON]]

// A variable as a template argument: declared only -> no hint, defined -> hint.
extern int fwd_var;
int local_var = 2;
int test_var() { return hdr_varp<&fwd_var>() + hdr_varp<&local_var>(); }
// CHECK-DAG: define linkonce_odr {{.*}} @_Z8hdr_varpIXadL_Z7fwd_varEEEiv() #[[OFF]]
// CHECK-DAG: define linkonce_odr {{.*}} @_Z8hdr_varpIXadL_Z9local_varEEEiv() #[[ON]]

// Defined after use, or an uninstantiated main.cpp specialization -> hint.
struct Later;
int test_defined_later() {
  return hdr_ty<Later *>() + hdr_ty<LocalBox<char> *>();
}
struct Later {};
// CHECK-DAG: define linkonce_odr {{.*}} @_Z6hdr_tyIP5LaterEiv() #[[ON]]
// CHECK-DAG: define linkonce_odr {{.*}} @_Z6hdr_tyIP8LocalBoxIcEEiv() #[[ON]]

// CHECK: attributes #[[OFF]] = {
// CHECK-NOT: likely_module_local
// CHECK-SAME: }
// CHECK: attributes #[[ON]] = { {{.*}}likely_module_local{{.*}} }

// NOHINTS-NOT: likely_module_local
