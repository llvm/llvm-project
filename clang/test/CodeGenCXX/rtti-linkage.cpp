// RUN: %clang_cc1 %std_cxx98- %s -I%S -triple=x86_64-apple-darwin10 -emit-llvm -Wno-dynamic-exception-spec -o - | FileCheck %s -check-prefixes=CHECK,CHECK-BOTH
// RUN: %clang_cc1 %std_cxx98- %s -I%S -triple=x86_64-apple-darwin10 -emit-llvm -Wno-dynamic-exception-spec -fvisibility=hidden -o - | FileCheck %s --check-prefixes=CHECK-WITH-HIDDEN,CHECK-BOTH
// RUN: %if cir-enabled %{ %clang_cc1 %std_cxx98- %s -I%S -triple=x86_64-apple-darwin10 -fclangir -emit-llvm -Wno-dynamic-exception-spec -o - | FileCheck %s -check-prefixes=CHECK,CHECK-BOTH %}
// RUN: %if cir-enabled %{ %clang_cc1 %std_cxx98- %s -I%S -triple=x86_64-apple-darwin10 -fclangir -emit-llvm -Wno-dynamic-exception-spec -fvisibility=hidden -o - | FileCheck %s --check-prefixes=CHECK-WITH-HIDDEN,CHECK-BOTH %}

#include <typeinfo>

// CHECK-BOTH-DAG: _ZTIP1C = internal constant
// CHECK-BOTH-DAG: _ZTSP1C = internal constant
// CHECK-BOTH-DAG: _ZTI1C = internal constant
// CHECK-BOTH-DAG: _ZTS1C = internal constant
// CHECK-BOTH-DAG: _ZTIPP1C = internal constant
// CHECK-BOTH-DAG: _ZTSPP1C = internal constant
// CHECK-BOTH-DAG: _ZTIM1Ci = internal constant
// CHECK-BOTH-DAG: _ZTSM1Ci = internal constant
// CHECK-BOTH-DAG: _ZTIPM1Ci = internal constant
// CHECK-BOTH-DAG: _ZTSPM1Ci = internal constant
// CHECK-BOTH-DAG: _ZTIM1CS_ = internal constant
// CHECK-BOTH-DAG: _ZTSM1CS_ = internal constant
// CHECK-BOTH-DAG: _ZTIM1CPS_ = internal constant
// CHECK-BOTH-DAG: _ZTSM1CPS_ = internal constant
// CHECK-BOTH-DAG: _ZTIM1A1C = internal constant
// CHECK-BOTH-DAG: _ZTSM1A1C = internal constant
// CHECK-DAG: _ZTI1A = linkonce_odr constant
// CHECK-WITH-HIDDEN-DAG: _ZTI1A = linkonce_odr hidden constant
// CHECK-DAG: _ZTS1A = linkonce_odr constant
// CHECK-WITH-HIDDEN-DAG: _ZTS1A = linkonce_odr hidden constant
// CHECK-BOTH-DAG: _ZTIM1AP1C = internal constant
// CHECK-BOTH-DAG: _ZTSM1AP1C = internal constant

// CHECK-WITH-HIDDEN-DAG: _ZTSFN12_GLOBAL__N_11DEvE = internal constant
// CHECK-WITH-HIDDEN-DAG: @_ZTIPK2T4 = linkonce_odr hidden constant
// CHECK-WITH-HIDDEN-DAG: @_ZTSPK2T4 = linkonce_odr hidden constant
// CHECK-WITH-HIDDEN-DAG: @_ZTI2T4 = linkonce_odr hidden constant
// CHECK-WITH-HIDDEN-DAG: @_ZTS2T4 = linkonce_odr hidden constant
// CHECK-WITH-HIDDEN-DAG: @_ZTIZ2t5vE1A = internal constant
// CHECK-WITH-HIDDEN-DAG: @_ZTSZ2t5vE1A = internal constant
// CHECK-WITH-HIDDEN-DAG: @_ZTIZ2t6vE1A = linkonce_odr hidden constant
// CHECK-WITH-HIDDEN-DAG: @_ZTSZ2t6vE1A = linkonce_odr hidden constant
// CHECK-WITH-HIDDEN-DAG: @_ZTIPZ2t7vE1A = linkonce_odr hidden constant
// CHECK-WITH-HIDDEN-DAG: @_ZTSPZ2t7vE1A = linkonce_odr hidden constant
// CHECK-WITH-HIDDEN-DAG: @_ZTIZ2t7vE1A = linkonce_odr hidden constant
// CHECK-WITH-HIDDEN-DAG: @_ZTSZ2t7vE1A = linkonce_odr hidden constant

// CHECK-DAG: _ZTIN12_GLOBAL__N_11DE = internal constant
// CHECK-DAG: _ZTSN12_GLOBAL__N_11DE = internal constant
// CHECK-DAG: _ZTIPN12_GLOBAL__N_11DE = internal constant
// CHECK-DAG: _ZTSPN12_GLOBAL__N_11DE = internal constant
// CHECK-DAG: _ZTIFN12_GLOBAL__N_11DEvE = internal constant
// CHECK-DAG: _ZTSFN12_GLOBAL__N_11DEvE = internal constant
// CHECK-DAG: _ZTIFvN12_GLOBAL__N_11DEE = internal constant
// CHECK-DAG: _ZTSFvN12_GLOBAL__N_11DEE = internal constant
// CHECK-DAG: _ZTIPFvvE = linkonce_odr constant
// CHECK-DAG: _ZTSPFvvE = linkonce_odr constant
// CHECK-DAG: _ZTIFvvE = linkonce_odr constant
// CHECK-DAG: _ZTSFvvE = linkonce_odr constant
// CHECK-DAG: _ZTIN12_GLOBAL__N_11EE = internal constant
// CHECK-DAG: _ZTSN12_GLOBAL__N_11EE = internal constant
// CHECK-DAG: _ZTIA10_i = linkonce_odr constant
// CHECK-DAG: _ZTSA10_i = linkonce_odr constant
// CHECK-DAG: _ZTI1TILj0EE = linkonce_odr constant
// CHECK-DAG: _ZTI1TILj1EE = weak_odr constant
// CHECK-DAG: _ZTI1TILj2EE = external constant
// CHECK-DAG: _ZTIZ2t5vE1A = internal constant
// CHECK-DAG: _ZTSZ2t5vE1A = internal constant
// CHECK-DAG: _ZTI1B ={{.*}} constant
// CHECK-DAG: _ZTS1B ={{.*}} constant
// CHECK-DAG: _ZTS1F = linkonce_odr constant
// CHECK-DAG: _ZTIZ2t6vE1A = linkonce_odr constant
// CHECK-DAG: _ZTSZ2t6vE1A = linkonce_odr constant
// CHECK-DAG: _ZTIPZ2t7vE1A = linkonce_odr constant
// CHECK-DAG: _ZTSPZ2t7vE1A = linkonce_odr constant
// CHECK-DAG: _ZTIZ2t7vE1A = linkonce_odr constant
// CHECK-DAG: _ZTSZ2t7vE1A = linkonce_odr constant

// CHECK: _ZTIN12_GLOBAL__N_11DE

// A has no key function, so its RTTI data should be linkonce_odr.
struct A { };

// B has a key function defined in the translation unit, so the RTTI data should
// be emitted in this translation unit and have external linkage.
struct B : A {
  virtual void f();
};
void B::f() { }

// C is an incomplete class type, so any direct or indirect pointer types should have 
// internal linkage, as should the type info for C itself.
struct C;

void t1() {
  (void)typeid(C*);
  (void)typeid(C**);
  (void)typeid(int C::*);
  (void)typeid(int C::**);
  (void)typeid(C C::*);
  (void)typeid(C *C::*);
  (void)typeid(C A::*);
  (void)typeid(C* A::*);
}

namespace {
  // D is inside an anonymous namespace, so all type information related to D should have
  // internal linkage.
  struct D { };
  
  // E is also inside an anonymous namespace.
  enum E { };
  
};

// F has a key function defined in the translation unit, but it is inline so the RTTI
// data should be emitted with linkonce_odr linkage.
struct F {
  virtual void f();
};

inline void F::f() { }
const D getD();

const std::type_info &t2() {
  (void)typeid(const D);
  (void)typeid(D *);
  (void)typeid(D (*)());
  (void)typeid(void (*)(D));
  (void)typeid(void (*)(D&));
  // The exception specification is not part of the RTTI descriptor, so it should not have
  // internal linkage.
  (void)typeid(void (*)() throw (D));
  
  (void)typeid(E);
  
  return typeid(getD());  
}

namespace Arrays {
  struct A {
    static const int a[10];
  };
  const std::type_info &f() {
    return typeid(A::a);
  }
}

template <unsigned N> class T {
  virtual void anchor() {}
};
template class T<1>;
template <> class T<2> { virtual void anchor(); };
void t3() {
  (void) typeid(T<0>);
  (void) typeid(T<1>);
  (void) typeid(T<2>);
}

struct T4 {};
void t4(const T4 *ptr) {
  const void *value = &typeid(ptr);
}

void t5() {
  struct A {};
  const void *value = &typeid(A);
}

inline void t6() {
  struct A {};
  const void *value = &typeid(A);
}
void t6_helper() {
  t6();
}

inline void t7() {
  struct A {};
  const void *value = &typeid(A*);
}
void t7_helper() {
  t7();
}
