// RUN: %clang_cc1 -emit-llvm -triple %itanium_abi_triple %s -o - | FileCheck --implicit-check-not=linkonce_odr %s

template<typename T>
struct X {
  void f(T) { }
  void f(char) { }
  
  void g(T) { }
  
  void h(T) { }
};

void foo(X<int> &xi, X<float> *xfp, int i, float f) {
  // CHECK: linkonce_odr{{.*}}@_ZN1XIiE1fEi(
  xi.f(i);

  // CHECK: linkonce_odr{{.*}}@_ZN1XIiE1gEi(
  xi.g(f);

  // CHECK: linkonce_odr{{.*}}@_ZN1XIfE1fEf(
  xfp->f(f);
}



