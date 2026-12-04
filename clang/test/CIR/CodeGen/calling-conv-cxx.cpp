// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++17 -fcxx-exceptions -fexceptions -mconstructor-aliases -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++17 -fcxx-exceptions -fexceptions -mconstructor-aliases -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++17 -fcxx-exceptions -fexceptions -mconstructor-aliases -emit-llvm %s -o %t-ogcg.ll
// RUN: FileCheck --input-file=%t-ogcg.ll %s --check-prefix=LLVM

struct Base {
  Base() __attribute__((ms_abi));
  ~Base() __attribute__((ms_abi));
  int method(int x) __attribute__((ms_abi));
  virtual int virt(int x) __attribute__((ms_abi));
  static int stat(int x) __attribute__((ms_abi));
  int member;
};

int call_method(Base *b, int x) { return b->method(x); }
int call_virtual(Base *b, int x) { return b->virt(x); }
int call_static(int x) { return Base::stat(x); }

typedef int (__attribute__((ms_abi)) Base::*MemFn)(int);
int call_member_pointer(Base *b, MemFn pm, int x) { return (b->*pm)(x); }

void construct_and_destroy() { Base b; }

int may_throw(int x) __attribute__((ms_abi));
int call_in_try(int x) {
  try {
    return may_throw(x);
  } catch (...) {
    return 0;
  }
}

int call_lambda(int x) {
  auto l = [](int y) __attribute__((ms_abi)) { return y; };
  return l(x);
}

struct A {
  virtual int f(int x) __attribute__((ms_abi));
  int a;
};
struct B {
  virtual int g(int x) __attribute__((ms_abi));
  int b;
};
struct C : A, B {
  int g(int x) override __attribute__((ms_abi));
};
int C::g(int x) { return x; }

struct Aliased {
  Aliased() __attribute__((ms_abi));
  ~Aliased() __attribute__((ms_abi));
  int member;
};
Aliased::Aliased() : member(0) {}
Aliased::~Aliased() {}
void construct_and_destroy_aliased() { Aliased a; }

// CIR-LABEL: cir.func {{.*}}@_Z11call_methodP4Basei(
// CIR:         cir.call @_ZN4Base6methodEi({{.*}}cc(win64)
// CIR:       cir.func private @_ZN4Base6methodEi({{.*}}cc(win64)

// CIR-LABEL: cir.func {{.*}}@_Z12call_virtualP4Basei(
// CIR:         cir.call %{{.*}}({{.*}}cc(win64)

// CIR-LABEL: cir.func {{.*}}@_Z11call_statici(
// CIR:         cir.call @_ZN4Base4statEi({{.*}}cc(win64)
// CIR:       cir.func private @_ZN4Base4statEi({{.*}}cc(win64)

// CIR-LABEL: cir.func {{.*}}@_Z19call_member_pointer
// CIR:         cir.call %{{.*}}({{.*}}cc(win64)

// CIR-LABEL: cir.func {{.*}}@_Z21construct_and_destroyv(
// CIR:         cir.call @_ZN4BaseC1Ev({{.*}}cc(win64)
// CIR:         cir.call @_ZN4BaseD1Ev({{.*}}cc(win64)
// CIR:       cir.func private unnamed_addr @_ZN4BaseC1Ev({{.*}}cc(win64)
// CIR:       cir.func private unnamed_addr @_ZN4BaseD1Ev({{.*}}cc(win64)

// CIR-LABEL: cir.func {{.*}}@_Z11call_in_tryi(
// CIR:         cir.call @_Z9may_throwi({{.*}}cc(win64)
// CIR:       cir.func private @_Z9may_throwi({{.*}}cc(win64)

// CIR-LABEL: cir.func {{.*}}@_Z11call_lambdai(
// CIR:         cir.call @_ZZ11call_lambdaiENK3$_0clEi({{.*}}cc(win64)
// CIR:       cir.func {{.*}}@_ZZ11call_lambdaiENK3$_0clEi({{.*}}cc(win64)

// CIR-DAG: cir.func {{.*}}@_ZN1C1gEi(%arg0{{.*}}cc(win64)
// CIR-DAG: cir.func {{.*}}@_ZThn16_N1C1gEi({{.*}}cc(win64)
// CIR-DAG: cir.call @_ZN1C1gEi({{.*}}cc(win64)
// CIR-DAG: cir.func private unnamed_addr @_ZN1A1fEi({{.*}}cc(win64)
// CIR-DAG: cir.func {{.*}}@_ZN7AliasedC2Ev({{.*}}cc(win64)
// CIR-DAG: cir.func {{.*}}@_ZN7AliasedC1Ev({{.*}}alias(@_ZN7AliasedC2Ev) cc(win64)
// CIR-DAG: cir.func {{.*}}@_ZN7AliasedD2Ev({{.*}}cc(win64)
// CIR-DAG: cir.func {{.*}}@_ZN7AliasedD1Ev({{.*}}alias(@_ZN7AliasedD2Ev) cc(win64)
// CIR-DAG: cir.call @_ZN7AliasedC1Ev({{.*}}cc(win64)
// CIR-DAG: cir.call @_ZN7AliasedD1Ev({{.*}}cc(win64)

// LLVM-DAG: @_ZN7AliasedC1Ev = unnamed_addr alias void (ptr), ptr @_ZN7AliasedC2Ev
// LLVM-DAG: @_ZN7AliasedD1Ev = unnamed_addr alias void (ptr), ptr @_ZN7AliasedD2Ev

// LLVM-LABEL: define {{.*}}@_Z11call_methodP4Basei(
// LLVM:         call win64cc noundef i32 @_ZN4Base6methodEi(ptr noundef nonnull align 8 dereferenceable(12) %{{.*}}, i32 noundef %{{.*}})
// LLVM:       declare win64cc noundef i32 @_ZN4Base6methodEi(ptr noundef nonnull align 8 dereferenceable(12), i32 noundef)

// LLVM-LABEL: define {{.*}}@_Z12call_virtualP4Basei(
// LLVM:         call win64cc noundef i32 %{{.*}}(ptr noundef nonnull align 8 dereferenceable(12) %{{.*}}, i32 noundef %{{.*}})

// LLVM-LABEL: define {{.*}}@_Z11call_statici(
// LLVM:         call win64cc noundef i32 @_ZN4Base4statEi(i32 noundef %{{.*}})
// LLVM:       declare win64cc noundef i32 @_ZN4Base4statEi(i32 noundef)

// LLVM-LABEL: define {{.*}}@_Z19call_member_pointer
// LLVM:         call win64cc noundef i32 %{{.*}}(ptr noundef nonnull align 8 dereferenceable(12) %{{.*}}, i32 noundef %{{.*}})

// LLVM-LABEL: define {{.*}}@_Z21construct_and_destroyv(
// LLVM:         call win64cc void @_ZN4BaseC1Ev(ptr noundef nonnull align 8 dereferenceable(12) %{{.*}})
// LLVM:         call win64cc void @_ZN4BaseD1Ev(ptr noundef nonnull align 8 dead_on_return(12) dereferenceable(12) %{{.*}})
// LLVM:       declare win64cc void @_ZN4BaseC1Ev(ptr noundef nonnull align 8 dereferenceable(12))
// LLVM:       declare win64cc void @_ZN4BaseD1Ev(ptr noundef nonnull align 8 dead_on_return(12) dereferenceable(12))

// LLVM-LABEL: define {{.*}}@_Z11call_in_tryi(
// LLVM:         invoke win64cc noundef i32 @_Z9may_throwi(i32 noundef %{{.*}})
// LLVM:       declare win64cc noundef i32 @_Z9may_throwi(i32 noundef)

// LLVM-LABEL: define {{.*}}@_Z11call_lambdai(
// LLVM:         call win64cc noundef i32 @"_ZZ11call_lambdaiENK3$_0clEi"(ptr noundef nonnull align 1 dereferenceable(1) %{{.*}}, i32 noundef %{{.*}})
// LLVM:       define internal win64cc noundef i32 @"_ZZ11call_lambdaiENK3$_0clEi"(ptr noundef nonnull align 1 dereferenceable(1) %{{.*}}, i32 noundef %{{.*}})

// LLVM-DAG: define dso_local win64cc noundef i32 @_ZN1C1gEi(
// LLVM-DAG: define dso_local win64cc noundef i32 @_ZThn16_N1C1gEi(
// LLVM-DAG: tail call win64cc noundef i32 @_ZN1C1gEi(
// LLVM-DAG: declare win64cc noundef i32 @_ZN1A1fEi(
// LLVM-DAG: define dso_local win64cc void @_ZN7AliasedC2Ev(
// LLVM-DAG: define dso_local win64cc void @_ZN7AliasedD2Ev(
// LLVM-DAG: call win64cc void @_ZN7AliasedC1Ev(
// LLVM-DAG: call win64cc void @_ZN7AliasedD1Ev(
