// UNSUPPORTED: target={{.*windows-msvc.*}}

// RUN: %clangxx_cfi -std=c++17 -o %t %s
// RUN: %run %t a
// RUN: %run %t b
// RUN: %run %t c
// RUN: %run %t d
// RUN: %run %t e
// RUN: %run %t f
// RUN: %expect_crash %run %t g
// RUN: %expect_crash %run %t h
// RUN: %expect_crash %run %t i

// RUN: %clangxx_cfi_diag -std=c++17 -o %t2 %s
// RUN: %run %t2 g 2>&1 | FileCheck --check-prefix=G %s
// RUN: %run %t2 h 2>&1 | FileCheck --check-prefix=H %s
// RUN: %run %t2 i 2>&1 | FileCheck --check-prefix=I %s

#include <assert.h>
#include <string.h>

struct Base {
  virtual int v() { return 1; }
  virtual int vn() noexcept { return 2; }
};

struct Derived : Base {
  int v() noexcept override { return 3; }
  int vn() noexcept override { return 4; }
};

struct S {
  int f() noexcept { return 10; }
  int fc() const noexcept { return 11; }
  void fv() noexcept {}
  void fparam(void (*)() noexcept) noexcept {}
};

struct T {
  int f() noexcept { return 20; }
};

namespace {
struct Local {
  int f() noexcept { return 30; }
};
} // namespace

template <typename To, typename From> To bitcast(From f) {
  assert(sizeof(To) == sizeof(From));
  To t;
  memcpy(&t, &f, sizeof(f));
  return t;
}

__attribute__((noinline)) int call_s(S *s, int (S::*p)()) { return (s->*p)(); }

__attribute__((noinline)) int call_s_noexcept(S *s, int (S::*p)() noexcept) {
  return (s->*p)();
}

__attribute__((noinline)) int call_s_const(const S *s, int (S::*p)() const) {
  return (s->*p)();
}

__attribute__((noinline)) int call_base(Base *b, int (Base::*p)()) {
  return (b->*p)();
}

__attribute__((noinline)) int call_local(Local *l, int (Local::*p)()) {
  return (l->*p)();
}

__attribute__((noinline)) void call_param(S *s, void (S::*p)(void (*)())) {
  (s->*p)(nullptr);
}

int main(int argc, char **argv) {
  S s;
  Derived d;
  Local l;

  switch (argv[1][0]) {
  case 'a':
    // Non-virtual noexcept method called through non-noexcept PMF.
    assert(call_s(&s, &S::f) == 10);
    break;
  case 'b':
    // Non-virtual noexcept method called through noexcept PMF.
    assert(call_s_noexcept(&s, &S::f) == 10);
    break;
  case 'c':
    // Const noexcept method called through const non-noexcept PMF.
    assert(call_s_const(&s, &S::fc) == 11);
    break;
  case 'd':
    // Virtual noexcept method called through non-noexcept base PMF.
    assert(call_base(&d, &Base::vn) == 4);
    break;
  case 'e':
    // noexcept override of non-noexcept base virtual method called through
    // base PMF.
    assert(call_base(&d, &Base::v) == 3);
    break;
  case 'f':
    // Internal-linkage class noexcept method called through non-noexcept PMF.
    assert(call_local(&l, &Local::f) == 30);
    break;
  case 'g':
    // Signature mismatch on noexcept methods must still fail CFI.
    // G: runtime error: control flow integrity check for type 'int (S::*)()' failed during non-virtual pointer to member function call
    // G: SUMMARY: UndefinedBehaviorSanitizer: cfi-mfcall
    call_s(&s, bitcast<int (S::*)()>(&S::fv));
    break;
  case 'h':
    // Class mismatch on noexcept methods must still fail CFI.
    // H: runtime error: control flow integrity check for type 'int (S::*)()' failed during non-virtual pointer to member function call
    // H: SUMMARY: UndefinedBehaviorSanitizer: cfi-mfcall
    call_s(&s, bitcast<int (S::*)()>(&T::f));
    break;
  case 'i':
    // Nested parameter noexcept mismatch must still fail CFI (C++17
    // [conv.fctptr] only converts top-level noexcept).
    // I: runtime error: control flow integrity check for type 'void (S::*)(void (*)())' failed during non-virtual pointer to member function call
    // I: SUMMARY: UndefinedBehaviorSanitizer: cfi-mfcall
    call_param(&s, bitcast<void (S::*)(void (*)())>(&S::fparam));
    break;
  }
}
