namespace GH200470{
  template <class T>
  void f(decltype(__uuidof(T::m)) arg) {}
  // RUN: %clang_cc1 -fsyntax-only -code-completion-at=%s:3:33 %s
}

void f(decltype());
// RUN: %clang_cc1 -fsyntax-only -code-completion-at=%s:7:17 %s
