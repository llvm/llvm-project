struct C {
  C(int);
  void g() { this->C::C(); }
  // RUN: %clang_cc1 -fms-extensions -fsyntax-only -code-completion-at=%s:3:25 %s
};
