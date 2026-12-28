namespace GH226788{
  template <int> struct index {};
  template <class, class...> struct V {
    template <int I> V(index<I>);
    template <class = void> V(index<0>);
    void f() { V(/*HERE*/); }
    // RUN: %clang_cc1 -std=c++17 -fsyntax-only -code-completion-at=%s:5:18 %s
  };
}
