#ifndef LLVM_CLANG_TOOLS_EXTRA_TEST_CLANG_TIDY_CHECKERS_INPUTS_TL_EXPECTED_HPP_
#define LLVM_CLANG_TOOLS_EXTRA_TEST_CLANG_TIDY_CHECKERS_INPUTS_TL_EXPECTED_HPP_

/// Minimal mock of `tl::expected` (https://github.com/TartanLlama/expected),
/// enough for smoke tests of the check. The model is tested more thoroughly,
/// with more realistic mocks, in
/// clang/unittests/Analysis/FlowSensitive/UncheckedExpectedAccessModelTest.cpp.

namespace tl {

template <class E> class unexpected {
public:
  explicit unexpected(E e);
};

template <class T, class E> class expected {
public:
  expected();

  const T *operator->() const;
  const T &operator*() const;
  explicit operator bool() const;
  bool has_value() const;
  const T &value() const;
  const E &error() const;

  // Defined, so that it can be called with lambdas, whose types have no
  // linkage.
  template <class F>
  auto map(F &&f) const -> expected<decltype(f(**this)), E> {
    return {};
  }
};

} // namespace tl

#endif // LLVM_CLANG_TOOLS_EXTRA_TEST_CLANG_TIDY_CHECKERS_INPUTS_TL_EXPECTED_HPP_
