#ifndef LLVM_CLANG_TOOLS_EXTRA_TEST_CLANG_TIDY_CHECKERS_INPUTS_STD_TYPES_EXPECTED_H_
#define LLVM_CLANG_TOOLS_EXTRA_TEST_CLANG_TIDY_CHECKERS_INPUTS_STD_TYPES_EXPECTED_H_

/// Minimal mock of `std::expected`, enough for smoke tests of the check.
/// The model is tested more thoroughly, with more realistic mocks, in
/// clang/unittests/Analysis/FlowSensitive/UncheckedExpectedAccessModelTest.cpp.

namespace std {

template <class E> class unexpected {
public:
  explicit unexpected(E e);
};

template <class T, class E> class expected {
public:
  expected();
  template <class U, class G> expected(const expected<U, G> &x);

  template <class G> expected &operator=(const unexpected<G> &e);

  const T *operator->() const;
  const T &operator*() const;
  explicit operator bool() const;
  bool has_value() const;
  const T &value() const;
  const E &error() const;

  template <class... Args> T &emplace(Args &&...args);

  // Defined, so that it can be called with lambdas, whose types have no
  // linkage.
  template <class F>
  auto transform(F &&f) const -> expected<decltype(f(**this)), E> {
    return {};
  }

  template <class T2, class E2>
  friend bool operator==(const expected &x, const expected<T2, E2> &y);
  template <class T2> friend bool operator==(const expected &x, const T2 &v);
  template <class E2>
  friend bool operator==(const expected &x, const unexpected<E2> &e);
};

} // namespace std

#endif // LLVM_CLANG_TOOLS_EXTRA_TEST_CLANG_TIDY_CHECKERS_INPUTS_STD_TYPES_EXPECTED_H_
