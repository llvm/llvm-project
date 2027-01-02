#ifndef LLVM_CLANG_TOOLS_EXTRA_TEST_CLANG_TIDY_CHECKERS_INPUTS_BDE_TYPES_BSL_EXPECTED_H_
#define LLVM_CLANG_TOOLS_EXTRA_TEST_CLANG_TIDY_CHECKERS_INPUTS_BDE_TYPES_BSL_EXPECTED_H_

/// Minimal mock of `bsl::expected` (https://github.com/bloomberg/bde), enough
/// for smoke tests of the check. The model is tested more thoroughly, with more
/// realistic mocks, in
/// clang/unittests/Analysis/FlowSensitive/UncheckedExpectedAccessModelTest.cpp.

namespace bsl {

template <class T, class E> class Expected_Base {
public:
  const T *operator->() const;
  const T &operator*() const;
  bool has_value() const;
  const T &value() const;
  const E &error() const;
};

template <class E> class Expected_VoidBase {
public:
  void operator*() const;
  bool has_value() const;
  void value() const;
  const E &error() const;
};

template <class T, class E> struct Expected_BaseType {
  typedef Expected_Base<T, E> type;
};
template <class E> struct Expected_BaseType<void, E> {
  typedef Expected_VoidBase<E> type;
};

template <class T, class E>
class expected : public Expected_BaseType<T, E>::type {
public:
  expected();
  explicit operator bool() const;
};

template <class T, class E> expected<T, E> make_unexpected_error(E &&error);

} // namespace bsl

#endif // LLVM_CLANG_TOOLS_EXTRA_TEST_CLANG_TIDY_CHECKERS_INPUTS_BDE_TYPES_BSL_EXPECTED_H_
