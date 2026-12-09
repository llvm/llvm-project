// RUN: %clang_cc1 -std=c++23 -fsyntax-only -verify %s

using size_t = decltype(sizeof(void *));

namespace std {
template <typename T> struct vector {
  T &operator[](size_t I);
};

struct string {
  const char *begin();
  const char *end();
};

} // namespace std

std::vector<std::string> getData();

void foo() {
  // Verifies we don't trigger a diagnostic from -Wdangling-gsl
  // when iterating over a temporary in C++23.
  for (auto c : getData()[0]) {
    (void)c;
  }
}

template <typename T> void danglingGslInTemplateInstantiation() {
  for (auto c : getData()[0]) {
    (void)c;
  }
}
template void danglingGslInTemplateInstantiation<int>();

template <typename T> struct vec {
  T *begin() const;
  T *end() const;
};
template <typename T> vec<T> make();
template <typename T>
const vec<T> &returnArgument(const vec<T> &v [[clang::lifetimebound]]);

template <typename T> void lifetimeboundRangeInTemplateInstantiation() {
  for (auto x : returnArgument(make<T>())) {
    (void)x;
  }
}
template void lifetimeboundRangeInTemplateInstantiation<int>();

// expected-no-diagnostics
