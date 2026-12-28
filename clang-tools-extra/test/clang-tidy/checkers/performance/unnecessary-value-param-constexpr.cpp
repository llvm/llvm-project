// RUN: %check_clang_tidy %s performance-unnecessary-value-param %t -std=c++17

struct Iter {
  ~Iter();
  void advance();
};
void read(const Iter &);
template <bool Forward, class I>
void rotate(I first, I middle) {
  // CHECK-FIXES: void rotate(I first, I middle) {
  if constexpr (Forward) {
    first.advance();
    middle = first;
  } else {
    read(first);
    read(middle);
  }
}
void test(const Iter &i) {
  rotate<false>(i, i);
  rotate<true>(i, i);
}

template <bool Forward, class I>
void inspect(I it) {
  // CHECK-MESSAGES: :[[@LINE-1]]:16: warning: the parameter 'it'
  // CHECK-FIXES: void inspect(const I& it) {
  if constexpr (Forward)
    read(it);
  else
    read(it);
}

void use(const Iter &i) { inspect<true>(i); }
