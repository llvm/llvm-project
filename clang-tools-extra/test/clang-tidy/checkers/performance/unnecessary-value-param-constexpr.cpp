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

template <class I, class... Args>
void beforePack(I it, Args... args) {
  // CHECK-MESSAGES: :[[@LINE-1]]:19: warning: the parameter 'it'
  // CHECK-FIXES: void beforePack(const I& it, Args... args) {
  read(it);
}

template <class... Args, class I>
void afterPack(int, Args... args, I it) {
  // CHECK-FIXES: void afterPack(int, Args... args, I it) {
  if constexpr (sizeof...(args) == 1)
    it.advance();
  else
    read(it);
}

template <class I, class... Args>
void mutatedBeforePack(I it, Args... args) {
  // CHECK-FIXES: void mutatedBeforePack(I it, Args... args) {
  if constexpr (sizeof...(args) == 1)
    it.advance();
  else
    read(it);
}

void usePacks(const Iter &i) {
  beforePack(i);
  beforePack(i, 1);
  afterPack<>(0, i);
  afterPack<int>(0, 1, i);
  mutatedBeforePack(i);
  mutatedBeforePack(i, 1);
}

template <bool Forward, class I>
void redeclared(I it) {
  // CHECK-FIXES: void redeclared(I it) {
  if constexpr (Forward)
    it.advance();
  else
    read(it);
}

void useRedeclared(const Iter &i) {
  redeclared<true>(i);
  redeclared<false>(i);
}

struct Friend {
  friend void redeclared<true, Iter>(Iter);
};
