// RUN: %clang_cc1 %s -verify -fsyntax-only

// ownership_takes and ownership_holds may name the implicit object parameter
// (index 1) of a non-static member function.

struct S {
  void release() __attribute__((ownership_takes(pool, 1)));
  void releaseConst() const __attribute__((ownership_takes(pool, 1)));
  void hold() __attribute__((ownership_holds(pool, 1)));

  // 'this' is index 1, 'p' is index 2.
  void releaseBoth(int *p) __attribute__((ownership_takes(pool, 1, 2)));
  void releaseArg(int *p) __attribute__((ownership_takes(pool, 2)));

  // ownership_returns requires an integer argument, but 'this' is a pointer.
  int *allocate() __attribute__((ownership_returns(pool, 1))); // expected-error {{'ownership_returns' attribute only applies to integer arguments}}

  // expected-error@+1 {{'ownership_takes' attribute parameter 1 is out of bounds}}
  void outOfBounds() __attribute__((ownership_takes(pool, 2)));

  // For a constructor, index 1 is the object being constructed.
  S(int *p) __attribute__((ownership_takes(pool, 1)));
  S(int *p, int) __attribute__((ownership_holds(pool, 1)));
};

// A static member function has no implicit object parameter, so index 1 is the
// first explicit parameter.
struct T {
  static void release(int *p) __attribute__((ownership_takes(pool, 1)));
};
