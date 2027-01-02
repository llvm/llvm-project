// RUN: %check_clang_tidy -std=c11-or-later %s misc-static-assert %t
// RUN: %check_clang_tidy -std=c11-or-later %s misc-static-assert %t -- -- -DC23_ASSERT
// RUN: clang-tidy %s -checks=-*,misc-static-assert -- -std=c99 | count 0

void abort(void) {}
#ifdef NDEBUG
#define assert(x) 1
#elif defined(C23_ASSERT)
// Same form as the GNU C23 assert of glibc 2.44.
_Bool assert_single_arg(_Bool);
#define assert(...)                                                            \
  ((void)sizeof(assert_single_arg(__VA_ARGS__)), __extension__({               \
     if (__VA_ARGS__)                                                          \
       ;                                                                       \
     else                                                                      \
       abort();                                                                \
   }))
#else
#define assert(x)                                                              \
  if (!(x))                                                                    \
  abort()
#endif

void f(void) {
  int x = 1;
  assert(x == 0);
  // CHECK-FIXES: assert(x == 0);

  #define static_assert(x, msg) _Static_assert(x, msg)
  assert(11 == 5 + 6);
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: found 'assert()' that could be
  // CHECK-FIXES: static_assert(11 == 5 + 6, "");
  #undef static_assert

  assert(10 == 5 + 5);
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: found 'assert()' that could be
  // CHECK-FIXES: static_assert(10 == 5 + 5, "");
}

void conditionalInArgument(int n) {
  assert(1 ? n : 0);
  // CHECK-FIXES: assert(1 ? n : 0);

  assert(1 ? 1 : 0);
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: found 'assert()' that could be
  // CHECK-FIXES: static_assert(1 ? 1 : 0, "");
}
