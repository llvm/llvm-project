// RUN: %check_clang_tidy %s google-build-explicit-make-pair %t

#include <string>
#include <utility>

template <typename T>
void templ(T a, T b) {
  std::make_pair<T, unsigned>(a, b);
  std::make_pair<int, int>(1, 2);
// CHECK-MESSAGES: :[[@LINE-1]]:3: warning: for C++11-compatibility, omit template arguments from 'make_pair'
// CHECK-FIXES: std::make_pair(1, 2);
}

template <typename T>
int t();

void test(int i) {
  std::make_pair<int, int>(i, i);
// CHECK-MESSAGES: :[[@LINE-1]]:3: warning: for C++11-compatibility, omit template arguments from 'make_pair'
// CHECK-FIXES: std::make_pair(i, i);

  std::make_pair<unsigned, int>(i, i);
// CHECK-MESSAGES: :[[@LINE-1]]:3: warning: for C++11-compatibility, use 'pair' directly
// CHECK-FIXES: std::pair<unsigned, int>(i, i);

  std::make_pair<int, unsigned>(i, i);
// CHECK-MESSAGES: :[[@LINE-1]]:3: warning: for C++11-compatibility, use 'pair' directly
// CHECK-FIXES: std::pair<int, unsigned>(i, i);

  // 'std::make_pair("a", i)' would deduce 'std::pair<const char *, int>'.
  std::make_pair<std::string, int>("a", i);
// CHECK-MESSAGES: :[[@LINE-1]]:3: warning: for C++11-compatibility, use 'pair' directly
// CHECK-FIXES: std::pair<std::string, int>("a", i);

  // No fix: 'std::pair' needs both template arguments.
  std::make_pair<std::string>("a", i);
// CHECK-MESSAGES: :[[@LINE-1]]:3: warning: for C++11-compatibility, use 'pair' directly
// CHECK-FIXES: std::make_pair<std::string>("a", i);

  std::make_pair<std::string, int>(std::string("a"), i);
// CHECK-MESSAGES: :[[@LINE-1]]:3: warning: for C++11-compatibility, omit template arguments from 'make_pair'
// CHECK-FIXES: std::make_pair(std::string("a"), i);

#define M std::make_pair<int, unsigned>(i, i);
M
// CHECK-MESSAGES: :[[@LINE-1]]:1: warning: for C++11-compatibility, use 'pair' directly
// Can't fix in macros.
// CHECK-FIXES: #define M std::make_pair<int, unsigned>(i, i);
// CHECK-FIXES-NEXT: M

  templ(i, i);
  templ(1U, 2U);

  std::make_pair(i, 1); // no-warning
  std::make_pair(t<int>, 1);
}
