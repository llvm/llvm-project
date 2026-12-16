// RUN: %check_clang_tidy -std=c++11-or-later %s readability-trailing-comma %t

#include <string>
#include <vector>

enum class SingleLine2 { X1, Y1 = 1, };
// CHECK-MESSAGES: :[[@LINE-1]]:36: warning: enum should not have a trailing comma
// CHECK-FIXES: enum class SingleLine2 { X1, Y1 = 1 };

enum EnumWithAttrs {
  E1 [[deprecated]] = 1,
  E2 [[deprecated]]
};
// CHECK-MESSAGES: :[[@LINE-2]]:20: warning: enum should have a trailing comma
// CHECK-FIXES: enum EnumWithAttrs {
// CHECK-FIXES-NEXT:   E1 {{\[\[}}deprecated{{\]\]}} = 1,
// CHECK-FIXES-NEXT:   E2 {{\[\[}}deprecated{{\]\]}},
// CHECK-FIXES-NEXT: };

enum EnumWithAttrs2 {
  E3 [[deprecated]] = 1,
  E4 [[deprecated]] = 2
};
// CHECK-MESSAGES: :[[@LINE-2]]:24: warning: enum should have a trailing comma
// CHECK-FIXES: enum EnumWithAttrs2 {
// CHECK-FIXES-NEXT:   E3 {{\[\[}}deprecated{{\]\]}} = 1,
// CHECK-FIXES-NEXT:   E4 {{\[\[}}deprecated{{\]\]}} = 2,
// CHECK-FIXES-NEXT: };

enum EnumWithAttrsTrailing {
  E5 [[deprecated]] = 1,
  E6 [[deprecated]],
};

enum SingleLineAttrs { E7 [[deprecated]], E8 [[deprecated]] [[deprecated  ]] , };
// CHECK-MESSAGES: :[[@LINE-1]]:78: warning: enum should not have a trailing comma
// CHECK-FIXES: enum SingleLineAttrs { E7 {{\[\[}}deprecated{{\]\]}}, E8 {{\[\[}}deprecated{{\]\]}} {{\[\[}}deprecated  {{\]\]}}  };

enum SingleLineAttrs2 { E9 [[deprecated]], E10 [[deprecated]] = 1, };
// CHECK-MESSAGES: :[[@LINE-1]]:66: warning: enum should not have a trailing comma
// CHECK-FIXES: enum SingleLineAttrs2 { E9 {{\[\[}}deprecated{{\]\]}}, E10 {{\[\[}}deprecated{{\]\]}} = 1 };

// Template pack expansions - no warnings
template <typename T, typename... Ts>
struct Pack {
  int values[sizeof...(Ts) + 1] = {sizeof(T), sizeof(Ts)...};
};

Pack<int> one;
Pack<int, double> two;
Pack<int, double, char> three;

template <typename... Ts>
struct PackSingle {
  int values[sizeof...(Ts)] = {sizeof(Ts)...};
};

PackSingle<int> p1;
PackSingle<int, double, char> p3;

// #endif before '}' is not a missing trailing comma.
enum class color_t : unsigned {
  RED = 0,
  GREEN = 1,
  BLUE = 2,
  CYAN = 3,
#ifdef USE_MAGENTA
  LAST = CYAN,
#else
  LAST = BLUE,
#endif
};

struct WithDefault { int foo = 1; };
void takesTwo(WithDefault, int);

void emptyInitListWithDefaultMember() {
  takesTwo(WithDefault{}, 1);
  int a[] = {1,};
  // CHECK-MESSAGES: :[[@LINE-1]]:15: warning: initializer list should not have a trailing comma
  // CHECK-FIXES: int a[] = {1};
}

struct Wrap { const char *s; };
struct Pair { int a, b; };

void singleElementLines() {
  int x{123 +
        456};
  char buf[]{"abc"
             "def"};
  Wrap w{"abc"
         "def"};
  std::vector<std::string> v{"abc"
                             "def"};
}

template <typename T>
struct CountOf {
  static constexpr unsigned Value{sizeof(T) +
                                  1};
};
template struct CountOf<int>;

void multipleElementsWrapped() {
  int bin[] = {1, 2, 3,
               4, 5, 6};
  // CHECK-MESSAGES: :[[@LINE-1]]:23: warning: initializer list should have a trailing comma
  // CHECK-FIXES: 4, 5, 6,};
}

void multipleElementsMultiLine(int a, int b, int c, int d) {
  Pair p1{a +
          b,
          c +
          d};
  // CHECK-MESSAGES: :[[@LINE-1]]:12: warning: initializer list should have a trailing comma
  // CHECK-FIXES: d,};
}

void closingBraceOnOwnLine() {
  std::vector<std::string> v{
    "abc"
    "def"
  };
}

#define ID(x) x
#define CALL(a, b) ((a) + (b))

int compute(int, int, int);
struct FnPtr { int (*p)(); };

void singleElementComplexExpressions(int a, int b, bool c) {
  int nestedCall{compute(compute(1,
                                 2,
                                 3),
                         a,
                         b)};
  int ternary{c ? a
                : b};
  long cast{static_cast<long>(a +
                              b)};
  Pair pr{1, 2};
  int member{pr
                 .a};
  int commented{a + // first
                b /* second */};
  int continued{a + \
                b};
  const char *many{"abc"
                   "def"
                   "ghi"
                   "jkl"};
  FnPtr fp{[] {
    int v = 1;
    return v;
  }};
  const char *raw{R"(abc
def)"};
  int macroBegin{ID(1) +
                 2};
  int macroArg{ID(1 +
                  2)};
  int macroCall{CALL(1,
                     2)};
}

template <typename T>
T singleElementDependent(T a, T b) {
  T v{a +
      b};
  T w{
    a
  };
  // CHECK-MESSAGES: :[[@LINE-2]]:6: warning: initializer list should have a trailing comma
  // CHECK-FIXES: T w{
  // CHECK-FIXES-NEXT:   a,
  // CHECK-FIXES-NEXT: };
  return v;
}
template int singleElementDependent<int>(int, int);
