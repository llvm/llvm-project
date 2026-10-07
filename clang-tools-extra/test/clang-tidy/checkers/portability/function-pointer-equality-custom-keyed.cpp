// RUN: %check_clang_tidy -std=c++11-or-later %s portability-function-pointer-equality %t -- \
// RUN:   -config='{CheckOptions: { portability-function-pointer-equality.KeyedContainerTypes: "::std::MyCustomContainer" }}'

#include <set>

void f();

namespace std
{
template<typename T>
class MyCustomContainer {
public:
  MyCustomContainer(T myVal): val(myVal) {};
  T val;
};
}

void test_custom_container() {
  std::MyCustomContainer<void (*)()> a(&f);
  // CHECK-MESSAGES: :[[@LINE-1]]:38: warning: associative or unordered container 'a' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard [portability-function-pointer-equality]
  // CHECK-MESSAGES: :[[@LINE-2]]:38: note: consider keying on unique identifiers instead of function pointers

  std::set<void (*)()> s;
}
