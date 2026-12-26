// RUN: %check_clang_tidy -std=c++11-or-later %s portability-function-pointer-equality %t

#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

void f();
void g();

using FnPtr = void(*)();

void test_equality_static() {
  bool equal = (f == g);
  // CHECK-MESSAGES: :[[@LINE-1]]:19: warning: function pointers can unexpectedly compare equal when linked with '--icf=all', violating the C++ language standard
  // CHECK-MESSAGES: :[[@LINE-2]]:19: note: consider comparing unique identifiers instead of function pointers
  bool not_equal = (f != g);
  // CHECK-MESSAGES: :[[@LINE-1]]:23: warning: function pointers can unexpectedly compare equal when linked with '--icf=all', violating the C++ language standard
}

void test_equality(void (*fp1)(), void (*fp2)()) {
  bool equal = (fp1 == fp2);
  // CHECK-MESSAGES: :[[@LINE-1]]:21: warning: function pointers can unexpectedly compare equal when linked with '--icf=all', violating the C++ language standard
  bool not_equal = (fp1 != fp2);
  // CHECK-MESSAGES: :[[@LINE-1]]:25: warning: function pointers can unexpectedly compare equal when linked with '--icf=all', violating the C++ language standard
  bool equal2 = (fp1 == f);
  // CHECK-MESSAGES: :[[@LINE-1]]:22: warning: function pointers can unexpectedly compare equal when linked with '--icf=all', violating the C++ language standard

  void (&rf)() = f;
  void (&rg)() = g;
  bool refs = (rf == rg);
  // CHECK-MESSAGES: :[[@LINE-1]]:19: warning: function pointers can unexpectedly compare equal when linked with '--icf=all', violating the C++ language standard

  void *intermediate = reinterpret_cast<void *>(&f);
  bool cast_compare = g == reinterpret_cast<void (*)()>(intermediate);
  // CHECK-MESSAGES: :[[@LINE-1]]:25: warning: function pointers can unexpectedly compare equal when linked with '--icf=all', violating the C++ language standard

  // Null pointer comparisons and comparisons to integer literals are always allowed and cannot lead to ICF issues.
  // In particular, some standard libraries use 1/-1 as sentinel function pointer values.
  bool n1 = (f == nullptr);
  bool n2 = (f != nullptr);
  bool n3 = (nullptr == fp1);
  bool n4 = (fp1 != 0);
  bool n5 = (fp1 == static_cast<void (*)()>(nullptr));
  bool n6 = f == reinterpret_cast<void (*)()>(1) || f == (void *) (-1);
  bool n7 = f == reinterpret_cast<void (*)()>(-1);
}

class Foo
{
public:
  int MyMethod1() {
    return 1;
  }
  int MyMethod2() {
    return 2;
  }
  static void MyStaticMethod1() {
    return;
  }
  static void MyStaticMethod2() {
    return;
  }
};

void test_member_function_equality() {
  bool equal = &Foo::MyMethod1 == &Foo::MyMethod2;
  // CHECK-MESSAGES: :[[@LINE-1]]:32: warning: function pointers can unexpectedly compare equal when linked with '--icf=all', violating the C++ language standard
  bool not_equal = &Foo::MyMethod1 != &Foo::MyMethod2;
  // CHECK-MESSAGES: :[[@LINE-1]]:36: warning: function pointers can unexpectedly compare equal when linked with '--icf=all', violating the C++ language standard
  bool static_equal = &Foo::MyStaticMethod1 == &Foo::MyStaticMethod2;
  // CHECK-MESSAGES: :[[@LINE-1]]:45: warning: function pointers can unexpectedly compare equal when linked with '--icf=all', violating the C++ language standard
  bool static_not_equal = &Foo::MyStaticMethod1 != &Foo::MyStaticMethod2;
  // CHECK-MESSAGES: :[[@LINE-1]]:49: warning: function pointers can unexpectedly compare equal when linked with '--icf=all', violating the C++ language standard
  bool nullptr_compare = &Foo::MyMethod1 == nullptr;
}

bool nullptr_t_helper(decltype(nullptr) a, void (*b)()) {
  // Should not report an issue, as `a` is a nullptr.
  return a == b;
}

void test_nullptr_t() {
  nullptr_t_helper(nullptr, &f);
}

void test_unevaluated() {
  // Unevaluated/compile-time contexts cannot be affected by link-time ICF.
  sizeof(f == g);
  decltype(f != g) decltype_check;
}

// Container code ---------

void test_containers_std() {
  std::set<void (*)()> set;
  // CHECK-MESSAGES: :[[@LINE-1]]:24: warning: associative or unordered container 'set' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard
  // CHECK-MESSAGES: :[[@LINE-2]]:24: note: consider keying on unique identifiers instead of function pointers
  std::multiset<void (*)()> multiset;
  // CHECK-MESSAGES: :[[@LINE-1]]:29: warning: associative or unordered container 'multiset' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard
  std::unordered_set<void (*)()> uset;
  // CHECK-MESSAGES: :[[@LINE-1]]:34: warning: associative or unordered container 'uset' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard
  std::unordered_multiset<void (*)()> umultiset;
  // CHECK-MESSAGES: :[[@LINE-1]]:39: warning: associative or unordered container 'umultiset' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard
  std::map<void (*)(), int> map;
  // CHECK-MESSAGES: :[[@LINE-1]]:29: warning: associative or unordered container 'map' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard
  std::multimap<void (*)(), int> multimap;
  // CHECK-MESSAGES: :[[@LINE-1]]:34: warning: associative or unordered container 'multimap' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard
  std::unordered_map<void (*)(), int> umap;
  // CHECK-MESSAGES: :[[@LINE-1]]:39: warning: associative or unordered container 'umap' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard
  std::unordered_multimap<void (*)(), int> umultimap;
  // CHECK-MESSAGES: :[[@LINE-1]]:44: warning: associative or unordered container 'umultimap' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard
  const std::set<void (*)()> const_set;
  // CHECK-MESSAGES: :[[@LINE-1]]:30: warning: associative or unordered container 'const_set' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard
  std::set<FnPtr> alias_set;
  // CHECK-MESSAGES: :[[@LINE-1]]:19: warning: associative or unordered container 'alias_set' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard

  using FnMap = std::unordered_map<void (*)(), int>;
  FnMap type_aliased;
  // CHECK-MESSAGES: :[[@LINE-1]]:9: warning: associative or unordered container 'type_aliased' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard

  std::map<int, void (*)()> pointer_value_map;
  std::unordered_map<int, void (*)()> pointer_value_umap;
  const std::set<void (*)()> &my_ref = const_set;
  const std::set<void (*)()> *my_ptr = &const_set;
  const std::set<int*> intptr_set;
}

namespace std
{
void test_containers_namespace() {
  set<void (*)()> my_set;
  // CHECK-MESSAGES: :[[@LINE-1]]:19: warning: associative or unordered container 'my_set' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard
  unordered_set<void (*)()> my_uset;
  // CHECK-MESSAGES: :[[@LINE-1]]:29: warning: associative or unordered container 'my_uset' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard
  map<void (*)(), int> my_map;
  // CHECK-MESSAGES: :[[@LINE-1]]:24: warning: associative or unordered container 'my_map' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard
  unordered_map<void (*)(), int> my_umap;
  // CHECK-MESSAGES: :[[@LINE-1]]:34: warning: associative or unordered container 'my_umap' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard

  vector<void (*)()> my_vec;
  map<int, void (*)()> my_map2;
}
}

struct S {
  std::set<void (*)()> member;
  // CHECK-MESSAGES: :[[@LINE-1]]:24: warning: associative or unordered container 'member' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard
};

std::set<void (*)()> global_set;
// CHECK-MESSAGES: :[[@LINE-1]]:22: warning: associative or unordered container 'global_set' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard

void test_param(std::set<void (*)()> param_set) {}
// CHECK-MESSAGES: :[[@LINE-1]]:38: warning: associative or unordered container 'param_set' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard

void test_unnamed_param(std::set<void (*)()>);
// CHECK-MESSAGES: :[[@LINE-1]]:45: warning: associative or unordered container with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard
// CHECK-MESSAGES: :[[@LINE-2]]:45: note: consider keying on unique identifiers instead of function pointers

std::set<void (*)()> returns_set();

template <typename T>
bool generic_eq(T a, T b) {
  return a == b;
  // CHECK-MESSAGES: :[[@LINE-1]]:12: warning: function pointers can unexpectedly compare equal when linked with '--icf=all', violating the C++ language standard
}

template <typename T>
void generic_set() {
  std::set<T> s;
  // CHECK-MESSAGES: :[[@LINE-1]]:15: warning: associative or unordered container 's' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard
}

template <typename T>
void non_dependent_in_template() {
  bool b = (f == g);
  // CHECK-MESSAGES: :[[@LINE-1]]:15: warning: function pointers can unexpectedly compare equal when linked with '--icf=all', violating the C++ language standard
  std::set<void (*)()> s;
  // CHECK-MESSAGES: :[[@LINE-1]]:24: warning: associative or unordered container 's' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard
}

void test_templates() {
  generic_eq(f, g);
  generic_set<void (*)()>();
  non_dependent_in_template<int>();
  non_dependent_in_template<double>();
}

void test_member_functions() {
  std::set<void (Foo::*)()> set;
  // CHECK-MESSAGES: :[[@LINE-1]]:29: warning: associative or unordered container 'set' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard
}

void test_lambda() {
  std::set<void (*)()> set;
  // CHECK-MESSAGES: :[[@LINE-1]]:24: warning: associative or unordered container 'set' with a function pointer key type can unexpectedly have key collisions when linked with '--icf=all', violating the C++ language standard

  [set]{};

  const auto lambda1 = +[]{};
  const auto lambda2 = +[]{};
  bool compare = lambda1 == lambda2;
  // CHECK-MESSAGES: :[[@LINE-1]]:26: warning: function pointers can unexpectedly compare equal when linked with '--icf=all', violating the C++ language standard
}
