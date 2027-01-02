// RUN: %check_clang_tidy %s readability-redundant-override %t
// RUN: %clang_cc1 -std=c++11 -fsyntax-only %t.cpp
// RUN: %clang_cc1 -std=c++11 -DDEBUG -fsyntax-only %t.cpp
// RUN: %check_clang_tidy %s readability-redundant-override %t-debug -- -- -DDEBUG
// RUN: %clang_cc1 -std=c++11 -fsyntax-only %t-debug.cpp
// RUN: %clang_cc1 -std=c++11 -DDEBUG -fsyntax-only %t-debug.cpp

struct Base {
  virtual int f() { return 1; }
};

struct Unconditional : Base {
  int f() override { return Base::f(); }
};
// CHECK-MESSAGES: :[[@LINE-2]]:7: warning: redundant override
// CHECK-FIXES: struct Unconditional : Base {
// CHECK-FIXES-NOT: f()
// CHECK-FIXES: };

struct ConditionalDefinition : Base {
  int f() override;
};
// CHECK-FIXES: struct ConditionalDefinition : Base {
// CHECK-FIXES-NEXT: int f() override;
#ifdef DEBUG
int ConditionalDefinition::f() { return 2; }
#else
int ConditionalDefinition::f() { return Base::f(); }
#endif
// CHECK-FIXES: int ConditionalDefinition::f() { return 2; }
// CHECK-FIXES: int ConditionalDefinition::f() { return Base::f(); }

struct ConditionalDeclaration : Base {
#ifdef DEBUG
  int f() override;
#else
  int f() override;
#endif
};
int ConditionalDeclaration::f() { return Base::f(); }
// CHECK-FIXES: struct ConditionalDeclaration : Base {
// CHECK-FIXES: int f() override;
// CHECK-FIXES: int f() override;
// CHECK-FIXES: int ConditionalDeclaration::f() { return Base::f(); }

struct ElifDefinition : Base {
  int f() override;
};
#if defined(OTHER)
int ElifDefinition::f() { return 3; }
#elif defined(DEBUG)
int ElifDefinition::f() { return Base::f(); }
#else
int ElifDefinition::f() { return Base::f(); }
#endif
// CHECK-FIXES: struct ElifDefinition : Base {
// CHECK-FIXES-NEXT: int f() override;
// CHECK-FIXES: int ElifDefinition::f() { return 3; }
// CHECK-FIXES: int ElifDefinition::f() { return Base::f(); }
// CHECK-FIXES: int ElifDefinition::f() { return Base::f(); }

struct AfterConditional : Base {
  int f() override;
};
int AfterConditional::f() { return Base::f(); }
// CHECK-MESSAGES: :[[@LINE-1]]:23: warning: redundant override
// CHECK-FIXES: struct AfterConditional : Base {
// CHECK-FIXES-NOT: f()
// CHECK-FIXES: };
// CHECK-FIXES-NOT: AfterConditional::f
