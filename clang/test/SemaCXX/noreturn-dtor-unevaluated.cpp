// RUN: %clang_cc1 %s -fsyntax-only -verify -Wreturn-type -Wunreachable-code \
// RUN:   -Wno-unused-value -Wno-vla-cxx-extension -Wno-c11-extensions

// A temporary in an unevaluated operand is never destroyed, so its noreturn
// destructor must not end the function.

struct NoReturn {
  NoReturn();
  [[noreturn]] ~NoReturn();
  int m();
};
struct Return {
  Return();
  ~Return();
};
void g();

namespace std {
class type_info;
}
struct Polymorphic {
  virtual ~Polymorphic();
};
Polymorphic &getPolymorphic(int);

int sizeofOperand() {
  (void)(Return(), sizeof(NoReturn().m()));
} // expected-warning {{non-void function does not return a value}}

void sizeofOperandIsReachable() {
  (void)(Return(), sizeof(NoReturn().m()));
  g(); // no-warning: the destructor never runs
}

int alignofOperand() {
  (void)(Return(), __alignof__(NoReturn().m()));
} // expected-warning {{non-void function does not return a value}}

int typeidOperand() {
  (void)(Return(), typeid(NoReturn().m()));
} // expected-warning {{non-void function does not return a value}}

int typeidOperandIsEvaluated() {
  (void)(Return(), typeid(getPolymorphic(NoReturn().m())));
} // no-warning: the polymorphic operand is evaluated

int genericControllingExpr() {
  (void)(Return(), _Generic(NoReturn().m(), int: 0));
} // expected-warning {{non-void function does not return a value}}

int genericNonSelectedAssociation() {
  (void)(Return(), _Generic(0, long: NoReturn().m(), int: 0));
} // expected-warning {{non-void function does not return a value}}

int genericDefaultSelected() {
  (void)(Return(), _Generic(0, long: NoReturn().m(), default: 0));
} // expected-warning {{non-void function does not return a value}}

int genericSelectedAssociation() {
  (void)(Return(), _Generic(0, long: 0, int: NoReturn().m()));
} // no-warning: the selected association is evaluated

int chooseExprNotChosen() {
  (void)(Return(), __builtin_choose_expr(1, 0, NoReturn().m()));
} // expected-warning {{non-void function does not return a value}}

int chooseExprChosen() {
  (void)(Return(), __builtin_choose_expr(1, NoReturn().m(), 0));
} // no-warning: the chosen subexpression is evaluated

int chooseExprFalseNotChosen() {
  (void)(Return(), __builtin_choose_expr(0, NoReturn().m(), 0));
} // expected-warning {{non-void function does not return a value}}

int chooseExprFalseChosen() {
  (void)(Return(), __builtin_choose_expr(0, 0, NoReturn().m()));
} // no-warning: the chosen subexpression is evaluated
