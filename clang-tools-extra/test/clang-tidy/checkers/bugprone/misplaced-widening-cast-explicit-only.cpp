// RUN: %check_clang_tidy %s bugprone-misplaced-widening-cast %t -- -config="{CheckOptions: {bugprone-misplaced-widening-cast.CheckImplicitCasts: false}}" --

void func(long arg) {}

void assign(int a, int b) {
  long l;

  l = a * b;
  l = (long)(a * b);
  // CHECK-MESSAGES: :[[@LINE-1]]:7: warning: result of operator '*' is computed in type 'int' and may be truncated before conversion to 'long'; cast an operand to 'long' first [bugprone-misplaced-widening-cast]
  l = (long)a * b;

  l = a << 8;
  l = (long)(a << 8);
  // CHECK-MESSAGES: :[[@LINE-1]]:7: warning: result of operator '<<' is computed in type 'int' and may be truncated before conversion to 'long'
  l = (long)b << 8;

  l = static_cast<long>(a * b);
  // CHECK-MESSAGES: :[[@LINE-1]]:7: warning: result of operator '*' is computed in type 'int' and may be truncated before conversion to 'long'
}

void compare(int a, int b, long c) {
  bool l;

  l = a * b == c;
  l = c == a * b;
  l = (long)(a * b) == c;
  // CHECK-MESSAGES: :[[@LINE-1]]:7: warning: result of operator '*' is computed in type 'int' and may be truncated before conversion to 'long'
  l = c == (long)(a * b);
  // CHECK-MESSAGES: :[[@LINE-1]]:12: warning: result of operator '*' is computed in type 'int' and may be truncated before conversion to 'long'
  l = (long)a * b == c;
  l = c == (long)a * b;
}

void init(unsigned int n) {
  long l1 = n << 8;
  long l2 = (long)(n << 8);
  // CHECK-MESSAGES: :[[@LINE-1]]:13: warning: result of operator '<<' is computed in type 'unsigned int' and may be truncated before conversion to 'long'
  long l3 = (long)n << 8;
}

void call(unsigned int n) {
  func(n << 8);
  func((long)(n << 8));
  // CHECK-MESSAGES: :[[@LINE-1]]:8: warning: result of operator '<<' is computed in type 'unsigned int' and may be truncated before conversion to 'long'
  func((long)n << 8);
}

void overloaded(int arg) {}
void overloaded(unsigned long arg) {}

void callOverloaded(int a, int b) {
  overloaded(static_cast<unsigned long>(a + b));
  // CHECK-MESSAGES: :[[@LINE-1]]:14: warning: result of operator '+' is computed in type 'int' and may be truncated before conversion to 'unsigned long'; cast an operand to 'unsigned long' first [bugprone-misplaced-widening-cast]
  overloaded(static_cast<unsigned long>(a) + b);
}

long ret(int a) {
  if (a < 0) {
    return a * 1000;
  } else if (a > 0) {
    return (long)(a * 1000);
    // CHECK-MESSAGES: :[[@LINE-1]]:12: warning: result of operator '*' is computed in type 'int' and may be truncated before conversion to 'long'
  } else {
    return (long)a * 1000;
  }
}

// Shall not generate an assert. https://bugs.llvm.org/show_bug.cgi?id=33660
template <class> class A {
  enum Type {};
  static char *m_fn1() { char p = (Type)(&p - m_fn1()); }
};

enum DaysEnum {
  MON,
  TUE,
  WED,
  THR,
  FRI,
  SAT,
  SUN
};

// Do not warn for int to enum casts.
void nextDay(DaysEnum day) {
  if (day < SUN)
    day = (DaysEnum)(day + 1);
  if (day < SUN)
    day = static_cast<DaysEnum>(day + 1);
}
