// DEFINE: %{analyze} = %clang_analyze_cc1 %s \
// DEFINE:   -analyzer-checker=core,debug.ExprInspection
// RUN: %{analyze} -verify -analyzer-config eagerly-assume=false
// RUN: %{analyze} -verify -analyzer-config eagerly-assume=true
// RUN: %{analyze} -verify=expected,cxx -x c++

// Branching on an unknown condition must keep the paths apart until a logical
// or conditional operator materializes its value (gh255210).

void clang_analyzer_eval(int);
void clang_analyzer_warnIfReached(void);
char *opaque(char *);
typedef __UINTPTR_TYPE__ uintptr_t;

void and_in_negated_if(void) {
  char mem[192];
  char *p = opaque(mem);
  if (!(p >= mem && p < mem + sizeof(mem)))
    return;
  clang_analyzer_warnIfReached(); // expected-warning{{REACHABLE}}
}

void or_in_negated_if(void) {
  char mem[192];
  char *p = opaque(mem);
  if (!(p < mem || p >= mem + sizeof(mem)))
    clang_analyzer_warnIfReached(); // expected-warning{{REACHABLE}}
}

void and_value(void) {
  char mem[192];
  char *p = opaque(mem);
  int v = p >= mem && p < mem + sizeof(mem);
  // The RHS is not a branch condition, so it stays unknown instead of TRUE.
  // expected-warning@+1 {{FALSE}} expected-warning@+1 {{UNKNOWN}}
  clang_analyzer_eval(v);
}

void nested_value(int x) {
  char mem[192];
  char *p = opaque(mem);
  int v = x && (p >= mem || p < mem + sizeof(mem));
  // expected-warning@+2 {{FALSE}} expected-warning@+2 {{TRUE}}
  // expected-warning@+1 {{UNKNOWN}}
  clang_analyzer_eval(v);
}

// In C, these conditions have pointer type and are conjured as regions.
void pointer_typed_operands(uintptr_t a) {
  char mem[4];
  if (!((char *)(a & (uintptr_t)mem) && (char *)(a | (uintptr_t)mem)))
    return;
  clang_analyzer_warnIfReached(); // expected-warning{{REACHABLE}}
}

// The operands do not need to be comparisons.
void bitwise_operands(void) {
  char mem[4];
  uintptr_t a = (uintptr_t)opaque(mem);
  if (!((a & (uintptr_t)mem) && (a | (uintptr_t)mem)))
    return;
  clang_analyzer_warnIfReached(); // expected-warning{{REACHABLE}}
}

// The conditional operator infers its value from the path the same way.
void conditional_operator(void) {
  char mem[192];
  char *p = opaque(mem);
  int v = (p < mem) ? 1 : 0;
  clang_analyzer_eval(v); // expected-warning{{FALSE}} expected-warning{{TRUE}}
}

// FIXME: The RHS path is lost in C.
// In C, these conditions have floating-point type, which cannot be symbolic.
// C++ is unaffected because it converts the operands to bool.
void floating_point_operands(double d) {
  if (!((d * 1.5) && (d * 2.5)))
    return;
  clang_analyzer_warnIfReached(); // cxx-warning{{REACHABLE}}
}
