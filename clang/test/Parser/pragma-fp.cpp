// RUN: %clang_cc1 -std=c++11 -verify %s
// RUN: %clang_cc1 -std=c++11 -fms-extensions -DMS_EXTENSIONS -verify=expected,ms %s

void test_0(int *List, int Length) {
/* expected-error@+1 {{missing option; expected 'contract', 'reassociate', 'reciprocal', 'exceptions', or 'accuracy'}} */
#pragma clang fp
  for (int i = 0; i < Length; i++) {
    List[i] = i;
  }
}
void test_1(int *List, int Length) {
/* expected-error@+1 {{invalid option 'blah'; expected 'contract', 'reassociate', 'reciprocal', 'exceptions', or 'accuracy'}} */
#pragma clang fp blah
  for (int i = 0; i < Length; i++) {
    List[i] = i;
  }
}

void test_3(int *List, int Length) {
/* expected-error@+1 {{expected '('}} */
#pragma clang fp contract on
  for (int i = 0; i < Length; i++) {
    List[i] = i;
  }
}

void test_4(int *List, int Length) {
/* expected-error@+1 {{unexpected argument 'while' to '#pragma clang fp contract'; expected 'fast' or 'on' or 'off'}} */
#pragma clang fp contract(while)
  for (int i = 0; i < Length; i++) {
    List[i] = i;
  }
}

void test_5(int *List, int Length) {
/* expected-error@+1 {{unexpected argument 'maybe' to '#pragma clang fp contract'; expected 'fast' or 'on' or 'off'}} */
#pragma clang fp contract(maybe)
  for (int i = 0; i < Length; i++) {
    List[i] = i;
  }
}

void test_6(int *List, int Length) {
/* expected-error@+1 {{expected ')'}} */
#pragma clang fp contract(fast
  for (int i = 0; i < Length; i++) {
    List[i] = i;
  }
}

void test_7(int *List, int Length) {
/* expected-warning@+1 {{extra tokens at end of '#pragma clang fp' - ignored}} */
#pragma clang fp contract(fast) *
  for (int i = 0; i < Length; i++) {
    List[i] = i;
  }
}

void test_8(int *List, int Length) {
  for (int i = 0; i < Length; i++) {
    List[i] = i;
/* expected-error@+1 {{'#pragma clang fp' can only appear at file scope or at the start of a compound statement}} */
#pragma clang fp contract(fast)
  }
}

void test_9(float *dest, float a, float b) {
/* expected-error@+1 {{unexpected argument 'on' to '#pragma clang fp exceptions'; expected 'ignore', 'maytrap' or 'strict'}} */
#pragma clang fp exceptions(on)
  *dest = a + b;
}

void test_10(float *dest, float a, float b) {
#pragma clang fp exceptions(maytrap) contract(fast) reassociate(on)
  *dest = a + b;
}

// The rest of a rejected pragma is discarded when it comes from a macro.
#define EXTRA_ARG on off extra
#define BAD_ARG maybe ) extra
#define BAD_OPTION blah(on) extra
void test_11(float *dest, float a, float b) {
/* expected-error@+1 {{expected ')'}} */
#pragma clang fp reassociate(EXTRA_ARG)
  *dest = a + b;
}

void test_12(float *dest, float a, float b) {
/* expected-error@+1 {{unexpected argument 'maybe' to '#pragma clang fp reassociate'; expected 'on' or 'off'}} */
#pragma clang fp reassociate(BAD_ARG)
  *dest = a + b;
}

void test_13(float *dest, float a, float b) {
/* expected-error@+1 {{invalid option 'blah'; expected 'contract', 'reassociate', 'reciprocal', 'exceptions', or 'accuracy'}} */
#pragma clang fp BAD_OPTION
  *dest = a + b;
}

// The discarded rest of a rejected pragma is not macro expanded.
#define FUNC_LIKE(x) x
void test_14(float *dest, float a, float b) {
/* expected-error@+1 {{invalid option 'blah'; expected 'contract', 'reassociate', 'reciprocal', 'exceptions', or 'accuracy'}} */
#pragma clang fp blah FUNC_LIKE(
  *dest = a + b;
}

void test_15(float *dest, float a, float b) {
/* expected-error@+1 {{invalid option 'blah'; expected 'contract', 'reassociate', 'reciprocal', 'exceptions', or 'accuracy'}} */
#pragma clang fp blah __has_include(
  *dest = a + b;
}

void test_16(float *dest, float a, float b) {
/* expected-error@+1 {{invalid option 'blah'; expected 'contract', 'reassociate', 'reciprocal', 'exceptions', or 'accuracy'}} */
#pragma clang fp blah __pragma(
  *dest = a + b;
}

void test_17(float *dest, float a, float b) {
/* expected-error@+1 {{invalid option 'blah'; expected 'contract', 'reassociate', 'reciprocal', 'exceptions', or 'accuracy'}} */
#pragma clang fp blah __COUNTER__
  *dest = a + b;
}
static_assert(__COUNTER__ == 0, "discarded __COUNTER__ was expanded");

#define FUNC_LIKE_TAIL blah FUNC_LIKE(
void test_18(float *dest, float a, float b) {
/* expected-error@+1 {{invalid option 'blah'; expected 'contract', 'reassociate', 'reciprocal', 'exceptions', or 'accuracy'}} */
#pragma clang fp FUNC_LIKE_TAIL
  *dest = a + b;
}

#define NO_PAREN reassociate on) extra
void test_19(float *dest, float a, float b) {
/* expected-error@+1 {{expected '('}} */
#pragma clang fp NO_PAREN
  *dest = a + b;
}

#define NOT_IDENTIFIER 1 extra
void test_20(float *dest, float a, float b) {
/* expected-error@+1 {{missing option; expected 'contract', 'reassociate', 'reciprocal', 'exceptions', or 'accuracy'}} */
#pragma clang fp NOT_IDENTIFIER
  *dest = a + b;
}

#define TRAILING reassociate(on) 1 extra
void test_21(float *dest, float a, float b) {
/* expected-warning@+1 {{extra tokens at end of '#pragma clang fp' - ignored}} */
#pragma clang fp TRAILING
  *dest = a + b;
}

void test_22(float *dest, float a, float b) {
/* expected-error@+1 {{invalid option 'blah'; expected 'contract', 'reassociate', 'reciprocal', 'exceptions', or 'accuracy'}} */
  _Pragma("clang fp BAD_OPTION")
  *dest = a + b;
}

#ifdef MS_EXTENSIONS
void test_23(float *dest, float a, float b) {
/* ms-error@+1 {{invalid option 'blah'; expected 'contract', 'reassociate', 'reciprocal', 'exceptions', or 'accuracy'}} */
  __pragma(clang fp BAD_OPTION)
  *dest = a + b;
}
#endif
