// RUN: %clang_cc1 -std=c17 -Warray-bounds-pointer-arithmetic -verify %s
// RUN: %clang_cc1 -x c++ -std=c++17 -Warray-bounds-pointer-arithmetic -verify %s
// RUN: %clang_cc1 -std=c17 -Wno-array-bounds-pointer-arithmetic -verify=off %s
// RUN: %clang_cc1 -std=c17 -Warray-bounds-pointer-arithmetic -fstrict-flex-arrays=3 -verify=expected,strict %s
// off-no-diagnostics

// GH136379
void consume(int *);
struct Record {
  int data[8];
};
void consume_record(struct Record *);

void test_object(int n) {
  int value; // expected-note 2 {{variable 'value' is declared here}}
  consume(&value + 0);
  consume(&value + 1);
  consume(&value + n);
  consume(&value + 2); // expected-warning {{pointer offset 2 is outside the bounds of object 'value'}}
  consume(&value - 1); // expected-warning {{pointer offset -1 is outside the bounds of object 'value'}}

  struct Record r; // expected-note {{variable 'r' is declared here}}
  consume_record(&r + 1);
  consume_record(2 + &r); // expected-warning {{pointer offset 2 is outside the bounds of object 'r'}}
}

void test_array(int *p, int i) {
  int a[2]; // expected-note 2 {{array 'a' declared here}}
  consume(&a[0] + 2);
  consume((&a[0]) + 3); // expected-warning {{the pointer incremented by 3 refers past the end of the array}}
  consume(&a[0] - 1); // expected-warning {{the pointer decremented by 1 refers before the beginning of the array}}
  consume(&a[1] - 1);
  consume(&a[i] + 1);
  consume(&p[0] + 3);
  consume(&*p + 3);
}

struct Tail {
  int size;
  int data[1]; // strict-note {{array 'data' declared here}}
};

void test_tail(struct Tail *t) {
  consume(&t->data[0] + 2); // strict-warning {{the pointer incremented by 2 refers past the end of the array}}
}

void test_cast(void) {
  int value;
  (void)((unsigned char *)&value + 2);
}

// The reproducer from the issue.
void g(unsigned long long, unsigned long long);
void test_issue(void) {
  unsigned char a; // expected-note {{variable 'a' is declared here}}
  g((unsigned long long)&a, (unsigned long long)(&a + 1));
  g((unsigned long long)&a, (unsigned long long)(&a + 2)); // expected-warning {{pointer offset 2 is outside the bounds of object 'a'}}
}

extern int external; // expected-note {{variable 'external' is declared here}}
int global; // expected-note {{variable 'global' is declared here}}

void test_non_local(int param) { // expected-note {{variable 'param' is declared here}}
  consume(&external + 2); // expected-warning {{pointer offset 2 is outside the bounds of object 'external'}}
  consume(&global - 2); // expected-warning {{pointer offset -2 is outside the bounds of object 'global'}}
  consume(&param + 3); // expected-warning {{pointer offset 3 is outside the bounds of object 'param'}}
}

struct Pair {
  int first[2]; // expected-note {{array 'first' declared here}}
  int second;
};

void test_member(struct Pair *p) {
  consume(&p->first[0] + 2);
  consume(&p->first[0] + 3); // expected-warning {{the pointer incremented by 3 refers past the end of the array (that has type 'int[2]')}}
  // Members that are not arrays are not handled.
  consume(&p->second + 2);
}

// The address of the first element of a row is checked against that row.
void test_multidim(int i) {
  int m[2][3]; // expected-note 4 {{array 'm' declared here}}
  consume(&m[1][0] + 3);
  consume(&m[1][0] + 4); // expected-warning {{the pointer incremented by 4 refers past the end of the array (that has type 'int[3]')}}
  consume(&m[0][0] - 1); // expected-warning {{the pointer decremented by 1 refers before the beginning of the array}}
  consume(&m[0][0] + 6); // expected-warning {{the pointer incremented by 6 refers past the end of the array (that has type 'int[3]')}}
  consume(&m[i][0] + 4); // expected-warning {{the pointer incremented by 4 refers past the end of the array (that has type 'int[3]')}}
  consume(&m[1][1] + 4);
}

void test_not_diagnosed(void) {
  int value;
  int m[2][3];
  // Pointers to whole arrays are not handled.
  (void)(&m + 2);
  // Unevaluated operands have no runtime behavior.
  (void)sizeof(&value + 2);
  if (0)
    consume(&value + 2);
}

#ifdef __cplusplus
void test_reference(int &element) {
  consume(&element + 2);
  int &alias = element;
  consume(&alias + 2);
}

struct Smart {
  int *operator&();
};

void test_overloaded_address_of() {
  Smart s;
  consume(&s + 2);
}

template <typename T> void test_dependent() {
  T value;
  consume(&value + 2);
}

template <typename T> void test_instantiated() {
  T value; // expected-note {{variable 'value' is declared here}}
  consume(&value + 2); // expected-warning {{pointer offset 2 is outside the bounds of object 'value'}}
}
template void test_instantiated<int>(); // expected-note {{in instantiation of function template specialization 'test_instantiated<int>' requested here}}
#endif
