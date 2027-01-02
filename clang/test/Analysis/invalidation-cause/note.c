// RUN: %clang_analyze_cc1 -analyzer-checker=core -analyzer-output=text -verify %s

void opaque(int *);
void opaquePtr(int **);

int test_call_changed_value(void) {
  int z = 0;
  opaque(&z); // expected-note {{Value of 'z' may have been changed by call to 'opaque'}}

  // expected-note@+2 {{Assuming 'z' is equal to 0}}
  // expected-note@+1 {{Taking true branch}}
  if (z == 0) {
    // expected-warning@+2 {{Division by zero}}
    // expected-note@+1    {{Division by zero}}
    return 1 / z;
  }
  return 0;
}

void test_pointer_changed_value(void) {
  int *p = 0;
  opaquePtr(&p); // expected-note {{Value of 'p' may have been changed by call to 'opaquePtr'}}
  // expected-note@+2 {{Assuming 'p' is null}}
  // expected-note@+1 {{Taking true branch}}
  if (!p) {
    // expected-warning@+2 {{Dereference of null pointer (loaded from variable 'p')}}
    // expected-note@+1    {{Dereference of null pointer (loaded from variable 'p')}}
    *p = 1;
  }
}

// A plain assignment keeps the existing wording.
int test_plain_assignment(int a) {
  int z = 0;
  z = a - a; // expected-note {{The value 0 is assigned to 'z'}}
  return 1 / z; // expected-warning {{Division by zero}}
                // expected-note@-1 {{Division by zero}}
}
