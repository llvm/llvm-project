// RUN: %clang_analyze_cc1 -analyzer-checker=core -analyzer-output=text -verify %s

// When the tracked value was produced by invalidating a region because of an
// unmodeled call, the store note names the call instead of claiming that some
// value was assigned.

void opaque(int *);
void opaquePtr(int **);

int test_call_changed_value(void) {
  int z = 0;
  opaque(&z); // expected-note {{Value of 'z' may have been changed by call to 'opaque'}}
  if (z == 0) // expected-note {{Assuming 'z' is equal to 0}}
              // expected-note@-1 {{Taking true branch}}
    return 1 / z; // expected-warning {{Division by zero}}
                  // expected-note@-1 {{Division by zero}}
  return 0;
}

void test_pointer_changed_value(void) {
  int *p = 0;
  opaquePtr(&p); // expected-note {{Value of 'p' may have been changed by call to 'opaquePtr'}}
  if (!p)            // expected-note {{Assuming 'p' is null}}
                     // expected-note@-1 {{Taking true branch}}
    *p = 1;          // expected-warning {{Dereference of null pointer}}
                     // expected-note@-1 {{Dereference of null pointer}}
}

// A plain assignment keeps the existing wording.
int test_plain_assignment(int a) {
  int z = 0;
  z = a - a; // expected-note {{The value 0 is assigned to 'z'}}
  return 1 / z; // expected-warning {{Division by zero}}
                // expected-note@-1 {{Division by zero}}
}
