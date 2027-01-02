// RUN: %clang_cc1 -fsyntax-only -fexperimental-overflow-behavior-types -verify %s 

// Issue 182534
int foo();

void bar(__attribute__((opencl_global)) int*); // #cldecl
void baz(__ob_wrap int*); // #ofdecl

void a() {
  bar(foo);
  // expected-error@-1 {{passing 'int (*)()' to parameter of type '__global int *' changes address space of pointer}}
  // expected-note@#cldecl {{passing argument to parameter here}}
  __ob_trap int val[10];
  baz(val);
  // expected-error@-1 {{assigning to '__ob_wrap int *' from '__ob_trap int *' with incompatible overflow behavior types ('__ob_wrap' and '__ob_trap')}}
  // expected-note@#ofdecl {{passing argument to parameter here}}
}

void gh50324_f(void);
__attribute__((address_space(256))) int *gh50324 = gh50324_f;
// expected-error@-1 {{initializing '__attribute__((address_space(256))) int *' with an expression of type 'void (*)(void)' changes address space of pointer}}
