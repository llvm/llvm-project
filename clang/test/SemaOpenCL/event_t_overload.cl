// RUN: %clang_cc1 %s -verify -pedantic -fsyntax-only

void __attribute__((overloadable)) foo(event_t, __local char *); // expected-note {{candidate function}}
void __attribute__((overloadable)) foo(event_t, __local float *); // expected-note {{candidate function}}

void kernel ker(__local char *src1, __local float *src2, __global int *src3) {
  event_t evt;
  foo(evt, src1);
  foo(0, src2);
  foo(evt, src3); // expected-error {{no matching function for call to 'foo'}}
}

// GH61929: Initializing event_t from an ambiguous overload call should not
// assert in Expr::isIntegerConstantExpr.
event_t __attribute__((overloadable)) bar(__local short *, const __global short *); // expected-note {{candidate function}}
event_t __attribute__((overloadable)) bar(__local unsigned short *, const __global unsigned short *); // expected-note {{candidate function}}

void kernel ker_ambiguous(__local unsigned short *src1, const __global short *src2) {
  event_t evt = bar(src1, src2); // expected-error {{call to 'bar' is ambiguous}}
}
