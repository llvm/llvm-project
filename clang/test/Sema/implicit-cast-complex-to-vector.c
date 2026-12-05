// RUN: %clang_cc1 -fsyntax-only -Wconversion -verify=c %s
// RUN: %clang_cc1 -fsyntax-only -Wconversion -verify=c %s -fexperimental-new-constant-interpreter
// RUN: %clang_cc1 -x c++ -fsyntax-only -verify=cxx %s

typedef char __attribute__((__vector_size__(64))) V;
typedef float __attribute__((ext_vector_type(4))) EV;

void implicit_cast_complex_to_vector() {
  _Complex double x;
  V y;
  // c-error@+2 {{cannot convert between vector and non-scalar values ('_Complex double' and 'V' (vector of 64 'char' values))}}
  // cxx-error@+1 {{cannot convert between vector and non-scalar values ('_Complex double' and 'V' (vector of 64 'char' values))}}
  V z = x + y;
}

void implicit_cast_complex_to_ext_vector(_Complex double x) {
  // c-warning@+2 {{implicit conversion discards imaginary component: '_Complex double' to 'EV' (vector of 4 'float' values)}}
  // cxx-error@+1 {{implicit conversion from '_Complex double' to 'EV' (vector of 4 'float' values) is not permitted in C++}}
  EV v = x;
  // c-warning@+2 {{implicit conversion discards imaginary component: '_Complex double' to 'EV' (vector of 4 'float' values)}}
  // cxx-error@+1 {{implicit conversion from '_Complex double' to 'EV' (vector of 4 'float' values) is not permitted in C++}}
  v = x;
}
