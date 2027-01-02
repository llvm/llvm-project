// RUN: %clang_cc1 -fsyntax-only -std=c++14 -verify %s

// Instantiating either out-of-class definition below is an error, so the
// diagnostics show which definitions are instantiated. Only an odr-use
// requires the definition.

struct Incomplete; // expected-note {{forward declaration of 'Incomplete'}}

template <class T> struct NotOdrUsed { static const int c = 1; };
template <class T> struct OdrUsed { static const int c = 1; };

int read() { return NotOdrUsed<Incomplete>::c; }
const int *address() {
  return &OdrUsed<Incomplete>::c; // expected-note {{in instantiation of static data member 'OdrUsed<Incomplete>::c' requested here}}
}

template <class T>
const int NotOdrUsed<T>::c __attribute__((aligned(sizeof(T))));
template <class T>
const int OdrUsed<T>::c __attribute__((aligned(sizeof(T)))); // expected-error {{invalid application of 'sizeof' to an incomplete type 'Incomplete'}}
