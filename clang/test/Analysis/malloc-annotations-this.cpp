// RUN: %clang_analyze_cc1 -verify \
// RUN:   -analyzer-checker=core \
// RUN:   -analyzer-checker=unix.Malloc \
// RUN:   -analyzer-config unix.DynamicMemoryModeling:Optimistic=true %s

// The ownership attributes may name the implicit object parameter (index 1) of
// a non-static member function.

typedef __typeof(sizeof(int)) size_t;
void *malloc(size_t);
void free(void *);

struct Obj {
  static Obj *create() __attribute__((ownership_returns(malloc)));
  void destroy() __attribute__((ownership_takes(malloc, 1)));
  void destroyWith(void *p) __attribute__((ownership_takes(malloc, 1, 2)));
  void handOff() __attribute__((ownership_holds(malloc, 1)));
  void operator()() __attribute__((ownership_takes(malloc, 1)));
  int Field;
};

void leak() {
  Obj *O = Obj::create();
  O->Field = 1;
} // expected-warning{{Potential leak of memory pointed to by 'O'}}

void takes_this() {
  Obj *O = Obj::create();
  O->destroy(); // no-warning: no leak
}

void takes_this_then_use() {
  Obj *O = Obj::create();
  O->destroy();
  O->Field = 1; // expected-warning{{Use of memory after it is released}}
}

void takes_this_twice() {
  Obj *O = Obj::create();
  O->destroy();
  O->destroy(); // expected-warning{{Attempt to release already released memory}}
}

void takes_this_then_free() {
  Obj *O = Obj::create();
  O->destroy();
  free(O); // expected-warning{{Attempt to release already released memory}}
}

void takes_this_by_reference(Obj &R) {
  R.destroy();
  R.Field = 1; // expected-warning{{Use of memory after it is released}}
}

void takes_this_and_param() {
  Obj *O = Obj::create();
  void *P = malloc(4);
  O->destroyWith(P);
  free(P); // expected-warning{{Attempt to release already released memory}}
}

void takes_this_via_operator() {
  Obj *O = Obj::create();
  (*O)();
  O->Field = 1; // expected-warning{{Use of memory after it is released}}
}

void takes_this_of_local() {
  Obj O;
  O.destroy(); // expected-warning{{Argument to 'destroy()' is the address of the local variable 'O', which is not memory allocated by 'malloc()'}}
}

void holds_this() {
  Obj *O = Obj::create();
  O->handOff(); // no-warning: no leak
}

void holds_this_then_use() {
  Obj *O = Obj::create();
  O->handOff();
  O->Field = 1; // no-warning: the object is still alive
}

void holds_this_then_free() {
  Obj *O = Obj::create();
  O->handOff();
  free(O); // expected-warning{{Attempt to release non-owned memory}}
}

// Ownership attributes on constructors are not modeled.
struct Registered {
  Registered() __attribute__((ownership_holds(malloc, 1)));
};

void holds_this_in_constructor() {
  Registered R; // no-crash
}
