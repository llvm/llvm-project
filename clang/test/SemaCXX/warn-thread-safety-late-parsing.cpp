// An attribute on a parameter of a function may name a parameter declared
// later in the same prototype. On a parameter of a lambda or of a nested
// prototype, it may do so only under -fexperimental-late-parse-attributes;
// without it, that forward reference is an error.
//
// RUN: %clang_cc1 -fexperimental-late-parse-attributes -fsyntax-only -verify=both,late -Wthread-safety -std=c++23 -fblocks %s
// RUN: %clang_cc1 -fexperimental-late-parse-attributes -fsyntax-only -verify=both,late,cxx26 -Wthread-safety -std=c++26 -fblocks -fopenmp %s
// RUN: %clang_cc1 -fsyntax-only -verify=both,early -Wthread-safety -std=c++23 -fblocks %s
// RUN: %clang_cc1 -fdelayed-template-parsing -fsyntax-only -verify=both,early -Wthread-safety -std=c++23 -fblocks %s

#define RELEASE(...)  __attribute__((release_capability(__VA_ARGS__)))
#define REQUIRES(...) __attribute__((requires_capability(__VA_ARGS__)))

class __attribute__((capability("mutex"))) Mutex {};

struct Holder {
  Mutex lock;
};

void put_later(void (*release)(int) RELEASE(mu),
               Mutex *mu);
// Also on a later declarator of a declaration.
void put_later_first(void (*release)(int) RELEASE(mu), Mutex *mu),
    put_later_second(void (*release)(int) RELEASE(mu), Mutex *mu);
int not_a_function,
    put_later_after_var(void (*release)(int) RELEASE(mu), Mutex *mu);

// In a lambda's parameter clause, it is an error without the flag.
auto lambda = [](void (*release)(int) RELEASE(mu), // early-error{{use of undeclared identifier 'mu'}}
                 Mutex *mu) {};

struct Methods {
  void put_later(void (*release)(int) RELEASE(mu),
                 Mutex *mu);
  // A class's attributes are late parsed in C++ regardless of the flag; one may
  // name a pointee parameter and a member of the class together.
  void (*cb)(Holder *h) REQUIRES(h->lock, own);
  Mutex own;
};


void default_arg(void (*release)(int) RELEASE(mu),
                 Mutex *mu = nullptr);

// A class's attributes were always late parsed, when a pointee's parameters
// were not in scope, so a name that would now bind to one instead of to a
// member or a global is ambiguous rather than silently rebound.
Mutex global_mu; // both-note{{candidate found by name lookup is 'global_mu'}}
struct Scoping {
  void (*shadow)(Holder *own) REQUIRES(own->lock); // both-error{{reference to 'own' is ambiguous}} \
                                                   // both-note{{candidate found by name lookup is 'own'}}
  Holder *own; // both-note{{candidate found by name lookup is 'Scoping::own'}}
  void (*shadow_global)(Mutex *global_mu) REQUIRES(global_mu); // both-error{{reference to 'global_mu' is ambiguous}} \
                                                               // both-note{{candidate found by name lookup is 'global_mu'}}
  // It is in scope only for its own attributes.
  void (*cb)(Holder *p) REQUIRES(p->lock);
  int x __attribute__((guarded_by(p->lock))); // both-error{{use of undeclared identifier 'p'}}
};

// guarded_by and pt_guarded_by describe the pointer itself rather than a call
// through it, so a pointee's parameters are not in scope for them and a member
// of the same name is not ambiguous.
struct Guarded {
  void (*cb)(Mutex *own) __attribute__((guarded_by(own)));
  int *(*get)(Mutex *own) __attribute__((pt_guarded_by(own)));
  Mutex own;
  void (*pointee)(Mutex *p) __attribute__((guarded_by(p))); // both-error{{use of undeclared identifier 'p'}}
};

// A nested class's attribute may name a pointee parameter and a member of the
// enclosing class.
struct Outer {
  struct Inner {
    void (*cb)(Holder *h) REQUIRES(h->lock, m);
  };
  static Mutex m;
};

// Template instantiation cannot yet map a pointee's parameters. A name binds
// the same way in a template as elsewhere, but an attribute naming one is
// rejected.
template <typename T>
struct InTemplate {
  void (*cb)(T *h) REQUIRES(h->lock); // both-error{{'requires_capability' attribute in a template cannot name pointee function parameter 'h'}}
  // Ambiguous, as outside a template.
  void (*shadow)(T *own) REQUIRES(own->lock); // both-error{{reference to 'own' is ambiguous}} \
                                              // both-note{{candidate found by name lookup is 'own'}}
  T *own; // both-note{{candidate found by name lookup is 'InTemplate::own'}}
  void method(void (*release)(T) RELEASE(mu),
              Mutex *mu);
};
InTemplate<Holder> in_template;

template <typename T>
void put_later_template(void (*release)(T) RELEASE(mu),
                        Mutex *mu);
void use_put_later_template(Mutex *mu) { put_later_template<int>(nullptr, mu); }

auto generic_lambda = [](auto x, void (*release)(int) RELEASE(mu), // early-error{{use of undeclared identifier 'mu'}}
                         Mutex *mu) {};
void use_generic_lambda(Mutex *mu) { generic_lambda(0, nullptr, mu); }

// An earlier parameter could always be named.
template <typename T>
void put_earlier_template(Mutex *mu, void (*release)(T) RELEASE(mu)) {}
void use_put_earlier_template(Mutex *mu) { put_earlier_template<int>(mu, nullptr); }

// Whether a parameter is declared later depends on its position in the
// prototype, not on how macros spell it.
#define SWAP(a, b) b, a
template <typename T>
void swapped_later(SWAP(Mutex *mu,
                        void (*release)(T) RELEASE(mu)));
void use_swapped_later(Mutex *mu) { swapped_later<int>(nullptr, mu); }
template <typename T>
void swapped_earlier(SWAP(void (*release)(T) RELEASE(mu), Mutex *mu)) {}
void use_swapped_earlier(Mutex *mu) { swapped_earlier<int>(mu, nullptr); }

// Nor on how deeply its prototype is nested.
template <typename T>
void nested_later(void (*cb)(void (*release)(T) RELEASE(mu), // early-error{{use of undeclared identifier 'mu'}}
                             Mutex *mu));
void use_nested_later(void (*cb)(void (*)(int), Mutex *)) { nested_later<int>(cb); }
template <typename T>
void nested_earlier(Mutex *mu, void (*cb)(void (*release)(T) RELEASE(mu))) {}
void use_nested_earlier(Mutex *mu) { nested_earlier<int>(mu, nullptr); }

// A later parameter shadows a name outside the function. Where the function has
// a body, warn-thread-safety-analysis.cpp checks which one the attribute names.
Mutex outer_mu;
void shadows_later(void (*release)(int) RELEASE(outer_mu), Mutex *outer_mu);
auto shadows_lambda = [](void (*release)(int) RELEASE(outer_mu),
                         Mutex *outer_mu) {};
struct ShadowsMember {
  Mutex own;
  void later(void (*release)(int) RELEASE(own), Mutex *own);
};

// A block-scope function declaration in a lambda, whose context is not
// enclosed by the lambda, must not crash.
void block_scope_decl_in_lambda() {
  auto l = [] {
    void f(Mutex *m) RELEASE(m);
    return 0;
  };
  auto g = [](auto) {
    void f(Mutex *m) RELEASE(m);
    return 0;
  };
}
int block_scope_decl_in_default_arg(int x = [] {
  void f(Mutex *m) RELEASE(m);
  return 0;
}());

// The same in a variadic generic lambda, an explicit object member function,
// a block, a block in a lambda and an instantiated lambda.
void block_scope_decl_in_variadic_lambda() {
  auto l = [](auto *...ms) {
    void f(Mutex *m) RELEASE(m);
    void g(Mutex *m) RELEASE(ms); // both-error{{expression contains unexpanded parameter pack 'ms'}}
    return 0;
  };
}
struct BlockScopeDeclMember {
  void member() {
    auto l = [](this auto self) {
      void f(Mutex *m) RELEASE(m);
      return 0;
    };
  }
};
void block_scope_decl_in_block() {
  void (^b)(void) = ^{
    void f(Mutex *m) RELEASE(m);
  };
  auto l = [] {
    void (^b2)(void) = ^{
      void g(Mutex *m) RELEASE(m);
    };
    return 0;
  };
}
template <typename T> void block_scope_decl_in_instantiated_lambda() {
  auto l = [](auto x) {
    void f(Mutex *m) RELEASE(m);
    return x;
  };
  l(T());
}
template void block_scope_decl_in_instantiated_lambda<int>();

// A block-scope function declaration in the late-parsed attribute of another
// one, whose lexical context is enclosed by the lambda or block although its
// semantic context is not, must not crash either.
Mutex late_global_mu;
void nested_block_scope_decl_in_lambda() {
  auto l = [] {
    void f(Mutex *m) RELEASE(({
      void inner(Mutex *m2) RELEASE(m2);
      m;
    }));
  };
}
#ifdef _OPENMP
void block_scope_decl_in_block_openmp() {
  void (^b)(void) = ^{
    void f(void) RELEASE(late_global_mu);
  };
}
#endif
#if __cplusplus > 202302L
struct LatePair {
  int a, b;
};
void binding_pack_in_late_attr_in_lambda() {
  auto l = [] {
    void f(Mutex *m) __attribute__((release_capability(({
      auto [...xs] = LatePair{1, 2}; // cxx26-error {{pack declaration outside of template}}
      m;
    }))));
  };
}
#endif

auto generic_lambda_pointee =
    [](auto x, void (*cb)(Mutex *r) RELEASE(r)) {}; // late-error{{'release_capability' attribute in a template cannot name pointee function parameter 'r'}}
