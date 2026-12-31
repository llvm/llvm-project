// RUN: %clang_cc1 -fsyntax-only -verify -Wthread-safety -Wthread-safety-pointer -Wthread-safety-beta %s
// RUN: %clang_cc1 -fsyntax-only -verify -Wthread-safety -Wthread-safety-pointer -Wthread-safety-beta -fexperimental-late-parse-attributes -DLATE_PARSING %s

#define LOCKABLE            __attribute__ ((lockable))
#define REENTRANT_CAPABILITY __attribute__ ((reentrant_capability))
#define SCOPED_LOCKABLE     __attribute__ ((scoped_lockable))
#define GUARDED_BY(...)     __attribute__ ((guarded_by(__VA_ARGS__)))
#define GUARDED_VAR         __attribute__ ((guarded_var))
#define PT_GUARDED_BY(...)  __attribute__ ((pt_guarded_by(__VA_ARGS__)))
#define PT_GUARDED_VAR      __attribute__ ((pt_guarded_var))
#define ACQUIRED_AFTER(...) __attribute__ ((acquired_after(__VA_ARGS__)))
#define ACQUIRED_BEFORE(...) __attribute__ ((acquired_before(__VA_ARGS__)))
#define EXCLUSIVE_LOCK_FUNCTION(...)    __attribute__ ((exclusive_lock_function(__VA_ARGS__)))
#define SHARED_LOCK_FUNCTION(...)       __attribute__ ((shared_lock_function(__VA_ARGS__)))
#define ASSERT_EXCLUSIVE_LOCK(...)      __attribute__ ((assert_exclusive_lock(__VA_ARGS__)))
#define ASSERT_SHARED_LOCK(...)         __attribute__ ((assert_shared_lock(__VA_ARGS__)))
#define EXCLUSIVE_TRYLOCK_FUNCTION(...) __attribute__ ((exclusive_trylock_function(__VA_ARGS__)))
#define SHARED_TRYLOCK_FUNCTION(...)    __attribute__ ((shared_trylock_function(__VA_ARGS__)))
#define UNLOCK_FUNCTION(...)            __attribute__ ((unlock_function(__VA_ARGS__)))
#define LOCK_RETURNED(x)    __attribute__ ((lock_returned(x)))
#define LOCKS_EXCLUDED(...) __attribute__ ((locks_excluded(__VA_ARGS__)))
#define EXCLUSIVE_LOCKS_REQUIRED(...) \
  __attribute__ ((exclusive_locks_required(__VA_ARGS__)))
#define SHARED_LOCKS_REQUIRED(...) \
  __attribute__ ((shared_locks_required(__VA_ARGS__)))
#define NO_THREAD_SAFETY_ANALYSIS  __attribute__ ((no_thread_safety_analysis))

#define __READ_ONCE(x)        (*(const volatile __typeof__(x) *)&(x))
#define __WRITE_ONCE(x, val)  do { *(volatile __typeof__(x) *)&(x) = (val); } while (0)

// Define the mutex struct.
// Simplified only for test purpose.
struct LOCKABLE Mutex {};

struct Task {
  struct Mutex mu;
};

struct Foo {
  struct Mutex *mu_;
  int  a_value GUARDED_BY(mu_);

  struct Bar {
    struct Mutex *other_mu ACQUIRED_AFTER(mu_); // Note: referencing the parent structure is convenient here, but this should probably be disallowed if the child structure is re-used outside of the parent.
    struct Mutex *third_mu ACQUIRED_BEFORE(other_mu);
  } bar;

  int* a_ptr PT_GUARDED_BY(bar.other_mu);

  struct Task *task;
  int  b_value GUARDED_BY(&task->mu);
  int* b_ptr PT_GUARDED_BY(&task->mu);
};

struct LOCKABLE Lock {};
struct A {
        struct Lock lock;
        union {
                int b __attribute__((guarded_by(lock))); // Note: referencing the parent structure is convenient here, but this should probably be disallowed if the child is re-used outside of the parent.
        };
};

// Declare mutex lock/unlock functions.
int mutex_exclusive_trylock(struct Mutex *mu) EXCLUSIVE_TRYLOCK_FUNCTION(1, mu);
void mutex_exclusive_lock(struct Mutex *mu) EXCLUSIVE_LOCK_FUNCTION(mu);
void mutex_shared_lock(struct Mutex *mu) SHARED_LOCK_FUNCTION(mu);
void mutex_unlock(struct Mutex *mu) UNLOCK_FUNCTION(mu);
void mutex_shared_unlock(struct Mutex *mu) __attribute__((release_shared_capability(mu)));
void mutex_exclusive_unlock(struct Mutex *mu) __attribute__((release_capability(mu)));

// Define global variables.
struct Mutex mu1;
struct Mutex mu2 ACQUIRED_AFTER(mu1);
struct Foo foo_ = {&mu1};
int a_ GUARDED_BY(foo_.mu_);
int *b_ PT_GUARDED_BY(foo_.mu_) = &a_;
int c_ GUARDED_VAR;
int *d_ PT_GUARDED_VAR = &c_;

// Define test functions.
int Foo_fun1(int i) SHARED_LOCKS_REQUIRED(mu2) EXCLUSIVE_LOCKS_REQUIRED(mu1) {
  return i;
}

int Foo_fun2(int i) EXCLUSIVE_LOCKS_REQUIRED(mu2) SHARED_LOCKS_REQUIRED(mu1) {
  return i;
}

int Foo_func3(int i) LOCKS_EXCLUDED(mu1, mu2) {
  return i;
}

static int Bar_fun1(int i) EXCLUSIVE_LOCKS_REQUIRED(mu1) {
  return i;
}

void set_value(int *a, int value) EXCLUSIVE_LOCKS_REQUIRED(foo_.mu_) {
  *a = value;
}

int get_value(int *p) SHARED_LOCKS_REQUIRED(foo_.mu_){
  return *p;
}

void unlock_scope(struct Mutex *const *mu) __attribute__((release_capability(**mu)));
void unlock_scope_type_erased(int **priv) __attribute__((release_capability(*(struct Mutex **)priv)));

// Verify late parsing:
#ifdef LATE_PARSING
struct LateParsing {
  int a_value_defined_before GUARDED_BY(a_mutex_defined_late);
  int *a_ptr_defined_before PT_GUARDED_BY(a_mutex_defined_late);
  struct Mutex *a_mutex_defined_early
    ACQUIRED_BEFORE(a_mutex_defined_late);
  struct Mutex *a_mutex_defined_late
    ACQUIRED_AFTER(a_mutex_defined_very_late);
  struct Mutex *a_mutex_defined_very_late;
} late_parsing;
#endif

int main(void) {

  Foo_fun1(1); // expected-warning{{calling function 'Foo_fun1' requires holding mutex 'mu2'}} \
                  expected-warning{{calling function 'Foo_fun1' requires holding mutex 'mu1' exclusively}}

  mutex_exclusive_lock(&mu1); // expected-note{{mutex acquired here}}
  mutex_shared_lock(&mu2);
  Foo_fun1(1);

  mutex_shared_lock(&mu1); // expected-warning{{acquiring mutex 'mu1' that is already held}} \
                              expected-warning{{mutex 'mu1' must be acquired before 'mu2'}}
  mutex_unlock(&mu1);
  mutex_unlock(&mu2);
  mutex_shared_lock(&mu1);
  mutex_exclusive_lock(&mu2);
  Foo_fun2(2);

  mutex_unlock(&mu2);
  mutex_unlock(&mu1);
  mutex_exclusive_lock(&mu1);
  Bar_fun1(3);
  mutex_unlock(&mu1);

  mutex_exclusive_lock(&mu1);
  Foo_func3(4);  // expected-warning{{cannot call function 'Foo_func3' while mutex 'mu1' is held}}
  mutex_unlock(&mu1);

  Foo_func3(5);

  set_value(&a_, 0); // expected-warning{{calling function 'set_value' requires holding mutex 'foo_.mu_' exclusively}}
                     // expected-warning@-1{{passing pointer to variable 'a_' requires holding mutex 'foo_.mu_'}}
  get_value(b_); // expected-warning{{calling function 'get_value' requires holding mutex 'foo_.mu_'}}
                 // expected-warning@-1{{passing pointer 'b_' requires holding mutex 'foo_.mu_'}}
  mutex_exclusive_lock(foo_.mu_);
  set_value(&a_, 1);
  mutex_unlock(foo_.mu_);
  mutex_shared_lock(foo_.mu_);
  (void)(get_value(b_) == 1);
  mutex_unlock(foo_.mu_);

  a_ = 0; // expected-warning{{writing variable 'a_' requires holding mutex 'foo_.mu_'}}
  __WRITE_ONCE(a_, 0); // expected-warning{{writing variable 'a_' requires holding mutex 'foo_.mu_'}}
  (void)(a_ == 0); // expected-warning{{reading variable 'a_' requires holding mutex 'foo_.mu_'}}
  (void)(__READ_ONCE(a_) == 0); // expected-warning{{reading variable 'a_' requires holding mutex 'foo_.mu_'}}
  *b_ = 0; // expected-warning{{writing the value pointed to by 'b_' requires holding mutex 'foo_.mu_' exclusively}}
  __WRITE_ONCE(*b_, 0); // expected-warning{{writing the value pointed to by 'b_' requires holding mutex 'foo_.mu_' exclusively}}
  (void)(*b_ == 0); // expected-warning{{reading the value pointed to by 'b_' requires holding mutex 'foo_.mu_'}}
  (void)(__READ_ONCE(*b_) == 0); // expected-warning{{reading the value pointed to by 'b_' requires holding mutex 'foo_.mu_'}}
  c_ = 0; // expected-warning{{writing variable 'c_' requires holding any mutex exclusively}}
  (void)(*d_ == 0); // expected-warning{{reading the value pointed to by 'd_' requires holding any mutex}}
  mutex_exclusive_lock(foo_.mu_);
  a_ = 0;
  __WRITE_ONCE(a_, 0);
  (void)(a_ == 0);
  (void)(__READ_ONCE(a_) == 0);
  *b_ = 0;
  __WRITE_ONCE(*b_, 0);
  (void)(*b_ == 0);
  (void)(__READ_ONCE(*b_) == 0);
  c_ = 1;
  (void)(*d_ == 1);
  mutex_unlock(foo_.mu_);

  mutex_exclusive_lock(&mu1);    // expected-note {{mutex acquired here}}
  mutex_shared_unlock(&mu1);     // expected-warning {{releasing mutex 'mu1' using shared access, expected exclusive access}}
                                 // expected-note@-1{{mutex released here}}
  mutex_exclusive_unlock(&mu1);  // expected-warning {{releasing mutex 'mu1' that was not held}}

  mutex_shared_lock(&mu1);      // expected-note {{mutex acquired here}}
  mutex_exclusive_unlock(&mu1); // expected-warning {{releasing mutex 'mu1' using exclusive access, expected shared access}}
                                // expected-note@-1{{mutex released here}}
  mutex_shared_unlock(&mu1);    // expected-warning {{releasing mutex 'mu1' that was not held}}

  /// Cleanup functions
  {
    struct Mutex* const __attribute__((cleanup(unlock_scope))) scope = &mu1;
    mutex_exclusive_lock(scope);  // Lock through scope works.
    // Cleanup happens automatically -> no warning.
  }
  {
    struct Mutex* const __attribute__((unused, cleanup(unlock_scope))) scope = &mu1;
    mutex_exclusive_lock(&mu1);  // With basic alias analysis lock through mu1 also works.
  }
  {
    int i = 0;
    mutex_exclusive_lock(&mu1);
    struct Mutex* const __attribute__((unused, cleanup(unlock_scope))) scope = &mu1;
    i++;
  }
  // Cleanup through cast alias pointer in a for-loop; a variant of this pattern
  // appears in the Linux kernel for generic scoped guard macros.
  for (int i = (mutex_exclusive_lock(foo_.mu_), 0),
       *priv __attribute__((cleanup(unlock_scope_type_erased))) = (int *)(__UINTPTR_TYPE__)(foo_.mu_);
       !i; i++) {
    a_ = 42;
  }

  foo_.a_value = 0; // expected-warning {{writing variable 'a_value' requires holding mutex 'foo_.mu_' exclusively}}
  *foo_.a_ptr = 1; // expected-warning {{writing the value pointed to by 'a_ptr' requires holding mutex 'foo_.bar.other_mu' exclusively}}
  foo_.b_value = 0; // expected-warning {{writing variable 'b_value' requires holding mutex 'foo_.task->mu' exclusively}}
  *foo_.b_ptr = 1; // expected-warning {{writing the value pointed to by 'b_ptr' requires holding mutex 'foo_.task->mu' exclusively}}

  mutex_exclusive_lock(foo_.bar.other_mu);
  *foo_.a_ptr = 1;
  mutex_exclusive_lock(foo_.bar.third_mu); // expected-warning{{mutex 'third_mu' must be acquired before 'other_mu'}}
  mutex_exclusive_lock(foo_.mu_); // expected-warning{{mutex 'mu_' must be acquired before 'other_mu'}}
  mutex_exclusive_unlock(foo_.mu_);
  mutex_exclusive_unlock(foo_.bar.other_mu);
  mutex_exclusive_unlock(foo_.bar.third_mu);

  mutex_exclusive_lock(&foo_.task->mu);
  foo_.b_value = 0;
  *foo_.b_ptr = 1;
  mutex_exclusive_unlock(&foo_.task->mu);

#ifdef LATE_PARSING
  late_parsing.a_value_defined_before = 1; // expected-warning{{writing variable 'a_value_defined_before' requires holding mutex 'late_parsing.a_mutex_defined_late' exclusively}}
  late_parsing.a_ptr_defined_before = 0;
  set_value(&late_parsing.a_value_defined_before, 0); // expected-warning{{calling function 'set_value' requires holding mutex 'foo_.mu_' exclusively}}
                                                      // expected-warning@-1{{passing pointer to variable 'a_value_defined_before' requires holding mutex 'late_parsing.a_mutex_defined_late'}}
  mutex_exclusive_lock(late_parsing.a_mutex_defined_late);
  mutex_exclusive_lock(late_parsing.a_mutex_defined_early); // expected-warning{{mutex 'a_mutex_defined_early' must be acquired before 'a_mutex_defined_late'}}
  mutex_exclusive_unlock(late_parsing.a_mutex_defined_early);
  mutex_exclusive_unlock(late_parsing.a_mutex_defined_late);
  mutex_exclusive_lock(late_parsing.a_mutex_defined_late);
  mutex_exclusive_lock(late_parsing.a_mutex_defined_very_late); // expected-warning{{mutex 'a_mutex_defined_very_late' must be acquired before 'a_mutex_defined_late'}}
  mutex_exclusive_unlock(late_parsing.a_mutex_defined_very_late);
  mutex_exclusive_unlock(late_parsing.a_mutex_defined_late);
#endif

  return 0;
}

/*** Reentrancy test ***/
struct LOCKABLE REENTRANT_CAPABILITY ReentrantMutex {};
void reentrant_mutex_lock(struct ReentrantMutex *mu) EXCLUSIVE_LOCK_FUNCTION(mu);
void reentrant_mutex_unlock(struct ReentrantMutex *mu) UNLOCK_FUNCTION(mu);

struct ReentrantMutex rmu;
int r_ GUARDED_BY(&rmu);

void test_reentrant(void) {
  reentrant_mutex_lock(&rmu);
  r_ = 1;
  reentrant_mutex_lock(&rmu);
  r_ = 1;
  reentrant_mutex_unlock(&rmu);
  r_ = 1;
  reentrant_mutex_unlock(&rmu);
  r_ = 1; // expected-warning{{writing variable 'r_' requires holding mutex 'rmu' exclusively}}
}

// In C code, object construction may want to initialize guarded members
// alongside a capability (initialization implies exclusive access); to do so,
// we can assert a capability as part of its initialization. To permit immediate
// use of the capability, it is necessarily to "promote" the type to a reentrant
// capability for the rest of the scope. While this avoids the false positive
// warning on member initialization and immediate use, it does pose the danger
// of false negatives (no warning on actual double-lock in the same function).
void mutex_init(struct Mutex *mu) ASSERT_EXCLUSIVE_LOCK((struct ReentrantMutex *)mu);

struct TestInit {
  struct Mutex mu;
  int a GUARDED_BY(&mu);
};

struct TestInit test_init(void) {
  struct TestInit foo;

  mutex_init(&foo.mu); // initialize capability before guarded members
  foo.a = 0;           // initialize guarded members normally

  // It should be allowed to immediately use the capability in the same
  // function, such as after spawning a thread.
  mutex_exclusive_lock(&foo.mu);
  mutex_exclusive_unlock(&foo.mu);

  return foo;
}

// Function pointer struct members.
struct FPOps {
  struct Mutex mu;
  int a GUARDED_BY(&mu);
  void (*lock)(void) EXCLUSIVE_LOCK_FUNCTION(&mu);
  void (*unlock)(void) UNLOCK_FUNCTION(&mu);
  void (*requires_mu)(void) EXCLUSIVE_LOCKS_REQUIRED(&mu);
};

void test_fp_ops(struct FPOps *ops) {
  ops->lock();
  ops->a = 42;
  ops->requires_mu();
  ops->unlock();
}

void test_fp_ops_fail(struct FPOps *ops) {
  ops->a = 42; // expected-warning {{writing variable 'a' requires holding mutex 'ops->mu' exclusively}}
  ops->requires_mu(); // expected-warning {{calling function 'requires_mu' requires holding mutex 'ops->mu' exclusively}}
}

// '&mu' names the mutex of the same object, as 'mu' does; C has no
// pointer-to-member syntax, so it is not the wildcard '&FPOps::mu' is in C++.
void test_fp_ops_other(struct FPOps *ops, struct FPOps *other) {
  other->lock();
  ops->a = 42; // expected-warning {{writing variable 'a' requires holding mutex 'ops->mu' exclusively}} \
               // expected-note {{found near match 'other->mu'}}
  ops->requires_mu(); // expected-warning {{calling function 'requires_mu' requires holding mutex 'ops->mu' exclusively}} \
                      // expected-note {{found near match 'other->mu'}}
  other->unlock();
}

// The object may be reached without a pointer, and the field may be called
// through an explicit dereference.
void test_fp_ops_value(struct FPOps foo, struct FPOps *ops) {
  foo.lock();
  foo.a = 42;
  (*ops->lock)();
  ops->a = 42;
  (*foo.unlock)();
  foo.a = 42; // expected-warning {{writing variable 'a' requires holding mutex 'foo.mu' exclusively}} \
              // expected-note {{found near match 'ops->mu'}}
  foo.requires_mu(); // expected-warning {{calling function 'requires_mu' requires holding mutex 'foo.mu' exclusively}} \
                     // expected-note {{found near match 'ops->mu'}}
  ops->unlock();
}

// An attribute on a member of an anonymous struct/union may name a field of
// the enclosing record, and vice versa.
struct AnonMembers {
  struct Mutex mu;
  union {
    int a GUARDED_BY(mu);
  };
  struct {
    struct Mutex inner;
    int c GUARDED_BY(inner);
    struct Also {
      int az GUARDED_BY(inner);
    } al;
  };
  int e GUARDED_BY(inner);
  struct {
    struct {
      struct Mutex deep;
      int f GUARDED_BY(mu);
    };
    int g GUARDED_BY(deep);
  };
  int h GUARDED_BY(deep);
  union { struct Mutex um; };
  union { int i GUARDED_BY(um); };
  int j GUARDED_BY(&um); // this object's um, as for i
  struct Mutex after ACQUIRED_AFTER(inner);
};

void test_anon_members(struct AnonMembers *s, struct AnonMembers *other) {
  mutex_exclusive_lock(&s->mu);
  s->a = 1;
  s->f = 6;
  mutex_unlock(&s->mu);
  mutex_exclusive_lock(&s->inner);
  s->c = 3;
  s->e = 5;
  s->al.az = 10;
  mutex_unlock(&s->inner);
  mutex_exclusive_lock(&s->deep);
  s->g = 7;
  s->h = 8;
  mutex_unlock(&s->deep);
  mutex_exclusive_lock(&s->um);
  s->i = 9;
  s->j = 10;
  mutex_unlock(&s->um);
  mutex_exclusive_lock(&other->um);
  s->j = 10; // expected-warning {{writing variable 'j' requires holding mutex 's->um' exclusively}} \
             // expected-note {{found near match 'other->um'}}
  mutex_unlock(&other->um);
  mutex_exclusive_lock(&other->mu);
  s->j = 10; // expected-warning {{writing variable 'j' requires holding mutex 's->um' exclusively}}
  s->a = 1; // expected-warning {{writing variable 'a' requires holding mutex 's->mu' exclusively}} \
            // expected-note {{found near match 'other->mu'}}
  s->e = 5; // expected-warning {{writing variable 'e' requires holding mutex 's->inner' exclusively}}
  s->al.az = 10; // expected-warning {{writing variable 'az' requires holding mutex 's->inner' exclusively}}
  s->f = 6; // expected-warning {{writing variable 'f' requires holding mutex 's->mu' exclusively}} \
            // expected-note {{found near match 'other->mu'}}
  s->g = 7; // expected-warning {{writing variable 'g' requires holding mutex 's->deep' exclusively}}
  s->h = 8; // expected-warning {{writing variable 'h' requires holding mutex 's->deep' exclusively}}
  s->i = 9; // expected-warning {{writing variable 'i' requires holding mutex 's->um' exclusively}}
  mutex_unlock(&other->mu);
}

void test_anon_members_value(struct AnonMembers s) {
  mutex_exclusive_lock(&s.deep);
  s.g = 7;
  s.h = 8;
  mutex_unlock(&s.deep);
  s.h = 8; // expected-warning {{writing variable 'h' requires holding mutex 's.deep' exclusively}}
}

void test_anon_members_order(struct AnonMembers *s) {
  mutex_exclusive_lock(&s->after);
  mutex_exclusive_lock(&s->inner); // expected-warning {{mutex 'inner' must be acquired before 'after'}}
  mutex_unlock(&s->inner);
  mutex_unlock(&s->after);
}

// A field of a named nested record may be guarded by a field of an enclosing
// record, resolved on the nearest enclosing object, and vice versa.
struct NamedNesting {
  struct Mutex mu;
  union { struct Mutex amu; };
  struct Named {
    struct Mutex nmu;
    int nx GUARDED_BY(nmu);
    int ny GUARDED_BY(mu);
    int nv GUARDED_BY(amu);
    struct NamedIn {
      int nix GUARDED_BY(nmu);
    } nin;
  } n, narr[2], *np, *pa[2];
  struct {
    struct Inner {
      struct Mutex imu;
      int w GUARDED_BY(mu);
    } in;
  };
  int y GUARDED_BY(n.nmu);
  int z GUARDED_BY(in.imu);
};

void test_named_nesting(struct NamedNesting *m, struct NamedNesting *o) {
  mutex_exclusive_lock(&m->mu);
  m->n.ny = 1;
  m->in.w = 2;
  m->narr[1].ny = 3;
  m->narr->ny = 3;
  (&m->n)->ny = 5;
  m->np->ny = 4; // expected-warning {{writing variable 'ny' requires holding mutex 'm->np->NamedNesting::mu' exclusively}} \
                 // expected-note {{found near match 'm->mu'}}
  mutex_unlock(&m->mu);
  mutex_exclusive_lock(&o->mu);
  m->n.ny = 1; // expected-warning {{writing variable 'ny' requires holding mutex 'm->mu' exclusively}} \
               // expected-note {{found near match 'o->mu'}}
  m->in.w = 2; // expected-warning {{writing variable 'w' requires holding mutex 'm->mu' exclusively}} \
               // expected-note {{found near match 'o->mu'}}
  mutex_unlock(&o->mu);
  mutex_exclusive_lock(&m->n.nmu);
  mutex_exclusive_lock(&m->in.imu);
  m->y = 1;
  m->z = 2;
  o->y = 1; // expected-warning {{writing variable 'y' requires holding mutex 'o->n.nmu' exclusively}} \
            // expected-note {{found near match 'm->n.nmu'}}
  o->z = 2; // expected-warning {{writing variable 'z' requires holding mutex 'o->in.imu' exclusively}} \
            // expected-note {{found near match 'm->in.imu'}}
  mutex_unlock(&m->in.imu);
  mutex_unlock(&m->n.nmu);
}

// An array of records accessed through its decayed pointer is still an object
// of its element type, whose own field may be named.
void test_named_nesting_array(struct NamedNesting *m, struct Named narr[2]) {
  mutex_exclusive_lock(&m->narr->nmu);
  m->narr->nx = 1;
  m->narr->nin.nix = 2;
  m->narr[1].nx = 3; // expected-warning {{writing variable 'nx' requires holding mutex 'm->narr[1].nmu' exclusively}} \
                     // expected-note {{found near match 'm->narr->nmu'}}
  mutex_unlock(&m->narr->nmu);
  m->narr->nx = 1; // expected-warning {{writing variable 'nx' requires holding mutex 'm->narr->nmu' exclusively}}
  m->narr->nin.nix = 2; // expected-warning {{writing variable 'nix' requires holding mutex 'm->narr->nmu' exclusively}}
  mutex_exclusive_lock(&narr->nmu);
  narr->nx = 1;
  narr->nin.nix = 2;
  mutex_unlock(&narr->nmu);
  // Pointer arithmetic is spelled as written, and is not a subscript.
  mutex_exclusive_lock(&(m->narr + 1)->nmu);
  (m->narr + 1)->nx = 1;
  m->narr[1].nx = 3; // expected-warning {{writing variable 'nx' requires holding mutex 'm->narr[1].nmu' exclusively}} \
                     // expected-note {{found near match '(m->narr + 1)->nmu'}}
  mutex_unlock(&(m->narr + 1)->nmu);
  (m->np + 1)->nx = 1; // expected-warning {{writing variable 'nx' requires holding mutex '(m->np + 1)->nmu' exclusively}}
  // An element of an array of pointers is a pointer.
  mutex_exclusive_lock(&m->pa[1]->nmu);
  m->pa[1]->nx = 1;
  m->pa[0]->nx = 1; // expected-warning {{writing variable 'nx' requires holding mutex 'm->pa[0]->nmu' exclusively}} \
                    // expected-note {{found near match 'm->pa[1]->nmu'}}
  mutex_unlock(&m->pa[1]->nmu);
}

// With only the nested object at hand, its enclosing record's field cannot be
// reached; the requirement is spelled with the field's record.
void test_unreachable(struct NamedNesting *o, struct Named *inner) {
  mutex_exclusive_lock(&o->mu);
  mutex_exclusive_lock(&o->amu);
  o->n.nv = 1;
  inner->ny = 1; // expected-warning {{writing variable 'ny' requires holding mutex 'inner->NamedNesting::mu' exclusively}} \
                 // expected-note {{found near match 'o->mu'}}
  inner->nv = 2; // expected-warning {{writing variable 'nv' requires holding mutex 'inner->NamedNesting::amu' exclusively}} \
                 // expected-note {{found near match 'o->amu'}}
  mutex_unlock(&o->amu);
  mutex_unlock(&o->mu);
}

// An unqualified name is the innermost record's field.
struct Shadowed {
  struct Mutex mu;
  struct Shadowing {
    struct Mutex mu;
    int ny GUARDED_BY(mu);
    struct Deeper {
      int dz GUARDED_BY(mu);
    } d;
  } n;
};

void test_shadowed(struct Shadowed *o) {
  mutex_exclusive_lock(&o->mu);
  o->n.ny = 1;   // expected-warning {{writing variable 'ny' requires holding mutex 'o->n.mu' exclusively}}
  o->n.d.dz = 1; // expected-warning {{writing variable 'dz' requires holding mutex 'o->n.mu' exclusively}}
  mutex_unlock(&o->mu);
  mutex_exclusive_lock(&o->n.mu);
  o->n.ny = 2;
  o->n.d.dz = 2;
  mutex_unlock(&o->n.mu);
}

// Function pointer parameters. The attributes constrain the function reached
// through the pointer, so they are checked where the pointer is called, and
// must not be mistaken for requirements of the enclosing function's callers
// (nor for scoped-lockable parameter annotations). SemaCXX's
// warn-thread-safety-analysis.cpp covers the C++ spellings of this.
typedef void (*visit_fn)(int);

void visit_cb(int x) EXCLUSIVE_LOCKS_REQUIRED(mu1);
void visit_all(visit_fn visit EXCLUSIVE_LOCKS_REQUIRED(mu1), int n);
void visit_all_locked_fp(visit_fn visit EXCLUSIVE_LOCKS_REQUIRED(mu1), int n)
    EXCLUSIVE_LOCKS_REQUIRED(mu1) {
  visit(n);
}
void visit_all_unlocked_fp(visit_fn visit EXCLUSIVE_LOCKS_REQUIRED(mu1), int n) {
  visit(n); // expected-warning {{calling function 'visit' requires holding mutex 'mu1' exclusively}}
}

// Passing an annotated callee is not itself a use of the capability, so these
// calls do not require mu1 to be held here.
void test_fp_param(int n) {
  visit_all(visit_cb, n);
  visit_all(&visit_cb, n);
  visit_all_unlocked_fp(visit_cb, n);
  // Only visit_all_locked_fp's own attribute requires mu1.
  visit_all_locked_fp(visit_cb, n); // expected-warning {{calling function 'visit_all_locked_fp' requires holding mutex 'mu1' exclusively}}
}

// Acquire/release on a function pointer parameter likewise describe the pointee,
// so calling the enclosing function neither acquires nor releases mu1.
void call_locker(void (*lock)(void) EXCLUSIVE_LOCK_FUNCTION(mu1));
void test_fp_param_acquire(void) {
  call_locker(0);
  mutex_exclusive_lock(&mu1);
  mutex_exclusive_unlock(&mu1);
}

// Function pointer attributes referring to parameters.
struct BDev {
  struct Mutex lock;
  int a GUARDED_BY(&lock);
};

struct BDevOps {
  void (*lock)(struct BDev *bdev) EXCLUSIVE_LOCK_FUNCTION(bdev->lock);
  void (*unlock)(struct BDev *bdev) UNLOCK_FUNCTION(bdev->lock);
};

void test_bdev_ops(struct BDevOps *ops, struct BDev *bdev) {
  ops->lock(bdev);
  bdev->a = 42;
  ops->unlock(bdev);
}

void test_bdev_ops_fail(struct BDevOps *ops, struct BDev *bdev) {
  ops->unlock(bdev); // expected-warning {{releasing mutex 'bdev->lock' that was not held}}
}

// lock_returned on a function pointer, naming the pointee's parameter.
struct Mutex *(*bdev_lock_of)(struct BDev *bdev) LOCK_RETURNED(&bdev->lock);
struct BDevLockOps {
  struct Mutex *(*lock_of)(struct BDev *bdev) LOCK_RETURNED(&bdev->lock);
};

void test_bdev_lock_of(struct BDevLockOps *ops, struct BDev *bdev) {
  mutex_exclusive_lock(bdev_lock_of(bdev));
  bdev->a = 42;
  mutex_exclusive_unlock(ops->lock_of(bdev));
  mutex_exclusive_lock(ops->lock_of(bdev));
  mutex_exclusive_unlock(&bdev->lock);
}

void test_bdev_lock_of_fail(struct BDevLockOps *ops, struct BDev *bdev) {
  mutex_exclusive_lock(&mu1);
  mutex_exclusive_unlock(ops->lock_of(bdev)); // expected-warning {{releasing mutex 'bdev->lock' that was not held}}
  mutex_exclusive_unlock(&mu1);
}

void test_lock_of_param(struct BDev *bdev,
                        struct Mutex *(*lock_of)(struct BDev *) LOCK_RETURNED(&bdev->lock)) {
  mutex_exclusive_lock(lock_of(bdev));
  bdev->a = 42;
  mutex_exclusive_unlock(&bdev->lock);
}

// A function pointer field may name a sibling member, which is resolved
// against the object the field was reached through.
struct BDevSelf {
  struct Mutex lock;
  int a GUARDED_BY(lock);
  struct Mutex *(*lock_of)(void) LOCK_RETURNED(lock);
  void (*unlock)(void) UNLOCK_FUNCTION(lock);
};

void test_bdev_self(struct BDevSelf *bdev) {
  mutex_exclusive_lock(bdev->lock_of());
  bdev->a = 42;
  bdev->unlock();
}

void test_bdev_self_fail(struct BDevSelf *bdev, struct BDevSelf *other) {
  mutex_exclusive_lock(other->lock_of());
  bdev->a = 42; // expected-warning {{writing variable 'a' requires holding mutex 'bdev->lock' exclusively}} \
                // expected-note {{found near match 'other->lock'}}
  mutex_exclusive_unlock(bdev->lock_of()); // expected-warning {{releasing mutex 'bdev->lock' that was not held}}
  other->unlock();
}

// The field may also be called through an explicit dereference.
void test_bdev_self_deref(struct BDevSelf *bdev, struct BDevSelf *other) {
  mutex_exclusive_lock((*bdev->lock_of)());
  bdev->a = 42;
  (*bdev->unlock)();
  mutex_exclusive_lock((**other->lock_of)());
  other->a = 42;
  bdev->a = 42; // expected-warning {{writing variable 'a' requires holding mutex 'bdev->lock' exclusively}} \
                // expected-note {{found near match 'other->lock'}}
  mutex_exclusive_unlock((*other->lock_of)());
}

// A pointee parameter shadows a member of the same name, in both modes: the
// release is of the argument, not of 'ops->mu'.
struct ShadowOps {
  void (*unlock)(struct Mutex *mu) UNLOCK_FUNCTION(mu);
  struct Mutex mu;
};

void test_shadow_ops(struct ShadowOps *ops, struct Mutex *m) {
  ops->unlock(m); // expected-warning {{releasing mutex 'm' that was not held}}
}

// Likewise a later parameter of the same name: 'release' releases its own
// argument, leaving the enclosing function's 'mu' held.
void shadow_param(void (*release)(struct Mutex *mu) UNLOCK_FUNCTION(mu),
                  struct Mutex *mu) EXCLUSIVE_LOCKS_REQUIRED(mu) {
  release(&mu1); // expected-warning {{releasing mutex 'mu1' that was not held}}
}

// guarded_by describes the pointer itself, not a call through it, so a pointee
// parameter of the same name does not shadow the member: reading 'cb' is
// guarded by 'ops->mu', in both modes.
struct GuardedOps {
  struct Mutex mu;
  void (*cb)(struct Mutex *mu) GUARDED_BY(mu);
};

void test_guarded_ops(struct GuardedOps *ops, struct Mutex *m) {
  ops->cb(m); // expected-warning {{reading variable 'cb' requires holding mutex 'ops->mu'}}
  mutex_exclusive_lock(&ops->mu);
  ops->cb(m);
  mutex_exclusive_unlock(&ops->mu);
}

#ifdef LATE_PARSING
// Likewise when the member is declared after the field.
struct GuardedOpsLater {
  void (*cb)(struct Mutex *mu) GUARDED_BY(mu);
  struct Mutex mu;
};

void test_guarded_ops_later(struct GuardedOpsLater *ops, struct Mutex *m) {
  ops->cb(m); // expected-warning {{reading variable 'cb' requires holding mutex 'ops->mu'}}
  mutex_exclusive_lock(&ops->mu);
  ops->cb(m);
  mutex_exclusive_unlock(&ops->mu);
}
#endif

#ifdef LATE_PARSING
// A requirement on a parameter may name another parameter declared later. The
// deferred attribute has to end up on the parameter it was written on and stay
// live, so check that the call through it is really honored rather than merely
// accepted: the release consumes the lock, making the second one unheld.
void late_param_cb(void (*release)(struct Mutex *) UNLOCK_FUNCTION(mu),
                   struct Mutex *mu) EXCLUSIVE_LOCKS_REQUIRED(mu) { // expected-note {{mutex acquired here}}
  release(mu); // expected-note {{mutex released here}}
  mutex_exclusive_unlock(mu); // expected-warning {{releasing mutex 'mu' that was not held}}
} // expected-warning {{expecting mutex 'mu' to be held at the end of function}}

// It names 'mu', not the neighbouring parameter: only 'mu' is consumed.
void late_param_other(void (*release)(struct Mutex *) UNLOCK_FUNCTION(mu),
                      struct Mutex *other, struct Mutex *mu)
    EXCLUSIVE_LOCKS_REQUIRED(mu, other) { // expected-note {{mutex acquired here}}
  release(mu);
} // expected-warning {{expecting mutex 'mu' to be held at the end of function}}
#endif

// Without arguments, an attribute on a function pointer field refers to the
// object the field is called through, as it refers to 'this' on a method.
struct LOCKABLE Node {
  void (*lock)(void) EXCLUSIVE_LOCK_FUNCTION();
  void (*unlock)(void) UNLOCK_FUNCTION();
};

void test_node(struct Node *n, struct Node *other) {
  n->lock();
  other->unlock(); // expected-warning {{releasing mutex 'other' that was not held}}
  n->unlock();
}

// Test unusual trylock patterns
void do_some_work(void);
int work_data GUARDED_BY(mu1);

void test_trylock_conditional(void) {
  if (({ int do_work = !!(!mutex_exclusive_trylock(&mu1));
         if (__builtin_expect(do_work, 0))
           do_some_work();
         __builtin_expect(do_work, 0); }))
    return;
  work_data = 1;
  mutex_unlock(&mu1);
}

// How glibc before 2.32 spells assert(): a void conditional operator whose
// false arm does not return. There is no result to branch on later, so the
// try-lock is acquired on the branch itself.
void assert_fail(void) __attribute__((noreturn));
#define assert_trylock(e) ((e) ? (void)0 : assert_fail())

void test_trylock_void_conditional(void) {
  assert_trylock(mutex_exclusive_trylock(&mu1));
  work_data = 1;
  mutex_unlock(&mu1);
}

void test_trylock_void_conditional_via_var(void) {
  int got = mutex_exclusive_trylock(&mu1);
  assert_trylock(got);
  work_data = 1;
  mutex_unlock(&mu1);
}

// Correlated local condition guards under -Wthread-safety-beta.
void escape_bool_ptr(int *p);
int cond_flag_val(void);
void cond_excludes_mu1(void) __attribute__((locks_excluded(mu1)));

void test_guarded_lock_positive(int param_cond, int other, int n) {
  // Init-time bool local.
  _Bool locked = cond_flag_val() != 0;
  if (locked)
    mutex_exclusive_lock(&mu1);
  if (other)
    other = 1;
  if (locked) {
    work_data = 1;
    mutex_unlock(&mu1);
  }

  // Single post-declaration assignment and loop-invariant guard.
  _Bool assigned_later;
  assigned_later = cond_flag_val() != 0;
  if (assigned_later)
    mutex_exclusive_lock(&mu1);
  for (int i = 0; i < n; ++i) {
    if (i == 2)
      continue;
  }
  if (assigned_later)
    mutex_unlock(&mu1);

  // Negated polarity with integer parameter.
  if (!param_cond)
    mutex_exclusive_lock(&mu1);
  if (!param_cond)
    mutex_unlock(&mu1);

  // Trylock inside guard (fs/readdir.c pattern).
  _Bool try_locked = cond_flag_val() != 0;
  if (try_locked) {
    if (!mutex_exclusive_trylock(&mu1))
      return;
  }
  if (other)
    other = 2;
  if (try_locked)
    mutex_unlock(&mu1);

  // Guarded lock promoted by early return on !cond.
  _Bool need_lock = cond_flag_val() != 0;
  if (need_lock)
    mutex_exclusive_lock(&mu1);
  if (!need_lock)
    return;
  work_data = 2;
  mutex_unlock(&mu1);
}

void test_guarded_lock_terminator_preferred(int a, int b) {
  int dummy = 0;
  if (a) {
    mutex_exclusive_lock(&mu1);
    dummy = 1;
  }
  (void)dummy;
  if (a)
    mutex_unlock(&mu1);

  // 3-way merge where both sub-branches lock under b.
  if (b) {
    if (a)
      mutex_exclusive_lock(&mu1);
    else
      mutex_exclusive_lock(&mu1);
  }
  if (b)
    mutex_unlock(&mu1);
}

void test_guarded_lock_negative_access_and_unlock(int cond) {
  if (cond)
    mutex_exclusive_lock(&mu1); // expected-note {{mutex acquired here}}
  work_data = 1; // expected-warning {{writing variable 'work_data' requires holding mutex 'mu1' exclusively}}
  cond_excludes_mu1(); // expected-warning {{cannot call function 'cond_excludes_mu1' while mutex 'mu1' is held}}
  mutex_unlock(&mu1); // expected-warning {{releasing mutex 'mu1' that was not held}}
} // expected-warning {{mutex 'mu1' is still held at the end of function}}

void test_guarded_lock_negative_double_lock(int cond) {
  if (cond)
    mutex_exclusive_lock(&mu1); // expected-note {{mutex acquired here}}
  if (cond) {
    mutex_exclusive_lock(&mu1); // expected-warning {{acquiring mutex 'mu1' that is already held}}
    mutex_unlock(&mu1);
  }
}

void test_guarded_lock_negative_inverted_unlock(int cond) {
  if (cond)
    mutex_exclusive_lock(&mu1); // expected-note {{mutex acquired here}}
  if (!cond)
    mutex_unlock(&mu1); // expected-warning {{releasing mutex 'mu1' that was not held}}
} // expected-warning {{mutex 'mu1' is still held at the end of function}}

void test_guarded_lock_negative_mutation(int cond) {
  if (cond)
    mutex_exclusive_lock(&mu1); // expected-note {{mutex acquired here}}
  cond = 0; // expected-warning {{mutex 'mu1' is not held on every path through here}}
  if (cond)
    mutex_unlock(&mu1); // expected-warning {{releasing mutex 'mu1' that was not held}}
}

void test_guarded_lock_negative_post_lock_mutation(int cond) {
  if (cond) {
    mutex_exclusive_lock(&mu1); // expected-note {{mutex acquired here}}
    cond = 0;
  }
  if (cond) // expected-warning {{mutex 'mu1' is not held on every path through here}}
    mutex_unlock(&mu1); // expected-warning {{releasing mutex 'mu1' that was not held}}
}

void test_guarded_lock_negative_escaped(void) {
  int cond = cond_flag_val();
  escape_bool_ptr(&cond);
  if (cond)
    mutex_exclusive_lock(&mu1); // expected-note {{mutex acquired here}}
  if (cond) // expected-warning {{mutex 'mu1' is not held on every path through here}}
    mutex_unlock(&mu1); // expected-warning {{releasing mutex 'mu1' that was not held}}
}

void test_guarded_lock_negative_loop_mutation(int n) {
  int cond = cond_flag_val();
  if (cond)
    mutex_exclusive_lock(&mu1); // expected-note 2{{mutex acquired here}}
  for (int i = 0; i < n; ++i) { // expected-warning {{expecting mutex 'mu1' to be held at start of each loop}}
    cond = 0; // expected-warning {{mutex 'mu1' is not held on every path through here}}
  }
  if (cond)
    mutex_unlock(&mu1);
}

void test_guarded_lock_negative_required_exit(int cond) // expected-note {{mutex acquired here}}
    __attribute__((acquire_capability(mu1))) {
  if (cond)
    mutex_exclusive_lock(&mu1);
} // expected-warning {{expecting mutex 'mu1' to be held at the end of function}}

void test_guarded_lock_trylock_rebranch(int cond, int other) {
  if (cond)
    mutex_exclusive_lock(&mu1); // expected-note {{mutex acquired here}}
  int locked = mutex_exclusive_trylock(&mu1);
  if (other)
    goto check;
  if (cond)
    mutex_unlock(&mu1);
check:
  if (locked) // expected-warning {{mutex 'mu1' is not held on every path through here}}
    mutex_unlock(&mu1);
}

void assert_mu1_held(void) __attribute__((assert_capability(mu1)));
void assert_mu1_shared_held(void)
    __attribute__((assert_shared_capability(mu1)));
void test_guarded_lock_assert_promotes(int cond) {
  if (cond)
    mutex_exclusive_lock(&mu1);
  assert_mu1_held();
  work_data = 1;
  mutex_unlock(&mu1);
}

void test_guarded_lock_assert_preserves_leak(int cond) {
  if (cond)
    mutex_exclusive_lock(&mu1); // expected-note {{mutex acquired here}}
  assert_mu1_held();
  work_data = 1;
} // expected-warning {{mutex 'mu1' is still held at the end of function}}

void test_guarded_lock_assert_shared_no_downgrade(int cond) {
  if (cond)
    mutex_exclusive_lock(&mu1);
  assert_mu1_shared_held();
  work_data = 1;
  mutex_unlock(&mu1);
}

void test_guarded_lock_narrowing_cast(void) {
  int flags = cond_flag_val();
  if ((char)flags)
    mutex_exclusive_lock(&mu1); // expected-note {{mutex acquired here}}
  if (flags) // expected-warning {{mutex 'mu1' is not held on every path through here}}
    mutex_unlock(&mu1); // expected-warning {{releasing mutex 'mu1' that was not held}}
}

void test_guarded_lock_bool_out_of_range_compare(void) {
  _Bool b = cond_flag_val() != 0;
  if (b)
    mutex_exclusive_lock(&mu1); // expected-note {{mutex acquired here}}
  if (b == 2) // expected-warning {{result of comparison of constant 2 with expression of type '_Bool' is always false}}
    mutex_unlock(&mu1);
  if (b != 2) // expected-warning {{result of comparison of constant 2 with expression of type '_Bool' is always true}}
    mutex_unlock(&mu1); // expected-warning {{releasing mutex 'mu1' that was not held}}
} // expected-warning {{mutex 'mu1' is still held at the end of function}}

void test_guarded_lock_volatile_ignored(volatile int cond) {
  if (cond)
    mutex_exclusive_lock(&mu1); // expected-note {{mutex acquired here}}
  if (cond) // expected-warning {{mutex 'mu1' is not held on every path through here}}
    mutex_unlock(&mu1); // expected-warning {{releasing mutex 'mu1' that was not held}}
}

// We had a problem where we'd skip all attributes that follow a late-parsed
// attribute in a single __attribute__.
void run(void) __attribute__((guarded_by(mu1), guarded_by(mu1))); // expected-warning 2{{only applies to non-static data members and global variables}}

int value_with_multiple_guarded_args GUARDED_BY(mu1, mu2);

int *ptr_with_multiple_guarded_args PT_GUARDED_BY(mu1, mu2);

int value_with_no_open_brace __attribute__((guarded_by)); // expected-error{{'guarded_by' attribute takes at least 1 argument}}
int *ptr_with_no_open_brace __attribute__((pt_guarded_by)); // expected-error{{'pt_guarded_by' attribute takes at least 1 argument}}

int value_with_no_open_brace_on_acquire_after __attribute__((acquired_after)); // expected-error{{'acquired_after' attribute takes at least 1 argument}}
int value_with_no_open_brace_on_acquire_before __attribute__((acquired_before)); // expected-error{{'acquired_before' attribute takes at least 1 argument}}

int value_with_bad_expr GUARDED_BY(bad_expr); // expected-error{{use of undeclared identifier 'bad_expr'}}
int *ptr_with_bad_expr PT_GUARDED_BY(bad_expr); // expected-error{{use of undeclared identifier 'bad_expr'}}

int value_with_bad_expr_on_acquire_after __attribute__((acquired_after(other_bad_expr))); //  expected-error{{use of undeclared identifier 'other_bad_expr'}}
int value_with_bad_expr_on_acquire_before __attribute__((acquired_before(other_bad_expr))); //  expected-error{{use of undeclared identifier 'other_bad_expr'}}

int a_final_expression = 0;
