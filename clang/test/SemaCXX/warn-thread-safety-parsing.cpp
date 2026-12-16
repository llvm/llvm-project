// RUN: %clang_cc1 -fsyntax-only -verify -Wthread-safety %s
// RUN: %clang_cc1 -fsyntax-only -verify -Wthread-safety -std=c++98 %s
// RUN: %clang_cc1 -fsyntax-only -verify -Wthread-safety -std=c++11 %s
// RUN: %clang_cc1 -fsyntax-only -verify -Wthread-safety -std=c++20 %s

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
#define TRY_ACQUIRE_RANGE(...)          __attribute__ ((try_acquire_capability_range(__VA_ARGS__)))
#define TRY_ACQUIRE_SHARED_RANGE(...)   __attribute__ ((try_acquire_shared_capability_range(__VA_ARGS__)))
#define UNLOCK_FUNCTION(...)            __attribute__ ((unlock_function(__VA_ARGS__)))
#define LOCK_RETURNED(x)    __attribute__ ((lock_returned(x)))
#define LOCKS_EXCLUDED(...) __attribute__ ((locks_excluded(__VA_ARGS__)))
#define EXCLUSIVE_LOCKS_REQUIRED(...) \
  __attribute__ ((exclusive_locks_required(__VA_ARGS__)))
#define SHARED_LOCKS_REQUIRED(...) \
  __attribute__ ((shared_locks_required(__VA_ARGS__)))
#define NO_THREAD_SAFETY_ANALYSIS  __attribute__ ((no_thread_safety_analysis))


class LOCKABLE Mutex {
  public:
  void Lock()          EXCLUSIVE_LOCK_FUNCTION();
  void ReaderLock()    SHARED_LOCK_FUNCTION();
  void Unlock()        UNLOCK_FUNCTION();

  bool TryLock()       EXCLUSIVE_TRYLOCK_FUNCTION(true);
  bool ReaderTryLock() SHARED_TRYLOCK_FUNCTION(true);

  void AssertHeld()       ASSERT_EXCLUSIVE_LOCK();
  void AssertReaderHeld() ASSERT_SHARED_LOCK();
};

class UnlockableMu{
};

class MuWrapper {
  public:
  Mutex mu;
  Mutex getMu() {
    return mu;
  }
  Mutex * getMuPointer() {
    return &mu;
  }
};


class MuDoubleWrapper {
  public:
  MuWrapper* muWrapper;
  MuWrapper* getWrapper() {
    return muWrapper;
  }
};

class SCOPED_LOCKABLE MutexLock {
 public:
  MutexLock(Mutex *mu) EXCLUSIVE_LOCK_FUNCTION(mu);
  ~MutexLock() UNLOCK_FUNCTION();
};

Mutex mu1;
UnlockableMu umu;
Mutex mu2;
MuWrapper muWrapper;
MuDoubleWrapper muDoubleWrapper;
Mutex* muPointer;
Mutex** muDoublePointer = & muPointer;
Mutex& muRef = mu1;

//---------------------------------------//
// Scoping tests
//--------------------------------------//

class Foo {
  Mutex foomu;
  void needLock() EXCLUSIVE_LOCK_FUNCTION(foomu);
};

class Foo2 {
  void needLock() EXCLUSIVE_LOCK_FUNCTION(foomu);
  Mutex foomu;
};

class Bar {
 Mutex barmu;
 Mutex barmu2 ACQUIRED_AFTER(barmu);
};


//-----------------------------------------//
//   No Thread Safety Analysis (noanal)    //
//-----------------------------------------//

// FIXME: Right now we cannot parse attributes put on function definitions
// We would like to patch this at some point.

#if !__has_attribute(no_thread_safety_analysis)
#error "Should support no_thread_safety_analysis attribute"
#endif

void noanal_fun() NO_THREAD_SAFETY_ANALYSIS;

void noanal_fun_args() __attribute__((no_thread_safety_analysis(1))); // \
  // expected-error {{'no_thread_safety_analysis' attribute takes no arguments}}

int noanal_testfn(int y) NO_THREAD_SAFETY_ANALYSIS;

int noanal_testfn(int y) {
  int x NO_THREAD_SAFETY_ANALYSIS = y; // \
    // expected-warning {{'no_thread_safety_analysis' attribute only applies to functions}}
  return x;
};

int noanal_test_var NO_THREAD_SAFETY_ANALYSIS; // \
  // expected-warning {{'no_thread_safety_analysis' attribute only applies to functions}}

class NoanalFoo {
 private:
  int test_field NO_THREAD_SAFETY_ANALYSIS; // \
    // expected-warning {{'no_thread_safety_analysis' attribute only applies to functions}}
  void test_method() NO_THREAD_SAFETY_ANALYSIS;
};

class NO_THREAD_SAFETY_ANALYSIS NoanalTestClass { // \
  // expected-warning {{'no_thread_safety_analysis' attribute only applies to functions}}
};

void noanal_fun_params(int lvar NO_THREAD_SAFETY_ANALYSIS); // \
  // expected-warning {{'no_thread_safety_analysis' attribute only applies to functions}}


//-----------------------------------------//
//  Guarded Var Attribute (gv)
//-----------------------------------------//

#if !__has_attribute(guarded_var)
#error "Should support guarded_var attribute"
#endif

int gv_var_noargs GUARDED_VAR;

int gv_var_args __attribute__((guarded_var(1))); // \
  // expected-error {{'guarded_var' attribute takes no arguments}}

class GVFoo {
 private:
  int gv_field_noargs GUARDED_VAR;
  int gv_field_args __attribute__((guarded_var(1))); // \
    // expected-error {{'guarded_var' attribute takes no arguments}}
};

class GUARDED_VAR GV { // \
  // expected-warning {{'guarded_var' attribute only applies to non-static data members and global variables}}
};

void gv_function() GUARDED_VAR; // \
  // expected-warning {{'guarded_var' attribute only applies to}}

void gv_function_params(int gv_lvar GUARDED_VAR); // \
  // expected-warning {{'guarded_var' attribute only applies to}}

int gv_testfn(int y){
  int x GUARDED_VAR = y; // \
    // expected-warning {{'guarded_var' attribute only applies to}}
  return x;
}

//-----------------------------------------//
//   Pt Guarded Var Attribute (pgv)
//-----------------------------------------//

//FIXME: add support for boost::scoped_ptr<int> fancyptr  and references

#if !__has_attribute(pt_guarded_var)
#error "Should support pt_guarded_var attribute"
#endif

int *pgv_pt_var_noargs PT_GUARDED_VAR;

int pgv_var_noargs PT_GUARDED_VAR; // \
    // expected-warning {{'pt_guarded_var' only applies to pointer types; type here is 'int'}}

class PGVFoo {
 private:
  int *pt_field_noargs PT_GUARDED_VAR;
  int field_noargs PT_GUARDED_VAR; // \
    // expected-warning {{'pt_guarded_var' only applies to pointer types; type here is 'int'}}
  int *gv_field_args __attribute__((pt_guarded_var(1))); // \
    // expected-error {{'pt_guarded_var' attribute takes no arguments}}
};

class PT_GUARDED_VAR PGV { // \
  // expected-warning {{'pt_guarded_var' attribute only applies to non-static data members and global variables}}
};

int *pgv_var_args __attribute__((pt_guarded_var(1))); // \
  // expected-error {{'pt_guarded_var' attribute takes no arguments}}


void pgv_function() PT_GUARDED_VAR; // \
  // expected-warning {{'pt_guarded_var' attribute only applies to}}

void pgv_function_params(int *gv_lvar PT_GUARDED_VAR); // \
  // expected-warning {{'pt_guarded_var' attribute only applies to}}

void pgv_testfn(int y){
  int *x PT_GUARDED_VAR = new int(0); // \
    // expected-warning {{'pt_guarded_var' attribute only applies to}}
  delete x;
}

//-----------------------------------------//
//  Lockable Attribute (l)
//-----------------------------------------//

//FIXME: In future we may want to add support for structs, ObjC classes, etc.

#if !__has_attribute(lockable)
#error "Should support lockable attribute"
#endif

class LOCKABLE LTestClass {
};

class __attribute__((lockable (1))) LTestClass_args { // \
    // expected-error {{'lockable' attribute takes no arguments}}
};

void l_test_function() LOCKABLE;  // \
  // expected-warning {{'lockable' attribute only applies to structs, unions, and classes}}

int l_testfn(int y) {
  int x LOCKABLE = y; // \
    // expected-warning {{'lockable' attribute only applies to}}
  return x;
}

int l_test_var LOCKABLE; // \
  // expected-warning {{'lockable' attribute only applies to}}

class LFoo {
 private:
  int test_field LOCKABLE; // \
    // expected-warning {{'lockable' attribute only applies to}}
  void test_method() LOCKABLE; // \
    // expected-warning {{'lockable' attribute only applies to}}
};


void l_function_params(int lvar LOCKABLE); // \
  // expected-warning {{'lockable' attribute only applies to}}

class LOCKABLE REENTRANT_CAPABILITY LTestReentrant {
};

// Attribute order does matter.
class REENTRANT_CAPABILITY LOCKABLE LTestReentrantWrongOrder { // \
  // expected-warning {{'reentrant_capability' attribute on 'LTestReentrantWrongOrder' must be preceded by 'capability' attribute}}
};

class REENTRANT_CAPABILITY LTestReentrantOnly { // \
  // expected-warning {{'reentrant_capability' attribute on 'LTestReentrantOnly' must be preceded by 'capability' attribute}}
};

//-----------------------------------------//
//  Scoped Lockable Attribute (sl)
//-----------------------------------------//

#if !__has_attribute(scoped_lockable)
#error "Should support scoped_lockable attribute"
#endif

class SCOPED_LOCKABLE SLTestClass {
};

class __attribute__((scoped_lockable (1))) SLTestClass_args { // \
  // expected-error {{'scoped_lockable' attribute takes no arguments}}
};

void sl_test_function() SCOPED_LOCKABLE;  // \
  // expected-warning {{'scoped_lockable' attribute only applies to structs, unions, and classes}}

int sl_testfn(int y) {
  int x SCOPED_LOCKABLE = y; // \
    // expected-warning {{'scoped_lockable' attribute only applies to}}
  return x;
}

int sl_test_var SCOPED_LOCKABLE; // \
  // expected-warning {{'scoped_lockable' attribute only applies to}}

class SLFoo {
 private:
  int test_field SCOPED_LOCKABLE; // \
    // expected-warning {{'scoped_lockable' attribute only applies to}}
  void test_method() SCOPED_LOCKABLE; // \
    // expected-warning {{'scoped_lockable' attribute only applies to}}
};


void sl_function_params(int lvar SCOPED_LOCKABLE); // \
  // expected-warning {{'scoped_lockable' attribute only applies to}}


//-----------------------------------------//
//  Guarded By Attribute (gb)
//-----------------------------------------//

#if !__has_attribute(guarded_by)
#error "Should support guarded_by attribute"
#endif

//1. Check applied to the right types & argument number

int gb_var_arg GUARDED_BY(mu1);

int gb_non_ascii GUARDED_BY(L"wide"); // expected-warning {{ignoring 'guarded_by' attribute because its argument is invalid}}

int gb_var_args GUARDED_BY(mu1, mu2);

int gb_var_noargs __attribute__((guarded_by)); // \
  // expected-error {{'guarded_by' attribute takes at least 1 argument}}

class GBFoo {
 private:
  int gb_field_noargs __attribute__((guarded_by)); // \
    // expected-error {{'guarded_by' attribute takes at least 1 argument}}
  int gb_field_args GUARDED_BY(mu1);
  int gb_field_multi GUARDED_BY(mu1, mu2);
};

class GUARDED_BY(mu1) GB { // \
  // expected-warning {{'guarded_by' attribute only applies to non-static data members and global variables}}
};

void gb_function() GUARDED_BY(mu1); // \
  // expected-warning {{'guarded_by' attribute only applies to}}

void gb_function_params(int gv_lvar GUARDED_BY(mu1)); // \
  // expected-warning {{'guarded_by' attribute only applies to}}

int gb_testfn(int y){
  int x GUARDED_BY(mu1) = y; // \
    // expected-warning {{'guarded_by' attribute only applies to}}
  return x;
}

//2. Check argument parsing.

// legal attribute arguments
int gb_var_arg_1 GUARDED_BY(muWrapper.mu);
int gb_var_arg_2 GUARDED_BY(muDoubleWrapper.muWrapper->mu);
int gb_var_arg_3 GUARDED_BY(muWrapper.getMu());
int gb_var_arg_4 GUARDED_BY(*muWrapper.getMuPointer());
int gb_var_arg_5 GUARDED_BY(&mu1);
int gb_var_arg_6 GUARDED_BY(muRef);
int gb_var_arg_7 GUARDED_BY(muDoubleWrapper.getWrapper()->getMu());
int gb_var_arg_8 GUARDED_BY(muPointer);
int gb_var_arg_9 GUARDED_BY(!&mu1);
int gb_var_arg_10 GUARDED_BY(!&*&mu1);

// illegal attribute arguments
int gb_var_arg_bad_1 GUARDED_BY(1); // \
  // expected-warning {{'guarded_by' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'int'}}
int gb_var_arg_bad_2 GUARDED_BY("mu"); // \
  // expected-warning {{ignoring 'guarded_by' attribute because its argument is invalid}}
int gb_var_arg_bad_3 GUARDED_BY(muDoublePointer); // \
  // expected-warning {{'guarded_by' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'Mutex **'}}
int gb_var_arg_bad_4 GUARDED_BY(umu); // \
  // expected-warning {{'guarded_by' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'UnlockableMu'}}

//3.
// Thread Safety analysis tests


//-----------------------------------------//
//  Pt Guarded By Attribute (pgb)
//-----------------------------------------//

#if !__has_attribute(pt_guarded_by)
#error "Should support pt_guarded_by attribute"
#endif

//1. Check applied to the right types & argument number

int *pgb_var_noargs __attribute__((pt_guarded_by)); // \
  // expected-error {{'pt_guarded_by' attribute takes at least 1 argument}}

int *pgb_ptr_var_arg PT_GUARDED_BY(mu1);

int *pgb_ptr_var_args PT_GUARDED_BY(mu1, mu2);

int pgb_var_args PT_GUARDED_BY(mu1); // \
  // expected-warning {{'pt_guarded_by' only applies to pointer types; type here is 'int'}}

class PGBFoo {
 private:
  int *pgb_field_noargs __attribute__((pt_guarded_by)); // \
    // expected-error {{'pt_guarded_by' attribute takes at least 1 argument}}
  int *pgb_field_args PT_GUARDED_BY(mu1);
  int *pgb_field_multi PT_GUARDED_BY(mu1, mu2);
};

class PT_GUARDED_BY(mu1) PGB { // \
  // expected-warning {{'pt_guarded_by' attribute only applies to non-static data members and global variables}}
};

void pgb_function() PT_GUARDED_BY(mu1); // \
  // expected-warning {{'pt_guarded_by' attribute only applies to}}

void pgb_function_params(int gv_lvar PT_GUARDED_BY(mu1)); // \
  // expected-warning {{'pt_guarded_by' attribute only applies to}}

void pgb_testfn(int y){
  int *x PT_GUARDED_BY(mu1) = new int(0); // \
    // expected-warning {{'pt_guarded_by' attribute only applies to}}
  delete x;
}

//2. Check argument parsing.

// legal attribute arguments
int * pgb_var_arg_1 PT_GUARDED_BY(muWrapper.mu);
int * pgb_var_arg_2 PT_GUARDED_BY(muDoubleWrapper.muWrapper->mu);
int * pgb_var_arg_3 PT_GUARDED_BY(muWrapper.getMu());
int * pgb_var_arg_4 PT_GUARDED_BY(*muWrapper.getMuPointer());
int * pgb_var_arg_5 PT_GUARDED_BY(&mu1);
int * pgb_var_arg_6 PT_GUARDED_BY(muRef);
int * pgb_var_arg_7 PT_GUARDED_BY(muDoubleWrapper.getWrapper()->getMu());
int * pgb_var_arg_8 PT_GUARDED_BY(muPointer);


// illegal attribute arguments
int * pgb_var_arg_bad_1 PT_GUARDED_BY(1); // \
  // expected-warning {{'pt_guarded_by' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'int'}}
int * pgb_var_arg_bad_2 PT_GUARDED_BY("mu"); // \
  // expected-warning {{ignoring 'pt_guarded_by' attribute because its argument is invalid}}
int * pgb_var_arg_bad_3 PT_GUARDED_BY(muDoublePointer); // \
  // expected-warning {{'pt_guarded_by' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'Mutex **'}}
int * pgb_var_arg_bad_4 PT_GUARDED_BY(umu); // \
  // expected-warning {{'pt_guarded_by' attribute requires arguments whose type is annotated with 'capability' attribute}}


//-----------------------------------------//
//  Acquired After (aa)
//-----------------------------------------//

// FIXME: Would we like this attribute to take more than 1 arg?

#if !__has_attribute(acquired_after)
#error "Should support acquired_after attribute"
#endif

Mutex mu_aa ACQUIRED_AFTER(mu1);

Mutex aa_var_noargs __attribute__((acquired_after)); // \
  // expected-error {{'acquired_after' attribute takes at least 1 argument}}

class AAFoo {
 private:
  Mutex aa_field_noargs __attribute__((acquired_after)); // \
    // expected-error {{'acquired_after' attribute takes at least 1 argument}}
  Mutex aa_field_args ACQUIRED_AFTER(mu1);
};

class ACQUIRED_AFTER(mu1) AA { // \
  // expected-warning {{'acquired_after' attribute only applies to non-static data members and global variables}}
};

void aa_function() ACQUIRED_AFTER(mu1); // \
  // expected-warning {{'acquired_after' attribute only applies to}}

void aa_function_params(int gv_lvar ACQUIRED_AFTER(mu1)); // \
  // expected-warning {{'acquired_after' attribute only applies to}}

void aa_testfn(int y){
  Mutex x ACQUIRED_AFTER(mu1) = Mutex(); // \
    // expected-warning {{'acquired_after' attribute only applies to}}
}

//Check argument parsing.

// legal attribute arguments
Mutex aa_var_arg_1 ACQUIRED_AFTER(muWrapper.mu);
Mutex aa_var_arg_2 ACQUIRED_AFTER(muDoubleWrapper.muWrapper->mu);
Mutex aa_var_arg_3 ACQUIRED_AFTER(muWrapper.getMu());
Mutex aa_var_arg_4 ACQUIRED_AFTER(*muWrapper.getMuPointer());
Mutex aa_var_arg_5 ACQUIRED_AFTER(&mu1);
Mutex aa_var_arg_6 ACQUIRED_AFTER(muRef);
Mutex aa_var_arg_7 ACQUIRED_AFTER(muDoubleWrapper.getWrapper()->getMu());
Mutex aa_var_arg_8 ACQUIRED_AFTER(muPointer);


// illegal attribute arguments
Mutex aa_var_arg_bad_1 ACQUIRED_AFTER(1); // \
  // expected-warning {{'acquired_after' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'int'}}
Mutex aa_var_arg_bad_2 ACQUIRED_AFTER("mu"); // \
  // expected-warning {{ignoring 'acquired_after' attribute because its argument is invalid}}
Mutex aa_var_arg_bad_3 ACQUIRED_AFTER(muDoublePointer); // \
  // expected-warning {{'acquired_after' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'Mutex **'}}
Mutex aa_var_arg_bad_4 ACQUIRED_AFTER(umu); // \
  // expected-warning {{'acquired_after' attribute requires arguments whose type is annotated with 'capability' attribute}}
UnlockableMu aa_var_arg_bad_5 ACQUIRED_AFTER(mu_aa); // \
  // expected-warning {{'acquired_after' attribute can only be applied in a context annotated with 'capability' attribute}}

//-----------------------------------------//
//  Acquired Before (ab)
//-----------------------------------------//

#if !__has_attribute(acquired_before)
#error "Should support acquired_before attribute"
#endif

Mutex mu_ab ACQUIRED_BEFORE(mu1);

Mutex ab_var_noargs __attribute__((acquired_before)); // \
  // expected-error {{'acquired_before' attribute takes at least 1 argument}}

class ABFoo {
 private:
  Mutex ab_field_noargs __attribute__((acquired_before)); // \
    // expected-error {{'acquired_before' attribute takes at least 1 argument}}
  Mutex ab_field_args ACQUIRED_BEFORE(mu1);
};

class ACQUIRED_BEFORE(mu1) AB { // \
  // expected-warning {{'acquired_before' attribute only applies to non-static data members and global variables}}
};

void ab_function() ACQUIRED_BEFORE(mu1); // \
  // expected-warning {{'acquired_before' attribute only applies to}}

void ab_function_params(int gv_lvar ACQUIRED_BEFORE(mu1)); // \
  // expected-warning {{'acquired_before' attribute only applies to}}

void ab_testfn(int y){
  Mutex x ACQUIRED_BEFORE(mu1) = Mutex(); // \
    // expected-warning {{'acquired_before' attribute only applies to}}
}

// Note: illegal int ab_int ACQUIRED_BEFORE(mu1) will
// be taken care of by warnings that ab__int is not lockable.

//Check argument parsing.

// legal attribute arguments
Mutex ab_var_arg_1 ACQUIRED_BEFORE(muWrapper.mu);
Mutex ab_var_arg_2 ACQUIRED_BEFORE(muDoubleWrapper.muWrapper->mu);
Mutex ab_var_arg_3 ACQUIRED_BEFORE(muWrapper.getMu());
Mutex ab_var_arg_4 ACQUIRED_BEFORE(*muWrapper.getMuPointer());
Mutex ab_var_arg_5 ACQUIRED_BEFORE(&mu1);
Mutex ab_var_arg_6 ACQUIRED_BEFORE(muRef);
Mutex ab_var_arg_7 ACQUIRED_BEFORE(muDoubleWrapper.getWrapper()->getMu());
Mutex ab_var_arg_8 ACQUIRED_BEFORE(muPointer);


// illegal attribute arguments
Mutex ab_var_arg_bad_1 ACQUIRED_BEFORE(1); // \
  // expected-warning {{'acquired_before' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'int'}}
Mutex ab_var_arg_bad_2 ACQUIRED_BEFORE("mu"); // \
  // expected-warning {{ignoring 'acquired_before' attribute because its argument is invalid}}
Mutex ab_var_arg_bad_3 ACQUIRED_BEFORE(muDoublePointer); // \
  // expected-warning {{'acquired_before' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'Mutex **'}}
Mutex ab_var_arg_bad_4 ACQUIRED_BEFORE(umu); // \
  // expected-warning {{'acquired_before' attribute requires arguments whose type is annotated with 'capability' attribute}}
UnlockableMu ab_var_arg_bad_5 ACQUIRED_BEFORE(mu_ab); // \
  // expected-warning {{'acquired_before' attribute can only be applied in a context annotated with 'capability' attribute}}


//-----------------------------------------//
//  Exclusive Lock Function (elf)
//-----------------------------------------//

#if !__has_attribute(exclusive_lock_function)
#error "Should support exclusive_lock_function attribute"
#endif

// takes zero or more arguments, all locks (vars/fields)

void elf_function() EXCLUSIVE_LOCK_FUNCTION(); // expected-warning {{'exclusive_lock_function' attribute without capability arguments can only be applied to non-static methods and function pointer members of a class}}

void elf_function_args() EXCLUSIVE_LOCK_FUNCTION(mu1, mu2);

int elf_testfn(int y) EXCLUSIVE_LOCK_FUNCTION(); // expected-warning {{'exclusive_lock_function' attribute without capability arguments can only be applied to non-static methods and function pointer members of a class}}

int elf_testfn(int y) {
  int x EXCLUSIVE_LOCK_FUNCTION() = y; // \
    // expected-warning {{'exclusive_lock_function' attribute on a variable requires the variable to be of function pointer type}}
  return x;
};

int elf_test_var EXCLUSIVE_LOCK_FUNCTION(); // \
  // expected-warning {{'exclusive_lock_function' attribute on a variable requires the variable to be of function pointer type}}

class ElfFoo {
 private:
  int test_field EXCLUSIVE_LOCK_FUNCTION(); // \
    // expected-warning {{'exclusive_lock_function' attribute on a field requires the field to be of function pointer type}}
  void test_method() EXCLUSIVE_LOCK_FUNCTION(); // \
    // expected-warning {{'exclusive_lock_function' attribute without capability arguments refers to 'this', but 'ElfFoo' isn't annotated with 'capability' or 'scoped_lockable' attribute}}
};

class EXCLUSIVE_LOCK_FUNCTION() ElfTestClass { // \
  // expected-warning {{'exclusive_lock_function' attribute only applies to functions, variables, and non-static data members}}
};

void elf_fun_params1(MutexLock& scope EXCLUSIVE_LOCK_FUNCTION(mu1));
void elf_fun_params2(int lvar EXCLUSIVE_LOCK_FUNCTION(mu1)); // \
  // expected-warning{{'exclusive_lock_function' attribute applies to function parameters only if their type is a function pointer or a reference to a 'scoped_lockable'-annotated type}}
void elf_fun_params3(MutexLock& scope EXCLUSIVE_LOCK_FUNCTION()); // \
  // expected-warning{{'exclusive_lock_function' attribute without capability arguments can only be applied to non-static methods and function pointer members of a class}}

// Check argument parsing.

// legal attribute arguments
int elf_function_1() EXCLUSIVE_LOCK_FUNCTION(muWrapper.mu);
int elf_function_2() EXCLUSIVE_LOCK_FUNCTION(muDoubleWrapper.muWrapper->mu);
int elf_function_3() EXCLUSIVE_LOCK_FUNCTION(muWrapper.getMu());
int elf_function_4() EXCLUSIVE_LOCK_FUNCTION(*muWrapper.getMuPointer());
int elf_function_5() EXCLUSIVE_LOCK_FUNCTION(&mu1);
int elf_function_6() EXCLUSIVE_LOCK_FUNCTION(muRef);
int elf_function_7() EXCLUSIVE_LOCK_FUNCTION(muDoubleWrapper.getWrapper()->getMu());
int elf_function_8() EXCLUSIVE_LOCK_FUNCTION(muPointer);
int elf_function_9(Mutex x) EXCLUSIVE_LOCK_FUNCTION(1);
int elf_function_9(Mutex x, Mutex y) EXCLUSIVE_LOCK_FUNCTION(1,2);


// illegal attribute arguments
int elf_function_bad_2() EXCLUSIVE_LOCK_FUNCTION("mu"); // \
  // expected-warning {{ignoring 'exclusive_lock_function' attribute because its argument is invalid}}
int elf_function_bad_3() EXCLUSIVE_LOCK_FUNCTION(muDoublePointer); // \
  // expected-warning {{'exclusive_lock_function' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'Mutex **'}}
int elf_function_bad_4() EXCLUSIVE_LOCK_FUNCTION(umu); // \
  // expected-warning {{'exclusive_lock_function' attribute requires arguments whose type is annotated with 'capability' attribute}}

int elf_function_bad_1() EXCLUSIVE_LOCK_FUNCTION(1); // \
  // expected-error {{'exclusive_lock_function' attribute parameter 1 is out of bounds: no parameters to index into}}
int elf_function_bad_5(Mutex x) EXCLUSIVE_LOCK_FUNCTION(0); // \
  // expected-error {{'exclusive_lock_function' attribute parameter 1 is out of bounds: can only be 1, since there is one parameter}}
int elf_function_bad_6(Mutex x, Mutex y) EXCLUSIVE_LOCK_FUNCTION(0); // \
  // expected-error {{'exclusive_lock_function' attribute parameter 1 is out of bounds: must be between 1 and 2}}
int elf_function_bad_7() EXCLUSIVE_LOCK_FUNCTION(0); // \
  // expected-error {{'exclusive_lock_function' attribute parameter 1 is out of bounds: no parameters to index into}}

template<typename Mu>
int elf_template(Mu& mu) EXCLUSIVE_LOCK_FUNCTION(mu) {}

template int elf_template<Mutex>(Mutex&);
// FIXME: warn on template instantiation.
template int elf_template<UnlockableMu>(UnlockableMu&);

#if __cplusplus >= 201103

template<typename... Mus>
int elf_variadic_template(Mus&... mus) EXCLUSIVE_LOCK_FUNCTION(mus...) {}

template int elf_variadic_template<Mutex, Mutex>(Mutex&, Mutex&);
// FIXME: warn on template instantiation.
template int elf_variadic_template<Mutex, UnlockableMu>(Mutex&, UnlockableMu&);

#endif


//-----------------------------------------//
//  Shared Lock Function (slf)
//-----------------------------------------//

#if !__has_attribute(shared_lock_function)
#error "Should support shared_lock_function attribute"
#endif

// takes zero or more arguments, all locks (vars/fields)

void slf_function() SHARED_LOCK_FUNCTION(); // expected-warning {{'shared_lock_function' attribute without capability arguments can only be applied to non-static methods and function pointer members of a class}}

void slf_function_args() SHARED_LOCK_FUNCTION(mu1, mu2);

int slf_testfn(int y) SHARED_LOCK_FUNCTION(); // expected-warning {{'shared_lock_function' attribute without capability arguments can only be applied to non-static methods and function pointer members of a class}}

int slf_testfn(int y) {
  int x SHARED_LOCK_FUNCTION() = y; // \
    // expected-warning {{'shared_lock_function' attribute on a variable requires the variable to be of function pointer type}}
  return x;
};

int slf_test_var SHARED_LOCK_FUNCTION(); // \
  // expected-warning {{'shared_lock_function' attribute on a variable requires the variable to be of function pointer type}}

void slf_fun_params1(MutexLock& scope SHARED_LOCK_FUNCTION(mu1));
void slf_fun_params2(int lvar SHARED_LOCK_FUNCTION(mu1)); // \
  // expected-warning {{'shared_lock_function' attribute applies to function parameters only if their type is a function pointer or a reference to a 'scoped_lockable'-annotated type}}
void slf_fun_params3(MutexLock& scope SHARED_LOCK_FUNCTION()); // \
  // expected-warning {{'shared_lock_function' attribute without capability arguments can only be applied to non-static methods and function pointer members of a class}}

class SlfFoo {
 private:
  int test_field SHARED_LOCK_FUNCTION(); // \
    // expected-warning {{'shared_lock_function' attribute on a field requires the field to be of function pointer type}}
  void test_method() SHARED_LOCK_FUNCTION(); // \
    // expected-warning {{'shared_lock_function' attribute without capability arguments refers to 'this', but 'SlfFoo' isn't annotated with 'capability' or 'scoped_lockable' attribute}}
};

class SHARED_LOCK_FUNCTION() SlfTestClass { // \
  // expected-warning {{'shared_lock_function' attribute only applies to functions, variables, and non-static data members}}
};

// Check argument parsing.

// legal attribute arguments
int slf_function_1() SHARED_LOCK_FUNCTION(muWrapper.mu);
int slf_function_2() SHARED_LOCK_FUNCTION(muDoubleWrapper.muWrapper->mu);
int slf_function_3() SHARED_LOCK_FUNCTION(muWrapper.getMu());
int slf_function_4() SHARED_LOCK_FUNCTION(*muWrapper.getMuPointer());
int slf_function_5() SHARED_LOCK_FUNCTION(&mu1);
int slf_function_6() SHARED_LOCK_FUNCTION(muRef);
int slf_function_7() SHARED_LOCK_FUNCTION(muDoubleWrapper.getWrapper()->getMu());
int slf_function_8() SHARED_LOCK_FUNCTION(muPointer);
int slf_function_9(Mutex x) SHARED_LOCK_FUNCTION(1);
int slf_function_9(Mutex x, Mutex y) SHARED_LOCK_FUNCTION(1,2);


// illegal attribute arguments
int slf_function_bad_2() SHARED_LOCK_FUNCTION("mu"); // \
  // expected-warning {{ignoring 'shared_lock_function' attribute because its argument is invalid}}
int slf_function_bad_3() SHARED_LOCK_FUNCTION(muDoublePointer); // \
  // expected-warning {{'shared_lock_function' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'Mutex **'}}
int slf_function_bad_4() SHARED_LOCK_FUNCTION(umu); // \
  // expected-warning {{'shared_lock_function' attribute requires arguments whose type is annotated with 'capability' attribute}}

int slf_function_bad_1() SHARED_LOCK_FUNCTION(1); // \
  // expected-error {{'shared_lock_function' attribute parameter 1 is out of bounds: no parameters to index into}}
int slf_function_bad_5(Mutex x) SHARED_LOCK_FUNCTION(0); // \
  // expected-error {{'shared_lock_function' attribute parameter 1 is out of bounds: can only be 1, since there is one parameter}}
int slf_function_bad_6(Mutex x, Mutex y) SHARED_LOCK_FUNCTION(0); // \
  // expected-error {{'shared_lock_function' attribute parameter 1 is out of bounds: must be between 1 and 2}}
int slf_function_bad_7() SHARED_LOCK_FUNCTION(0); // \
  // expected-error {{'shared_lock_function' attribute parameter 1 is out of bounds: no parameters to index into}}

template<typename Mu>
int slf_template(Mu& mu) SHARED_LOCK_FUNCTION(mu) {}

template int slf_template<Mutex>(Mutex&);
// FIXME: warn on template instantiation.
template int slf_template<UnlockableMu>(UnlockableMu&);

#if __cplusplus >= 201103

template<typename... Mus>
int slf_variadic_template(Mus&... mus) SHARED_LOCK_FUNCTION(mus...) {}

template int slf_variadic_template<Mutex, Mutex>(Mutex&, Mutex&);
// FIXME: warn on template instantiation.
template int slf_variadic_template<Mutex, UnlockableMu>(Mutex&, UnlockableMu&);

#endif


//-----------------------------------------//
//  Exclusive TryLock Function (etf)
//-----------------------------------------//

#if !__has_attribute(exclusive_trylock_function)
#error "Should support exclusive_trylock_function attribute"
#endif

// takes a mandatory boolean or integer argument specifying the retval
// plus an optional list of locks (vars/fields)

void etf_function() __attribute__((exclusive_trylock_function)); // \
  // expected-error {{'exclusive_trylock_function' attribute takes at least 1 argument}}

void etf_function_args() EXCLUSIVE_TRYLOCK_FUNCTION(1, mu2);

void etf_function_arg() EXCLUSIVE_TRYLOCK_FUNCTION(1); // \
  // expected-warning {{'exclusive_trylock_function' attribute without capability arguments can only be applied to non-static methods and function pointer members of a class}}

int etf_testfn(int y) EXCLUSIVE_TRYLOCK_FUNCTION(1); // \
  // expected-warning {{'exclusive_trylock_function' attribute without capability arguments can only be applied to non-static methods and function pointer members of a class}}

int etf_testfn(int y) {
  int x EXCLUSIVE_TRYLOCK_FUNCTION(1) = y; // \
    // expected-warning {{'exclusive_trylock_function' attribute on a variable requires the variable to be of function pointer type}}
  return x;
};

int etf_test_var EXCLUSIVE_TRYLOCK_FUNCTION(1); // \
  // expected-warning {{'exclusive_trylock_function' attribute on a variable requires the variable to be of function pointer type}}

class EtfFoo {
 private:
  int test_field EXCLUSIVE_TRYLOCK_FUNCTION(1); // \
    // expected-warning {{'exclusive_trylock_function' attribute on a field requires the field to be of function pointer type}}
  void test_method() EXCLUSIVE_TRYLOCK_FUNCTION(1); // \
    // expected-warning {{'exclusive_trylock_function' attribute without capability arguments refers to 'this', but 'EtfFoo' isn't annotated with 'capability' or 'scoped_lockable' attribute}}
};

class EXCLUSIVE_TRYLOCK_FUNCTION(1) EtfTestClass { // \
  // expected-warning {{'exclusive_trylock_function' attribute only applies to functions, variables, and non-static data members}}
};

void etf_fun_params(int lvar EXCLUSIVE_TRYLOCK_FUNCTION(1)); // \
  // expected-warning {{'exclusive_trylock_function' attribute on a variable requires the variable to be of function pointer type}}

// Check argument parsing.

// legal attribute arguments
int etf_function_1() EXCLUSIVE_TRYLOCK_FUNCTION(1, muWrapper.mu);
int etf_function_2() EXCLUSIVE_TRYLOCK_FUNCTION(1, muDoubleWrapper.muWrapper->mu);
int etf_function_3() EXCLUSIVE_TRYLOCK_FUNCTION(1, muWrapper.getMu());
int etf_function_4() EXCLUSIVE_TRYLOCK_FUNCTION(1, *muWrapper.getMuPointer());
int etf_function_5() EXCLUSIVE_TRYLOCK_FUNCTION(1, &mu1);
int etf_function_6() EXCLUSIVE_TRYLOCK_FUNCTION(1, muRef);
int etf_function_7() EXCLUSIVE_TRYLOCK_FUNCTION(1, muDoubleWrapper.getWrapper()->getMu());
int etf_functetfn_8() EXCLUSIVE_TRYLOCK_FUNCTION(1, muPointer);
int etf_function_9() EXCLUSIVE_TRYLOCK_FUNCTION(true); // \
  // expected-warning {{'exclusive_trylock_function' attribute without capability arguments can only be applied to non-static methods and function pointer members of a class}}


// illegal attribute arguments
int etf_function_bad_1() EXCLUSIVE_TRYLOCK_FUNCTION(mu1); // \
  // expected-error {{'exclusive_trylock_function' attribute requires parameter 1 to be int or bool}}
int etf_function_bad_2() EXCLUSIVE_TRYLOCK_FUNCTION("mu"); // \
  // expected-error {{'exclusive_trylock_function' attribute requires parameter 1 to be int or bool}}
int etf_function_bad_3() EXCLUSIVE_TRYLOCK_FUNCTION(muDoublePointer); // \
  // expected-error {{'exclusive_trylock_function' attribute requires parameter 1 to be int or bool}}

bool etf_nonconst;
int etf_function_bad_nonconst() EXCLUSIVE_TRYLOCK_FUNCTION(etf_nonconst, mu1); // \
  // expected-warning {{'exclusive_trylock_function' attribute success value is not a constant expression; ignoring the attribute}}

// Evaluating the success value must neither instantiate nor odr-use functions
// that are not constexpr.
template <typename T> bool etf_nonconstexpr_template() { return T::nonexistent; }
int etf_function_nonconstexpr_template() EXCLUSIVE_TRYLOCK_FUNCTION(etf_nonconstexpr_template<int>(), mu1); // \
  // expected-warning {{'exclusive_trylock_function' attribute success value is not a constant expression; ignoring the attribute}}
static bool etf_undefined_helper();
int etf_function_undefined_helper() EXCLUSIVE_TRYLOCK_FUNCTION(etf_undefined_helper(), mu1); // \
  // expected-warning {{'exclusive_trylock_function' attribute success value is not a constant expression; ignoring the attribute}}

int etf_function_bad_4() EXCLUSIVE_TRYLOCK_FUNCTION(1, "mu"); // \
  // expected-warning {{ignoring 'exclusive_trylock_function' attribute because its argument is invalid}}
int etf_function_bad_5() EXCLUSIVE_TRYLOCK_FUNCTION(1, muDoublePointer); // \
  // expected-warning {{'exclusive_trylock_function' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'Mutex **'}}
int etf_function_bad_6() EXCLUSIVE_TRYLOCK_FUNCTION(1, umu); // \
  // expected-warning {{'exclusive_trylock_function' attribute requires arguments whose type is annotated with 'capability' attribute}}

template<typename Mu>
int etf_template(Mu& mu) EXCLUSIVE_TRYLOCK_FUNCTION(1, mu) {}

template int etf_template<Mutex>(Mutex&);
// FIXME: warn on template instantiation.
template int etf_template<UnlockableMu>(UnlockableMu&);

#if __cplusplus >= 201103

template<typename... Mus>
int etf_variadic_template(Mus&... mus) EXCLUSIVE_TRYLOCK_FUNCTION(1, mus...) {}

template int etf_variadic_template<Mutex, Mutex>(Mutex&, Mutex&);
// FIXME: warn on template instantiation.
template int etf_variadic_template<Mutex, UnlockableMu>(Mutex&, UnlockableMu&);

#endif


//-----------------------------------------//
//  Shared TryLock Function (stf)
//-----------------------------------------//

#if !__has_attribute(shared_trylock_function)
#error "Should support shared_trylock_function attribute"
#endif

// takes a mandatory boolean or integer argument specifying the retval
// plus an optional list of locks (vars/fields)

void stf_function() __attribute__((shared_trylock_function));  // \
  // expected-error {{'shared_trylock_function' attribute takes at least 1 argument}}

void stf_function_args() SHARED_TRYLOCK_FUNCTION(1, mu2);

void stf_function_arg() SHARED_TRYLOCK_FUNCTION(1); // \
  // expected-warning {{'shared_trylock_function' attribute without capability arguments can only be applied to non-static methods and function pointer members of a class}}

int stf_testfn(int y) SHARED_TRYLOCK_FUNCTION(1); // \
  // expected-warning {{'shared_trylock_function' attribute without capability arguments can only be applied to non-static methods and function pointer members of a class}}

int stf_testfn(int y) {
  int x SHARED_TRYLOCK_FUNCTION(1) = y; // \
    // expected-warning {{'shared_trylock_function' attribute on a variable requires the variable to be of function pointer type}}
  return x;
};

int stf_test_var SHARED_TRYLOCK_FUNCTION(1); // \
  // expected-warning {{'shared_trylock_function' attribute on a variable requires the variable to be of function pointer type}}

void stf_fun_params(int lvar SHARED_TRYLOCK_FUNCTION(1)); // \
  // expected-warning {{'shared_trylock_function' attribute on a variable requires the variable to be of function pointer type}}


class StfFoo {
 private:
  int test_field SHARED_TRYLOCK_FUNCTION(1); // \
    // expected-warning {{'shared_trylock_function' attribute on a field requires the field to be of function pointer type}}
  void test_method() SHARED_TRYLOCK_FUNCTION(1); // \
    // expected-warning {{'shared_trylock_function' attribute without capability arguments refers to 'this', but 'StfFoo' isn't annotated with 'capability' or 'scoped_lockable' attribute}}
};

class SHARED_TRYLOCK_FUNCTION(1) StfTestClass { // \
    // expected-warning {{'shared_trylock_function' attribute only applies to functions, variables, and non-static data members}}
};

// Check argument parsing.

// legal attribute arguments
int stf_function_1() SHARED_TRYLOCK_FUNCTION(1, muWrapper.mu);
int stf_function_2() SHARED_TRYLOCK_FUNCTION(1, muDoubleWrapper.muWrapper->mu);
int stf_function_3() SHARED_TRYLOCK_FUNCTION(1, muWrapper.getMu());
int stf_function_4() SHARED_TRYLOCK_FUNCTION(1, *muWrapper.getMuPointer());
int stf_function_5() SHARED_TRYLOCK_FUNCTION(1, &mu1);
int stf_function_6() SHARED_TRYLOCK_FUNCTION(1, muRef);
int stf_function_7() SHARED_TRYLOCK_FUNCTION(1, muDoubleWrapper.getWrapper()->getMu());
int stf_function_8() SHARED_TRYLOCK_FUNCTION(1, muPointer);
int stf_function_9() SHARED_TRYLOCK_FUNCTION(true); // \
  // expected-warning {{'shared_trylock_function' attribute without capability arguments can only be applied to non-static methods and function pointer members of a class}}


// illegal attribute arguments
int stf_function_bad_1() SHARED_TRYLOCK_FUNCTION(mu1); // \
  // expected-error {{'shared_trylock_function' attribute requires parameter 1 to be int or bool}}
int stf_function_bad_2() SHARED_TRYLOCK_FUNCTION("mu"); // \
  // expected-error {{'shared_trylock_function' attribute requires parameter 1 to be int or bool}}
int stf_function_bad_3() SHARED_TRYLOCK_FUNCTION(muDoublePointer); // \
  // expected-error {{'shared_trylock_function' attribute requires parameter 1 to be int or bool}}

int stf_function_bad_4() SHARED_TRYLOCK_FUNCTION(1, "mu"); // \
  // expected-warning {{ignoring 'shared_trylock_function' attribute because its argument is invalid}}
int stf_function_bad_5() SHARED_TRYLOCK_FUNCTION(1, muDoublePointer); // \
  // expected-warning {{'shared_trylock_function' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'Mutex **'}}
int stf_function_bad_6() SHARED_TRYLOCK_FUNCTION(1, umu); // \
  // expected-warning {{'shared_trylock_function' attribute requires arguments whose type is annotated with 'capability' attribute}}

template<typename Mu>
int stf_template(Mu& mu) SHARED_TRYLOCK_FUNCTION(1, mu) {}

template int stf_template<Mutex>(Mutex&);
// FIXME: warn on template instantiation.
template int stf_template<UnlockableMu>(UnlockableMu&);

#if __cplusplus >= 201103

template<typename... Mus>
int stf_variadic_template(Mus&... mus) SHARED_TRYLOCK_FUNCTION(1, mus...) {}

template int stf_variadic_template<Mutex, Mutex>(Mutex&, Mutex&);
// FIXME: warn on template instantiation.
template int stf_variadic_template<Mutex, UnlockableMu>(Mutex&, UnlockableMu&);

#endif


//-----------------------------------------//
//  Unlock Function (uf)
//-----------------------------------------//

#if !__has_attribute(unlock_function)
#error "Should support unlock_function attribute"
#endif

// takes zero or more arguments, all locks (vars/fields)

void uf_function() UNLOCK_FUNCTION(); // \
  // expected-warning {{'unlock_function' attribute without capability arguments can only be applied to non-static methods and function pointer members of a class}}


void uf_function_args() UNLOCK_FUNCTION(mu1, mu2);

int uf_testfn(int y) UNLOCK_FUNCTION(); //\
  // expected-warning {{'unlock_function' attribute without capability arguments can only be applied to non-static methods and function pointer members of a class}}

int uf_testfn(int y) {
  int x UNLOCK_FUNCTION() = y; // \
    // expected-warning {{'unlock_function' attribute on a variable requires the variable to be of function pointer type}}
  return x;
};

int uf_test_var UNLOCK_FUNCTION(); // \
  // expected-warning {{'unlock_function' attribute on a variable requires the variable to be of function pointer type}}

class UfFoo {
 private:
  int test_field UNLOCK_FUNCTION(); // \
    // expected-warning {{'unlock_function' attribute on a field requires the field to be of function pointer type}}
  void test_method() UNLOCK_FUNCTION(); // \
    // expected-warning {{'unlock_function' attribute without capability arguments refers to 'this', but 'UfFoo' isn't annotated with 'capability' or 'scoped_lockable' attribute}}
};

class NO_THREAD_SAFETY_ANALYSIS UfTestClass { // \
  // expected-warning {{'no_thread_safety_analysis' attribute only applies to functions}}
};

void uf_fun_params1(MutexLock& scope UNLOCK_FUNCTION(mu1));
void uf_fun_params2(int lvar UNLOCK_FUNCTION(mu1)); // \
  // expected-warning {{'unlock_function' attribute applies to function parameters only if their type is a function pointer or a reference to a 'scoped_lockable'-annotated type}}
void uf_fun_params3(MutexLock& scope UNLOCK_FUNCTION()); // \
  // expected-warning {{'unlock_function' attribute without capability arguments can only be applied to non-static methods and function pointer members of a class}}

// Check argument parsing.

// legal attribute arguments
int uf_function_1() UNLOCK_FUNCTION(muWrapper.mu);
int uf_function_2() UNLOCK_FUNCTION(muDoubleWrapper.muWrapper->mu);
int uf_function_3() UNLOCK_FUNCTION(muWrapper.getMu());
int uf_function_4() UNLOCK_FUNCTION(*muWrapper.getMuPointer());
int uf_function_5() UNLOCK_FUNCTION(&mu1);
int uf_function_6() UNLOCK_FUNCTION(muRef);
int uf_function_7() UNLOCK_FUNCTION(muDoubleWrapper.getWrapper()->getMu());
int uf_function_8() UNLOCK_FUNCTION(muPointer);
int uf_function_9(Mutex x) UNLOCK_FUNCTION(1);
int uf_function_9(Mutex x, Mutex y) UNLOCK_FUNCTION(1,2);


// illegal attribute arguments
int uf_function_bad_2() UNLOCK_FUNCTION("mu"); // \
  // expected-warning {{ignoring 'unlock_function' attribute because its argument is invalid}}
int uf_function_bad_3() UNLOCK_FUNCTION(muDoublePointer); // \
  // expected-warning {{'unlock_function' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'Mutex **'}}
int uf_function_bad_4() UNLOCK_FUNCTION(umu); // \
  // expected-warning {{'unlock_function' attribute requires arguments whose type is annotated with 'capability' attribute}}

int uf_function_bad_1() UNLOCK_FUNCTION(1); // \
  // expected-error {{'unlock_function' attribute parameter 1 is out of bounds: no parameters to index into}}
int uf_function_bad_5(Mutex x) UNLOCK_FUNCTION(0); // \
  // expected-error {{'unlock_function' attribute parameter 1 is out of bounds: can only be 1, since there is one parameter}}
int uf_function_bad_6(Mutex x, Mutex y) UNLOCK_FUNCTION(0); // \
  // expected-error {{'unlock_function' attribute parameter 1 is out of bounds: must be between 1 and 2}}
int uf_function_bad_7() UNLOCK_FUNCTION(0); // \
  // expected-error {{'unlock_function' attribute parameter 1 is out of bounds: no parameters to index into}}

template<typename Mu>
int uf_template(Mu& mu) UNLOCK_FUNCTION(mu) {}

template int uf_template<Mutex>(Mutex&);
// FIXME: warn on template instantiation.
template int uf_template<UnlockableMu>(UnlockableMu&);

#if __cplusplus >= 201103

template<typename... Mus>
int uf_variadic_template(Mus&... mus) UNLOCK_FUNCTION(mus...) {}

template int uf_variadic_template<Mutex, Mutex>(Mutex&, Mutex&);
// FIXME: warn on template instantiation.
template int uf_variadic_template<Mutex, UnlockableMu>(Mutex&, UnlockableMu&);

#endif


//-----------------------------------------//
//  Lock Returned (lr)
//-----------------------------------------//

#if !__has_attribute(lock_returned)
#error "Should support lock_returned attribute"
#endif

// Takes exactly one argument, a var/field

void lr_function() __attribute__((lock_returned)); // \
  // expected-error {{'lock_returned' attribute takes one argument}}

void lr_function_arg() LOCK_RETURNED(mu1);

void lr_function_args() __attribute__((lock_returned(mu1, mu2))); // \
  // expected-error {{'lock_returned' attribute takes one argument}}

int lr_testfn(int y) LOCK_RETURNED(mu1);

int lr_testfn(int y) {
  int x LOCK_RETURNED(mu1) = y; // \
    // expected-warning {{'lock_returned' attribute on a variable requires the variable to be of function pointer type}}
  return x;
};

int lr_test_var LOCK_RETURNED(mu1); // \
  // expected-warning {{'lock_returned' attribute on a variable requires the variable to be of function pointer type}}

void lr_fun_params(int lvar LOCK_RETURNED(mu1)); // \
  // expected-warning {{'lock_returned' attribute on a variable requires the variable to be of function pointer type}}

class LrFoo {
 private:
  int test_field LOCK_RETURNED(mu1); // \
    // expected-warning {{'lock_returned' attribute on a field requires the field to be of function pointer type}}
  void test_method() LOCK_RETURNED(mu1);
};

class LOCK_RETURNED(mu1) LrTestClass { // \
    // expected-warning {{'lock_returned' attribute only applies to functions}}
};

// Check argument parsing.

// legal attribute arguments
int lr_function_1() LOCK_RETURNED(muWrapper.mu);
int lr_function_2() LOCK_RETURNED(muDoubleWrapper.muWrapper->mu);
int lr_function_3() LOCK_RETURNED(muWrapper.getMu());
int lr_function_4() LOCK_RETURNED(*muWrapper.getMuPointer());
int lr_function_5() LOCK_RETURNED(&mu1);
int lr_function_6() LOCK_RETURNED(muRef);
int lr_function_7() LOCK_RETURNED(muDoubleWrapper.getWrapper()->getMu());
int lr_function_8() LOCK_RETURNED(muPointer);


// illegal attribute arguments
int lr_function_bad_1() LOCK_RETURNED(1); // \
  // expected-warning {{'lock_returned' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'int'}}
int lr_function_bad_2() LOCK_RETURNED("mu"); // \
  // expected-warning {{ignoring 'lock_returned' attribute because its argument is invalid}}
int lr_function_bad_3() LOCK_RETURNED(muDoublePointer); // \
  // expected-warning {{'lock_returned' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'Mutex **'}}
int lr_function_bad_4() LOCK_RETURNED(umu); // \
  // expected-warning {{'lock_returned' attribute requires arguments whose type is annotated with 'capability' attribute}}



//-----------------------------------------//
//  Locks Excluded (le)
//-----------------------------------------//

#if !__has_attribute(locks_excluded)
#error "Should support locks_excluded attribute"
#endif

// takes one or more arguments, all locks (vars/fields)

void le_function() __attribute__((locks_excluded)); // \
  // expected-error {{'locks_excluded' attribute takes at least 1 argument}}

void le_function_arg() LOCKS_EXCLUDED(mu1);

void le_function_args() LOCKS_EXCLUDED(mu1, mu2);

int le_testfn(int y) LOCKS_EXCLUDED(mu1);

int le_testfn(int y) {
  int x LOCKS_EXCLUDED(mu1) = y; // \
    // expected-warning {{'locks_excluded' attribute on a variable requires the variable to be of function pointer type}}
  return x;
};

int le_test_var LOCKS_EXCLUDED(mu1); // \
  // expected-warning {{'locks_excluded' attribute on a variable requires the variable to be of function pointer type}}

void le_fun_params1(MutexLock& scope LOCKS_EXCLUDED(mu1));
void le_fun_params2(int lvar LOCKS_EXCLUDED(mu1)); // \
  // expected-warning{{'locks_excluded' attribute applies to function parameters only if their type is a function pointer or a reference to a 'scoped_lockable'-annotated type}}

template <typename T>
void le_fun_params3(T& lvar LOCKS_EXCLUDED(mu1)) {} // \
  // expected-warning{{'locks_excluded' attribute applies to function parameters only if their type is a function pointer or a reference to a 'scoped_lockable'-annotated type}}
void call_le_fun_params3(int i) {
  MutexLock scope(&mu1);
  le_fun_params3(i); // expected-note {{while substituting deduced template arguments into function template 'le_fun_params3' [with T = int]}}
  le_fun_params3(scope);
}

class LeFoo {
 private:
  int test_field LOCKS_EXCLUDED(mu1); // \
    // expected-warning {{'locks_excluded' attribute on a field requires the field to be of function pointer type}}
  void test_method() LOCKS_EXCLUDED(mu1);
};

class LOCKS_EXCLUDED(mu1) LeTestClass { // \
  // expected-warning {{'locks_excluded' attribute only applies to functions, variables, and non-static data members}}
};

// Check argument parsing.

// legal attribute arguments
int le_function_1() LOCKS_EXCLUDED(muWrapper.mu);
int le_function_2() LOCKS_EXCLUDED(muDoubleWrapper.muWrapper->mu);
int le_function_3() LOCKS_EXCLUDED(muWrapper.getMu());
int le_function_4() LOCKS_EXCLUDED(*muWrapper.getMuPointer());
int le_function_5() LOCKS_EXCLUDED(&mu1);
int le_function_6() LOCKS_EXCLUDED(muRef);
int le_function_7() LOCKS_EXCLUDED(muDoubleWrapper.getWrapper()->getMu());
int le_function_8() LOCKS_EXCLUDED(muPointer);


// illegal attribute arguments
int le_function_bad_1() LOCKS_EXCLUDED(1); // \
  // expected-warning {{'locks_excluded' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'int'}}
int le_function_bad_2() LOCKS_EXCLUDED("mu"); // \
  // expected-warning {{ignoring 'locks_excluded' attribute because its argument is invalid}}
int le_function_bad_3() LOCKS_EXCLUDED(muDoublePointer); // \
  // expected-warning {{'locks_excluded' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'Mutex **'}}
int le_function_bad_4() LOCKS_EXCLUDED(umu); // \
  // expected-warning {{'locks_excluded' attribute requires arguments whose type is annotated with 'capability' attribute}}

template<typename Mu>
int le_template(Mu& mu) LOCKS_EXCLUDED(mu) {}

template int le_template<Mutex>(Mutex&);
// FIXME: warn on template instantiation.
template int le_template<UnlockableMu>(UnlockableMu&);

#if __cplusplus >= 201103

template<typename... Mus>
int le_variadic_template(Mus&... mus) LOCKS_EXCLUDED(mus...) {}

template int le_variadic_template<Mutex, Mutex>(Mutex&, Mutex&);
// FIXME: warn on template instantiation.
template int le_variadic_template<Mutex, UnlockableMu>(Mutex&, UnlockableMu&);

#endif


//-----------------------------------------//
//  Exclusive Locks Required (elr)
//-----------------------------------------//

#if !__has_attribute(exclusive_locks_required)
#error "Should support exclusive_locks_required attribute"
#endif

// takes one or more arguments, all locks (vars/fields)

void elr_function() __attribute__((exclusive_locks_required)); // \
  // expected-error {{'exclusive_locks_required' attribute takes at least 1 argument}}

void elr_function_arg() EXCLUSIVE_LOCKS_REQUIRED(mu1);

void elr_function_args() EXCLUSIVE_LOCKS_REQUIRED(mu1, mu2);

int elr_testfn(int y) EXCLUSIVE_LOCKS_REQUIRED(mu1);

int elr_testfn(int y) {
  int x EXCLUSIVE_LOCKS_REQUIRED(mu1) = y; // \
    // expected-warning {{'exclusive_locks_required' attribute on a variable requires the variable to be of function pointer type}}
  return x;
};

int elr_test_var EXCLUSIVE_LOCKS_REQUIRED(mu1); // \
  // expected-warning {{'exclusive_locks_required' attribute on a variable requires the variable to be of function pointer type}}

void elr_fun_params1(MutexLock& scope EXCLUSIVE_LOCKS_REQUIRED(mu1));
void elr_fun_params2(int lvar EXCLUSIVE_LOCKS_REQUIRED(mu1)); // \
  // expected-warning {{'exclusive_locks_required' attribute applies to function parameters only if their type is a function pointer or a reference to a 'scoped_lockable'-annotated type}}

class ElrFoo {
 private:
  int test_field EXCLUSIVE_LOCKS_REQUIRED(mu1); // \
    // expected-warning {{'exclusive_locks_required' attribute on a field requires the field to be of function pointer type}}
  void test_method() EXCLUSIVE_LOCKS_REQUIRED(mu1);
};

class EXCLUSIVE_LOCKS_REQUIRED(mu1) ElrTestClass { // \
  // expected-warning {{'exclusive_locks_required' attribute only applies to functions, variables, and non-static data members}}
};

// Check argument parsing.

// legal attribute arguments
int elr_function_1() EXCLUSIVE_LOCKS_REQUIRED(muWrapper.mu);
int elr_function_2() EXCLUSIVE_LOCKS_REQUIRED(muDoubleWrapper.muWrapper->mu);
int elr_function_3() EXCLUSIVE_LOCKS_REQUIRED(muWrapper.getMu());
int elr_function_4() EXCLUSIVE_LOCKS_REQUIRED(*muWrapper.getMuPointer());
int elr_function_5() EXCLUSIVE_LOCKS_REQUIRED(&mu1);
int elr_function_6() EXCLUSIVE_LOCKS_REQUIRED(muRef);
int elr_function_7() EXCLUSIVE_LOCKS_REQUIRED(muDoubleWrapper.getWrapper()->getMu());
int elr_function_8() EXCLUSIVE_LOCKS_REQUIRED(muPointer);


// illegal attribute arguments
int elr_function_bad_1() EXCLUSIVE_LOCKS_REQUIRED(1); // \
  // expected-warning {{'exclusive_locks_required' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'int'}}
int elr_function_bad_2() EXCLUSIVE_LOCKS_REQUIRED("mu"); // \
  // expected-warning {{ignoring 'exclusive_locks_required' attribute because its argument is invalid}}
int elr_function_bad_3() EXCLUSIVE_LOCKS_REQUIRED(muDoublePointer); // \
  // expected-warning {{'exclusive_locks_required' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'Mutex **'}}
int elr_function_bad_4() EXCLUSIVE_LOCKS_REQUIRED(umu); // \
  // expected-warning {{'exclusive_locks_required' attribute requires arguments whose type is annotated with 'capability' attribute}}

template<typename Mu>
int elr_template(Mu& mu) EXCLUSIVE_LOCKS_REQUIRED(mu) {}

template int elr_template<Mutex>(Mutex&);
// FIXME: warn on template instantiation.
template int elr_template<UnlockableMu>(UnlockableMu&);

#if __cplusplus >= 201103

template<typename... Mus>
int elr_variadic_template(Mus&... mus) EXCLUSIVE_LOCKS_REQUIRED(mus...) {}

template int elr_variadic_template<Mutex, Mutex>(Mutex&, Mutex&);
// FIXME: warn on template instantiation.
template int elr_variadic_template<Mutex, UnlockableMu>(Mutex&, UnlockableMu&);

#endif




//-----------------------------------------//
//  Shared Locks Required (slr)
//-----------------------------------------//

#if !__has_attribute(shared_locks_required)
#error "Should support shared_locks_required attribute"
#endif

// takes one or more arguments, all locks (vars/fields)

void slr_function() __attribute__((shared_locks_required)); // \
  // expected-error {{'shared_locks_required' attribute takes at least 1 argument}}

void slr_function_arg() SHARED_LOCKS_REQUIRED(mu1);

void slr_function_args() SHARED_LOCKS_REQUIRED(mu1, mu2);

int slr_testfn(int y) SHARED_LOCKS_REQUIRED(mu1);

int slr_testfn(int y) {
  int x SHARED_LOCKS_REQUIRED(mu1) = y; // \
    // expected-warning {{'shared_locks_required' attribute on a variable requires the variable to be of function pointer type}}
  return x;
};

int slr_test_var SHARED_LOCKS_REQUIRED(mu1); // \
  // expected-warning {{'shared_locks_required' attribute on a variable requires the variable to be of function pointer type}}

void slr_fun_params1(MutexLock& scope SHARED_LOCKS_REQUIRED(mu1));
void slr_fun_params2(int lvar SHARED_LOCKS_REQUIRED(mu1)); // \
  // expected-warning {{'shared_locks_required' attribute applies to function parameters only if their type is a function pointer or a reference to a 'scoped_lockable'-annotated type}}

class SlrFoo {
 private:
  int test_field SHARED_LOCKS_REQUIRED(mu1); // \
    // expected-warning {{'shared_locks_required' attribute on a field requires the field to be of function pointer type}}
  void test_method() SHARED_LOCKS_REQUIRED(mu1);
};

class SHARED_LOCKS_REQUIRED(mu1) SlrTestClass { // \
  // expected-warning {{'shared_locks_required' attribute only applies to functions, variables, and non-static data members}}
};

// Check argument parsing.

// legal attribute arguments
int slr_function_1() SHARED_LOCKS_REQUIRED(muWrapper.mu);
int slr_function_2() SHARED_LOCKS_REQUIRED(muDoubleWrapper.muWrapper->mu);
int slr_function_3() SHARED_LOCKS_REQUIRED(muWrapper.getMu());
int slr_function_4() SHARED_LOCKS_REQUIRED(*muWrapper.getMuPointer());
int slr_function_5() SHARED_LOCKS_REQUIRED(&mu1);
int slr_function_6() SHARED_LOCKS_REQUIRED(muRef);
int slr_function_7() SHARED_LOCKS_REQUIRED(muDoubleWrapper.getWrapper()->getMu());
int slr_function_8() SHARED_LOCKS_REQUIRED(muPointer);


// illegal attribute arguments
int slr_function_bad_1() SHARED_LOCKS_REQUIRED(1); // \
  // expected-warning {{'shared_locks_required' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'int'}}
int slr_function_bad_2() SHARED_LOCKS_REQUIRED("mu"); // \
  // expected-warning {{ignoring 'shared_locks_required' attribute because its argument is invalid}}
int slr_function_bad_3() SHARED_LOCKS_REQUIRED(muDoublePointer); // \
  // expected-warning {{'shared_locks_required' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'Mutex **'}}
int slr_function_bad_4() SHARED_LOCKS_REQUIRED(umu); // \
  // expected-warning {{'shared_locks_required' attribute requires arguments whose type is annotated with 'capability' attribute}}

template<typename Mu>
int slr_template(Mu& mu) SHARED_LOCKS_REQUIRED(mu) {}

template int slr_template<Mutex>(Mutex&);
// FIXME: warn on template instantiation.
template int slr_template<UnlockableMu>(UnlockableMu&);

#if __cplusplus >= 201103

template<typename... Mus>
int slr_variadic_template(Mus&... mus) SHARED_LOCKS_REQUIRED(mus...) {}

template int slr_variadic_template<Mutex, Mutex>(Mutex&, Mutex&);
// FIXME: warn on template instantiation.
template int slr_variadic_template<Mutex, UnlockableMu>(Mutex&, UnlockableMu&);

#endif


//-----------------------------------------//
//  Regression tests for unusual cases.
//-----------------------------------------//

int trivially_false_edges(bool b) {
  // Create NULL (never taken) edges in CFG
  if (false) return 1;
  else       return 2;
}

// Possible Clang bug -- method pointer in template parameter
class UnFoo {
public:
  void foo();
};

template<void (UnFoo::*methptr)()>
class MCaller {
public:
  static void call_method_ptr(UnFoo *f) {
    // FIXME: Possible Clang bug:
    // getCalleeDecl() returns NULL in the following case:
    (f->*methptr)();
  }
};

void call_method_ptr_inst(UnFoo* f) {
  MCaller<&UnFoo::foo>::call_method_ptr(f);
}

int temp;
void empty_back_edge() {
  // Create a back edge to a block with no statements
  for (;;) {
    ++temp;
    if (temp > 10) break;
  }
}

struct Foomger {
  void operator++();
};

struct Foomgoper {
  Foomger f;

  bool done();
  void invalid_back_edge() {
    do {
      // FIXME: Possible Clang bug:
      // The first statement in this basic block has no source location
      ++f;
    } while (!done());
  }
};

template <typename Mutex>
struct SCOPED_LOCKABLE SLTemplateClass {
  ~SLTemplateClass() UNLOCK_FUNCTION();
};

template <typename Mutex>
struct NonSLTemplateClass {
  ~NonSLTemplateClass() UNLOCK_FUNCTION(); // \
    // expected-warning{{'unlock_function' attribute without capability arguments refers to 'this', but 'NonSLTemplateClass' isn't annotated with 'capability' or 'scoped_lockable' attribute}}
};

template <>
struct SLTemplateClass<int> {};

template <typename Mutex>
struct SLTemplateDerived : public SLTemplateClass<Mutex> {
  ~SLTemplateDerived() UNLOCK_FUNCTION();
};

// FIXME: warn on template instantiation.
template struct SLTemplateDerived<int>;

struct SLDerived1 : public SLTemplateClass<double> {
  ~SLDerived1() UNLOCK_FUNCTION();
};

struct SLDerived2 : public SLTemplateClass<int> {
  ~SLDerived2() UNLOCK_FUNCTION(); // \
    // expected-warning{{'unlock_function' attribute without capability arguments refers to 'this', but 'SLDerived2' isn't annotated with 'capability' or 'scoped_lockable' attribute}}
};

struct SLDerived3 : public SLTemplateDerived<int> {
  ~SLDerived3() UNLOCK_FUNCTION(); // \
    // expected-warning{{'unlock_function' attribute without capability arguments refers to 'this', but 'SLDerived3' isn't annotated with 'capability' or 'scoped_lockable' attribute}}
};

//-----------------------------------------------------
// Parsing of member variables and function parameters
//------------------------------------------------------

Mutex gmu;

class StaticMu {
  static Mutex statmu;
};

class FooLate {
public:
  void foo1()           EXCLUSIVE_LOCKS_REQUIRED(gmu)   { }
  void foo2()           EXCLUSIVE_LOCKS_REQUIRED(mu)    { }
  void foo3(Mutex *m)   EXCLUSIVE_LOCKS_REQUIRED(m)     { }
  void foo3(FooLate *f) EXCLUSIVE_LOCKS_REQUIRED(f->mu) { }
  void foo4(FooLate *f) EXCLUSIVE_LOCKS_REQUIRED(f->mu);

  static void foo5()    EXCLUSIVE_LOCKS_REQUIRED(mu);
//FIXME: Bug 32066 - Error should be emitted irrespective of C++ dialect
#if __cplusplus <= 199711L
  // expected-error@-3 {{invalid use of member 'mu' in static member function}}
#endif

  template <class T>
  void foo6() EXCLUSIVE_LOCKS_REQUIRED(T::statmu) { }

  template <class T>
  void foo7(T* f) EXCLUSIVE_LOCKS_REQUIRED(f->mu) { }

  int a GUARDED_BY(gmu);
  int b GUARDED_BY(mu);
  int c GUARDED_BY(this->mu);

  Mutex mu;
};

//-------------------------
// Empty argument lists
//-------------------------

class LOCKABLE EmptyArgListsTest {
  void lock() EXCLUSIVE_LOCK_FUNCTION() { }
  void unlock() UNLOCK_FUNCTION() { }
};


namespace FunctionDefinitionParseTest {
// Test parsing of attributes on function definitions.

class Foo {
public:
  Mutex mu_;
  void foo1();
  void foo2(Foo *f);
};

template <class T>
class Bar {
public:
  Mutex mu_;
  void bar();
};

void Foo::foo1()       EXCLUSIVE_LOCKS_REQUIRED(mu_) { }
void Foo::foo2(Foo *f) EXCLUSIVE_LOCKS_REQUIRED(f->mu_) { }

template <class T>
void Bar<T>::bar() EXCLUSIVE_LOCKS_REQUIRED(mu_) { }

void baz(Foo *f) EXCLUSIVE_LOCKS_REQUIRED(f->mu_) { }

} // end namespace


namespace TestMultiDecl {

class Foo {
public:
  int GUARDED_BY(mu_) a;
  int GUARDED_BY(mu_) b, c;

private:
  Mutex mu_;
};

} // end namespace TestMultiDecl


namespace NestedClassLateDecl {

class Foo {
  class Bar {
    int a GUARDED_BY(mu);
    int b GUARDED_BY(fooMuStatic);

    void bar()        EXCLUSIVE_LOCKS_REQUIRED(mu)       { a = 0;    }
    void bar2(Bar* b) EXCLUSIVE_LOCKS_REQUIRED(b->mu)    { b->a = 0; }
    void bar3(Foo* f) EXCLUSIVE_LOCKS_REQUIRED(f->fooMu) { f->a = 0; }

    Mutex mu;
  };

  int a GUARDED_BY(fooMu);
  Mutex fooMu;
  static Mutex fooMuStatic;
};

}

namespace PointerToMemberTest {

// Empty string should be ignored.
int  testEmptyAttribute GUARDED_BY("");
void testEmptyAttributeFunction() EXCLUSIVE_LOCKS_REQUIRED("");

class Graph {
public:
  Mutex mu_;

  static Mutex* get_static_mu() LOCK_RETURNED(&Graph::mu_);
};

class Node {
public:
  void foo() EXCLUSIVE_LOCKS_REQUIRED(&Graph::mu_);
  int a GUARDED_BY(&Graph::mu_);
};

}


namespace SmartPointerTest {

template<class T>
class smart_ptr {
 public:
  T* operator->() { return ptr_; }
  T& operator*()  { return ptr_; }

 private:
  T* ptr_;
};


Mutex gmu;
smart_ptr<int> gdat PT_GUARDED_BY(gmu);


class MyClass {
public:
  Mutex mu_;
  smart_ptr<Mutex> smu_;


  smart_ptr<int> a PT_GUARDED_BY(mu_);
  int b            GUARDED_BY(smu_);
};

}


namespace InheritanceTest {

class LOCKABLE Base {
 public:
  void lock()   EXCLUSIVE_LOCK_FUNCTION();
  void unlock() UNLOCK_FUNCTION();
};

class Base2 { };

class Derived1 : public Base { };

class Derived2 : public Base2, public Derived1 { };

class Derived3 : public Base2 { };

class Foo {
  Derived1 mu1_;
  Derived2 mu2_;
  Derived3 mu3_;
  int a GUARDED_BY(mu1_);
  int b GUARDED_BY(mu2_);
  int c GUARDED_BY(mu3_);  // \
    // expected-warning {{'guarded_by' attribute requires arguments whose type is annotated with 'capability' attribute; type here is 'Derived3'}}

  void foo() EXCLUSIVE_LOCKS_REQUIRED(mu1_, mu2_) {
    a = 0;
    b = 0;
  }
};

}


namespace InvalidDeclTest {

class Foo { };
namespace {
void Foo::bar(Mutex* mu) LOCKS_EXCLUDED(mu) { } // \
   // expected-error   {{cannot define or redeclare 'bar' here because namespace '' does not enclose namespace 'Foo'}} \
   // expected-warning {{attribute locks_excluded ignored, because it is not attached to a declaration}}
}

} // end namespace InvalidDeclTest


namespace StaticScopeTest {

class FooStream;

class Foo {
  mutable Mutex mu;
  int a GUARDED_BY(mu);

  static int si GUARDED_BY(mu);
//FIXME: Bug 32066 - Error should be emitted irrespective of C++ dialect
#if __cplusplus <= 199711L
  // expected-error@-3 {{invalid use of non-static data member 'mu'}}
#endif

  static void foo() EXCLUSIVE_LOCKS_REQUIRED(mu);
//FIXME: Bug 32066 - Error should be emitted irrespective of C++ dialect
#if __cplusplus <= 199711L
  // expected-error@-3 {{invalid use of member 'mu' in static member function}}
#endif

  friend FooStream& operator<<(FooStream& s, const Foo& f)
    EXCLUSIVE_LOCKS_REQUIRED(mu);
//FIXME: Bug 32066 - Error should be emitted irrespective of C++ dialect
#if __cplusplus <= 199711L
    // expected-error@-3 {{invalid use of non-static data member 'mu'}}
#endif
};


} // end namespace StaticScopeTest


namespace FunctionAttributesInsideClass_ICE_Test {

class Foo {
public:
  /*  Originally found when parsing foo() as an ordinary method after the
   *  the following:

  template <class T>
  void syntaxErrorMethod(int i) {
    if (i) {
      foo(
    }
  }
  */

  void method() {
    void foo() EXCLUSIVE_LOCKS_REQUIRED(mu); // \
      // expected-error {{use of undeclared identifier 'mu'}}
  }
};

}  // end namespace FunctionAttributesInsideClass_ICE_Test


#if __cplusplus >= 201103
namespace CRASH_POST_R301735 {
  class SomeClass {
   public:
     void foo() {
       auto l = [this] { auto l = [] () EXCLUSIVE_LOCKS_REQUIRED(mu_) {}; };
     }
     Mutex mu_;
   };
}
#endif

//-----------------------------------------//
//  Function pointer attributes
//-----------------------------------------//

namespace FunctionPointers {

void (*fp_lock)(void) EXCLUSIVE_LOCK_FUNCTION(mu1);
void (*fp_unlock)(void) UNLOCK_FUNCTION(mu1);
void (*fp_requires)(void) EXCLUSIVE_LOCKS_REQUIRED(mu1);
void (*fp_excludes)(void) LOCKS_EXCLUDED(mu1);
bool (*fp_trylock)(void) EXCLUSIVE_TRYLOCK_FUNCTION(true, mu1);
void (*fp_assert)(void) ASSERT_EXCLUSIVE_LOCK(mu1);
Mutex *(*fp_returned)(void) LOCK_RETURNED(&mu1);
void (*fp_shared_lock)(void) SHARED_LOCK_FUNCTION(mu1);
void (*fp_shared_require)(void) SHARED_LOCKS_REQUIRED(mu1);
void (*fp_shared_trylock)(void) SHARED_TRYLOCK_FUNCTION(true, mu1);

struct FPFields {
  void (*lock)(void) EXCLUSIVE_LOCK_FUNCTION(mu1);
  void (*unlock)(void) UNLOCK_FUNCTION(mu1);
  void (*requires_mu)(void) EXCLUSIVE_LOCKS_REQUIRED(mu1);
  Mutex *(*returned)(void) LOCK_RETURNED(&mu1);
};

// Function pointer parameters and references-to-function-pointer.
void fp_param(void (*pf)(void) EXCLUSIVE_LOCK_FUNCTION(mu1));
void fp_param_returned(Mutex *(*pf)(void) LOCK_RETURNED(&mu1));
void fp_param_assert(void (*pf)(void) ASSERT_EXCLUSIVE_LOCK(mu1));
void fp_param_try(bool (*pf)(void) EXCLUSIVE_TRYLOCK_FUNCTION(true, mu1));
void fp_ref(void (*&rf)(void) EXCLUSIVE_LOCKS_REQUIRED(mu1));

// Function references name a function to call, just like function pointers.
void fn_impl(void);
void (&fn_ref_lock)(void) EXCLUSIVE_LOCK_FUNCTION(mu1) = fn_impl;
void (&fn_ref_requires)(void) EXCLUSIVE_LOCKS_REQUIRED(mu1) = fn_impl;
struct FnRefFields {
  void (&lock)(void) EXCLUSIVE_LOCK_FUNCTION(mu1);
  void (&requires_mu)(void) EXCLUSIVE_LOCKS_REQUIRED(mu1);
};
void fn_ref_param(void (&rf)(void) EXCLUSIVE_LOCK_FUNCTION(mu1));
void fn_ref_param_requires(void (&rf)(void) EXCLUSIVE_LOCKS_REQUIRED(mu1));
Mutex &mu1_impl(void);
Mutex &(&fn_ref_returned)(void) LOCK_RETURNED(mu1) = mu1_impl;

// Without arguments, an attribute on a field refers to the object the field is
// called through, as it refers to 'this' on a method. The class's own
// attributes may follow its closing brace: a field's GNU attributes are parsed
// after them, but C++11 ones are applied before.
struct FPSelf {
  void (*lock)(void) EXCLUSIVE_LOCK_FUNCTION();
  void (*unlock)(void) UNLOCK_FUNCTION();
#if __cplusplus >= 201103
  [[clang::acquire_capability]] void (*lock11)(void);
#endif
} LOCKABLE;
struct FPNotLockable {
  void (*lock)(void) EXCLUSIVE_LOCK_FUNCTION(); // \
    // expected-warning {{'exclusive_lock_function' attribute without capability arguments refers to the object it is called through, but 'FPNotLockable' isn't annotated with 'capability' or 'scoped_lockable' attribute}}
#if __cplusplus >= 201103
  [[clang::acquire_capability]] void (*lock11)(void); // \
    // expected-warning {{'clang::acquire_capability' attribute without capability arguments refers to the object it is called through, but 'FPNotLockable' isn't annotated with 'capability' or 'scoped_lockable' attribute}}
#endif
};
// The record may be a capability through a base, as the class of a method may.
struct FPDerived : FPSelf {
  void (*relock)(void) EXCLUSIVE_LOCK_FUNCTION();
};
// A static member is not called through an object.
struct LOCKABLE FPStatic {
  static void (*lock)(void) EXCLUSIVE_LOCK_FUNCTION(); // \
    // expected-warning {{'exclusive_lock_function' attribute without capability arguments can only be applied to non-static methods and function pointer members of a class}}
};

// lock_returned may name the pointee's parameters.
struct MutexHolder {
  Mutex mu;
};
Mutex *(*fp_returned_param)(MutexHolder *h) LOCK_RETURNED(&h->mu);

int bad_fp_var EXCLUSIVE_LOCK_FUNCTION(mu1); // \
  // expected-warning {{'exclusive_lock_function' attribute on a variable requires the variable to be of function pointer type}}
struct BadFPFields {
  int bad_field EXCLUSIVE_LOCKS_REQUIRED(mu1); // \
    // expected-warning {{'exclusive_locks_required' attribute on a field requires the field to be of function pointer type}}
};

// Compound types (array of, pointer/reference to array of function pointers)
// are not analyzed; a plain function pointer is required.
void (*fp_array[4])(void) EXCLUSIVE_LOCK_FUNCTION(mu1); // \
  // expected-warning {{'exclusive_lock_function' attribute on a variable requires the variable to be of function pointer type}}
void (*(*fp_ptr_to_array)[4])(void) EXCLUSIVE_LOCK_FUNCTION(mu1); // \
  // expected-warning {{'exclusive_lock_function' attribute on a variable requires the variable to be of function pointer type}}
void (*(&fp_ref_to_array)[4])(void) EXCLUSIVE_LOCK_FUNCTION(mu1) = fp_array; // \
  // expected-warning {{'exclusive_lock_function' attribute on a variable requires the variable to be of function pointer type}}

// C++11 spelling at the declaration prefix so attribute applies to variable.
[[clang::acquire_capability(mu1)]] void (*fp_cxx11)(void);
[[clang::requires_capability(mu1)]] void (*fp_cxx11_req)(void);

template <typename FuncPtr>
struct DependentFPFields {
  FuncPtr lock EXCLUSIVE_LOCK_FUNCTION(mu1); // \
    // expected-warning {{'exclusive_lock_function' attribute on a field requires the field to be of function pointer type}}
  FuncPtr requires_mu EXCLUSIVE_LOCKS_REQUIRED(mu1); // \
    // expected-warning {{'exclusive_locks_required' attribute on a field requires the field to be of function pointer type}}
  FuncPtr returned LOCK_RETURNED(&mu1); // \
    // expected-warning {{'lock_returned' attribute on a field requires the field to be of function pointer type}}
};

typedef void (*GoodLockFn)(void);
DependentFPFields<GoodLockFn> dependent_fp_fields_ok;
DependentFPFields<int> dependent_fp_fields_bad; // expected-note {{in instantiation of template class 'FunctionPointers::DependentFPFields<int>' requested here}}

}  // namespace FunctionPointers

//-----------------------------------------//
//  TryAcquireCapability
//-----------------------------------------//

namespace TryAcquireParsing {

#if __cplusplus >= 201103
int side_effect_fn();
int etf_side_effect_comma() EXCLUSIVE_TRYLOCK_FUNCTION((side_effect_fn(), 1), mu1); // \
  // expected-warning {{'exclusive_trylock_function' attribute success value is not a constant expression; ignoring the attribute}}

// A scoped enumerator is not an integer, so it is not a valid success value.
enum class TacScopedEnum { A, B };
int tac_scoped_enum_success() EXCLUSIVE_TRYLOCK_FUNCTION(TacScopedEnum::B, mu1); // \
  // expected-error {{'exclusive_trylock_function' attribute requires parameter 1 to be int or bool}}

#if __cplusplus >= 201402L
template <typename T> constexpr T kZeroTmpl = 0;
bool tac_var_tmpl() EXCLUSIVE_TRYLOCK_FUNCTION(!kZeroTmpl<int>, mu1);
#endif
#endif

int tac_non_binary_val() EXCLUSIVE_TRYLOCK_FUNCTION(2, mu1); // \
  // expected-warning {{'exclusive_trylock_function' attribute success value 2 is treated as 'true'}}
int tac_shared_non_binary_val() SHARED_TRYLOCK_FUNCTION(-1, mu1); // \
  // expected-warning {{'shared_trylock_function' attribute success value -1 is treated as 'true'}}

int tac_redecl_conflict(Mutex *m) EXCLUSIVE_TRYLOCK_FUNCTION(0, m); // \
  // expected-note {{previous attribute is here}}
int tac_redecl_conflict(Mutex *p) EXCLUSIVE_TRYLOCK_FUNCTION(1, p); // \
  // expected-warning {{'exclusive_trylock_function' attribute on redeclaration conflicts with previous declaration; ignoring the attribute}}

int tac_redecl_match(Mutex *m) EXCLUSIVE_TRYLOCK_FUNCTION(1, m);
int tac_redecl_match(Mutex *p) EXCLUSIVE_TRYLOCK_FUNCTION(true, p);

// Parameters of an enclosing function referenced in a local function pointer's
// try_acquire attribute are distinct capabilities, not parameters of the
// function pointer itself.
void local_fun_ptr_enclosing_params(Mutex &m1, Mutex &m2) {
  extern int (*local_fp_redecl)() EXCLUSIVE_TRYLOCK_FUNCTION(1, m1); // \
    // expected-note {{previous attribute is here}}
  extern int (*local_fp_redecl)() EXCLUSIVE_TRYLOCK_FUNCTION(1, m2); // \
    // expected-warning {{'exclusive_trylock_function' attribute on redeclaration conflicts with previous declaration; ignoring the attribute}}
}

} // namespace TryAcquireParsing

//-----------------------------------------//
//  TryAcquireCapabilityRange
//-----------------------------------------//

#if !__has_attribute(try_acquire_capability_range)
#error "Should support try_acquire_capability_range attribute"
#endif

#if !__has_attribute(try_acquire_shared_capability_range)
#error "Should support try_acquire_shared_capability_range attribute"
#endif

#if __cplusplus >= 201103
#if !__has_cpp_attribute(clang::try_acquire_capability_range)
#error "Should support clang::try_acquire_capability_range attribute"
#endif
#if !__has_cpp_attribute(clang::try_acquire_shared_capability_range)
#error "Should support clang::try_acquire_shared_capability_range attribute"
#endif
#endif

namespace TryAcquireRangeParsing {

enum RangeEnum { RE_Neg = -2, RE_Zero = 0, RE_Pos = 5 };
int non_const_range_bound;

class LOCKABLE RangeLock {
public:
  int tryLock() TRY_ACQUIRE_RANGE(0, 1);
  int readerTryLock() TRY_ACQUIRE_SHARED_RANGE(0, 1);

  static int badStaticImplicit() TRY_ACQUIRE_RANGE(0, 1); // \
    // expected-warning {{'try_acquire_capability_range' attribute without capability arguments can only be applied to non-static methods and function pointer members of a class}}
  static int badStaticSharedImplicit() TRY_ACQUIRE_SHARED_RANGE(0, 1); // \
    // expected-warning {{'try_acquire_shared_capability_range' attribute without capability arguments can only be applied to non-static methods and function pointer members of a class}}
};

class RangeNonLockable {
public:
  int field TRY_ACQUIRE_RANGE(0, 1, mu1); // \
    // expected-warning {{'try_acquire_capability_range' attribute on a field requires the field to be of function pointer type}}
  int method() TRY_ACQUIRE_RANGE(0, 1); // \
    // expected-warning {{'try_acquire_capability_range' attribute without capability arguments refers to 'this', but 'RangeNonLockable' isn't annotated with 'capability' or 'scoped_lockable' attribute}}
  int sharedMethod() TRY_ACQUIRE_SHARED_RANGE(0, 1); // \
    // expected-warning {{'try_acquire_shared_capability_range' attribute without capability arguments refers to 'this', but 'RangeNonLockable' isn't annotated with 'capability' or 'scoped_lockable' attribute}}
};

class TRY_ACQUIRE_RANGE(0, 1, mu1) RangeBadClassSubject { // \
  // expected-warning {{'try_acquire_capability_range' attribute only applies to functions, variables, and non-static data members}}
};

// Valid declarations
int tacr_fn_1() TRY_ACQUIRE_RANGE(0, 0, mu1);
int tacr_fn_2() TRY_ACQUIRE_RANGE(-10, -1, mu1, mu2);
int tacr_fn_3() TRY_ACQUIRE_RANGE(RE_Neg, RE_Pos, muWrapper.mu);
int tacr_fn_4() TRY_ACQUIRE_RANGE(-1, 1U, mu1);
int tascr_fn_1() TRY_ACQUIRE_SHARED_RANGE(0, 100, mu1);
int (*tacr_fp)(void) TRY_ACQUIRE_RANGE(0, 1, mu1);
int (*tascr_fp)(void) TRY_ACQUIRE_SHARED_RANGE(0, 1, mu1);

// Several ranges for the same capability and access mode describe the union of
// their ranges, but a return value must not acquire a capability both
// exclusively and shared.
int tacr_union() TRY_ACQUIRE_RANGE(0, 0, mu1) TRY_ACQUIRE_RANGE(2, 2, mu1);
int tacr_modes() TRY_ACQUIRE_RANGE(0, 3, mu1) TRY_ACQUIRE_SHARED_RANGE(4, 9, mu1);
int tacr_bool_modes() EXCLUSIVE_TRYLOCK_FUNCTION(true, mu1) TRY_ACQUIRE_SHARED_RANGE(0, 0, mu1);
int tacr_overlap() TRY_ACQUIRE_RANGE(0, 3, mu1) TRY_ACQUIRE_SHARED_RANGE(3, 9, mu1); // \
  // expected-note {{previous attribute is here}} \
  // expected-warning {{'try_acquire_shared_capability_range' attribute conflicts with an earlier attribute on the same declaration; ignoring the attribute}}
int tacr_bool_overlap() EXCLUSIVE_TRYLOCK_FUNCTION(true, mu1) TRY_ACQUIRE_SHARED_RANGE(-1, -1, mu1); // \
  // expected-note {{previous attribute is here}} \
  // expected-warning {{'try_acquire_shared_capability_range' attribute conflicts with an earlier attribute on the same declaration; ignoring the attribute}}

// Missing capability arguments on free functions
int tacr_no_cap() TRY_ACQUIRE_RANGE(0, 1); // \
  // expected-warning {{'try_acquire_capability_range' attribute without capability arguments can only be applied to non-static methods and function pointer members of a class}}
int tascr_no_cap() TRY_ACQUIRE_SHARED_RANGE(0, 1); // \
  // expected-warning {{'try_acquire_shared_capability_range' attribute without capability arguments can only be applied to non-static methods and function pointer members of a class}}

// Invalid argument counts, types, and empty ranges
int tacr_bad_0() TRY_ACQUIRE_RANGE(); // \
  // expected-error {{'try_acquire_capability_range' attribute takes at least 2 arguments}}
int tacr_bad_1() TRY_ACQUIRE_RANGE(0); // \
  // expected-error {{'try_acquire_capability_range' attribute takes at least 2 arguments}}
int tascr_bad_1() TRY_ACQUIRE_SHARED_RANGE(0); // \
  // expected-error {{'try_acquire_shared_capability_range' attribute takes at least 2 arguments}}
int tacr_bad_bool_1() TRY_ACQUIRE_RANGE(false, 1, mu1); // \
  // expected-error {{'try_acquire_capability_range' attribute requires parameter 1 to be an integer constant}}
int tacr_bad_bool_2() TRY_ACQUIRE_RANGE(0, true, mu1); // \
  // expected-error {{'try_acquire_capability_range' attribute requires parameter 2 to be an integer constant}}
int tascr_bad_bool() TRY_ACQUIRE_SHARED_RANGE(true, true, mu1); // \
  // expected-error {{'try_acquire_shared_capability_range' attribute requires parameter 1 to be an integer constant}}
int tacr_bad_nonconst_1() TRY_ACQUIRE_RANGE(non_const_range_bound, 1, mu1); // \
  // expected-error {{'try_acquire_capability_range' attribute requires parameter 1 to be an integer constant}}
int tacr_bad_nonconst_2() TRY_ACQUIRE_RANGE(0, non_const_range_bound, mu1); // \
  // expected-error {{'try_acquire_capability_range' attribute requires parameter 2 to be an integer constant}}
int tacr_bad_str() TRY_ACQUIRE_RANGE("0", 1, mu1); // \
  // expected-error {{'try_acquire_capability_range' attribute requires parameter 1 to be an integer constant}}
int tacr_bad_mu() TRY_ACQUIRE_RANGE(mu1, 1, mu1); // \
  // expected-error {{'try_acquire_capability_range' attribute requires parameter 1 to be an integer constant}}
int tacr_bad_empty_1() TRY_ACQUIRE_RANGE(5, 1, mu1); // \
  // expected-error {{'try_acquire_capability_range' attribute range [5, 1] is empty}}
int tacr_bad_empty_2() TRY_ACQUIRE_RANGE(1U, -1, mu1); // \
  // expected-error {{'try_acquire_capability_range' attribute range [1, -1] is empty}}
int tascr_bad_empty() TRY_ACQUIRE_SHARED_RANGE(-1, -5, mu1); // \
  // expected-error {{'try_acquire_shared_capability_range' attribute range [-1, -5] is empty}}
int tacr_bad_cap() TRY_ACQUIRE_RANGE(0, 1, umu); // \
  // expected-warning {{'try_acquire_capability_range' attribute requires arguments whose type is annotated with 'capability' attribute}}

// Return types
RangeEnum tacr_ret_enum() TRY_ACQUIRE_RANGE(RE_Zero, RE_Zero, mu1);
unsigned tacr_ret_unsigned() TRY_ACQUIRE_RANGE(-1, 0, mu1);
void *tacr_ret_ptr() TRY_ACQUIRE_RANGE(1, 1, mu1);
void *(*tacr_fp_ret_ptr)(void) TRY_ACQUIRE_RANGE(0, (__UINTPTR_TYPE__)-4096, mu1);
void tacr_ret_void() TRY_ACQUIRE_RANGE(0, 0, mu1); // \
  // expected-warning {{'try_acquire_capability_range' attribute only applies to functions and function pointers or references that return a non-boolean integer, unscoped enumeration, or pointer type; type here is 'void'; ignoring the attribute}}
bool tacr_ret_bool() TRY_ACQUIRE_RANGE(0, 1, mu1); // \
  // expected-warning {{'try_acquire_capability_range' attribute only applies to functions and function pointers or references that return a non-boolean integer, unscoped enumeration, or pointer type; type here is 'bool'; ignoring the attribute}}
double tacr_ret_double() TRY_ACQUIRE_RANGE(0, 1, mu1); // \
  // expected-warning {{'try_acquire_capability_range' attribute only applies to functions and function pointers or references that return a non-boolean integer, unscoped enumeration, or pointer type; type here is 'double'; ignoring the attribute}}
int RangeNonLockable::*tacr_ret_memptr() TRY_ACQUIRE_RANGE(0, 1, mu1); // \
  // expected-warning {{'try_acquire_capability_range' attribute only applies to functions and function pointers or references that return a non-boolean integer, unscoped enumeration, or pointer type; type here is 'int RangeNonLockable::*'; ignoring the attribute}}
void (*tacr_fp_ret_void)(void) TRY_ACQUIRE_RANGE(0, 0, mu1); // \
  // expected-warning {{'try_acquire_capability_range' attribute only applies to functions and function pointers or references that return a non-boolean integer, unscoped enumeration, or pointer type; type here is 'void'; ignoring the attribute}}
void tac_ret_void() EXCLUSIVE_TRYLOCK_FUNCTION(1, mu1);
float tac_ret_float() EXCLUSIVE_TRYLOCK_FUNCTION(1, mu1);
double tac_ret_double() SHARED_TRYLOCK_FUNCTION(1, mu1);
RangeNonLockable tac_ret_struct() EXCLUSIVE_TRYLOCK_FUNCTION(1, mu1);
int RangeNonLockable::*tac_ret_memptr() EXCLUSIVE_TRYLOCK_FUNCTION(1, mu1);
void (*tac_fp_ret_void)(void) EXCLUSIVE_TRYLOCK_FUNCTION(true, mu1);
RangeEnum tac_ret_enum() EXCLUSIVE_TRYLOCK_FUNCTION(1, mu1);
void *tac_ret_ptr() EXCLUSIVE_TRYLOCK_FUNCTION(true, mu1);
unsigned tacr_ret_unsigned_neg() TRY_ACQUIRE_RANGE(-2, -1, mu1); // \
  // expected-warning {{'try_acquire_capability_range' attribute range [-2, -1] does not contain any value of return type 'unsigned int'; ignoring the attribute}}
void *tacr_ret_ptr_neg() TRY_ACQUIRE_RANGE(-2, -1, mu1); // \
  // expected-warning {{'try_acquire_capability_range' attribute range [-2, -1] does not contain any value of return type 'void *'; ignoring the attribute}}
signed char tacr_ret_schar() TRY_ACQUIRE_SHARED_RANGE(128, 300, mu1); // \
  // expected-warning {{'try_acquire_shared_capability_range' attribute range [128, 300] does not contain any value of return type 'signed char'; ignoring the attribute}}

// The function bodies below only exist to allow explicit instantiation.
// Clang does not run the thread safety analysis on them because this file
// contains errors. See SemaTemplate/warn-thread-safety-analysis.cpp for
// tests that verify the implementation of template trylock functions.
template <typename T>
T tacr_template_ret() TRY_ACQUIRE_RANGE(0, 0, mu1) { return T(); } // \
  // expected-warning {{'try_acquire_capability_range' attribute only applies to functions and function pointers or references that return a non-boolean integer, unscoped enumeration, or pointer type; type here is 'double'; ignoring the attribute}}
template int tacr_template_ret<int>();
template void *tacr_template_ret<void *>();
template double tacr_template_ret<double>(); // \
  // expected-note {{in instantiation of function template specialization 'TryAcquireRangeParsing::tacr_template_ret<double>' requested here}}

// Templates
template <typename Mu>
int tacr_template_cap(Mu &mu) TRY_ACQUIRE_RANGE(0, 1, mu) { return 0; }
template int tacr_template_cap<Mutex>(Mutex &);

template <int Lo, int Hi>
int tacr_template_bounds() TRY_ACQUIRE_RANGE(Lo, Hi, mu1) { return Lo; }
template int tacr_template_bounds<0, 1>();
template int tacr_template_bounds<5, 1>(); // \
  // expected-error@-2 {{'try_acquire_capability_range' attribute range [5, 1] is empty}} \
  // expected-note {{in instantiation of function template specialization 'TryAcquireRangeParsing::tacr_template_bounds<5, 1>' requested here}}

template <typename T, T Lo, T Hi>
int tacr_template_dep_type() TRY_ACQUIRE_RANGE(Lo, Hi, mu1) { return 0; }
template int tacr_template_dep_type<int, 0, 1>();
template int tacr_template_dep_type<bool, false, true>(); // \
  // expected-error@-2 {{'try_acquire_capability_range' attribute requires parameter 1 to be an integer constant}} \
  // expected-note {{in instantiation of function template specialization 'TryAcquireRangeParsing::tacr_template_dep_type<bool, false, true>' requested here}}

template <typename FuncPtr>
struct DependentRangeFP {
  FuncPtr trylock TRY_ACQUIRE_RANGE(0, 1, mu1); // \
    // expected-warning {{'try_acquire_capability_range' attribute on a field requires the field to be of function pointer type}}
};
typedef int (*GoodTryLockRangeFn)(void);
DependentRangeFP<GoodTryLockRangeFn> dep_range_fp_ok;
DependentRangeFP<int> dep_range_fp_bad; // \
  // expected-note {{in instantiation of template class 'TryAcquireRangeParsing::DependentRangeFP<int>' requested here}}

#if __cplusplus >= 201103
constexpr int kLo = -3;
constexpr int kHi = 0;
constexpr bool kBool = true;
enum class ScopedEnum { A = 0, B = 1 };

[[clang::try_acquire_capability_range(kLo, kHi, mu1)]] int tacr_cxx11();
[[clang::try_acquire_shared_capability_range(kLo, kHi, mu1)]] int tascr_cxx11();
[[clang::try_acquire_capability_range(kLo, kHi, mu1)]] int (*tacr_fp_cxx11)(void);

// Constexpr function templates must be instantiated to evaluate the bounds.
template <typename T> constexpr T maxOf() { return T(~0u >> 1); }
int tacr_constexpr_template() TRY_ACQUIRE_RANGE(0, maxOf<int>(), mu1);

[[clang::try_acquire_capability_range(kBool, 1, mu1)]] int tacr_cxx11_bool(); // \
  // expected-error {{'clang::try_acquire_capability_range' attribute requires parameter 1 to be an integer constant}}
[[clang::try_acquire_capability_range(ScopedEnum::A, ScopedEnum::B, mu1)]] int tacr_cxx11_scoped_enum(); // \
  // expected-error {{'clang::try_acquire_capability_range' attribute requires parameter 1 to be an integer constant}}

template <typename... Mus>
int tacr_variadic(Mus &...mus) TRY_ACQUIRE_RANGE(0, 1, mus...) { return 0; }
template int tacr_variadic<Mutex, Mutex>(Mutex &, Mutex &);

template <int... Bs>
int tacr_pack_bounds() TRY_ACQUIRE_RANGE(Bs..., mu1); // \
  // expected-error {{'try_acquire_capability_range' attribute requires parameter 1 to be an integer constant}}
template <int... Bs>
int tacr_pack_last_bound() TRY_ACQUIRE_RANGE(0, Bs..., mu1); // \
  // expected-error {{'try_acquire_capability_range' attribute requires parameter 2 to be an integer constant}}

struct StaticThisCheck {
  Mutex mu;
  constexpr int bound() const { return 0; }
  static int s1() TRY_ACQUIRE_RANGE(0, 1, this->mu); // \
    // expected-error {{invalid use of 'this' outside of a non-static member function}}
  static int s2() TRY_ACQUIRE_RANGE(this->bound(), 1, mu1); // \
    // expected-error {{invalid use of 'this' outside of a non-static member function}}
  static int s3() TRY_ACQUIRE_RANGE(0, this->bound(), mu1); // \
    // expected-error {{invalid use of 'this' outside of a non-static member function}}
  static int s4();
  static int s5();
  static int s6();
};
int StaticThisCheck::s4() TRY_ACQUIRE_RANGE(0, 1, this->mu) { return 0; } // \
  // expected-error {{invalid use of 'this' outside of a non-static member function}}
int StaticThisCheck::s5() TRY_ACQUIRE_RANGE(this->bound(), 1, mu1) { return 0; } // \
  // expected-error {{invalid use of 'this' outside of a non-static member function}}
int StaticThisCheck::s6() TRY_ACQUIRE_RANGE(0, bound(), mu1) { return 0; } // \
  // expected-error {{call to non-static member function without an object argument}}

ScopedEnum tac_ret_scoped_enum() EXCLUSIVE_TRYLOCK_FUNCTION(true, mu1);
ScopedEnum tacr_ret_scoped_enum() TRY_ACQUIRE_RANGE(0, 1, mu1); // \
  // expected-warning {{'try_acquire_capability_range' attribute only applies to functions and function pointers or references that return a non-boolean integer, unscoped enumeration, or pointer type; type here is 'ScopedEnum'; ignoring the attribute}}

class SCOPED_LOCKABLE ScopedLockForParam {};
template <typename T>
struct DependentRangeParam {
  void f(T p TRY_ACQUIRE_RANGE(0, 1, mu1)); // \
    // expected-warning {{'try_acquire_capability_range' attribute on a variable requires the variable to be of function pointer type}}
};
DependentRangeParam<GoodTryLockRangeFn> dep_range_param_ok;
DependentRangeParam<ScopedLockForParam &> dep_range_param_bad; // \
  // expected-note {{in instantiation of template class 'TryAcquireRangeParsing::DependentRangeParam<TryAcquireRangeParsing::ScopedLockForParam &>' requested here}}

constexpr int fwd_lo();
constexpr int fwd_hi();
int tacr_fwd_constexpr(int x) TRY_ACQUIRE_RANGE(fwd_lo() + x, fwd_hi(), mu1); // \
  // expected-error {{'try_acquire_capability_range' attribute requires parameter 1 to be an integer constant}}
int tacr_fwd_constexpr_undef() TRY_ACQUIRE_RANGE(0, fwd_hi(), mu1); // \
  // expected-error {{'try_acquire_capability_range' attribute requires parameter 2 to be an integer constant}}
constexpr int fwd_lo() { return 10; }
constexpr int fwd_hi() { return 5; }

#if __cplusplus >= 201402L
template <typename T> constexpr T kZeroTmpl = 0;
int tacr_var_tmpl() TRY_ACQUIRE_RANGE(kZeroTmpl<int>, kZeroTmpl<int> + 1, mu1);

auto tacr_auto_ok() TRY_ACQUIRE_RANGE(0, 1, mu1) { return 0; }
auto tacr_auto_double() TRY_ACQUIRE_RANGE(0, 1, mu1) { return 3.14; } // \
  // expected-warning {{'try_acquire_capability_range' attribute only applies to functions and function pointers or references that return a non-boolean integer, unscoped enumeration, or pointer type; type here is 'double'; ignoring the attribute}}
auto tacr_auto_bool() TRY_ACQUIRE_RANGE(0, 1, mu1) { return true; } // \
  // expected-warning {{'try_acquire_capability_range' attribute only applies to functions and function pointers or references that return a non-boolean integer, unscoped enumeration, or pointer type; type here is 'bool'; ignoring the attribute}}
auto tac_auto_void() EXCLUSIVE_TRYLOCK_FUNCTION(1, mu1) {}
auto tacr_auto_out_of_range() TRY_ACQUIRE_RANGE(200, 300, mu1) { return (signed char)0; } // \
  // expected-warning {{'try_acquire_capability_range' attribute range [200, 300] does not contain any value of return type 'signed char'; ignoring the attribute}}
#endif

#if __cplusplus >= 201103L
// The return type of a lambda without a trailing return type is deduced.
void tacr_lambda_deduced() {
  auto ok = []() TRY_ACQUIRE_RANGE(0, 1, mu1) { return 0; };
  auto bad = []() TRY_ACQUIRE_RANGE(0, 1, mu1) { return true; }; // \
    // expected-warning {{'try_acquire_capability_range' attribute only applies to functions and function pointers or references that return a non-boolean integer, unscoped enumeration, or pointer type; type here is 'bool'; ignoring the attribute}}
  auto explicit_int = []() TRY_ACQUIRE_RANGE(0, 1, mu1) -> int { return 0; };
  (void)ok;
  (void)bad;
  (void)explicit_int;
}
#endif

#if __cplusplus >= 202002L
template <typename T>
struct ConstexprDtorBox {
  T v;
  constexpr ~ConstexprDtorBox() {}
};
int tacr_constexpr_dtor()
    TRY_ACQUIRE_RANGE(kZeroTmpl<int>, ConstexprDtorBox<int>{1}.v, mu1);
#endif
#endif

// Attributes of different kinds conflict, even if they describe the same
// success values for the return type.
unsigned char tac_redecl_mixed_kinds() TRY_ACQUIRE_RANGE(1, 255, mu1); // \
  // expected-note {{previous attribute is here}}
unsigned char tac_redecl_mixed_kinds() EXCLUSIVE_TRYLOCK_FUNCTION(true, mu1); // \
  // expected-warning {{'exclusive_trylock_function' attribute on redeclaration conflicts with previous declaration; ignoring the attribute}}

template <typename T>
T tac_dep_redecl_conflict() TRY_ACQUIRE_RANGE(1, 255, mu1); // \
  // expected-note {{previous attribute is here}}
template <typename T>
T tac_dep_redecl_conflict() EXCLUSIVE_TRYLOCK_FUNCTION(true, mu1) { // \
  // expected-warning {{'exclusive_trylock_function' attribute on redeclaration conflicts with previous declaration; ignoring the attribute}}
  return 0;
}
template int tac_dep_redecl_conflict<int>();

#if __cplusplus >= 201402L
// Default arguments and default member initializers referencing uninstantiated
// constexpr templates.
template <int N>
constexpr int tac_templ_const() { return N; }
constexpr int tac_with_def_arg(int x = tac_templ_const<2>()) { return x; }
struct TacWithDefInit {
  int v = tac_templ_const<2>();
};

struct DefaultArgAndInitConstexpr {
  Mutex mu;
  int tryLockDefArg() TRY_ACQUIRE_RANGE(0, tac_with_def_arg(), mu);
  int tryLockDefInit() TRY_ACQUIRE_RANGE(0, TacWithDefInit{}.v, mu);
};
#endif

#if __cplusplus >= 201103L
bool deduced_fp_target();
auto (*deduced_fp_bool)() TRY_ACQUIRE_RANGE(0, 1, mu1) = &deduced_fp_target; // \
  // expected-warning {{'try_acquire_capability_range' attribute only applies to functions and function pointers or references that return a non-boolean integer, unscoped enumeration, or pointer type; type here is 'bool'; ignoring the attribute}}
#endif

// With try_acquire_capability_range available, the warning about non-binary
// success values suggests it.
int tac_non_binary_val_hint() EXCLUSIVE_TRYLOCK_FUNCTION(2, mu1); // \
  // expected-warning {{'exclusive_trylock_function' attribute success value 2 is treated as 'true'; specify 'true' or use 'try_acquire_capability_range' to match a specific return value}}
int tac_shared_non_binary_val_hint() SHARED_TRYLOCK_FUNCTION(-1, mu1); // \
  // expected-warning {{'shared_trylock_function' attribute success value -1 is treated as 'true'; specify 'true' or use 'try_acquire_shared_capability_range' to match a specific return value}}

} // namespace TryAcquireRangeParsing
