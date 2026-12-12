// RUN: %clang_cc1 -fsycl-is-host -fsyntax-only -std=c++20 -verify %s
// RUN: %clang_cc1 -fsycl-is-device -fsyntax-only -std=c++20 -verify %s

// The SYCL address space attributes are type attributes that may be applied
// to non-function non-reference types. This test exercises that appropriate
// diagnostics are issued for other uses.

using fn_t = void();

//===----------------------------------------------------------------------===//
// sycl_global
//===----------------------------------------------------------------------===//

// expected-error@+1{{'clang::sycl_global' attribute cannot be applied to a declaration}}
[[clang::sycl_global]];

// expected-error@+1{{'clang::sycl_global' attribute cannot be applied to a declaration}}
namespace [[clang::sycl_global]] global_ns {}

// expected-error@+1{{'clang::sycl_global' attribute cannot be applied to a declaration}}
struct [[clang::sycl_global]] global_struct {};

// expected-error@+1{{'clang::sycl_global' attribute cannot be applied to a declaration}}
enum [[clang::sycl_global]] global_enum {};

enum {
  // expected-error@+1{{'clang::sycl_global' attribute cannot be applied to a declaration}}
  global_enumerator [[clang::sycl_global]]
};

template <typename>
// expected-error@+1{{'clang::sycl_global' attribute cannot be applied to a declaration}}
concept global_concept [[clang::sycl_global]] = true;

// expected-error@+1{{function type may not be qualified with an address space}}
[[clang::sycl_global]] int global_ret();

// expected-error@+1{{function type may not be qualified with an address space}}
int global_fn_param(void (fp [[clang::sycl_global]])());

// expected-error@+1{{function type may not be qualified with an address space}}
int global_trailing() [[clang::sycl_global]];

struct global_members {
  // expected-error@+1{{function type may not be qualified with an address space}}
  [[clang::sycl_global]] int mf();
  // expected-error@+2{{field may not be qualified with an address space}}
  // expected-error@+1{{'clang::sycl_global' attribute cannot be applied to a declaration}}
  [[clang::sycl_global]] int dm;
};

// expected-error@+1{{function type may not be qualified with an address space}}
fn_t [[clang::sycl_global]] *global_fp1;

// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_global]]' address space attribute}}
void (* [[clang::sycl_global]] global_fp2)();

// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_global]]' address space attribute}}
int [[clang::sycl_global]] global_object;

// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_global]]' address space attribute}}
int * [[clang::sycl_global]] global_pointer_object;

// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_global]]' address space attribute}}
int [[clang::sycl_global]] global_array[4];

// Only the local address space permits an extern array of unknown bound.
// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_global]]' address space attribute}}
extern int [[clang::sycl_global]] global_extern_unbounded_array[];

using global_int = int [[clang::sycl_global]];
// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_global]]' address space attribute}}
global_int global_object_via_typedef;

void global_storage_durations() {
  // expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_global]]' address space attribute}}
  int [[clang::sycl_global]] automatic_object;
  // expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_global]]' address space attribute}}
  static int [[clang::sycl_global]] static_object;
}

struct global_S;
int [[clang::sycl_global]] global_S::*global_member_pointer;
using global_int_ptr = global_int *;
global_int_ptr global_pointer_via_typedef;
int [[clang::sycl_global]] *global_pointer;
void global_reference(int [[clang::sycl_global]] &r);
int [[clang::sycl_global]] *global_returns_pointer();

//===----------------------------------------------------------------------===//
// sycl_local
//===----------------------------------------------------------------------===//

// expected-error@+1{{'clang::sycl_local' attribute cannot be applied to a declaration}}
[[clang::sycl_local]];

// expected-error@+1{{'clang::sycl_local' attribute cannot be applied to a declaration}}
namespace [[clang::sycl_local]] local_ns {}

// expected-error@+1{{'clang::sycl_local' attribute cannot be applied to a declaration}}
struct [[clang::sycl_local]] local_struct {};

// expected-error@+1{{'clang::sycl_local' attribute cannot be applied to a declaration}}
enum [[clang::sycl_local]] local_enum {};

enum {
  // expected-error@+1{{'clang::sycl_local' attribute cannot be applied to a declaration}}
  local_enumerator [[clang::sycl_local]]
};

template <typename>
// expected-error@+1{{'clang::sycl_local' attribute cannot be applied to a declaration}}
concept local_concept [[clang::sycl_local]] = true;

// expected-error@+1{{function type may not be qualified with an address space}}
[[clang::sycl_local]] int local_ret();

// expected-error@+1{{function type may not be qualified with an address space}}
int local_fn_param(void (fp [[clang::sycl_local]])());

// expected-error@+1{{function type may not be qualified with an address space}}
int local_trailing() [[clang::sycl_local]];

struct local_members {
  // expected-error@+1{{function type may not be qualified with an address space}}
  [[clang::sycl_local]] int mf();
  // expected-error@+2{{field may not be qualified with an address space}}
  // expected-error@+1{{'clang::sycl_local' attribute cannot be applied to a declaration}}
  [[clang::sycl_local]] int dm;
};

// expected-error@+1{{function type may not be qualified with an address space}}
fn_t [[clang::sycl_local]] *local_fp1;

// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_local]]' address space attribute}}
void (* [[clang::sycl_local]] local_fp2)();

// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_local]]' address space attribute}}
int [[clang::sycl_local]] local_object;

// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_local]]' address space attribute}}
int * [[clang::sycl_local]] local_pointer_object;

// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_local]]' address space attribute}}
int [[clang::sycl_local]] local_array[4];

using local_int = int [[clang::sycl_local]];
// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_local]]' address space attribute}}
local_int local_object_via_typedef;

void local_storage_durations() {
  // expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_local]]' address space attribute}}
  int [[clang::sycl_local]] automatic_object;
  // expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_local]]' address space attribute}}
  static int [[clang::sycl_local]] static_object;
}

struct local_S;
int [[clang::sycl_local]] local_S::*local_member_pointer;
using local_int_ptr = local_int *;
local_int_ptr local_pointer_via_typedef;
int [[clang::sycl_local]] *local_pointer;
void local_reference(int [[clang::sycl_local]] &r);
int [[clang::sycl_local]] *local_returns_pointer();

//===----------------------------------------------------------------------===//
// sycl_local dynamic local memory
//===----------------------------------------------------------------------===//

// An extern declaration of a local array of unknown bound is allowed; it refers
// to the dynamic local memory of a kernel launch. Outside of system headers, it
// is warned about since declaring it is reserved for the SYCL implementation.

// expected-warning@+1{{'extern' arrays of unknown bound declared with the '[[clang::sycl_local]]' attribute are reserved for the SYCL implementation}}
extern int [[clang::sycl_local]] local_dynamic_array[];
// expected-warning@+1{{'extern' arrays of unknown bound declared with the '[[clang::sycl_local]]' attribute are reserved for the SYCL implementation}}
extern local_int local_dynamic_array_via_typedef[];
using local_int_array = local_int[];
// expected-warning@+1{{'extern' arrays of unknown bound declared with the '[[clang::sycl_local]]' attribute are reserved for the SYCL implementation}}
extern local_int_array local_dynamic_array_via_typedef2;

template <typename T> void local_dynamic_array_template() {
  // expected-warning@+1{{'extern' arrays of unknown bound declared with the '[[clang::sycl_local]]' attribute are reserved for the SYCL implementation}}
  extern T [[clang::sycl_local]] dependent_dynamic_array[];
}
// expected-note@+1{{in instantiation of function template specialization 'local_dynamic_array_template<int>' requested here}}
template void local_dynamic_array_template<int>();

template <typename T> void local_nondependent_dynamic_array_template() {
  // expected-warning@+1{{'extern' arrays of unknown bound declared with the '[[clang::sycl_local]]' attribute are reserved for the SYCL implementation}}
  extern int [[clang::sycl_local]] nondependent_dynamic_array[];
}
template void local_nondependent_dynamic_array_template<int>();

template <typename T> void local_uninstantiated_nondependent_dynamic_array_template() {
  // expected-warning@+1{{'extern' arrays of unknown bound declared with the '[[clang::sycl_local]]' attribute are reserved for the SYCL implementation}}
  extern int [[clang::sycl_local]] uninstantiated_nondependent_dynamic_array[];
}

template <typename T> void local_dynamic_array_template_with_dependent_qualifier() {
  // expected-warning@+1{{'extern' arrays of unknown bound declared with the '[[clang::sycl_local]]' attribute are reserved for the SYCL implementation}}
  extern T dependent_qualifier_dynamic_array[];
}
// expected-note@+1{{in instantiation of function template specialization 'local_dynamic_array_template_with_dependent_qualifier<[[clang::sycl_local]] int>' requested here}}
template void local_dynamic_array_template_with_dependent_qualifier<int [[clang::sycl_local]]>();

template <typename T> void local_dynamic_array_template_without_qualifier() {
  extern T unqualified_array[];
}
template void local_dynamic_array_template_without_qualifier<int>();

// Other extern or unbounded local array declarations are not allowed.

// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_local]]' address space attribute}}
extern int [[clang::sycl_local]] local_extern_object;
// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_local]]' address space attribute}}
extern int [[clang::sycl_local]] local_extern_array[4];
// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_local]]' address space attribute}}
extern int [[clang::sycl_local]] local_extern_unbounded_array_with_init[] = {1};
// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_local]]' address space attribute}}
int [[clang::sycl_local]] local_unbounded_array[] = {1};
// expected-error@+2{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_local]]' address space attribute}}
// expected-error@+1{{definition of variable with array type needs an explicit size or an initializer}}
int [[clang::sycl_local]] local_unbounded_array_without_init[];
template <typename T> void local_extern_array_template() {
  // expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_local]]' address space attribute}}
  extern T [[clang::sycl_local]] dependent_extern_array[4];
}

//===----------------------------------------------------------------------===//
// sycl_private
//===----------------------------------------------------------------------===//

// expected-error@+1{{'clang::sycl_private' attribute cannot be applied to a declaration}}
[[clang::sycl_private]];

// expected-error@+1{{'clang::sycl_private' attribute cannot be applied to a declaration}}
namespace [[clang::sycl_private]] private_ns {}

// expected-error@+1{{'clang::sycl_private' attribute cannot be applied to a declaration}}
struct [[clang::sycl_private]] private_struct {};

// expected-error@+1{{'clang::sycl_private' attribute cannot be applied to a declaration}}
enum [[clang::sycl_private]] private_enum {};

enum {
  // expected-error@+1{{'clang::sycl_private' attribute cannot be applied to a declaration}}
  private_enumerator [[clang::sycl_private]]
};

template <typename>
// expected-error@+1{{'clang::sycl_private' attribute cannot be applied to a declaration}}
concept private_concept [[clang::sycl_private]] = true;

// expected-error@+1{{function type may not be qualified with an address space}}
[[clang::sycl_private]] int private_ret();

// expected-error@+1{{function type may not be qualified with an address space}}
int private_fn_param(void (fp [[clang::sycl_private]])());

// expected-error@+1{{function type may not be qualified with an address space}}
int private_trailing() [[clang::sycl_private]];

struct private_members {
  // expected-error@+1{{function type may not be qualified with an address space}}
  [[clang::sycl_private]] int mf();
  // expected-error@+2{{field may not be qualified with an address space}}
  // expected-error@+1{{'clang::sycl_private' attribute cannot be applied to a declaration}}
  [[clang::sycl_private]] int dm;
};

// expected-error@+1{{function type may not be qualified with an address space}}
fn_t [[clang::sycl_private]] *private_fp1;

// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_private]]' address space attribute}}
void (* [[clang::sycl_private]] private_fp2)();

// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_private]]' address space attribute}}
int [[clang::sycl_private]] private_object;

// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_private]]' address space attribute}}
int * [[clang::sycl_private]] private_pointer_object;

// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_private]]' address space attribute}}
int [[clang::sycl_private]] private_array[4];

// Only the local address space permits an extern array of unknown bound.
// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_private]]' address space attribute}}
extern int [[clang::sycl_private]] private_extern_unbounded_array[];

using private_int = int [[clang::sycl_private]];
// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_private]]' address space attribute}}
private_int private_object_via_typedef;

void private_storage_durations() {
  // expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_private]]' address space attribute}}
  int [[clang::sycl_private]] automatic_object;
  // expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_private]]' address space attribute}}
  static int [[clang::sycl_private]] static_object;
}

struct private_S;
int [[clang::sycl_private]] private_S::*private_member_pointer;
using private_int_ptr = private_int *;
private_int_ptr private_pointer_via_typedef;
int [[clang::sycl_private]] *private_pointer;
void private_reference(int [[clang::sycl_private]] &r);
int [[clang::sycl_private]] *private_returns_pointer();

//===----------------------------------------------------------------------===//
// sycl_generic
//===----------------------------------------------------------------------===//

// expected-error@+1{{'clang::sycl_generic' attribute cannot be applied to a declaration}}
[[clang::sycl_generic]];

// expected-error@+1{{'clang::sycl_generic' attribute cannot be applied to a declaration}}
namespace [[clang::sycl_generic]] generic_ns {}

// expected-error@+1{{'clang::sycl_generic' attribute cannot be applied to a declaration}}
struct [[clang::sycl_generic]] generic_struct {};

// expected-error@+1{{'clang::sycl_generic' attribute cannot be applied to a declaration}}
enum [[clang::sycl_generic]] generic_enum {};

enum {
  // expected-error@+1{{'clang::sycl_generic' attribute cannot be applied to a declaration}}
  generic_enumerator [[clang::sycl_generic]]
};

template <typename>
// expected-error@+1{{'clang::sycl_generic' attribute cannot be applied to a declaration}}
concept generic_concept [[clang::sycl_generic]] = true;

// expected-error@+1{{function type may not be qualified with an address space}}
[[clang::sycl_generic]] int generic_ret();

// expected-error@+1{{function type may not be qualified with an address space}}
int generic_fn_param(void (fp [[clang::sycl_generic]])());

// expected-error@+1{{function type may not be qualified with an address space}}
int generic_trailing() [[clang::sycl_generic]];

struct generic_members {
  // expected-error@+1{{function type may not be qualified with an address space}}
  [[clang::sycl_generic]] int mf();
  // expected-error@+2{{field may not be qualified with an address space}}
  // expected-error@+1{{'clang::sycl_generic' attribute cannot be applied to a declaration}}
  [[clang::sycl_generic]] int dm;
};

// expected-error@+1{{function type may not be qualified with an address space}}
fn_t [[clang::sycl_generic]] *generic_fp1;

// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_generic]]' address space attribute}}
void (* [[clang::sycl_generic]] generic_fp2)();

// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_generic]]' address space attribute}}
int [[clang::sycl_generic]] generic_object;

// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_generic]]' address space attribute}}
int * [[clang::sycl_generic]] generic_pointer_object;

// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_generic]]' address space attribute}}
int [[clang::sycl_generic]] generic_array[4];

// Only the local address space permits an extern array of unknown bound.
// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_generic]]' address space attribute}}
extern int [[clang::sycl_generic]] generic_extern_unbounded_array[];

using generic_int = int [[clang::sycl_generic]];
// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_generic]]' address space attribute}}
generic_int generic_object_via_typedef;

void generic_storage_durations() {
  // expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_generic]]' address space attribute}}
  int [[clang::sycl_generic]] automatic_object;
  // expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_generic]]' address space attribute}}
  static int [[clang::sycl_generic]] static_object;
}

struct generic_S;
int [[clang::sycl_generic]] generic_S::*generic_member_pointer;
using generic_int_ptr = generic_int *;
generic_int_ptr generic_pointer_via_typedef;
int [[clang::sycl_generic]] *generic_pointer;
void generic_reference(int [[clang::sycl_generic]] &r);
int [[clang::sycl_generic]] *generic_returns_pointer();

//===----------------------------------------------------------------------===//
// sycl_constant
//===----------------------------------------------------------------------===//

// expected-error@+1{{'clang::sycl_constant' attribute cannot be applied to a declaration}}
[[clang::sycl_constant]];

// expected-error@+1{{'clang::sycl_constant' attribute cannot be applied to a declaration}}
namespace [[clang::sycl_constant]] constant_ns {}

// expected-error@+1{{'clang::sycl_constant' attribute cannot be applied to a declaration}}
struct [[clang::sycl_constant]] constant_struct {};

// expected-error@+1{{'clang::sycl_constant' attribute cannot be applied to a declaration}}
enum [[clang::sycl_constant]] constant_enum {};

enum {
  // expected-error@+1{{'clang::sycl_constant' attribute cannot be applied to a declaration}}
  constant_enumerator [[clang::sycl_constant]]
};

template <typename>
// expected-error@+1{{'clang::sycl_constant' attribute cannot be applied to a declaration}}
concept constant_concept [[clang::sycl_constant]] = true;

// expected-error@+1{{function type may not be qualified with an address space}}
[[clang::sycl_constant]] int constant_ret();

// expected-error@+1{{function type may not be qualified with an address space}}
int constant_fn_param(void (fp [[clang::sycl_constant]])());

// expected-error@+1{{function type may not be qualified with an address space}}
int constant_trailing() [[clang::sycl_constant]];

struct constant_members {
  // expected-error@+1{{function type may not be qualified with an address space}}
  [[clang::sycl_constant]] int mf();
  // expected-error@+2{{field may not be qualified with an address space}}
  // expected-error@+1{{'clang::sycl_constant' attribute cannot be applied to a declaration}}
  [[clang::sycl_constant]] int dm;
};

// expected-error@+1{{function type may not be qualified with an address space}}
fn_t [[clang::sycl_constant]] *constant_fp1;

// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_constant]]' address space attribute}}
void (* [[clang::sycl_constant]] constant_fp2)();

// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_constant]]' address space attribute}}
int [[clang::sycl_constant]] constant_object;

// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_constant]]' address space attribute}}
int * [[clang::sycl_constant]] constant_pointer_object;

// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_constant]]' address space attribute}}
int [[clang::sycl_constant]] constant_array[4];

// Only the local address space permits an extern array of unknown bound.
// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_constant]]' address space attribute}}
extern int [[clang::sycl_constant]] constant_extern_unbounded_array[];

using constant_int = int [[clang::sycl_constant]];
// expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_constant]]' address space attribute}}
constant_int constant_object_via_typedef;

void constant_storage_durations() {
  // expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_constant]]' address space attribute}}
  int [[clang::sycl_constant]] automatic_object;
  // expected-error@+1{{the top-level type of a variable declaration cannot be qualified with the '[[clang::sycl_constant]]' address space attribute}}
  static int [[clang::sycl_constant]] static_object;
}

struct constant_S;
int [[clang::sycl_constant]] constant_S::*constant_member_pointer;
using constant_int_ptr = constant_int *;
constant_int_ptr constant_pointer_via_typedef;
int [[clang::sycl_constant]] *constant_pointer;
void constant_reference(int [[clang::sycl_constant]] &r);
int [[clang::sycl_constant]] *constant_returns_pointer();
