// RUN: %clang_cc1 -fsyntax-only -verify=warn %s
// RUN: %clang_cc1 -fsyntax-only -std=c23 -verify=warn,c23 %s
// RUN: %clang_cc1 -fsyntax-only -Wno-return-range -verify=nowarn %s
// RUN: %clang_cc1 -fsyntax-only -DTEST_ERRORS -Wno-return-range -verify=err %s

// nowarn-no-diagnostics

#if !__has_attribute(return_range)
#error "Should support return_range attribute"
#endif

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 202311L
#if !__has_c_attribute(clang::return_range)
#error "Should support [[clang::return_range]] attribute"
#endif
#endif

#define RETURN_RANGE(lo, hi) __attribute__((return_range(lo, hi)))

enum Color { C_Neg = -2, C_Zero = 0, C_Pos = 5 };
enum IncompleteEnum;
struct S { int x; };

//-----------------------------------------//
//  Attribute parsing & Sema checks
//-----------------------------------------//

#ifdef TEST_ERRORS
int bad_args_0(void) __attribute__((return_range())); // err-error {{'return_range' attribute requires exactly 2 arguments}}
int bad_args_1(void) __attribute__((return_range(0))); // err-error {{'return_range' attribute requires exactly 2 arguments}}
int bad_args_3(void) __attribute__((return_range(0, 1, 2))); // err-error {{'return_range' attribute requires exactly 2 arguments}}

int non_const_global = 1;
const int const_var_in_c = 1;
int bad_nonconst_1(void) RETURN_RANGE(non_const_global, 1); // err-error {{'return_range' attribute requires parameter 1 to be an integer constant}}
int bad_nonconst_2(void) RETURN_RANGE(0, non_const_global); // err-error {{'return_range' attribute requires parameter 2 to be an integer constant}}
int bad_const_c(void) RETURN_RANGE(0, const_var_in_c); // err-error {{'return_range' attribute requires parameter 2 to be an integer constant}}
int bad_str(void) RETURN_RANGE("0", 1); // err-error {{'return_range' attribute requires parameter 1 to be an integer constant}}
int bad_bool_1(void) RETURN_RANGE((_Bool)0, 1); // err-error {{'return_range' attribute requires parameter 1 to be an integer constant}}
int bad_bool_2(void) RETURN_RANGE(0, (_Bool)1); // err-error {{'return_range' attribute requires parameter 2 to be an integer constant}}

// Empty ranges are errors.
int bad_empty_1(void) RETURN_RANGE(5, 1); // err-error {{'return_range' attribute range [5, 1] is empty}}
int bad_empty_2(void) RETURN_RANGE(1U, -1); // err-error {{'return_range' attribute range [1, -1] is empty}}
int bad_empty_3(void) RETURN_RANGE(-1, -5); // err-error {{'return_range' attribute range [-1, -5] is empty}}
#endif

// 64-bit bound limits.
long long ok_s64(void) RETURN_RANGE((-9223372036854775807LL - 1), 9223372036854775807LL);
unsigned long long ok_u64(void) RETURN_RANGE(0, 18446744073709551615ULL);
#ifdef __SIZEOF_INT128__
__int128 ok_i128_in_64(void) RETURN_RANGE((-9223372036854775807LL - 1), 9223372036854775807LL);
#ifdef TEST_ERRORS
__int128 bad_too_neg(void) RETURN_RANGE((__int128)(-9223372036854775807LL - 1) - 1, 0); // err-error {{'return_range' attribute bound -9223372036854775809 does not fit in a 64-bit integer}}
unsigned __int128 bad_too_pos(void) RETURN_RANGE(0, (unsigned __int128)18446744073709551615ULL + 1); // err-error {{'return_range' attribute bound 18446744073709551616 does not fit in a 64-bit integer}}
#endif
#endif

// Subjects: functions, function pointers, fields, parameters.
int bad_var RETURN_RANGE(0, 1); // warn-warning {{'return_range' attribute on a variable requires the variable to be of function pointer type}}
struct BadField {
  int f RETURN_RANGE(0, 1); // warn-warning {{'return_range' attribute on a field requires the field to be of function pointer type}}
  int (*ok_fp)(void) RETURN_RANGE(0, 10);
};
int (*ok_global_fp)(void) RETURN_RANGE(-10, 10);
void ok_param_fp(int (*cb)(void) RETURN_RANGE(0, 5));

// Return types: only non-boolean integers and unscoped enums (no pointers).
void bad_ret_void(void) RETURN_RANGE(0, 0); // warn-warning {{'return_range' attribute only applies to functions and function pointers or references that return a non-boolean integer or unscoped enumeration type; type here is 'void'; ignoring the attribute}}
_Bool bad_ret_bool(void) RETURN_RANGE(0, 1); // warn-warning-re {{'return_range' attribute only applies to functions and function pointers or references that return a non-boolean integer or unscoped enumeration type; type here is '{{(_Bool|bool)}}'; ignoring the attribute}}
float bad_ret_float(void) RETURN_RANGE(0, 1); // warn-warning {{'return_range' attribute only applies to functions and function pointers or references that return a non-boolean integer or unscoped enumeration type; type here is 'float'; ignoring the attribute}}
void *bad_ret_ptr(void) RETURN_RANGE(0, 1); // warn-warning {{'return_range' attribute only applies to functions and function pointers or references that return a non-boolean integer or unscoped enumeration type; type here is 'void *'; ignoring the attribute}}
struct S bad_ret_struct(void) RETURN_RANGE(0, 1); // warn-warning {{'return_range' attribute only applies to functions and function pointers or references that return a non-boolean integer or unscoped enumeration type; type here is 'struct S'; ignoring the attribute}}
void *(*bad_fp_ret_ptr)(void) RETURN_RANGE(0, 1); // warn-warning {{'return_range' attribute only applies to functions and function pointers or references that return a non-boolean integer or unscoped enumeration type; type here is 'void *'; ignoring the attribute}}
enum Color ok_ret_enum(void) RETURN_RANGE(C_Neg, C_Pos);
enum IncompleteEnum ok_ret_inc_enum(void) RETURN_RANGE(0, 1);

// Bounds outside the return type.
signed char bad_bound_schar_hi(void) RETURN_RANGE(0, 128); // warn-warning {{'return_range' attribute range [0, 128] exceeds the range of return type 'signed char'; ignoring the attribute}}
signed char bad_bound_schar_lo(void) RETURN_RANGE(-129, 0); // warn-warning {{'return_range' attribute range [-129, 0] exceeds the range of return type 'signed char'; ignoring the attribute}}
unsigned int bad_bound_uint_neg(void) RETURN_RANGE(-1, 10); // warn-warning {{'return_range' attribute range [-1, 10] exceeds the range of return type 'unsigned int'; ignoring the attribute}}
long long bad_bound_s64_u64(void) RETURN_RANGE(0, 18446744073709551615ULL); // warn-warning {{'return_range' attribute range [0, 18446744073709551615] exceeds the range of return type 'long long'; ignoring the attribute}}
unsigned char ok_bound_uchar(void) RETURN_RANGE(0, 255);

// Duplicate attribute on the same declaration.
int dup_attr(void) RETURN_RANGE(0, 10) RETURN_RANGE(0, 10); // warn-note {{previous attribute is here}} \
                                                            // warn-warning {{duplicate 'return_range' attribute; ignoring the attribute}}
int dup_attr_diff(void) RETURN_RANGE(0, 10) RETURN_RANGE(0, 5); // warn-note {{previous attribute is here}} \
                                                                // warn-warning {{duplicate 'return_range' attribute; ignoring the attribute}}

// Redeclarations: identical bounds OK, omitted inherits, conflicting warns.
int redecl_ok(void) RETURN_RANGE(0, 10);
int redecl_ok(void) RETURN_RANGE(0, 10) { return 5; }

int redecl_inherit(void) RETURN_RANGE(0, 10);
int redecl_inherit(void) { return 20; } // warn-warning {{returning value 20 outside declared 'return_range' [0, 10]}}

int redecl_conflict(void) RETURN_RANGE(0, 10); // warn-note {{previous attribute is here}}
int redecl_conflict(void) RETURN_RANGE(0, 5); // warn-warning {{'return_range' attribute on redeclaration conflicts with previous declaration; ignoring the attribute}}
int redecl_conflict(void) {
  return 8; // Inherited [0, 10] still applies, so 8 is valid.
}

extern int (*fp_redecl)(void) RETURN_RANGE(0, 10); // warn-note {{previous attribute is here}}
int (*fp_redecl)(void) RETURN_RANGE(0, 5); // warn-warning {{'return_range' attribute on redeclaration conflicts with previous declaration; ignoring the attribute}}

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 202311L
[[clang::return_range(0, 10)]] int c23_ok(void) { return 7; }
[[clang::return_range(0, 10)]] int c23_bad(void) { return 11; } // c23-warning {{returning value 11 outside declared 'return_range' [0, 10]}}
#endif

//-----------------------------------------//
//  Body verification
//-----------------------------------------//

int unknown_fn(void);
unsigned char unknown_uchar(void);
int helper_0_5(void) RETURN_RANGE(0, 5);
int helper_neg(void) RETURN_RANGE(-4095, -1);
void my_abort(void) __attribute__((noreturn));

int verify_const_ok(void) RETURN_RANGE(-10, 10) { return 0; }
int verify_const_lo(void) RETURN_RANGE(-10, 10) { return -10; }
int verify_const_hi(void) RETURN_RANGE(-10, 10) { return 10; }
int verify_const_bad_lo(void) RETURN_RANGE(-10, 10) { return -11; } // warn-warning {{returning value -11 outside declared 'return_range' [-10, 10]}}
int verify_const_bad_hi(void) RETURN_RANGE(-10, 10) { return 11; } // warn-warning {{returning value 11 outside declared 'return_range' [-10, 10]}}

int verify_clamp_ok(int x) RETURN_RANGE(0, 100) {
  if (x < 0)
    return 0;
  if (x > 100)
    return 100;
  return x;
}

int verify_ternary_clamp_ok(int x) RETURN_RANGE(0, 100) {
  return x < 0 ? 0 : (x > 100 ? 100 : x);
}

int verify_and_guard_ok(int x) RETURN_RANGE(0, 10) {
  if (x >= 0 && x <= 10)
    return x;
  return 0;
}

int verify_unguarded_param(int x) RETURN_RANGE(0, 10) {
  return x; // warn-warning {{cannot verify that return value is within declared 'return_range' [0, 10]}}
}

int verify_half_guarded_param(int x) RETURN_RANGE(0, 10) {
  if (x < 0)
    return 0;
  return x; // warn-warning {{cannot verify that return value is within declared 'return_range' [0, 10]}}
}

int verify_definitely_outside_range(int x) RETURN_RANGE(0, 10) {
  if (x < 0)
    return x; // warn-warning {{returning value outside declared 'return_range' [0, 10]}}
  return 0;
}

int verify_switch_ok(int x) RETURN_RANGE(0, 2) {
  switch (x) {
  case 0:
  case 1:
  case 2:
    return x;
  default:
    return 0;
  }
}

int verify_switch_bad(int x) RETURN_RANGE(0, 2) {
  switch (x) {
  case 0:
  case 3:
    return x; // warn-warning {{cannot verify that return value is within declared 'return_range' [0, 2]}}
  default:
    return 0;
  }
}

int verify_branch_assign_ok(int c) RETURN_RANGE(-1, 1) {
  int r = 0;
  if (c)
    r = -1;
  else
    r = 1;
  return r;
}

int verify_branch_assign_bad(int c) RETURN_RANGE(-1, 1) {
  int r = 0;
  if (c)
    r = 5;
  return r; // warn-warning {{cannot verify that return value is within declared 'return_range' [-1, 1]}}
}

// Calls to return_range functions, fields, and parameters.
int verify_call_ok(void) RETURN_RANGE(0, 10) {
  return helper_0_5() + helper_0_5();
}

int verify_call_narrow_ok(void) RETURN_RANGE(-4095, 0) {
  int r = helper_neg();
  return r;
}

int verify_call_outside(void) RETURN_RANGE(0, 10) {
  return helper_neg(); // warn-warning {{returning value outside declared 'return_range' [0, 10]}}
}

int verify_call_unverified(void) RETURN_RANGE(0, 10) {
  return unknown_fn(); // warn-warning {{cannot verify that return value is within declared 'return_range' [0, 10]}}
}

int verify_fp_param_ok(int (*cb)(void) RETURN_RANGE(0, 5)) RETURN_RANGE(0, 10) {
  return cb();
}

int verify_fp_field_ok(struct BadField *b) RETURN_RANGE(0, 10) {
  return b->ok_fp();
}

// Arithmetic, bitwise, shifts, modulo, casts, comparisons.
int verify_bitand_ok(int x) RETURN_RANGE(0, 255) {
  return x & 0xff;
}

int verify_rem_unsigned_ok(unsigned u) RETURN_RANGE(0, 9) {
  return (int)(u % 10);
}

int verify_rem_signed_ok(int x) RETURN_RANGE(-9, 9) {
  return x % 10;
}

int verify_shr_ok(unsigned int x) RETURN_RANGE(0, 255) {
  return (int)(x >> 24);
}

int verify_div_ok(unsigned char x) RETURN_RANGE(0, 25) {
  return x / 10;
}

int verify_mul_ok(int x) RETURN_RANGE(0, 10) {
  if (x >= 0 && x <= 5)
    return x * 2;
  return 0;
}

int verify_widen_uchar_ok(unsigned char c) RETURN_RANGE(0, 255) {
  return c;
}

int verify_widen_call_uchar_ok(void) RETURN_RANGE(0, 255) {
  return unknown_uchar();
}

unsigned char verify_full_domain_ok(void) RETURN_RANGE(0, 255) {
  return unknown_uchar();
}

int verify_cmp_ok(int x, int y) RETURN_RANGE(0, 1) {
  return x < y;
}

int verify_lnot_ok(int x) RETURN_RANGE(0, 1) {
  return !x;
}

int verify_compound_assign_ok(void) RETURN_RANGE(1, 6) {
  int r = helper_0_5();
  r += 1;
  return r;
}

int verify_inc_ok(void) RETURN_RANGE(1, 6) {
  int r = helper_0_5();
  ++r;
  return r;
}

// Statement expressions.
int verify_stmt_expr_ok(int x) RETURN_RANGE(1, 8) {
  return ({
    int y = x & 7;
    y + 1;
  });
}

// Loops.
int verify_loop_break_ok(int n) RETURN_RANGE(-1, 0) {
  int ret = 0;
  for (int i = 0; i < n; ++i) {
    if (unknown_fn()) {
      ret = -1;
      break;
    }
  }
  return ret;
}

int verify_loop_bounded_assign_ok(int n) RETURN_RANGE(0, 5) {
  int ret = 0;
  for (int i = 0; i < n; ++i)
    ret = helper_0_5();
  return ret;
}

int verify_loop_unbounded_inc(int n) RETURN_RANGE(0, 10) {
  int ret = 0;
  for (int i = 0; i < n; ++i)
    ret += 1;
  return ret; // warn-warning {{cannot verify that return value is within declared 'return_range' [0, 10]}}
}

// Escaped local variable & global variable must not be trusted.
void mutate(int *p);
int verify_escaped_local(void) RETURN_RANGE(0, 10) {
  int x = 5;
  mutate(&x);
  return x; // warn-warning {{cannot verify that return value is within declared 'return_range' [0, 10]}}
}

void read_only(const int *p);
int verify_const_ptr_ok(void) RETURN_RANGE(0, 10) {
  int x = 5;
  read_only(&x);
  return x;
}

int global_var;
int verify_global_untrusted(void) RETURN_RANGE(0, 10) {
  if (global_var >= 0 && global_var <= 10)
    return global_var; // warn-warning {{cannot verify that return value is within declared 'return_range' [0, 10]}}
  return 0;
}

// Dead / noreturn paths must not trigger false positives.
int verify_infeasible_ok(int x) RETURN_RANGE(0, 10) {
  if (x < 0) {
    if (x >= 0)
      return 999;
    my_abort();
  }
  if (x <= 10)
    return x;
  return 10;
}

// Inline helper expansion.
static inline int clamp_to_5(int x) {
  if (x < 0)
    return 0;
  return x > 5 ? 5 : x;
}

int verify_inline_helper_ok(int x) RETURN_RANGE(0, 5) {
  return clamp_to_5(x);
}

// Goto cleanup pattern.
int verify_goto_ok(int c) RETURN_RANGE(-4095, 0) {
  int ret = 0;
  if (c) {
    ret = -12;
    goto out;
  }
  ret = helper_neg();
out:
  return ret;
}

// Pragma suppression on a single return statement.
int verify_pragma_suppress(int x) RETURN_RANGE(0, 10) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-range"
  return x;
#pragma clang diagnostic pop
}

// 64-bit unsigned and signed bounds in body verification.
unsigned long long verify_u64_ok(unsigned long long x)
    RETURN_RANGE(18446744073709551610ULL, 18446744073709551615ULL) {
  if (x >= 18446744073709551610ULL)
    return x;
  return 18446744073709551615ULL;
}

unsigned long long verify_u64_bad(void)
    RETURN_RANGE(18446744073709551610ULL, 18446744073709551615ULL) {
  return 18446744073709551609ULL; // warn-warning {{returning value 18446744073709551609 outside declared 'return_range' [18446744073709551610, 18446744073709551615]}}
}

long long verify_s64_bad(void)
    RETURN_RANGE((-9223372036854775807LL - 1), -1) {
  return 0; // warn-warning {{returning value 0 outside declared 'return_range' [-9223372036854775808, -1]}}
}

// no_thread_safety_analysis does not suppress -Wreturn-range.
int verify_no_tsa_still_warns(void)
    __attribute__((no_thread_safety_analysis)) RETURN_RANGE(0, 10) {
  return 42; // warn-warning {{returning value 42 outside declared 'return_range' [0, 10]}}
}

// Compound assignment expression value used directly in return.
int verify_compound_assign_expr_ok(void) RETURN_RANGE(1, 6) {
  int r = helper_0_5();
  return (r += 1);
}

// Function pointer typedef with return_range.
typedef int (*fp_t)(void);
fp_t fp_typedef_ok RETURN_RANGE(0, 5);
int verify_fp_typedef_ok(void) RETURN_RANGE(0, 5) { return fp_typedef_ok(); }
