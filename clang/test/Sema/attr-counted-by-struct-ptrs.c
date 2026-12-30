// RUN: %clang_cc1 -fsyntax-only -Wpointer-arith -verify=expected,immediate %s
// RUN: %clang_cc1 -fsyntax-only -Wpointer-arith -fexperimental-late-parse-attributes %s -verify=expected,late

#define __counted_by(f)  __attribute__((counted_by(f)))

struct size_unknown;
struct size_known {
  int field;
};

typedef void(*fn_ptr_ty)(void);

//==============================================================================
// __counted_by on struct member pointer in decl attribute position
//==============================================================================

struct on_member_pointer_complete_ty {
  int count;
  struct size_known * buf __counted_by(count);
};

struct on_member_pointer_incomplete_ty {
  int count;
  struct size_unknown * buf __counted_by(count); // ok
};

struct on_member_pointer_const_incomplete_ty {
  int count;
  const struct size_unknown * buf __counted_by(count); // ok
};

struct on_member_pointer_void_ty {
  int count;
  // expected-warning@+2{{'counted_by' on a pointer to void is a GNU extension, treated as 'sized_by'}}
  // expected-note@+1{{use '__sized_by' to suppress this warning}}
  void* buf __counted_by(count);
};

struct on_member_pointer_fn_ptr_ty {
  int count;
  // buffer of `count` function pointers is allowed
  void (**fn_ptr)(void) __counted_by(count);
};

struct on_member_pointer_fn_ptr_ty_ptr_ty {
  int count;
  // buffer of `count` function pointers is allowed
  fn_ptr_ty* fn_ptr __counted_by(count);
};

struct on_member_pointer_fn_ty {
  int count;
  // buffer of `count` functions is not allowed
  // expected-error@+1{{'counted_by' cannot be applied to a pointer with pointee of unknown size because 'void (void)' is a function type}}
  void (*fn_ptr)(void) __counted_by(count);
};

struct on_member_pointer_fn_ptr_ty_ty {
  int count;
  // buffer of `count` functions is not allowed
  // expected-error@+1{{'counted_by' cannot be applied to a pointer with pointee of unknown size because 'void (void)' is a function type}}
  fn_ptr_ty fn_ptr __counted_by(count);
};

struct has_unannotated_vla {
  int count;
  int buffer[];
};

struct on_member_pointer_struct_with_vla {
  int count;
  // expected-error@+1{{'counted_by' cannot be applied to a pointer with pointee of unknown size because 'struct has_unannotated_vla' is a struct type with a flexible array member}}
  struct has_unannotated_vla* objects __counted_by(count);
};

struct has_annotated_vla {
  int count;
  int buffer[] __counted_by(count);
};

// Currently prevented because computing the size of `objects` at runtime would
// require an O(N) walk of `objects` to take into account the length of the VLA
// in each struct instance.
struct on_member_pointer_struct_with_annotated_vla {
  int count;
  // expected-error@+1{{'counted_by' cannot be applied to a pointer with pointee of unknown size because 'struct has_annotated_vla' is a struct type with a flexible array member}}
  struct has_annotated_vla* objects __counted_by(count);
};

struct on_pointer_anon_buf {
  int count;
  struct {
    struct size_known *buf __counted_by(count);
  };
};

struct on_pointer_anon_count {
  struct {
    int count;
  };
  struct size_known *buf __counted_by(count);
};

//==============================================================================
// __counted_by on struct member pointer in type attribute position
//==============================================================================
// TODO: Correctly parse counted_by as a type attribute. Currently it is parsed
// as a declaration attribute

struct on_member_pointer_complete_ty_ty_pos {
  int count;
  struct size_known *__counted_by(count) buf;
};

struct on_member_pointer_incomplete_ty_ty_pos {
  int count;
  struct size_unknown * __counted_by(count) buf; // ok
};

struct on_member_pointer_const_incomplete_ty_ty_pos {
  int count;
  const struct size_unknown * __counted_by(count) buf; // ok
};

struct on_member_pointer_void_ty_ty_pos {
  int count;
  // expected-warning@+2{{'counted_by' on a pointer to void is a GNU extension, treated as 'sized_by'}}
  // expected-note@+1{{use '__sized_by' to suppress this warning}}
  void *__counted_by(count) buf;
};

// -

struct on_member_pointer_fn_ptr_ty_pos {
  int count;
  // buffer of `count` function pointers is allowed
  void (** __counted_by(count) fn_ptr)(void);
};

struct on_member_pointer_fn_ptr_ty_ptr_ty_pos {
  int count;
  // buffer of `count` function pointers is allowed
  fn_ptr_ty* __counted_by(count) fn_ptr;
};

struct on_member_pointer_fn_ty_ty_pos {
  int count;
  // buffer of `count` functions is not allowed
  // expected-error@+1{{'counted_by' cannot be applied to a pointer with pointee of unknown size because 'void (void)' is a function type}}
  void (* __counted_by(count) fn_ptr)(void);
};

struct on_member_pointer_fn_ptr_ty_ty_pos {
  int count;
  // buffer of `count` functions is not allowed
  // expected-error@+1{{'counted_by' cannot be applied to a pointer with pointee of unknown size because 'void (void)' is a function type}}
  fn_ptr_ty __counted_by(count) fn_ptr;
};

// Forbidden: the pointee is a function type. With
// -fexperimental-late-parse-attributes it's still treated as a declaration
// attribute on the outermost pointer until late parsing handles type
// attributes.
// FIXME: See https://github.com/llvm/llvm-project/issues/166411.
struct on_member_pointer_fn_ptr_ty_ty_pos_inner {
  int count;
  // immediate-error@+1{{'counted_by' cannot be applied to a pointer with pointee of unknown size because 'void (void)' is a function type}}
  void (* __counted_by(count) * fn_ptr)(void);
};

struct on_member_pointer_struct_with_vla_ty_pos {
  int count;
  // expected-error@+1{{'counted_by' cannot be applied to a pointer with pointee of unknown size because 'struct has_unannotated_vla' is a struct type with a flexible array member}}
  struct has_unannotated_vla *__counted_by(count) objects;
};

// Currently prevented because computing the size of `objects` at runtime would
// require an O(N) walk of `objects` to take into account the length of the VLA
// in each struct instance.
struct on_member_pointer_struct_with_annotated_vla_ty_pos {
  int count;
  // expected-error@+1{{counted_by' cannot be applied to a pointer with pointee of unknown size because 'struct has_annotated_vla' is a struct type with a flexible array member}}
  struct has_annotated_vla* __counted_by(count) objects;
};

struct on_nested_pointer_inner {
  // Nested bounds attributes are not allowed. With
  // -fexperimental-late-parse-attributes it's still treated as a declaration
  // attribute on the outermost pointer until late parsing handles type
  // attributes.
  // FIXME: See https://github.com/llvm/llvm-project/issues/166411.
  int count;
  // immediate-error@+1{{'counted_by' attribute on nested pointer type is not allowed}}
  struct size_known *__counted_by(count) *buf;
};

typedef int *int_ptr;

// Only an attribute before the type specifier moves to the top-level pointer.
struct on_pointer_decl_spec_pos {
  int count;
  __counted_by(count) struct size_known *buf;
  const __counted_by(count) struct size_known *buf2;
  int_ptr __counted_by(count) alias;
  __counted_by(count) unsigned int *before;
  // Late parsing still treats these as declaration attributes (#166411).
  // immediate-error@+1{{'counted_by' only applies to pointers or C99 flexible array members}}
  struct size_known __counted_by(count) *buf3;
  // immediate-error@+1{{'counted_by' only applies to pointers or C99 flexible array members}}
  int __counted_by(count) *p, *r;
  // immediate-error@+1{{'counted_by' only applies to pointers or C99 flexible array members}}
  unsigned __counted_by(count) *q;
  // immediate-error@+1{{'counted_by' only applies to pointers or C99 flexible array members}}
  unsigned __counted_by(count) int *between;
  // immediate-error@+1{{'counted_by' attribute on nested pointer type is not allowed}}
  int_ptr __counted_by(count) *nested;
  __counted_by(count) struct size_known *(buf4);
  // For a flexible array member this remains a declaration attribute.
  int __counted_by(count) data[];
};

// The attribute only applies to fields.
// expected-error@+1{{'counted_by' attribute only applies to non-static data members}}
__counted_by(10) struct size_known *on_decl_spec_pos_fn(void);

// The record and the count are checked before the field's type is built.
union on_pointer_in_union {
  int count;
  // expected-error@+1{{'counted_by' cannot be applied to a union member}}
  struct size_known *__counted_by(count) volatile buf;
};

struct on_pointer_non_int_count {
  double count;
  // expected-error@+1{{'counted_by' requires a non-boolean integer type argument}}
  struct size_known *__counted_by(count) buf;
};

struct on_nested_pointer_outer {
  int count;
  struct size_known **__counted_by(count) buf;
};

// An attribute written on a pointer is checked against how deeply that pointer
// is nested in the declared type. An array counts as a level of nesting, just
// like a pointer does.
struct on_pointers_to_arrays {
  int count;
  // On the outermost pointer, to an array of known size.
  int (*__counted_by(count) ok)[4];
  // The same, with the attribute after the declarator, where it applies to the
  // whole declared type, which is the pointer.
  int (*ok_trailing)[4] __counted_by(count);
  // On the outermost pointer, parenthesized.
  int (*__counted_by(count) ok_paren);
  // On the outermost pointer, to an array of unknown size.
  // expected-error@+1{{'counted_by' cannot be applied to a pointer with pointee of unknown size because 'int[]' is an incomplete type}}
  int (*__counted_by(count) incomplete)[];
  // The same, with the attribute after the declarator, where it applies to the
  // whole declared type, which is the pointer.
  // expected-error@+1{{'counted_by' cannot be applied to a pointer with pointee of unknown size because 'int[]' is an incomplete type}}
  int (*incomplete_trailing)[] __counted_by(count);
  // On a pointer inside the array a pointer points to. With
  // -fexperimental-late-parse-attributes it's still treated as a declaration
  // attribute on the outermost pointer until late parsing handles type
  // attributes.
  // FIXME: See https://github.com/llvm/llvm-project/issues/166411.
  // immediate-error@+1{{'counted_by' attribute on nested pointer type is not allowed}}
  int *__counted_by(count) (*nested)[4];
  // On the array a pointer points to: an attribute right after `(` applies to
  // the type inside the parentheses. Same as above in late-parse mode.
  // immediate-error@+1{{'counted_by' attribute on nested pointer type is not allowed}}
  int (__counted_by(count) *nested_array)[4];
  // The same, on an incomplete array, the only array that can be counted. In
  // late-parse mode it's applied to the pointer instead, whose pointee is
  // incomplete.
  // immediate-error@+2{{'counted_by' attribute on nested pointer type is not allowed}}
  // late-error@+1{{'counted_by' cannot be applied to a pointer with pointee of unknown size because 'int[]' is an incomplete type}}
  int (__counted_by(count) *nested_incomplete_array)[];
  // On the return type of a function pointer, in an array a pointer points to.
  // immediate-error@+1{{'counted_by' attribute on a function return type is not yet supported}}
  int *__counted_by(count) (*(*(*fn_ptr_return)[4])(void))(void);
};

struct on_pointer_anon_buf_ty_pos {
  int count;
  struct {
    struct size_known * __counted_by(count) buf;
  };
};

struct on_pointer_anon_count_ty_pos {
  struct {
    int count;
  };
  struct size_known *__counted_by(count) buf;
};

//==============================================================================
// __counted_by on struct non-pointer members
//==============================================================================

struct on_pod_ty {
  int count;
  // expected-error@+1{{'counted_by' only applies to pointers or C99 flexible array members}}
  int wrong_ty __counted_by(count);
};

struct on_void_ty {
  int count;
  // expected-error@+2{{'counted_by' only applies to pointers or C99 flexible array members}}
  // expected-error@+1{{field has incomplete type 'void'}}
  void wrong_ty __counted_by(count);
};
