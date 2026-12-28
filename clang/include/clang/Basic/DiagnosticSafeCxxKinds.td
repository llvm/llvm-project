//==--- DiagnosticSafeCxxKinds.td - Safe C++ diagnostics ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

let Component = "Parse" in {
let CategoryName = "Parse Issue" in {
def err_safe_specifier_before_exception_spec : Error<
  "'safe' must follow the exception specification">;
def err_lifetime_param_expected : Error<
  "expected a lifetime parameter name">;
def err_lifetime_param_duplicate : Error<
  "lifetime parameter '%0' declared more than once">;
def err_lifetime_param_reserved : Error<
  "'%0' cannot be the name of a lifetime parameter">;
def err_lifetime_constraint_unknown : Error<
  "'%0' is not a lifetime parameter of this list">;
def err_lifetime_param_default : Error<
  "only a lifetime parameter of a class can have a default, which must be "
  "'static'">;
def err_lifetime_type_constraint_not_param : Error<
  "outlives-constraint on %0, which is not a template type parameter">;
def err_lifetime_type_constraint_pack : Error<
  "%select{template parameter pack %1 needs '...' in an outlives-constraint|"
  "'...' follows %1, which is not a template parameter pack}0">;
def err_lifetime_arg_expected : Error<
  "expected a lifetime name after '/'">;
def err_lifetime_params_not_function : Error<
  "a lifetime-parameter-list must be followed by a function parameter list">;
} // end of Parse Issue category.

def err_safecxx_trivial_out_of_class : Error<
  "'= trivial' must be on the declaration in the class, not on a later "
  "definition">;
def err_safecxx_choice_unnamed : Error<"a choice type must have a name">;
def err_safecxx_match_expected_pattern : Error<"expected a pattern">;
def err_safecxx_match_expected_fat_arrow : Error<
  "expected '=>' after a match pattern">;
def err_safecxx_match_jump_outside_function : Error<
  "a match arm can be '%0' only inside a function">;
def err_safecxx_match_block_outside_function : Error<
  "a match arm can be a block only inside a function">;
def err_safecxx_unwrap_outside_function : Error<
  "'%0?' can be used only inside a function">;
def err_safecxx_unwrap_dependent : Error<
  "the operand of '%0?' must not have a dependent type">;
def err_safecxx_unwrap_operand : Error<
  "the operand of '%0?' has type %1, which is not a choice with a "
  "[[safety::unwrap]] alternative">;
def err_safecxx_match_value_parens : Error<
  "a pattern that is not a literal must be parenthesized">;
} // end of Parse component.

let Component = "Sema" in {
def err_safe_specifier_mismatch : Error<
  "%0 is declared %select{without|with}1 'safe' in a previous declaration">;
def err_safe_context_unsafe_operation : Error<
  "%select{dereferencing a pointer|using a legacy reference|"
  "pointer arithmetic|pointer difference|relational comparison of pointers|"
  "accessing a union member|"
  "naming a mutable variable with static or thread storage duration|"
  "naming a mutable member of a const object|inline assembly|"
  "a delete-expression|throwing an exception|a try block|"
  "naming an alternative of a choice object, which reads its payload "
  "unchecked,|"
  "a construct that the borrow checker does not follow yet|"
  "calling a literal operator that takes a pointer by name, rather than "
  "through a literal,|an explicit destructor call|"
  "replacing an object that may be the base of another, of a class that has "
  "virtual functions and is not 'final',|"
  "naming, other than to call it, a member function whose signature uses the "
  "lifetimes of its class, which a function pointer does not keep track of,|"
  "resuming the coroutine that 'await_suspend' returns a handle to, which may "
  "have been destroyed,|"
  "using the 'this' that a lambda captured, which may outlive the object it "
  "points to,|"
  "a cast that gives a value a type it may not be valid for|"
  "a cast that removes 'const'|"
  "an atomic operation through a pointer|"
  "reading an argument passed through '...'|"
  "subscripting an array whose length isn't part of its type|"
  "declaring a variable-length array|"
  "an assumption that nothing checks|"
  "a 'musttail' call, which ends the lifetimes of local variables before it,|"
  "borrowing a member of a packed class, which may not be aligned for its "
  "type,|"
  "using 'this' in a default member initializer of an object that no "
  "constructor of its class checks|"
  "calling a function that is not 'safe'}0 "
  "is unsafe in a safe context">;
def err_safe_context_unsafe_call : Error<
  "calling %select{|constructor |destructor |allocation function }0%1, "
  "which is not 'safe', is unsafe in a safe context">;
def err_safe_context_unsafe_destroy : Error<
  "destroying %0 is unsafe in a safe context, because it "
  "%select{calls|may call an override of}1 %2, which is not "
  "%select{|declared }1'safe'">;
def err_safe_context_destroying_call : Error<
  "calling %0 is unsafe in a safe context, because it may destroy an object "
  "and so call %select{|an override of }1%2, which is not "
  "%select{|declared }1'safe'">;
def err_safe_context_copies_owner : Error<
  "%select{copying|assigning with the implicit assignment operator of}0 %1 is "
  "unsafe in a safe context, because it copies the bytes of an object of class "
  "%2, whose destructor would then run for both objects">;
def note_safe_context_copies_owner : Note<
  "%1 has a destructor and an implicit copy %select{constructor|assignment "
  "operator}0; declare %select{a copy constructor|an assignment operator}0 that "
  "makes a second object, or use 'rel' to relocate the object">;
def err_safe_context_static_variable : Error<
  "naming %0 is unsafe in a safe context: %select{"
  "its initializer isn't a constant expression, so it could be used before it "
  "is initialized|"
  "it has no initializer in this translation unit so far, so it could be used "
  "before it is initialized|"
  "its type %2 isn't 'sync', and every thread can use it|"
  "it is destroyed when the program exits, and could be used after that|"
  "it is destroyed when its thread ends, and could be used after that}1">;
def note_safe_context_static_fix : Note<
  "%select{"
  "make it a static variable of a function or a 'std2::lazy_lock', which are "
  "initialized when they are first used|"
  "declare it 'constinit' if its initializer is a constant expression|"
  "put the value in a 'std2::mutex' or 'std2::atomic'%select{|, or declare the "
  "class '[[unsafe::sync]]' if several threads can use it at once}1|"
  "a const variable declared where the safety feature is on isn't destroyed|"
  "put the value in a 'std2::local_key'}0">;
def note_safe_context_unsafe_element : Note<
  "qualify the element type 'unsafe' to take responsibility for destroying "
  "%0">;
def note_safe_context_unsafe_block : Note<
  "%select{wrap the statement in an 'unsafe' block|"
  "put 'unsafe' before the match arm's expression}0">;
def note_unsafe_callee_declared : Note<
  "%0 is declared here without 'safe'"
  "%select{|; its definition performs only safe operations, so it can be "
  "declared 'safe'}1">;
def note_unsafe_lambda_declared : Note<
  "the lambda is declared here without 'safe'">;
def warn_unused_unsafe : Warning<
  "unnecessary 'unsafe' %select{block|condition|mem-initializer|match arm}0: "
  "it contains no unsafe operation">,
  InGroup<UnusedUnsafe>;
def warn_unused_lifetime_param : Warning<
  "lifetime parameter '%0' of the function isn't used">,
  InGroup<UnusedLifetime>;
def err_borrow_invalid_pointee : Error<
  "%select{cannot form|'%1' declared as}0 a borrow of "
  "%select{reference|void|function}2 type %3">;
def err_borrow_operand_not_lvalue : Error<
  "cannot borrow %select{an expression|a bit-field}0 of type %1">;
def err_throw_or_catch_borrow : Error<
  "cannot %select{throw|catch}0 an exception of borrow type %1">;
def err_borrow_uninitialized : Error<
  "%select{variable|member|new expression|array element|temporary}0 of "
  "borrow type %1 must be initialized">;
def err_lifetime_undeclared : Error<"use of undeclared lifetime '%0'">;
def warn_safecxx_not_rust_portable : Warning<
  "%select{a base class|a virtual function|an overloaded function|"
  "a default argument|an implicit converting constructor|"
  "an implicit conversion operator|a throw expression|a try statement|"
  "a C++ reference in a function signature|"
  "a template whose type parameters have no interface constraints|"
  "a goto statement|a friend declaration|a 'mutable' member|"
  "a mutable global variable|a mutable static local variable|"
  "a user-defined relocation|a union|a variadic template}0 has no Rust "
  "equivalent; %select{use an interface and composition|"
  "use an interface|give each overload its own name|"
  "use separate functions or an options struct|make it 'explicit'|"
  "make it 'explicit'|return 'std2::expected' or panic|"
  "handle 'std2::expected' results instead|"
  "use a borrow ('T^' or 'const T^')|"
  "constrain them with 'requires impl<T, I>'|"
  "use a loop with 'break' or 'continue'|use access within a namespace|"
  "use 'std2::cell' or 'std2::ref_cell'|"
  "pass the state in, or use 'std2::mutex' or 'std2::atomic'|"
  "pass the state in, or use 'std2::mutex' or 'std2::atomic'|"
  "use the default bitwise relocation|use a 'choice'|"
  "use a tuple or fixed arities}0">,
  InGroup<SafeCxxRustPortability>, DefaultIgnore;
def err_class_member_lifetime_missing : Error<
  "%select{member|alternative}0 %1 of type %2 holds a lifetime that is not "
  "named; give the class a lifetime parameter and name it in the type "
  "(for example 'int^/a'), or use '/static'">;
def note_lifetime_introduce_named : Note<
  "consider introducing a named lifetime parameter '%0'">;
def err_class_lifetime_unused : Error<
  "lifetime parameter '%0' of %1 is not used by any non-static data member">;
def err_safecxx_string_constant_invalid_utf : Error<
  "string literal converted to %0 is not well-formed "
  "%select{UTF-8|UTF-16|UTF-32}1; use an array of 'unsigned char' for "
  "arbitrary bytes">;
def err_safecxx_uninitialized_use : Error<
  "cannot use %select{uninitialized|potentially uninitialized|"
  "partially initialized}0 object '%1' of type %2">;
def note_safecxx_uninitialized_declared : Note<
  "'%0' declared here%select{|; initialize it in its declaration}1">;
def err_safecxx_use_after_move : Error<
  "cannot use '%0' of type %1 after %select{it was|it may have been|part of "
  "it was}2 %select{relocated|dropped|relocated or dropped}3">;
def note_safecxx_moved_here : Note<
  "'%0' %select{relocated|dropped}1 here">;
def err_safecxx_ctor_member_uninitialized : Error<
  "constructor %select{does not initialize|may not initialize|does not fully "
  "initialize}0 %select{member|base class}1 %2">;
def err_safecxx_missing_return : Error<
  "%select{safe function %1|safe lambda}0 can reach its end without returning "
  "a value">;
def err_safecxx_coroutine_falls_off : Error<
  "%select{coroutine %1|coroutine lambda}0 can reach its end without "
  "'co_return', which is undefined because its promise type %2 has no "
  "'return_void'">;
def err_safecxx_coroutine_object : Error<
  "a safe coroutine can't be %select{a member function that uses 'this'|a "
  "lambda with captures}0, because the coroutine may run after the object it "
  "is called on is gone; %select{declare an explicit 'self' parameter|pass the "
  "captured values as parameters}0">;
def err_safecxx_coroutine_parameter : Error<
  "the coroutine keeps parameter %0 until it is destroyed, but %1 doesn't "
  "outlive a lifetime of the type it returns, %2">;
def note_safecxx_destroyed_at_suspension : Note<
  "the coroutine is suspended here, and its variables end if it is destroyed "
  "instead of resumed">;
def note_safecxx_switch_not_exhaustive : Note<
  "this switch has a case for every enumerator, but an enumeration can hold "
  "other values; add a 'default'">;
def err_safecxx_noreturn_returns : Error<
  "%select{safe function %1|safe lambda}0 is declared 'noreturn' but can "
  "return">;
def err_safecxx_override_not_noreturn : Error<
  "%0 overrides a safe function declared 'noreturn', so it must be declared "
  "'noreturn' too">;
def err_safecxx_override_not_safe : Error<
  "%0 overrides a safe function, so it must be declared 'safe' too">;
def err_safecxx_override_lifetimes : Error<
  "%0 needs %1 to %select{outlive %3|be '/static'}2, which the function that "
  "it overrides does not promise">;
def err_safecxx_override_destructor_unsafe : Error<
  "the destructor of %0 overrides a safe destructor, but it calls %1, which "
  "is not 'safe'">;
def note_safecxx_declare_override_safe : Note<"declare it 'safe'">;
def err_safecxx_noreturn_after_definition : Error<
  "safe function %0 must be declared 'noreturn' before it is defined">;
def err_safecxx_this_before_init : Error<
  "cannot use 'this' before every member is initialized">;
def note_safecxx_member_not_initialized : Note<
  "%select{member|base class}0 %1 is %select{not initialized|not initialized "
  "on every path|only partly initialized}2 there">;
def err_safecxx_default_init_uninitialized : Error<
  "%select{default-initializing %0|the inherited constructor of %0}3 leaves "
  "%select{member|base class}1 %2 without a value%select{; value-initialize it "
  "with '%4'|}3">;
def note_safecxx_member_declared : Note<
  "%select{member|base class}0 %1 declared here; %select{give it a default "
  "member initializer or initialize it in the constructor|initialize it in "
  "the constructor's member initializer list}0">;
def err_safecxx_borrow_conflict : Error<
  "cannot %select{read|write to|relocate|borrow|mutably borrow|"
  "take a mutable address of|drop}0 %select{'%2'|a temporary}1 while it is "
  "%select{mutably borrowed|borrowed}3">;
def err_safecxx_change_through_shared_borrow : Error<
  "cannot %select{read|write to|relocate|borrow|mutably borrow|"
  "take a mutable address of|drop}0 %select{'%2'|a temporary}1: it is "
  "reached through a shared borrow">;
def err_safecxx_borrow_out_of_scope : Error<
  "%select{'%1'|a temporary}0 goes out of scope while it is still borrowed">;
def err_safecxx_thread_local_borrow : Error<
  "%select{'%1' is thread_local|a temporary has thread storage duration}0, so "
  "a borrow of it must end before the %select{function returns|"
  "initialization is complete}2">;
def note_safecxx_thread_local_borrow : Note<
  "the borrow could reach another thread and be used after this thread has "
  "ended and destroyed %select{'%1'|the temporary}0">;
def err_safecxx_lifetime_too_short : Error<
  "lifetime may not live long enough: %0 must outlive %1">;
def note_safecxx_declare_outlives : Note<
  "declare it with the outlives-constraint '%0 : %1' in the function's "
  "lifetime parameters">;
def note_safecxx_loan_used : Note<
  "%select{borrow later used here|borrow later used here, through '%1'|"
  "borrow later returned here}0">;
def note_safecxx_loan_created : Note<
  "%select{mutable|shared}0 borrow of %select{'%2'|a temporary}1 created here">;
def note_safecxx_reference_capture : Note<
  "a safe lambda holds a shared borrow of %0, which it captures by reference; "
  "to change %0, capture a mutable borrow, as in '[p = ^%1]', and declare the "
  "lambda 'mutable'">;
def err_safecxx_mutable_binding : Error<
  "binding a mutable reference of type %0 to an lvalue requires 'mut' or "
  "'&'">;
def err_safecxx_mutable_object : Error<
  "calling non-const member function %0 requires the object in the mutable "
  "context; write 'mut' before the expression">;
def note_safecxx_mutable_object : Note<
  "without 'mut', only const member functions can be called on this object">;
def err_safecxx_not_owned_place : Error<
  "%select{rel|drp}0 operand does not refer to an owned place">;
def note_safecxx_owned_place : Note<
  "an owned place is a local variable or parameter, or a subobject of one; "
  "%select{"
  "the place involves a dereference of %1|"
  "the place involves a subscript of %1|"
  "%1 is not a local variable|"
  "%1 is a reference|"
  "%1 is captured from an enclosing function|"
  "the operand does not name a variable or a subobject of one|"
  "the place is a member of union %1|"
  "%1 is a structured binding|"
  "the place involves a call returning %1|"
  "%1 is a virtual base class, which classes derived from its class share}0">;
def err_safecxx_rel_user_destructor : Error<
  "cannot %select{relocate|drop}0 a subobject of %1, which has a "
  "user-provided destructor">;
def err_safecxx_implicit_copy : Error<
  "implicit copy from an lvalue of type %0 is not allowed; write 'cpy' to "
  "copy it or 'rel' to relocate it">;
def err_safecxx_operator_rel_decl : Error<
  "'operator rel' must be a non-static member function taking one parameter "
  "of its class type by value">;
def err_safecxx_rel_pinned : Error<
  "cannot relocate an object of type %0, which is pinned">;
def note_safecxx_pinned : Note<
  "%select{its relocation constructor is deleted here|"
  "member %1 has pinned type %2|base class %2 is pinned|"
  "member %1 has type %2, a class defined without the safety feature that "
  "is not trivially copyable; qualify the member 'unsafe' if its bytes can "
  "be relocated}0">;
def err_safecxx_rel_legacy : Error<
  "cannot relocate an object of type %0: the class is defined without the "
  "safety feature and is not trivially copyable, so it may point into "
  "itself; move it with 'std::move', or qualify the object 'unsafe' if its "
  "bytes can be relocated">;
def err_safecxx_rel_builtin_pointer : Error<
  "first argument to '%select{__rel_read|__rel_write}0' must be a pointer to "
  "%select{an|a non-const}0 object type that is not an array (have %1)">;
def err_safecxx_rel_builtin_user : Error<
  "'%select{__rel_read|__rel_write}0' cannot relocate an object of type %1: "
  "relocating it runs a user-defined relocation constructor, and the builtin "
  "copies bytes">;
def err_safecxx_slice_pointer_arg : Error<
  "first argument to '__slice_pointer' must be a pointer to an object type "
  "that is not an array or slice (have %0)">;
def err_safecxx_slice_property : Error<
  "'~%select{length|as_pointer}0' must be applied to an array or slice, not "
  "%1">;
def err_safecxx_slice_pointer_cast : Error<
  "cannot convert between %select{slice|'dyn'}2 pointer type %0 and %1">;
def err_safecxx_unsafe_subscript_tag : Error<
  "unsafe subscript of class type %0 requires 'std2::no_runtime_check' to be "
  "defined">;
def err_safecxx_impl_not_interface : Error<"%0 is not an interface">;
def err_safecxx_expansion_statement : Error<
  "expansion statements are not supported yet where the safety feature is "
  "on: their bodies are not checked">;
def err_safecxx_interface_template : Error<
  "an interface template cannot be specialized or instantiated explicitly">;
def err_safecxx_interface_member : Error<
  "an interface can only declare associated types and member functions">;
def err_safecxx_interface_base : Error<
  "an interface cannot have base classes">;
def err_safecxx_impl_missing_associated_type : Error<
  "%1 does not declare associated type '%0'">;
def err_safecxx_impl_missing_method : Error<
  "%1 does not implement '%0'">;
def err_safecxx_impl_missing_override : Error<
  "'%0' implements '%1' and must be marked 'override'">;
def err_safecxx_impl_not_noreturn : Error<
  "'%0' implements '%1', which is declared 'noreturn', so it must be declared "
  "'noreturn' too">;
def err_safecxx_impl_not_safe : Error<
  "'%0' implements '%1', which is declared 'safe', so it must be declared "
  "'safe' too">;
def err_safecxx_impl_lifetimes : Error<
  "'%0' needs %1 to %select{outlive %3|be '/static'}2, which '%4' does not "
  "promise">;
def err_safecxx_impl_overrides_nothing : Error<
  "'%0' is marked 'override' but does not implement a method of interface "
  "%1">;
def note_safecxx_interface_declared_here : Note<"interface %0 declared here">;
def note_safecxx_interface_member_here : Note<"'%0' declared here">;
def err_safecxx_dyn_interface : Error<
  "interface %0 can't be used with 'dyn': %select{"
  "it has the associated type|"
  "it can't be called without knowing the type, since it is static:|"
  "it can't be called without knowing the type, since it is a template:|"
  "it doesn't take 'self' by borrow:|"
  "it uses 'self_type' apart from 'self':|"
  "its return type is deduced:|"
  "it is variadic:|"
  "a 'dyn' type doesn't keep the lifetimes of its argument}1 %2">;
def err_safecxx_dyn_incomplete : Error<
  "the size of %0 isn't known when compiling; use it behind a borrow or a "
  "pointer">;
def err_safecxx_asm_fat_pointer : Error<
  "%0 is two words and cannot be the operand of asm constraint '%1'; pass its "
  "address and its length or method table separately">;
def err_safecxx_capture_unsized_reference : Error<
  "%select{a block|a captured region}2 cannot capture %0 of type %1; "
  "use a pointer or a borrow">;
def err_safecxx_dyn_pointer_arg : Error<
  "argument to '%0' must be a pointer to a 'dyn' type (have %1)">;
def err_safecxx_dyn_marker : Error<
  "only 'send' and 'sync' can follow '+' in a 'dyn' type, not %0">;
def err_safecxx_not_implemented : Error<
  "%0 does not implement interface %1">;
def err_safecxx_std2_interface_missing : Error<
  "range-based for over %0 needs interface 'std2::%1', which is not declared">;
def err_safecxx_for_range_no_unwrap : Error<
  "range-based for over %0: the iterator's 'next' returns %1, which is not a "
  "choice type with a [[safety::unwrap]] alternative that has a payload">;
def err_safecxx_special_noexcept : Error<
  "%select{a relocation constructor|a trivial destructor}0 cannot be "
  "potentially throwing">;
def err_safecxx_choice_member : Error<
  "a choice type cannot have %select{a non-static data member|a "
  "user-declared constructor|a virtual function|a base class}0">;
def err_safecxx_choice_default_payload : Error<
  "a 'default' choice alternative cannot have a payload">;
def err_safecxx_choice_multiple_default : Error<
  "choice %0 has more than one 'default' alternative">;
def note_safecxx_choice_default : Note<
  "'default' alternative %0 is here">;
def err_safecxx_choice_payload_type : Error<
  "choice alternative %0 cannot have a payload of %select{void|function|"
  "variably modified}1 type %2">;
def err_safecxx_choice_payload_incomplete : Error<
  "choice alternative %0 has incomplete payload type %1">;
def err_safecxx_choice_payload_abstract : Error<
  "choice alternative %0 has abstract payload type %1">;
def err_safecxx_tuple_element_type : Error<
  "tuple element %0 cannot have %select{void|function}1 type %2">;
def err_safecxx_tuple_void_operand : Error<
  "a comma in parentheses makes a tuple, and a tuple element cannot have void "
  "type %0">;
def note_safecxx_tuple_comma_operator : Note<
  "for the comma operator, remove the parentheses or write the first operand "
  "as a statement of its own">;
def err_safecxx_tuple_element_incomplete : Error<
  "tuple element %0 has incomplete type %1">;
def err_safecxx_tuple_element_abstract : Error<
  "tuple element %0 has abstract type %1">;
def err_safecxx_unknown_type_trait : Error<"unknown type trait %0">;
def err_safecxx_literal_suffix_overflow : Error<
  "integer literal is too large for its suffix type %0">;
def err_safecxx_format_string_kind : Error<
  "'.format' requires an ordinary or UTF-8 string literal">;
def err_safecxx_format_arg_type : Error<
  "cannot format an argument of type %0; '.format' takes ordinary or UTF-8 "
  "string literals and integral constants">;
def err_safecxx_format_unmatched_brace : Error<
  "unmatched '%0' in format string">;
def err_safecxx_format_field : Error<
  "unsupported replacement field '%0' in format string; only '{}' and '{N}' "
  "are supported">;
def err_safecxx_format_missing_arg : Error<
  "format string refers to argument %0, but %plural{0:no arguments were|"
  "1:only 1 argument was|:only %1 arguments were}1 given">;
def err_safecxx_slice_base_type : Error<
  "cannot slice an expression of type %0; only tuples and arrays can be "
  "sliced">;
def err_safecxx_slice_base_prvalue : Error<
  "the sliced %select{tuple|array}0 must be an lvalue">;
def err_safecxx_slice_base_pack : Error<
  "the sliced expression cannot contain an unexpanded parameter pack">;
def err_safecxx_slice_bound_range : Error<
  "slice bound %0 is out of range for %select{a tuple|an array}1 of "
  "%2 element%s2">;
def err_safecxx_slice_bounds_order : Error<
  "slice begins at element %0, after it ends at element %1">;
def err_safecxx_member_pack_without_packs : Error<
  "type %0 of member pack does not contain any unexpanded parameter packs">;
def err_safecxx_member_pack_not_data_member : Error<
  "only non-static data members can be member packs">;
def err_safecxx_member_pack_unsupported : Error<
  "a member pack cannot have %select{a default member initializer|"
  "a bit-field width}0">;
def err_safecxx_choice_alternative_expr : Error<
  "choice alternative %0 %select{has no payload to name|has a reference "
  "payload, which only 'match' can read}1">;
def err_safecxx_choice_alternative_uncalled : Error<
  "choice alternative %0 must be called to construct %1">;
def err_safecxx_choice_dot_no_type : Error<
  "cannot determine the choice type of '.%0'">;
def err_safecxx_choice_dot_not_choice : Error<
  "'.%0' cannot initialize %1, which is not a choice type">;
def err_safecxx_choice_not_alternative : Error<
  "%0 is not an alternative of choice %1">;
def err_safecxx_choice_no_payload : Error<
  "choice alternative %0 has no payload; its argument list must be empty">;
def note_safecxx_choice_no_default : Note<
  "choice %0 has no 'default' alternative">;
def err_safecxx_match_not_choice : Error<
  "pattern '.%0' cannot match a value of type %1, which is not a choice type">;
def err_safecxx_match_no_payload : Error<
  "choice alternative %0 has no payload to match">;
def err_safecxx_match_value_type : Error<
  "a value pattern cannot match a value of type %0; it must be an integral "
  "or enumeration type">;
def err_safecxx_match_range_type : Error<
  "a range pattern cannot match a value of type %0; it must be an integer "
  "type">;
def err_safecxx_match_range_empty : Error<
  "range pattern matches no value: %0 is %select{not less than|greater "
  "than}1 %2">;
def err_safecxx_match_type_not_choice : Error<
  "a type pattern for %0 cannot match a value of type %1, which is not a "
  "choice type">;
def err_safecxx_match_type_no_alternative : Error<
  "no alternative of %0 has a payload of type %1">;
def err_safecxx_match_not_aggregate : Error<
  "an aggregate pattern cannot match a value of type %0; it must be a tuple, "
  "an array of known bound, a slice or an aggregate class">;
def err_safecxx_match_aggregate_member : Error<
  "an aggregate pattern cannot match %0, which has %select{a base class|an "
  "anonymous struct or union member}1">;
def err_safecxx_match_aggregate_count : Error<
  "aggregate pattern has %0 element%s0, but a value of type %1 has %2">;
def err_safecxx_match_rest_count : Error<
  "aggregate pattern needs at least %0 element%s0, but a value of type %1 has "
  "%2">;
def err_safecxx_match_rest_misplaced : Error<
  "'..' must be an element of its own in an aggregate pattern">;
def err_safecxx_match_rest_twice : Error<
  "an aggregate pattern can have only one '..'">;
def err_safecxx_match_rest_binding : Error<
  "'..' cannot be bound to a name in a pattern for %0; only elements of an "
  "array or a slice can">;
def err_safecxx_match_rest_mode : Error<
  "the elements '..' matches cannot be bound with '%select{cpy|rel}0', because "
  "a slice has no size at compile time; borrow them with '^' or '^const'">;
def err_safecxx_slice_pattern_builtin : Error<
  "'%0' is part of how slice patterns are compiled and cannot be called">;
def err_safecxx_match_pointer_operand : Error<
  "cannot match a value of pointer type %0; dereference it first">;
def err_safecxx_match_binding_redeclared : Error<
  "%0 is bound more than once in the same pattern">;
def note_safecxx_match_shared_binding : Note<
  "'^%0' is a shared borrow here, because 'match' reads its operand; write "
  "'match (mut ...)' to borrow it mutably">;
def err_safecxx_match_or_bindings : Error<
  "each alternative of an or-pattern must bind the same names; %0 is not "
  "bound in every alternative">;
def err_safecxx_match_or_binding_type : Error<
  "%0 is bound to type %1 here but to type %2 in an earlier alternative of "
  "the or-pattern">;
def err_safecxx_match_or_binding_mode : Error<
  "%0 is bound with a different binding mode than in an earlier alternative "
  "of the or-pattern">;
def err_safecxx_match_arm_type : Error<
  "match arm has type %0, but an earlier arm has type %1; give the match a "
  "result type with '-> type'">;
def note_safecxx_match_arm_type : Note<"earlier arm of type %0 is here">;
def err_safecxx_match_not_exhaustive : Error<
  "match is not exhaustive: pattern '%0' is not covered">;
def note_safecxx_match_guarded_arms : Note<
  "an arm with a guard does not count towards covering a pattern">;
def warn_safecxx_match_unreachable_arm : Warning<
  "unreachable match arm: earlier arms cover every value its pattern "
  "matches">, InGroup<DiagGroup<"safecxx-unreachable-pattern">>;
def err_safecxx_trivial_spec : Error<
  "only a destructor or a relocation constructor can be '= trivial'">;
def err_safecxx_rel_array : Error<
  "relocation of an object of array type %0 is not supported">;
def note_safecxx_address_for_borrow : Note<
  "%select{pass the object, which is borrowed implicitly|"
  "write '^' to borrow the object mutably}0">;
def note_safecxx_const_overload : Note<
  "the const overload of %0 is called because its object is not in the "
  "mutable context; write 'mut' to call the non-const overload">;
def note_ovl_candidate_safecxx_mutable_binding : Note<
  "candidate %sub{select_ovl_candidate_kind}0,1,2 not viable: binding a "
  "mutable reference for the %ordinal3 argument requires 'mut' or '&'">;
def err_lifetime_return_elision : Error<
  "cannot infer the lifetime of the return type: the function has "
  "%select{no lifetime parameters|%1 lifetime parameters}0; "
  "give the return type a lifetime argument">;
def err_lifetime_args_on_type : Error<
  "lifetime arguments on type %0, which has no lifetime parameters">;
def err_lifetime_args_too_many : Error<
  "too many lifetime arguments for %select{borrow|class}0 type %1 "
  "(expected at most %2)">;
def err_class_lifetime_params_mismatch : Error<
  "lifetime parameters of %0 differ from a previous declaration">;
def note_previous_lifetime_params : Note<"previous declaration is here">;
} // end of Sema component.
