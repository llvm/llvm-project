// RUN: %offload-tblgen -gen-doc -I %S/../../../liboffload/API %s | %fcheck-generic --check-prefix=CHECK-DOC
// RUN: %offload-tblgen -gen-api -I %S/../../../liboffload/API %s | %fcheck-generic --check-prefix=CHECK-API

// Check that the documentation links the names of the API functions, types,
// macros and enumerators that a description mentions, but not the name of the
// object being described or of anything else. The header is not affected.

include "APIDefs.td"

def OL_FOO_MAX : Macro {
    let desc = "Limit of `ol_foo_t`, not `OL_FOO_MAX`.";
    let value = "8";
}

def ol_foo_handle_t : Handle {
    let desc = "Created by `FunctionB`, not an `ol_foo_handle_t`.";
}

def ol_foo_t : Typedef {
    let desc = "Number of `ol_foo_handle_t`";
    let value = "uint32_t";
}

def ol_foo_cb_t : FptrTypedef {
    let desc = "Callback";
    let params = [
        Param<"ol_foo_handle_t", "Foo", "Passed to `FunctionA`", PARAM_IN>
    ];
    let return = "void";
}

def ol_foo_kind_t : Enum {
    let desc = "Kind of an `ol_foo_handle_t`, unlike `ol_foo_kind_t`.";
    let etors = [
        Etor<"ONE", "Set by `FunctionA`">,
        Etor<"TWO", "Unlike `OL_FOO_KIND_ONE`, at most `OL_FOO_MAX`">
    ];
}

def ol_foo_desc_t : Struct {
    let desc = "Describes an `ol_foo_handle_t`.";
    let members = [
        StructMember<"ol_foo_kind_t", "Kind", "An `ol_foo_kind_t`">
    ];
}

def FunctionA : Function {
    let desc = "Like `FunctionB`, unlike `FunctionA`.";
    let details = [
        "`FunctionA` is followed by `FunctionB` and takes `Foo`.",
        "- A bullet about `ol_foo_handle_t`, `ol_foo_t`, `ol_foo_cb_t`, "
        "`ol_foo_kind_t`, `ol_foo_desc_t` and `OL_FOO_KIND_ONE`."
    ];
    let params = [
        Param<"ol_foo_handle_t", "Foo", "Released by `FunctionB`, not by `FunctionA`", PARAM_IN>
    ];
    let returns = [];
}

def FunctionB : Function {
    let desc = "B description";
    let details = [ "Undoes `FunctionA`." ];
    let params = [];
    let returns = [];
}

// CHECK-DOC: Limit of :c:type:`ol_foo_t`, not `OL_FOO_MAX`.
// CHECK-DOC: Created by :c:func:`FunctionB`, not an `ol_foo_handle_t`.
// CHECK-DOC: Number of :c:type:`ol_foo_handle_t`
// CHECK-DOC: :param Foo: Passed to :c:func:`FunctionA`
// CHECK-DOC: Kind of an :c:type:`ol_foo_handle_t`, unlike `ol_foo_kind_t`.
// CHECK-DOC: Set by :c:func:`FunctionA`
// CHECK-DOC: Unlike :c:enumerator:`OL_FOO_KIND_ONE`, at most :c:macro:`OL_FOO_MAX`
// CHECK-DOC: Describes an :c:type:`ol_foo_handle_t`.
// CHECK-DOC: An :c:enum:`ol_foo_kind_t`
// CHECK-DOC: c:function:: ol_result_t FunctionA(
// CHECK-DOC: Like :c:func:`FunctionB`, unlike `FunctionA`.
// CHECK-DOC: `FunctionA` is followed by :c:func:`FunctionB` and takes `Foo`.
// CHECK-DOC: * A bullet about :c:type:`ol_foo_handle_t`, :c:type:`ol_foo_t`, :c:type:`ol_foo_cb_t`, :c:enum:`ol_foo_kind_t`, :c:struct:`ol_foo_desc_t` and :c:enumerator:`OL_FOO_KIND_ONE`.
// CHECK-DOC: :param Foo: Released by :c:func:`FunctionB`, not by `FunctionA`
// CHECK-DOC: c:function:: ol_result_t FunctionB(
// CHECK-DOC: Undoes :c:func:`FunctionA`.

// CHECK-API-NOT: :c:
// CHECK-API: Like `FunctionB`, unlike `FunctionA`.
// CHECK-API-NOT: :c:
// CHECK-API: Undoes `FunctionA`.
// CHECK-API-NOT: :c:
