// RUN: %clang_cc1 -std=c++20 -fsyntax-only -verify -Wreserved-identifier -Wpragmas %s

// The linkage of a variable can be computed while its initializer is parsed,
// before its type is deduced. Deduction can change it, so the cached value is
// discarded, and checks that depend on the language linkage of a variable
// whose linkage can still change are deferred until the type is deduced.

const int ci = 1;
const int carr[2] = {1, 2};

namespace structured_binding {
// The pending '#pragma weak' looks up 'a' and 'b' before the binding
// declaration gets the const array type, and with it internal linkage.
#pragma weak not_declared_anywhere // expected-warning {{weak identifier 'not_declared_anywhere' never declared}}
auto [a, b] = carr;
} // namespace structured_binding

namespace explicit_specialization {
// The linkage of the specialization comes from the template argument before
// the type is deduced, and from the deduced type afterwards.
namespace { struct A {}; enum Tag { tag }; }
template <class T> int v = 0;
template <> auto v<A> = A();
template <Tag> auto w = 0;
template <> auto w<tag> = [] {};
} // namespace explicit_specialization

namespace extern_c_registration {
// 'x' has internal linkage, so it does not have C language linkage, and it
// does not conflict with the global 'x'.
namespace A { extern "C" { decltype(auto) x = ci; } }
int x;
namespace B { extern "C" { const int y = ci; } }
int y;

struct Value {};
namespace N { extern "C" { decltype(auto) value = static_cast<const Value>(Value{}); } }
namespace M { extern "C" int value; }
} // namespace extern_c_registration

// The pragma does not apply to internal variables, whether it is seen in the
// initializer or after the declaration.
template <class F> const int &pick(F) { return ci; }
decltype(auto) rx = pick([] { // expected-warning {{#pragma redefine_extname is applicable to external C declarations only; not applied to variable 'rx'}}
#pragma redefine_extname rx ry
});
decltype(auto) rz = ci; // expected-warning {{#pragma redefine_extname is applicable to external C declarations only; not applied to variable 'rz'}}
#pragma redefine_extname rz rw

namespace alias {
// The alias attribute is diagnosed once the type is deduced.
static int target asm("target");
decltype(auto) value __attribute__((alias("target"))) = 1; // expected-error {{definition 'value' cannot also be an alias}}
} // namespace alias

// The reserved identifier check depends on C language linkage, so it is
// deferred for variables whose type can still give them internal linkage,
// and done once per declaration.
template <class T> decltype(auto) _Tmpl = ci; // expected-warning {{identifier '_Tmpl' is reserved because it starts with '_' followed by a capital letter}}
template <> decltype(auto) _Tmpl<int> = ci;
decltype(auto) _Plain = ci; // expected-warning {{identifier '_Plain' is reserved because it starts with '_' followed by a capital letter}}
namespace reserved {
extern "C" { decltype(auto) _x = ci; } // no-warning
extern "C" { decltype(auto) _y = 1; } // expected-warning {{identifier '_y' is reserved because it starts with '_' and has C language linkage}}
} // namespace reserved
