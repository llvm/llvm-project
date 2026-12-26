// RUN: %clang_cc1 -std=c++26 -freflection -fsyntax-only -verify %s
// expected-no-diagnostics

using info = decltype(^^int);
constexpr info r = ^^int;
namespace N { constexpr info r = ^^long; }

// `[:::` is `[:` followed by `::`.
using A = [:::r:];
static_assert(__is_same(A, int));
using B = [:::N::r:];
static_assert(__is_same(B, long));
using C = [: ::N::r :];
static_assert(__is_same(C, long));

// `[::` is `[` followed by `::`.
int arr[2];
constexpr int idx = 1;
int &elem = arr[::idx];

// `[:>` is `[` followed by the digraph `:>`, i.e. `[]`.
int digraph[:> = {1, 2};
static_assert(sizeof(digraph) == 2 * sizeof(int));

// `[[using CC:]]` is ill-formed in C++26,
// but `[[using CC: ]]` is well-formed.
struct [[using CC: ]] S;
