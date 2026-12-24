# Safe C++


## Introduction

This fork of Clang implements Safe C++, the memory-safe dialect of C++
described in D3390 "Safe C++" (Sean Baxter and Christian Mazakas). A file
that turns the feature on gets `safe` functions, in which the operations that
can break memory safety are errors, and borrows, which a borrow checker
verifies as the Rust compiler does. Code that doesn't turn it on is compiled
as ordinary C++, and the two call each other freely.

The implementation is experimental. See [Limitations](#limitations).

## Turning it on

The feature is per file and needs C++20 or later; below C++20,
`#feature on safety` is a fatal error. There is no command-line flag:

```c++
#feature on safety
#include <std2.h>

int main() safe {
  std2::vector<int> v { };
  mut v.push_back(1);
  std2::println(v[0]);
}
```

`#feature on safety` applies to the rest of the file it appears in, not to
files that include it or that it includes. Each file states its own choice,
so a header under the feature can be included by ordinary C++ and the other
way round. Preprocessed output (`-E`, `-save-temps`, `-frewrite-includes`)
is one file, so it keeps the `#feature` lines and adds one wherever the text
of a file with another setting begins or ends; compiling it gives what
compiling the source gives. Under the feature, `safe`, `unsafe`, `choice`, `match`, `mut`,
`cpy`, `rel`, `drp`, `interface` and `impl` are keywords where the grammar
expects them.

The macro `__SAFE_CXX__` is defined by every compiler that implements the
feature, whether or not a file has turned it on.

## Safe functions

A function declared `safe` is checked: dereferencing a pointer, pointer
arithmetic, calling a function that is not `safe`, reading a union member,
and the other operations the proposal lists are errors in it. An `unsafe`
block lifts the checks for the statements inside it:

```c++
int first(const int *p) safe {
  unsafe { return *p; }
}
```

Naming a mutable global is one of those operations. A `const` one at
namespace scope can be named when its initializer is a constant expression and
its type is `sync`; it is never destroyed. Put any other value in a
`std2::lazy_lock` or in a `static const` variable of a function, and a
`thread_local` value with a destructor in a `std2::local_key`.

`safe(expr)` is a constant expression that says whether `expr` could appear
in a safe function, in the way `noexcept(expr)` reports on exceptions.

The `unsafe` type qualifier marks an object whose uses are exempt, which
keeps `unsafe` blocks out of code that handles raw pointers member by
member.

## Borrows and the borrow checker

`T^` is a mutable borrow and `const T^` a shared borrow; `^x` and `^const x`
create them. The checker enforces that a mutable borrow is the only way to
reach its object while it is in use, and that no borrow outlives what it
refers to. Lifetime parameters relate the borrows in a function's signature:

```c++
auto longer/(a)(const std2::string^/a x, const std2::string^/a y) safe
  -> const std2::string^/a;
```

The same elision rules as Rust's apply, so most functions need none, with one
exception: in a member function of an `impl` for a class with one lifetime
parameter, an elided result has that class lifetime, which an `impl` has no
way to name. The checker runs on every function in a file under the feature,
and only when the translation unit has no other errors.

A mutable borrow that is reached through a shared borrow gives no right to
change what it refers to, since the shared borrow may have copies:

```c++
struct M/(a) { int^/a p; };
void f(const M^ m) safe { *m->p = 1; }  // error
```

The same holds for the implicit object of a `const` member function and for
the captures of a closure. A closure that changes something through a capture
is therefore `mutable` and is called with `mut f(args)`; its parameters have
lifetimes of their own, so an argument need not outlive the closure and
cannot be kept in a capture.

## The standard library

`<std2.h>` is installed with Clang's own headers and needs no include path.
It provides the safe counterparts of the `std` types: `vector`, `string`,
`string_view`, `map`, `set`, `unordered_map`, `deque`, `optional`,
`expected`, `box`, `rc`, `arc`, `mutex`, `atomic`, `thread`, `chrono` and
others.

Generic code constrains its type parameters with std2's interfaces, which
follow Rust's core traits: `cloneable`, `equal`, `ordered`, `hashable`,
`display`, `default_value` and `error`. The built-in types and the std2 types
implement them, and a class implements one with an `impl`:

```c++
template<std2::ordered T>
bool before(const T^ a, const T^ b) safe {
  return impl<T, std2::ordered>::lt(a, b);
}
```

`<std2.h>` includes all of it. Most of what including it costs is the
standard headers behind each part, so the parts can be included separately
where build time matters:

| Header | Contents | Relative cost |
|---|---|---|
| `<std2/core.h>` | strings, `optional`, `expected`, `box`, `rc`, the containers, algorithms, interfaces, views, time, files | 1 |
| `<std2/sync.h>` | `atomic`, `arc`, `mutex`, `condition_variable`, `thread` | about 2.4 |
| `<std2/format.h>` | `format`, and `print` with a format string | about 2.4 |
| `<std2.h>` | everything | about 3.3 |

`std2::format`, and `std2::print` and `std2::println` given a format string,
use `std::format`'s syntax. The format string is a literal that is checked
against the argument types when the call is compiled:

```c++
std2::println("{} scored {:>6.2f}", name, score);
```

Safe code can't call most `std` functions, because they are not declared
`safe`. The compiler knows the ones that take and return numbers and can't
cause undefined behaviour, which covers most of `<cmath>`, `<bit>` and
`std::numeric_limits`, and allows them, and `assert`, `std::abort` and
`std::terminate`. `-fsafecxx-apinotes=<file>` loads a list of your own, in
the API notes format with a `SafeCxxSafe: true` key on each function.

## Command-line options

| Option | Effect |
|---|---|
| `-fsafecxx-apinotes=<file>` | Load an API notes file that marks functions safe |
| `-fsafecxx-no-panic` | Omit the run-time checks for array bounds and division by zero |
| `-Wsafecxx-rust-portability` | Warn about uses of C++ features with no Rust equivalent in safe code |
| `-Xclang -fsafecxx-port-report=<file>` | Write a JSON report, per function, of whether it is safe and portable to Rust |
| `-Xclang -fsafecxx-dump-mir` | Print the borrow checker's intermediate representation of each function |
| `-Xclang -fsafecxx-dump-regions` | Print the liveness and region information the borrow checker computed |
| `-Xclang -fsafecxx-polonius-facts=<dir>` | Write each borrow-checked function's input facts for Polonius, Rust's rule-based borrow checker, with this checker's verdict, one directory per function, for cross-checking (see `test/tools/polonius-diff.py`) |

## Run-time checks

An out-of-bounds subscript on an array, slice or std2 container, and an
integer division by zero, panic: the program writes a message to standard
error and aborts. The panic routine is emitted into each object file that
needs it, so nothing extra is linked.

## Building with other compilers

`<safecxx_compat.h>` has no dependencies and can be copied into a project.
It defines `SAFECXX_SAFE` and `SAFECXX_UNSAFE`, which expand to `safe` and
`unsafe` under a Safe C++ compiler and to nothing elsewhere:

```c++
#include <safecxx_compat.h>
#if defined(__SAFE_CXX__)
#feature on safety
#endif

int first(const int *p) SAFECXX_SAFE {
  int v = 0;
  SAFECXX_UNSAFE { v = *p; }
  return v;
}
```

This covers files that use only `safe` and `unsafe`. A file that uses
borrows or std2 needs a Safe C++ compiler.

## Tools

clangd built from this fork reports the safe-context and borrow-checker
errors in the editor. clang-tidy has two checks for migrating existing code,
`safecxx-mark-safe` and `safecxx-param-to-borrow`; see the clang-tidy
documentation. The compiler attaches fix-it hints to the common errors:
wrapping an operation in an `unsafe` block, introducing a lifetime
parameter, and adding an outlives constraint.

## Limitations

- Safe code cannot throw or catch: `throw` and `try` are errors in a safe
  context, and an exception that reaches a `safe` function from the code it
  calls ends the program, as it does for a `noexcept` function. A panic also
  ends the program and can't be caught.
- A user-defined `operator rel` is not supported in code generation;
  relocation is always bitwise.
- Overflow checks other than division by zero are not implemented.
- `template<...> interface` and impls for built-in tuple types are not
  implemented (`std2::tuple` has the core impls),
  and an interface can't declare a method with the interface's own name. An
  interface declared in a class template (`std2::from<T>::conv`) serves as an
  interface template.
- `mut` before a conditional expression does not reach an overloaded
  operator in one of its operands: write `(c ? mut *a : mut *b) = 1` and
  `c ? ^mut *a : ^mut *b` for boxes `a` and `b`, not `mut (c ? *a : *b) = 1`.
- The Microsoft ABI is not supported for the new function and borrow types.
- C++26 contracts are not available, and reflection in this Clang reflects
  only fundamental types (`T^^` in a type stays a borrow of a borrow).
- Expansion statements (`template for`) are errors where the safety feature
  is on: their bodies are not checked yet.
- A construct the borrow checker does not follow is an unsafe operation in a
  safe function, so it needs an `unsafe` block: a member reached through a
  pointer to member (`s.*pm`), a statement expression whose value carries a
  lifetime, a coroutine, and any kind of statement the checker has no case
  for.
- A function whose return type is pack-indexed (`Ts...[0]`) can't return a
  borrow when the pack has several: the lifetime is not carried.
- clang-format lays out the new syntax only after a `#feature on safety`
  line and before a `#feature off safety` one. A borrow is written against
  its type (`T^ x`) whatever `PointerAlignment` and `ReferenceAlignment`
  say. A lifetime written with no spaces (`str/a`, `holder/(a)`) and an
  array type (`[int; 3]`) are kept as written, inside as well; division
  written without spaces in such code is kept as written too.

## Differences from the proposal

The fork differs from D3390 and from the Circle compiler in a few places on
purpose. The main ones:

- Copying a mutable borrow reborrows it, as in Rust, instead of duplicating
  it.
- Relocation is always a bitwise move, and the callee destroys by-value
  parameters of class types defined under the feature.
- A class that holds a borrow must declare a lifetime parameter for it.
- A structured binding is checked as the member or element it names; one
  into a legacy reference (`auto& [a, b] = x;`) is an unsafe operation to
  use.
- A class that holds a mutable borrow, including a phantom one
  (`T^/a __phantom_data`), has no implicit copy or move; its objects are
  relocated with `rel`.
- `rel` of a class defined without the safety feature is an error unless the
  class is trivially copyable, and so is `rel` of a class that holds one:
  such a class may point into itself (a `std::string` with a short value
  does), and relocation copies bytes. Move it with `std::move`, or qualify
  the object or member `unsafe` if its bytes can be relocated. A by-value
  parameter of such a class is moved from with its move constructor.
  `__rel_read` and `__rel_write` refuse the same types, and also a type
  whose relocation runs a user-defined relocation constructor (its own, a
  base's or a member's), since they copy bytes. So std2's containers, `swap`
  and `replace` refuse such a type.
- Calling a literal operator that takes a pointer by name
  (`operator""sv2(p, n)`), rather than through a literal, is an unsafe
  operation: only the literal syntax guarantees the pointer is the literal's
  own array.
- Writing an element of an uninitialized array is an error.
- Template lifetime parameters follow the proposal's "Post-submission
  developments" section; `typename T+` is accepted and means `typename T`.
