```{title} clang-tidy - portability-function-pointer-equality
```

# portability-function-pointer-equality

Detects equality comparisons between function pointers and containers keyed by
function pointers, which are not compatible with aggressive Identical Code
Folding link-time optimizations (`--icf=all`). These comparisons and containers
can behave unpredictably and may miscompile when ICF is set to `all`.

Identical Code Folding (ICF) is a link-time optimization that merges identical
code, which saves `.text` size. When linking with `--icf=all`, the linker
merges distinct functions that have identical machine code into a single copy
in the final binary, even when their addresses are taken. As a result, two
distinct function pointers can point to the same address at runtime. Code that
relies on function pointer comparisons is not compatible with `--icf=all`.

This warns on:

- Equality (`==`) and inequality (`!=`) comparisons between two function
  pointers, which may evaluate unexpectedly.
- Various associative and unordered standard library containers (e.g.
  `std::set`, `std::multiset`, or `std::map`) that are keyed by
  function pointers rely on address ordering or equality, which can cause
  distinct functions to collide as equivalent keys or produce non-deterministic
  ordering. This can be configured with {option}`KeyedContainerTypes`.

This check exists to determine if the code is compatible with `--icf=all`
link-time optimizations. If the code is not, it could introduce
miscompilations. For example, the following code may violate the C++ Standard
with `--icf=all`, as its behavior relies on the uniqueness of function
addresses.

```c++
// clang++ -std=c++23 -fuse-ld=lld -O2 -flto=thin -Wl,--icf=all ./main.cpp

void f() {}
void g() {}
int main() {
  volatile auto fAddr = &f;
  volatile auto gAddr = &g;
  // Should always return 0, but may incorrectly return 1 if folded.
  return fAddr == gAddr ? 1 : 0;
}
```

**If you do not ever intend to enable `--icf=all`, you
can safely ignore this check.**

Some examples of what is linted:

```c++
#include <unordered_map>

void f();
void g();

bool compare() {
  // Warning: function pointers can unexpectedly compare equal when linked with
  // '--icf=all', violating the C++ language standard
  // Note: consider comparing unique identifiers instead of function pointers
  return f == g;
}

// Warning: associative or unordered container 'callbacks' with a function
// pointer key type can unexpectedly have key collisions when linked with
// '--icf=all', violating the C++ language standard
// Note: consider keying on unique identifiers instead of function pointers
std::unordered_map<void (*)(), int> callbacks;
```

Comparisons against null pointer constants (`nullptr`, `NULL`, `0`) or `nullptr_t`
or against sentinel values are ignored.

```c++
bool is_null(void (*fp)()) {
  return fp == nullptr;
}

bool is_one(void (*fp)()) {
  return fp == reinterpret_cast<void (*)()>(1);
}
```

Comparisons in common compile-time evaluations (e.g. `decltype`, `sizeof`) are
ignored.

## Options

```{option} KeyedContainerTypes

Semicolon-separated list of container regex patterns to check for whether their
first template argument is a function pointer. For many associative and
associative-like containers, this is the key type. Default is
`^::std::flat_map;^::std::flat_set;^::std::map;^::std::multimap;^::std::multiset;^::std::set;^::std::flat_multimap;^::std::flat_multiset;^::std::unordered_map;^::std::unordered_multimap;^::std::unordered_multiset;^::std::unordered_set`
```
