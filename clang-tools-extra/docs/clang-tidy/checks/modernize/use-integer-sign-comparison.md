```{title} clang-tidy - modernize-use-integer-sign-comparison
```

# modernize-use-integer-sign-comparison

Replace comparisons between signed and unsigned integers with their safe
C++20 `std::cmp_*` alternative, if available.

The check provides a replacement only for C++20 or later, otherwise
it highlights the problem and expects the user to fix it manually.

Examples of fixes created by the check:

```c++
unsigned int func(int a, unsigned int b) {
  return a == b;
}
```

becomes

```c++
#include <utility>

unsigned int func(int a, unsigned int b) {
  return std::cmp_equal(a, b);
}
```

Explicit casts of variables to an integer type of the same or a greater width are
removed from the operands. Narrowing casts of variables, casts that change the
value of a constant, and casts from non-integer types are kept:

```c++
bool func(long long a, unsigned int b) {
  return (int)a == b;
}
```

becomes

```c++
#include <utility>

bool func(long long a, unsigned int b) {
  return std::cmp_equal((int)a , b);
}
```

The check does not warn when an operand is cast to a floating-point type, or when
a kept cast gives both operands the same signedness, as in `a == (uint64_t)-2`
for an unsigned `a`.

## Options

```{option} IncludeStyle
A string specifying which include-style is used, `llvm` or `google`.
Default is `llvm`.
```

```{option} EnableQtSupport
Makes C++17 `q20::cmp_*` alternative available for Qt-based
applications. Default is `false`.
```
