```{title} clang-tidy - safecxx-param-to-borrow
```

# safecxx-param-to-borrow

Suggests a Safe C++ borrow for a function parameter of lvalue reference
type, in code where `#feature on safety` is in effect. A borrow is checked by
the borrow checker and maps onto a Rust reference.

- `const T&` becomes `const T^`.
- `T&` that the function never writes through becomes `const T^`, found with
  the same mutation analysis as `misc-const-correctness`.
- `T&` that it writes through is reported without a fix: as a borrow it is
  `T^`, and each call site, in every translation unit, borrows its argument
  with `^`.

A shared borrow is formed implicitly from an lvalue, so call sites are
unchanged. In the body, member access with `.` works on a borrow as on a
reference; other uses of the parameter become `*p`, or `(*p)` before a
postfix operator. Every declaration of the function in the translation unit
is rewritten, so each must be in code with the safety feature.

```cpp
#feature on safety

int area(const Rect& r, Scale& s) {
  return r.w * r.h * s.factor;
}

// becomes

int area(const Rect^ r, const Scale^ s) {
  return r.w * r.h * s.factor;
}
```

A parameter keeps its reference when the function takes its address,
returns it by reference, binds a reference to it, captures it in a lambda or
binds a reference member to it, since the borrow checker couldn't follow the
alias. Virtual functions, overriding functions, overloaded operators, copy
and move constructors, `extern "C"` functions, `main`, and parameters with
default arguments are left alone.
