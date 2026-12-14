```{title} clang-tidy - safecxx-param-to-borrow
```

# safecxx-param-to-borrow

Suggests a Safe C++ borrow for a function parameter of lvalue reference or
pointer type, in code where `#feature on safety` is in effect. A borrow is
checked by the borrow checker and maps onto a Rust reference.

- `const T&` becomes `const T^`.
- `T&` that the function never writes through becomes `const T^`, found with
  the same mutation analysis as `misc-const-correctness`.
- `T&` that it writes through becomes `T^`, and each call site borrows its
  argument with `^`: `mut x` and `&x` become `^x`.
- `T*` that the function only dereferences (`*p`, `p->m`) becomes `const T^`
  or `T^` by the same rule, and each call site's `&x` becomes `x` for a
  shared borrow or `^x` for a mutable one.

A shared borrow is formed implicitly from an lvalue, so the first two changes
leave call sites as they are. In the body, member access with `.` works on a
borrow as on a reference, and `*p` and `p->m` work as on a pointer; other
uses of a reference parameter become `*p`, or `(*p)` before a postfix
operator. Every declaration of the function in the translation unit is
rewritten, so each must be in code with the safety feature.

```cpp
#feature on safety

int area(const Rect& r, Scale& s) {
  return r.w * r.h * s.factor;
}

static void shrink(Rect* p) { p->w = p->w - 1; }
void caller(Rect& r) { shrink(&r); }

// becomes

int area(const Rect^ r, const Scale^ s) {
  return r.w * r.h * s.factor;
}

static void shrink(Rect^ p) { p->w = p->w - 1; }
void caller(Rect& r) { shrink(^r); }
```

The changes that rewrite call sites are made only when every call site is in
the translation unit: the function has internal linkage (`static`, or in an
unnamed namespace), every use of its name is a direct call, and no
dependent call in a template could resolve to it. Each call must also be in
code with the safety feature, and pass `&x` for a pointer of the
parameter's own pointee type. Otherwise the
parameter is reported without a fix, naming the borrow it would be.

A parameter keeps its reference or pointer when the function takes its
address, returns it by reference, binds a reference to it, captures it in a
lambda or binds a reference member to it, since the borrow checker couldn't
follow the alias. A pointer is also kept when it is used other than by
dereferencing it (pointer arithmetic, comparison, passing it on), and
pointers to characters, `void` and functions are left alone. Virtual
functions, overriding functions, overloaded operators, copy and move
constructors, `extern "C"` functions, `main`, and parameters with default
arguments are left alone.

## Options

```{option} RewriteExternalFunctions
```

When `true`, a function with external linkage is changed as well, with
its declarations and call sites in the translation unit being checked.
Calls in other translation units then fail to compile, and the compiler's
fix-it on each one (`^x` for `&x`, or `x` for a shared borrow) completes
the change: apply them with `clang -Xclang -fixit` or with clang-tidy's
`--fix-notes`. Use it for functions whose callers are all in the code being
migrated. Default is `false`.
