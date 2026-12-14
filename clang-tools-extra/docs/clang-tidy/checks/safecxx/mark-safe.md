```{title} clang-tidy - safecxx-mark-safe
```

# safecxx-mark-safe

Reports a function definition that isn't declared `safe`, in code where
`#feature on safety` is in effect. The fix adds the `safe` specifier to every
declaration of the function, after its cv-qualifiers, ref-qualifier and
exception specification.

The check doesn't decide whether the body is safe. Apply the fixes, then
compile: each "unsafe in a safe context" error names an operation to rewrite
with a safe equivalent (a borrow for a pointer, a slice for a pointer and
length) or to wrap in an `unsafe` block. A function whose body can't be made
safe yet keeps its errors until its `safe` is removed by hand.

```cpp
#feature on safety

struct Fp {
  int e;
  int exponent() const { return e; }
};
int twice(int x) noexcept { return 2 * x; }
```

becomes

```cpp
#feature on safety

struct Fp {
  int e;
  int exponent() const safe { return e; }
};
int twice(int x) noexcept safe { return 2 * x; }
```

Virtual functions, lambdas, C-variadic, defaulted, deleted, `extern "C"`
functions and `main` are not reported. Neither is a function with a
declaration outside the safety feature or written by a macro, since every
declaration has to change together.
