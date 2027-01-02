```{title} clang-tidy - bugprone-overloaded-address-of-operator
```

# bugprone-overloaded-address-of-operator

Finds overloads of unary `operator&`.

Overloading the address-of operator can lead to several issues:

- `&x` silently returns something other than the address of `x`.
- Generic code that uses `&` instead of `std::addressof` may break.
- `&x` may still use the built-in operator where the overload is not visible, for example when the class is only forward-declared.

For example:

```c++
struct Buffer {
  // Warning
  char *operator&() { return Data; }

  // No warning: binary 'operator&'.
  Buffer operator&(const Buffer &Other) const;

  char *Data;
};

void f(Buffer B) {
  auto *P = &B;                // 'char *', not 'Buffer *'.
  auto *Q = std::addressof(B); // 'Buffer *'.
}
```
