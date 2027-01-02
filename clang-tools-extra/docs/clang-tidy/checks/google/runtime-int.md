```{title} clang-tidy - google-runtime-int
```

# google-runtime-int

Finds uses of `short`, `long` and `long long` and suggest replacing them
with `u?intXX(_t)?`.

This check corresponds to the Google C++ Style Guide section
[Integer Types](https://google.github.io/styleguide/cppguide.html#Integer_Types).

Corresponding cpplint.py check: `runtime/int`.

## Options

```{option} UnsignedTypePrefix
A string specifying the unsigned type prefix. Default is `uint`.
```

```{option} SignedTypePrefix
A string specifying the signed type prefix. Default is `int`.
```

```{option} TypeSuffix
A string specifying the type suffix. Default is an empty string.
```
