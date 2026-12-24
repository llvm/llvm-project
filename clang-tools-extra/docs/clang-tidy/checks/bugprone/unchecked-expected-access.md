```{title} clang-tidy - bugprone-unchecked-expected-access
```

# bugprone-unchecked-expected-access

*Note*: This check uses a flow-sensitive static analysis to produce its
results. Therefore, it may be more resource intensive (RAM, CPU) than the
average clang-tidy check.

Identifies unsafe accesses to values and errors contained in
`std::expected<T, E>` or `tl::expected<T, E>`
([TartanLlama/expected](https://github.com/TartanLlama/expected)) objects.
Below we will refer to both types as `expected<T, E>`. The `map` and
`map_error` member functions of `tl::expected` are treated like `transform`
and `transform_error`.

An access to the value of an `expected<T, E>` occurs when one of its `value`,
`operator*`, or `operator->` member functions is invoked. An access to its
error occurs when its `error` member function is invoked.

An access to the value is considered safe if and only if code in the local
scope (for example, a function body) ensures that the `expected<T, E>` holds a
value in all possible execution paths that can reach the access. That should
happen either through an explicit check, using the `has_value` member function
or the conversion to `bool`, or by giving it a value (e.g. with `emplace`).
Likewise, an access to the error is considered safe if and only if the
`expected<T, E>` provably holds an error.

## Unsafe access patterns

```c++
void f(std::expected<int, Error> e) {
  use(*e);            // unsafe: it is unclear whether `e` holds a value.
  report(e.error());  // unsafe: it is unclear whether `e` holds an error.
  if (!e)
    use(e.value());   // unsafe: `e` holds an error here.
}
```

## Safe access patterns

```c++
void f(std::expected<int, Error> e) {
  if (!e) {
    report(e.error());
    return;
  }
  use(*e);
}

int g(std::expected<int, Error> e) {
  if (e == 42)
    return *e; // only an expected that holds a value compares equal to one.
  if (!e)
    e.emplace(0);
  return *e.transform([](int v) { return v + 1; });
}
```

## Additional notes

### GoogleTest awareness

The check recognizes the `ASSERT_TRUE` and `ASSERT_FALSE` macros:

```c++
TEST(ExpectedTest, CheckValue) {
  std::expected<int, Error> e = compute();
  EXPECT_TRUE(e.has_value());
  EXPECT_EQ(*e, 42); // unsafe: EXPECT_TRUE doesn't terminate the test.

  ASSERT_TRUE(e.has_value());
  EXPECT_EQ(*e, 42); // safe: ASSERT_TRUE terminates if there is no value.
}
```

Other macros such as `ASSERT_EQ` and `ASSERT_THAT` are not supported and are
ignored, which may result in false positives.

### Limitations

- `swap`, `and_then` and `or_else` are not modeled yet, so accessing their
  result without a check of its own is diagnosed, even when it is safe.
- Classes derived from `std::expected` or `tl::expected` are not analyzed.
- Unsafe accesses inside lambdas are not reported yet:

  ```c++
  void f(std::expected<int, Error> e) {
    auto get = [&e] { return *e; }; // unsafe, but not diagnosed.
    use(get());
  }
  ```

### Options

```{option} IgnoreValueCalls
If set to `true`, the check does not diagnose calls to `expected::value()`,
which throws `bad_expected_access` when there is no value. Diagnostics for
`operator*()`, `operator->()` and `error()` remain enabled. Default is `false`.
```

```{option} BoolSolverModel
Can be set to `SAT` or `Simple`. The `SAT` model uses a SAT solver to prove
that an access is safe, so it can handle correlated branches, such as
`if (b && !e) return; if (b) use(*e);`, and conditions that contain ORs. The
`Simple` model only tracks known truth values. It is faster, but may have more
false positives. Default is `SAT`.
```
