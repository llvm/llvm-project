```{title} clang-tidy - google-readability-avoid-underscore-in-googletest-name
```

# google-readability-avoid-underscore-in-googletest-name

Checks whether there are underscores in googletest test suite names and test
names in test macros:

- `TEST`
- `TEST_F`
- `TEST_P`
- `TYPED_TEST`
- `TYPED_TEST_P`

The `FRIEND_TEST` macro is not included.

For example:

```c++
TEST(TestSuiteName, Illegal_TestName) {}
TEST(Illegal_TestSuiteName, TestName) {}
```

would trigger the check. [Underscores are not allowed][underscores] in test
suite names or test names.

The `DISABLED_` prefix, which may be used to
[disable test suites and individual tests][disable], is removed from the test
suite name and test name before checking for underscores.

This check does not propose any fixes.

[disable]: https://google.github.io/googletest/advanced.html#temporarily-disabling-tests
[underscores]: https://google.github.io/googletest/faq.html#why-should-test-suite-names-and-test-names-not-contain-underscore
