```{title} clang-tidy - modernize-use-noexcept
```

# modernize-use-noexcept

Replaces deprecated dynamic exception specifications with
the appropriate noexcept specification (introduced in C++11). By
default this check will replace `throw()` with `noexcept`,
and `throw(<exception>[,...])` or `throw(...)` with
`noexcept(false)`.

## Example

```c++
void foo() throw();
void bar() throw(int) {}
```

transforms to:

```c++
void foo() noexcept;
void bar() noexcept(false) {}
```

## Options

(modernize-use-noexcept-replacement-string)=

```{option} ReplacementString
Users can use [`ReplacementString`](#modernize-use-noexcept-replacement-string)
to specify a macro to use instead of `noexcept`. This is useful when
maintaining source code that uses custom exception specification marking other
than `noexcept`. Fix-it hints will only be generated for non-throwing
specifications. Default is an empty string.
```

### Example

```c++
void bar() throw(int);
void foo() throw();
```

transforms to:

```c++
void bar() throw(int);  // No fix-it generated.
void foo() NOEXCEPT;
```

if [`ReplacementString`](#modernize-use-noexcept-replacement-string) is set to
`NOEXCEPT`.

```{option} UseNoexceptFalse
If set to `false`, the check will generate fix-it hints that remove
throwing dynamic exception specs, e.g., `throw(<something>)`,
completely without providing a replacement text, except for
destructors and delete operators that are `noexcept(true)` by
default. Default is `true`.
```

### Example

```c++
void foo() throw(int) {}

struct bar {
  void foobar() throw(int);
  void operator delete(void *ptr) throw(int);
  void operator delete[](void *ptr) throw(int);
  ~bar() throw(int);
}
```

transforms to:

```c++
void foo() {}

struct bar {
  void foobar();
  void operator delete(void *ptr) noexcept(false);
  void operator delete[](void *ptr) noexcept(false);
  ~bar() noexcept(false);
}
```

if {option}`UseNoexceptFalse` is set to `false`.
