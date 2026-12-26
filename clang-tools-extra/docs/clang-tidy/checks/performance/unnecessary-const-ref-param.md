```{title} clang-tidy - performance-unnecessary-const-ref-param
```

# performance-unnecessary-const-ref-param

Flags const reference parameters of cheap to copy types that could be passed
by value instead.

The check is only applied to parameters of the types named by the
{option}`ValueTypes` option. It is the counterpart of
{doc}`performance-unnecessary-value-param <unnecessary-value-param>`.

Example:

```c++
size_t count(const std::string_view &Text, char C);
```

Will become:

```c++
size_t count(std::string_view Text, char C);
```

The fix-it rewrites every declaration of the function that is visible in the
translation unit. A parameter is not reported when:

- a pointer or reference to it may outlive the call: its address is taken, it
  is returned by reference, it initializes a reference variable or member, or
  a lambda captures it by reference;
- its function is referenced other than to call it;
- its function is a copy constructor or copy assignment operator, is defaulted
  or deleted, is marked `override` or `final`, has C linkage, or is an
  explicit template specialization or a member of a class template
  specialization;
- its type is spelled with a member type alias, such as `key_type`, that is
  not itself listed in {option}`ValueTypes`;
- its type is not defined ahead of the function or, for a function in a
  header, the header does not include the definition.

Parameters of virtual functions and parameters declared in macros are reported
without a fix-it.

Because the fix-it changes the signature of the function, it may break builds
if the function is used in multiple translation units.

## Options

```{option} ValueTypes
A semicolon-separated list of regular expressions matching the names of the
types to pass by value. An expression that starts with `::` (or `^::`) is
matched against the fully qualified name (i.e. `::namespace::Type`), one that
contains `::` elsewhere against the qualified name (i.e. `namespace::Type`),
and any other against the unqualified name (i.e. `Type`). Default is
`^::std::basic_string_view$;^::std::span$`.
```
