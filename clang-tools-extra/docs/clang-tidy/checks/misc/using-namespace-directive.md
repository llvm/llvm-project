```{title} clang-tidy - misc-using-namespace-directive
```

# misc-using-namespace-directive

Finds `using namespace` directives, which make all names from a namespace visible in the scope where they appear.

This can lead to several issues:

- Names from the namespace may be ambiguous with other visible names.
- Adding a name to the namespace may break existing code or silently change
  which function it calls.
- A directive in a header affects every file that includes it.

Use qualified names, using-declarations for individual names, or namespace aliases to shorten long namespace names instead.

For example:

```cpp
namespace foo { void f(); }
namespace foo::bar { void g(); }
namespace foo::bar::baz { void h(); }

// Warning: makes all names from 'foo' visible.
using namespace foo;

// Warning: makes all names from 'foo::bar' visible.
using namespace foo::bar;

// No warning: only makes 'g' visible.
using foo::bar::g;

// No warning: 'h' can be called as 'fbb::h'.
namespace fbb = foo::bar::baz;

// No warning: standard namespace for user-defined literals.
using namespace std::chrono_literals;
```
