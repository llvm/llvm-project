```{title} clang-tidy - misc-global-using-in-header
```

# misc-global-using-in-header

Finds using-declarations and `using namespace` directives in the global namespace of header files,
which make names visible in every file that includes the header.

This can lead to several issues:

- Names may be ambiguous with other names in files that include the header.
- Including a header may silently change which function existing code calls.
- Files may start to rely on these names and break when the header changes.

Use qualified names in headers or move the `using` into a namespace or a function instead.

For example:

```cpp
// Foo.h
namespace foo {
class Bar;
}

// Warning
using foo::Bar;

// Warning
using namespace foo;

namespace ns {
// No warning: not in the global namespace.
using foo::Bar;
}
```
