```{title} clang-tidy - safecxx-panicking-call
```

# safecxx-panicking-call

Reports a call of a std2 function that can panic, and names the std2 function
that reports the same condition in what it returns.

A panic is memory-safe, but it ends the program. This check is for code that
must not end that way: a server that has to answer every request, or a
library whose caller decides what a failure means. It is not meant to be on
for all code, where `v[i]` with an index known to be good is the right thing
to write.

```cpp
#feature on safety
#include <std2.h>

int third(const std2::vector<int>^ v) safe {
  return v[2];
}
```

gives

```
warning: 'vector::operator[]' panics if the position is out of bounds;
'get' or 'get_mut' reports it instead [safecxx-panicking-call]
```

and the function can be written so that its caller decides:

```cpp
std2::optional<int> third(const std2::vector<int>^ v) safe {
  return match (v.get(2)) {
    .some(x) => .some(*x);
    .none    => .none;
  };
}
```

There is no fix-it: the function that reports the condition returns an
`optional`, an `expected` or a `bool`, and what to do with it is for the
author to decide.

## What is reported

- Positions and empty containers: `operator[]`, `front`, `back`, `top`,
  `insert`, `remove`, `swap`, `erase` and `split_off` on the containers;
  `substr` and the members of `string` that take a position; `subslice`,
  `split_at`, `rotate`, `nth_element`, `partial_sort`, `copy` and
  `swap_ranges` on slices.
- Values that aren't there: `or_panic`, `expect` and `err_or_panic` on
  `optional` and `expected`, `operator[]` on the maps, and `borrow` and
  `borrow_mut` on `ref_cell`.
- Arithmetic: `+`, `-`, `*` and `/` on `chrono::duration`, `sum`, `product`
  and `abs`.
- `format`, for a width or precision from an argument that is out of range,
  and `panic` itself.

## Limits

The check knows the functions of std2 by name. It doesn't report:

- a call of a function of the program's own that panics, or that calls one of
  these;
- the checks the compiler inserts: a subscript of an array or a slice, an
  integer division, and arithmetic with `-fsafecxx-overflow-panic`;
- a type's own `display` implementation that leaves `try_fmt` as the default,
  which panics when `try_format` calls it and memory runs out.

## Options

`AllocationFailure`

: When `true`, also reports the functions that panic only when memory runs
  out, such as `push_back`, `reserve`, `append`, a `box` or `rc` made from a
  value, and a copy made with `cpy`, with the `try_` function that reports it.
  A function that is reported anyway then names running out of memory as a
  second reason. Default is `false`.
