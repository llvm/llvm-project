```{title} clang-tidy - performance-noexcept-move-trait
```

# performance-noexcept-move-trait

Flags user types whose move constructor is not marked `noexcept` at the
point where the compiler is asked whether the move is `noexcept`, i.e. at
instantiations of `std::is_nothrow_move_constructible` /
`std::is_nothrow_move_constructible_v`, and at calls to
`std::move_if_noexcept`.

In those contexts the missing `noexcept` silently downgrades a move into a
copy: `std::vector` growth, `std::optional<T>` / `std::variant<T>`
operations, and any hand-written code that forwards through
`std::move_if_noexcept` all copy the object instead of moving it. The cost
is invisible at the call site.

```c++
struct Buffer {
  Buffer(Buffer&&) /* missing noexcept */ { /* ... */ }
};

// Warning at the trait instantiation, not at Buffer's declaration:
// standard-library code at this point will fall back to copying.
bool b = std::is_nothrow_move_constructible<Buffer>::value;
std::vector<Buffer> v;
v.push_back({});   // growth copies instead of moving
```

Fix by annotating the move constructor with `noexcept` (or
`noexcept(cond)` with a condition that evaluates to `true` for the
instantiated type).

## Relation to `performance-noexcept-move-constructor`

{doc}`performance-noexcept-move-constructor <noexcept-move-constructor>`
is declaration-driven: it flags every move constructor that lacks
`noexcept`, regardless of whether anything downstream cares. This check
is instantiation-driven: it fires only where the missing `noexcept`
actually causes standard-library code to fall back to copying. The two
are complementary; enable this one for a low-noise signal and the
declaration-driven one for sweeps.

Implicit move constructors (which are usually `noexcept`), deleted move
constructors, and types from system headers are not flagged.
