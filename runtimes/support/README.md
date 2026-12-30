# Runtimes Support Library (rts)

This library contains ADTs that can be used by multiple runtimes to avoid code
duplication for commonly needed helper classes and methods.

Its main purpose is to
- avoid code duplication
- have no link-time dependency on the C++ STL
- have no link-time dependency on llvm / the llvm ADTs

CMake:
- build target: `llvm-runtimes-support`
- test target: `check-runtimes-support` - included by `check-runtimes`, and can
  be run individually in `runtimes/runtimes-bins`

Current design decisions:
- header-only to avoid cross-project linking steps.
- no includes of C or C++ standard library headers, so that the rts can be used
  where these are unavailable (within `libc`, for example). The exception is
  MSVC, which lacks the compiler builtins and uses `<string.h>` instead.
- no forced link-time dependency on the C stdlib: the rts classes take their
  necessary dependencies (e.g. allocation/deallocation of memory) from a type
  `Ops` that the consumer passes as a template argument (see
  `llvm-rts/ADT/Ops.h`).
  `llvm_rts::DefaultMemoryOps` provides memory operations based on compiler
  builtins that may lower to calls to `memcpy`, `memcmp` and `strlen`. A
  consumer that must not call these (`libc`, for example) provides its own.
- all declarations are in the namespace `llvm_rts` and are the same for every
  consumer. Every consumer passes an `Ops` type of its own, so that its
  instantiations don't clash with those of other runtimes that use different
  operations or check settings. Nothing in `llvm_rts` may depend on a
  consumer's configuration by other means, such as macros.
- no dependency on specific allocators: can be used with stdlib allocators, or
  with OpenMP allocators, for example. Current restriction: over-aligned types
  (aka, usually alignment > 16B) aren't supported at the moment.
