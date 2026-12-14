# Safe C++ adapter kit

`safecxx_adapter_kit.py` turns the fork's port report into the code that lets a
C++ module move to Rust one function at a time. Each function is called across
a C ABI in both directions:

- Rust calls C++ through generated shims while a function is still C++.
- C++ calls Rust through generated forwarders once it is ported.

Calls recorded through the shims are replayed against the Rust port to check it.

## Running it

```sh
clang -std=c++20 -fsyntax-only -Xclang -fsafecxx-port-report=report.json module.cpp
python3 safecxx_adapter_kit.py report.json -I module.h -o kit
```

Several reports, one per translation unit, can be given at once. A function
declared in a shared header is listed once. `-I` names the headers that the
generated C++ includes. `--prefix` (default `skit`) prefixes every generated C
symbol and the crate name (`<prefix>_port`).

## What it writes

| File | Contents |
| --- | --- |
| `kit.json` | Each function: whether it crosses the boundary (`bridged`) and why not; whether it fits a plain C interface (`c_path`); whether calls to it can be replayed (`replayable`); its shim and export symbols; its C parameters; and, for a returned borrow, the parameters it borrows from (`result_borrows_from`). Each type: `plain`, `opaque` or neither. |
| `cxx/safecxx_kit.h` | A C header: mirrors of plain structs, opaque handle typedefs, the shims (`skit_<name>`) and the Rust exports (`skit_rs_<name>`). |
| `cxx/safecxx_kit.cpp` | `extern "C"` shims that call the C++ functions. Static assertions check the C mirrors against the C++ layouts. With `SAFECXX_KIT_RECORD` defined, each call appends a JSON line to the file named by `$SAFECXX_KIT_RECORD`. |
| `cxx/safecxx_kit_forward.cpp` | C++ definitions that forward to the Rust exports. Each is compiled only when `SKIT_FORWARD_<name>` (or `SKIT_FORWARD_ALL`) is defined. |
| `rust/` | A Cargo crate with no dependencies; see below. |

## The Rust crate

The crate has these modules:

- `types`: `#[repr(C)]` mirrors of the plain structs, and zero-sized opaque handles for other classes. Namespaces become modules.
- `ffi`: declarations of the shims.
- `cxx`: safe wrappers over the shims, with the report's Rust signatures and lifetimes. Ported code calls these for functions that are still C++.
- `port`: one stub per function. Methods are in `impl` blocks on their types. The module has `#![forbid(unsafe_code)]`. A stub's body calls `crate::cxx` until it is ported.
- `exports`: the port as `#[no_mangle] extern "C"` functions with the shims' C signatures.
- `json` and `replay`: replay of recorded calls, used by the `replay` binary (`replay calls.jsonl`). The binary exits non-zero on a mismatch.

`build.rs` links the C++ side when these are set:

- `SAFECXX_KIT_LIB_DIR`: the directory of the static libraries.
- `SAFECXX_KIT_LIBS`: their names, comma-separated.
- `SAFECXX_KIT_CXX_RUNTIME` (default `stdc++`): the C++ runtime library.

## Porting one function

1. Build the C++ module and `cxx/safecxx_kit.cpp`, with `SAFECXX_KIT_RECORD` defined, into a static library.
2. Drive the module through the shims with `SAFECXX_KIT_RECORD=calls.jsonl` to record calls.
3. Build the crate against the library. `replay calls.jsonl` passes while every stub calls C++.
4. Write the function's Rust body in `port.rs`, and replay until it passes.
5. Remove the C++ definition, and compile `safecxx_kit_forward.cpp` with `SKIT_FORWARD_<name>`. C++ callers now run the Rust code.

Forwarding a function whose stub still calls C++ makes the two call each other forever.

## What crosses the boundary

| Rust type in the report | At the C boundary |
| --- | --- |
| `bool`, `i8`–`i64`, `u8`–`u64`, `f32`, `f64` | the fixed-width C type |
| a plain struct by value | its C mirror, by value |
| `&T`, `&mut T` of a scalar, plain struct or opaque class | `const T*`, `T*` |
| `&[T]`, `&mut [T]` of a scalar or plain struct | pointer and `size_t` length |
| `&self`, `&mut self` | a `self_` pointer as the first parameter |
| a returned `&T` / `&mut T` | a pointer; `kit.json` names the parameters it borrows from |
| `Vec<T>` by value, `&Vec<T>` | pointer and `size_t` length |
| `String` by value, `&String`, `&str` | `const char*` and `size_t` length (UTF-8) |
| a returned `Vec<T>` or `String` | `skit_buf { void* ptr; size_t len; }` |
| `Box<T>` | `T` by value |
| `Option<T>` | `skit_opt_<T> { bool some; T value; }` |

A plain struct is portable, trivially copyable, and has no lifetime or type
parameters. Its fields are scalars, other plain structs, or fixed arrays of
those. A portable class that isn't plain is opaque: it crosses only by
reference, and calls that pass it can't be replayed.

Owned library values cross as copies of their contents, so their element or
payload type must be a scalar or a plain struct. The receiving side builds its
own value from the contents: a `std2::vector` or a `Vec`, a `std2::string` or
a `String`. A borrowed `Vec` or `String` is copied in for the call. A returned
`skit_buf` is allocated with `malloc` by the side that returns it, and the
receiver frees it with `free`. A C++ string passed to Rust must be UTF-8.

These don't cross yet, and `kit.json` gives the reason for each:

- owned values of other types (`Vec<String>`, `Option<Vec<T>>`, `Rc`, …);
- `&mut Vec<T>` and `&mut String`;
- choice types;
- generic functions;
- constructors and operators;
- raw pointers and legacy references;
- returned slices and `&str`.

## Fit with a plain C interface

`c_path` marks the functions whose C signature uses only these shapes:

- scalars;
- structs of scalars, by value;
- one `&mut` scalar as an out parameter;
- `&[u8]` / `&mut [u8]` as pointer and length.

Tools that port C libraries handle these shapes. Member functions are never on
the C path.
