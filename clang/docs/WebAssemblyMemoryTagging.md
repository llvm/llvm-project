# WebAssembly Memory Tagging


## Introduction

WebAssembly memory tagging is an experimental memory-safety mechanism for
WebAssembly that applies the lock-and-key model of hardware memory tagging
(such as Arm Memory Tagging Extension, MTE) to WebAssembly's linear memory,
stack, heap, and globals. It is described in:

> Shengdun Wang and Aravind Prakash. **"WebAssembly Memory Tagging."** In
> *Proceedings of the 2025 ACM Cloud Computing Security Workshop (CCSW '25)*,
> pages 63–79, 2025. DOI:
> [10.1145/3733812.3765536](https://dl.acm.org/doi/10.1145/3733812.3765536).

The paper proposes extending the WebAssembly instruction set with `memtag.*`
instructions and using them from the compiler and runtime to:

- Assign tags to memory at 16-byte granularity and carry the expected tag in
  the upper bits of pointers.
- Detect spatial memory errors such as out-of-bounds accesses across 16-byte
  allocation granules.
- Detect temporal memory errors such as use-after-free, use-after-return, and
  double-free when tags are changed on allocation, scope exit, or deallocation.
- Detect null-pointer dereferences by assigning a non-zero tag to the memory at
  address zero when a module is instantiated.

Detection is probabilistic: a stale or forged pointer only traps if its tag
differs from the allocation tag. Memory tagging also does not detect all memory
errors, such as intra-object overflows or type confusion. It reduces the
effectiveness of exploitation rather than providing deterministic memory
safety.

The implementation in this tree is an experimental draft. The instruction
encodings, names, and ABI are not standardized and may change. Compiler and
linker support alone is not sufficient to run tagged programs: the
WebAssembly VM, module loader, and memory allocator must also implement the
instructions and tag metadata.

## Design

The paper uses a 16-byte tag granule, matching Arm MTE. For each granule, the
runtime stores an allocation tag in metadata (a shadow memory region that is
not directly addressable by the WebAssembly program). A pointer access checks
the pointer's tag against the allocation tag for the accessed granule.

The tag width is a VM/runtime choice:

- **Wasm64:** The paper's software implementation uses 8-bit tags. With
  uniformly random tags, the probability of detecting an invalid access is
  99.61%, and the theoretical shadow-memory overhead is about 6.25% (one byte
  per 16-byte granule).
- **Wasm32:** The paper's implementation uses 4-bit tags, leaving 28 bits for
  addressing and reducing the usable addressable memory to about 256 MiB with
  that pointer layout. Four-bit tags have a 93.75% detection probability for a
  random tag; the paper also reports lower detection when tags are reused by
  allocator alternation.
- **Arm MTE acceleration:** On CPUs with MTE, the paper's prototype translates
  WebAssembly memory-tagging instructions to MTE. It maps the 4-bit tag into
  pointer bits 56–59 and uses the host base address; the prototype uses a
  looped-buffer implementation to avoid entropy-generation overheads.

The paper's prototype modifies LLVM, wasi-libc, and WAVM. The LLVM changes add
the `memtag.*` instructions to the WebAssembly backend and enable Clang's
`-fsanitize=memtag` infrastructure for WebAssembly. In the paper's design,
release checks the first byte of an access and debug checks both the first and
last bytes to catch accesses that cross a tag granule. Changing between these
checking modes does not change the ABI.

The paper reports average runtime overheads of 48.91% for Wasm64 and 72.38% for
Wasm32 in pure software, reduced to 5.71% and 18.05% respectively on Arm
MTE-enabled CPUs. It also compares the mechanism against AddressSanitizer and
includes a case study on real-world CVEs.

## Status in This LLVM Tree

This tree contains the compiler and linker side of the Wasm memory-tagging
prototype:

- TableGen definitions for 20 `memtag.*` instructions and their LLVM
  intrinsics.
- Clang builtins for invoking the instructions directly.
- LLVM IR passes that tag stack allocations and global variables when the
  corresponding sanitizer is enabled.
- `wasm-ld` support for synthesizing a `memtag.globals` custom section that
  describes tagged globals to the runtime.
- A Wasm subtarget feature named `memory-tagging` (internally
  `FeatureMemtag`/`HasMemtag`), exposed as `-mmemory-tagging` and
  `-mno-memory-tagging`, `+memory-tagging`/`-memory-tagging`, and the
  `__wasm_memory_tagging__` predefined macro. The `memtag.*` instructions are
  gated by this feature.

The following pieces are still experimental or intentionally incomplete:

- **No runtime or allocator is included.** WebAssembly VMs, module loaders,
  and allocators (for example, a modified wasi-libc) must implement the
  instructions and shadow memory. Clang does not link a Wasm memory-tagging
  sanitizer runtime.
- **Heap tagging is not implemented by the Clang/LLVM passes here.**
  `-fsanitize=memtag` accepts `memtag-heap` through the common sanitizer flag
  handling, but the Wasm backend only instruments stack allocations and globals.
  Heap tagging is the responsibility of the allocator/runtime.
- **`-fsanitize-memtag-mode` does not affect Wasm code generation.** The
  driver validates `-fsanitize-memtag-mode=sync` and `async`, but the setting
  has no effect on the Wasm backend or linker.
- **The Wasm driver ignores hardware-MTE options.** On Wasm, Clang suppresses
  the diagnostic that otherwise requires the target hardware feature for
  `-fsanitize=memtag-stack` and omits the non-Wasm linker options
  `-z memtag-mode=...`, `-z memtag-heap`, and `-z memtag-stack`.
- **The instruction set is a draft.** The encodings used here may conflict
  with or be replaced by a future WebAssembly proposal. `memtag.randommask*`
  and `memtag.addstore*` were removed from this prototype because the VM chooses
  tags and the exclusion-mask operations had no role in the current design;
  their opcode slots are left unused.
- **`memtag.add` is a placeholder.** Its semantics do not assume a particular
  tag width or tag arithmetic model. The `memtag.hint` family is the preferred
  way to request a derived tag, and a VM is free to ignore hints.

## Usage

Compile and link with `-fsanitize=memtag`:

```console
% clang --target=wasm32-unknown-unknown -O1 -g -fsanitize=memtag program.c -o program.wasm
% clang --target=wasm64-unknown-unknown -O1 -g -fsanitize=memtag program.c -o program.wasm
```

`-fsanitize=memtag` is the group consisting of `-fsanitize=memtag-stack`,
`-fsanitize=memtag-heap`, and `-fsanitize=memtag-globals`. The Wasm backend
instruments functions marked with `SanitizeMemTag` and globals marked with the
`sanitize_memtag` metadata. Because the backend instructions require the
feature, the driver automatically passes `+memory-tagging` to the compiler when
a memory-tagging sanitizer is enabled. The driver rejects combining
`-fsanitize=memtag` with `-fsanitize=address` or `-fsanitize=hwaddress`.

The feature can also be controlled explicitly with `-mmemory-tagging` and
`-mno-memory-tagging`, or with `+memory-tagging`/`-memory-tagging` target
features, and enabling it defines `__wasm_memory_tagging__`. Like other
WebAssembly features, an enabled feature sets the `wasm-feature-memory-tagging`
module flag and causes `"memory-tagging"` to be recorded in the emitted module's
`target_features` custom section. Runtimes can inspect that feature list to
require memory tagging or reject modules that do not declare it.

The resulting module is only executable on a VM that implements the
`memtag.*` instructions and the required runtime metadata handling. In
particular, the final module must be processed by a runtime or loader that
assigns tags to stack memory at execution time, to heap memory in the
allocator, and to globals listed in the linker's descriptor section.

## Compiler Instrumentation

### Stack Tagging

The `WebAssemblyStackTagging` pass runs on each function that has the
`SanitizeMemTag` function attribute.

- Each instrumented `alloca` is aligned and padded to a multiple of 16 bytes.
- A tagged pointer is produced for the allocation. For a single instrumented
  allocation the pass uses `memtag.random`/`memtag.randomstore`, and for
  multiple allocations it generates one base tag with `memtag.random` and uses
  `memtag.hint`/`memtag.hintstore` with the base pointer and a per-allocation
  index. Hints let the VM choose a tag without requiring a new random tag per
  allocation, but the VM may ignore them.
- When the allocation has a single provable lifetime interval whose start
  dominates all uses, the pass can combine tag generation and tag storage into
  `memtag.randomstore` or `memtag.hintstore`. Otherwise it stores the tag for
  each lifetime interval using `memtag.store`.
- At reachable exits and lifetime ends, the pass calls `memtag.untagstore` for
  the allocation's aligned size, preventing stale accesses after the stack
  slot is reused or the function returns.
- If the function calls a function that may return twice (for example,
  `setjmp`/`longjmp`), lifetime analysis is not used; the pass emits a tag store
  near the allocation and untags on each return path.
- LLVM debug records are annotated with the tag assigned to each allocation.

The pass currently uses fixed 16-byte granules. It emits the non-zeroing store
forms; the zeroing forms (`*z`) are available to runtimes and allocators that
want to clear memory as part of tagging.

### Global Tagging

The `WebAssemblyGlobalsTagging` pass runs on the whole module and processes
defined `GlobalVariable` objects marked `sanitize_memtag`.

- Eligible globals are padded to a multiple of 16 bytes (with zero-initialized
  padding) and aligned to 16 bytes. Their `unnamed_addr` attribute is cleared
  so identical constants are not merged by ICF, since tagged globals receive
  distinct runtime tags.
- Declarations, constant globals, thread-local globals, and names starting
  with `llvm.` are not tagged and have their `sanitize_memtag` metadata removed.
- A global that is transitively used by another global's initializer or by an
  alias is left untagged. Such uses require a link-time constant and cannot be
  replaced with a pointer materialized at runtime.
- Every use of a tagged global in a function is rewritten to use a pointer
  returned by a single `memtag.load` call at the function's entry. Constant
  expressions that reference tagged globals are materialized as instructions
  so their operands can be replaced with the runtime-tagged pointer.

The tag for a global is assigned by the runtime when the module is
instantiated; the compiler does not pick tag values for globals.

### Linker Descriptor: `memtag.globals`

Tagged data symbols are marked with the Wasm object-file symbol flag
`WASM_SYMBOL_MEMTAG` (`0x400`); in assembly, the symbol attribute is emitted as
`.memtag`.

When `wasm-ld` produces a final non-relocatable, non-PIC module, it collects
live defined data symbols with the memtag flag, including local symbols that do
not appear in the Wasm global symbol table. It sorts and deduplicates the
`(address, size)` pairs and synthesizes a custom section named
`memtag.globals`. The payload is:

1. `ULEB128(1)` — format version.
2. `ULEB128(count)` — number of tagged globals.
3. `count` pairs of `ULEB128(address)`, `ULEB128(size)`, sorted by address.

The section is omitted if there are no tagged globals. It is also omitted for
relocatable or PIC outputs, because final addresses are not known at that link
step and must be assigned by a later link or loader.

A runtime reads this section during instantiation, assigns a tag to each listed
global region, and implements `memtag.load` so that pointers to globals carry
the assigned tag. This is the Wasm counterpart of the globals descriptor
emitted for AArch64 MTE.

## Instructions and Builtins

All instructions take a leading `i32` immediate named `tableidx` in the LLVM
TableGen definitions; currently generated code passes `0`. Pointer operands
and pointer results use the target's address size: `i32` for wasm32 and `i64`
for wasm64. In the intrinsic names, the address-sized integer type is encoded
with an `.i32` or `.i64` suffix where applicable. The corresponding Clang
builtins are named `__builtin_wasm_memtag_<operation>` and take the `tableidx`
immediate as their first argument.

Store-like instructions accept an address-sized byte count referred to as
`b16`. It is not required to be a literal 16: the runtime aligns it down to a
multiple of the 16-byte granule, `(b16 >> 4) << 4`. The `z` variants also zero
the aligned memory range.

| Instruction | Opcode | Clang builtin | Description |
| --- | --- | --- | --- |
| `memtag.status` | `0xFC20` | `__builtin_wasm_memtag_status` | Returns a VM-defined memory-tagging status value. |
| `memtag.extract` | `0xFC21` | `__builtin_wasm_memtag_extract` | Extracts the tag value from a pointer. |
| `memtag.insert` | `0xFC22` | `__builtin_wasm_memtag_insert` | Returns a pointer with its tag replaced by the given tag value. |
| `memtag.tagbits` | `0xFC23` | `__builtin_wasm_memtag_tagbits` | Returns the number of tag bits used by the VM. |
| `memtag.startbit` | `0xFC24` | `__builtin_wasm_memtag_startbit` | Returns the bit position where the pointer tag starts. |
| `memtag.copy` | `0xFC25` | `__builtin_wasm_memtag_copy` | Copies the tag from the source pointer to the destination pointer. |
| `memtag.sub` | `0xFC26` | `__builtin_wasm_memtag_sub` | Subtracts two pointers while ignoring their tags. |
| `memtag.load` | `0xFC27` | `__builtin_wasm_memtag_load` | Loads the allocation tag for the memory at the pointer and returns the pointer carrying that tag. |
| `memtag.untag` | `0xFC28` | `__builtin_wasm_memtag_untag` | Returns a pointer with its tag cleared. |
| `memtag.untagstore` | `0xFC29` | `__builtin_wasm_memtag_untagstore` | Stores an untagged tag over the memory range and returns an untagged pointer. |
| `memtag.untagstorez` | `0xFC2A` | `__builtin_wasm_memtag_untagstorez` | Like `memtag.untagstore`, but also zeroes the memory range. |
| `memtag.store` | `0xFC2B` | `__builtin_wasm_memtag_store` | Stores the tag from the pointer over the memory range. |
| `memtag.storez` | `0xFC2C` | `__builtin_wasm_memtag_storez` | Like `memtag.store`, but also zeroes the memory range. |
| `memtag.random` | `0xFC2D` | `__builtin_wasm_memtag_random` | Generates a random tag and returns a pointer carrying it without storing the tag to memory. |
| `memtag.randomstore` | `0xFC2E` | `__builtin_wasm_memtag_randomstore` | Generates a random tag, stores it over the memory range, and returns a pointer carrying it. |
| `memtag.randomstorez` | `0xFC2F` | `__builtin_wasm_memtag_randomstorez` | Like `memtag.randomstore`, but also zeroes the memory range. |
| `memtag.add` | `0xFC33` | `__builtin_wasm_memtag_add` | Adds an address offset and a tag offset to a tagged pointer. Placeholder; does not prescribe a tag width or arithmetic model. |
| `memtag.hint` | `0xFC36` | `__builtin_wasm_memtag_hint` | Derives a hinted tag for a pointer using a source pointer, hint address, and index. The VM may ignore the hint. |
| `memtag.hintstore` | `0xFC37` | `__builtin_wasm_memtag_hintstore` | Performs a hinted tag store over the memory range and returns the hinted pointer. |
| `memtag.hintstorez` | `0xFC38` | `__builtin_wasm_memtag_hintstorez` | Like `memtag.hintstore`, but also zeroes the memory range. |

The IR intrinsics are declared under the `llvm.wasm.memtag.*` prefix. Their
memory attributes reflect the operation: pure pointer/integer operations have
`IntrNoMem`, `memtag.load` reads memory (`IntrReadMem`), store variants write
memory (`IntrWriteMem`), and the random variants have side effects and are not
removable. The instructions carry `Requires<[HasMemtag]>` (the
`memory-tagging` subtarget feature), so LLVM only selects them when
`+memory-tagging` is enabled. The instruction-selection tests pass
`-mattr=+memory-tagging`.

## Runtime Requirements

To execute modules produced by this toolchain, a Wasm runtime and toolchain
need to provide:

- **Execution of the `memtag.*` instructions.** The VM must implement tag
  extraction/insertion, tag loads and stores, tag-aware pointer operations, and
  the zeroing behavior of `*z` variants. A VM may choose its own tag width and
  whether it ignores hints, but must still preserve the zeroing behavior.
- **Shadow tag memory with 16-byte granules.** Every allocation and memory
  region must have an allocation tag associated with each 16-byte granule.
  Accesses check the pointer's tag against the relevant granule tag.
- **Stack instrumentation support.** The LLVM stack-tagging pass emits
  `memtag.random*`, `memtag.hint*`, `memtag.store*`, and `memtag.untagstore*`
  sequences; the runtime must implement those operations with matching tag
  semantics so that stack reuse and returns clear or change tags as requested.
- **Global descriptor processing.** The module loader must read the
  `memtag.globals` custom section, assign tags to the listed global ranges,
  and make `memtag.load` return pointers carrying the corresponding tags.
- **Heap and null-page tagging.** The allocator used by the program (for
  example, a modified wasi-libc allocator) must tag new allocations, validate
  and clear/reassign tags on deallocation, and the runtime should assign a
  non-zero tag to address zero. These runtime pieces are outside this LLVM
  change set; without them, only parts of the instrumentation take effect.

## Current Limitations

- Tag widths, pointer bit positions, and tag checking modes are defined by the
  VM/paper prototype; LLVM does not assume that wasm32 uses four bits or
  wasm64 uses eight bits.
- The implementation is probabilistic and 16-byte-granular. It cannot detect
  all out-of-bounds accesses within a granule or all type-confusion bugs.
- Current stack and global passes use the non-zeroing instruction forms.
- `-fsanitize=memtag` on Wasm enables the `memory-tagging` target feature and
  emits the `"memory-tagging"` feature in `target_features`, but it does not
  link a memory-tagging runtime. The driver's `-fsanitize-memtag-mode` setting
  is not propagated to Wasm code generation or the Wasm linker.
- `wasm-ld` omits the `memtag.globals` section for relocatable and PIC outputs;
  those outputs need a later link or loader step to produce final addresses.
- Globals used in initializers or aliases remain untagged.
- The instruction names, opcodes, and descriptor format are experimental and
  may change as the design is standardized.
