<!-- This document is written in Markdown and uses extra directives provided by
MyST (https://myst-parser.readthedocs.io/en/latest/). -->

<!-- If you want to modify sections/contents permanently, you should modify both
ReleaseNotes.md and ReleaseNotesTemplate.txt. -->

# LLVM {{env.config.release}} Release Notes


::::{only} PreRelease
:::{warning} These are in-progress notes for the upcoming LLVM {{env.config.release}}
             release. Release notes for previous releases can be found on
             [the Download Page](https://releases.llvm.org/download.html).
:::
::::

## Introduction

This document contains the release notes for the LLVM Compiler Infrastructure,
release {{env.config.release}}.  Here we describe the status of LLVM, including
major improvements from the previous release, improvements in various subprojects
of LLVM, and some of the current users of the code.  All LLVM releases may be
downloaded from the [LLVM releases web site](https://llvm.org/releases/).

For more information about LLVM, including information about the latest
release, please check out the [main LLVM web site](https://llvm.org/).  If you
have questions or comments, the [Discourse forums](https://discourse.llvm.org)
is a good place to ask them.

Note that if you are reading this file from a Git checkout or the main
LLVM web page, this document applies to the *next* release, not the current
one.  To see the release notes for a specific release, please see the
[releases page](https://llvm.org/releases/).

## Non-comprehensive list of changes in this release

<!-- For small 1-3 sentence descriptions, just add an entry at the end of
this list. If your description won't fit comfortably in one bullet
point (e.g. maybe you would like to give an example of the
functionality, or simply have a lot to talk about), see the comment below
for adding a new subsection. -->

* ...

<!-- If you would like to document a larger change, then you can add a
subsection about it right here. You can copy the following boilerplate:

### Special New Feature

Makes programs 10x faster by doing Special New Thing.
-->

### Changes to the LLVM IR

* The `optnone` function attribute now implies `noinline`, and no longer
  requires `noinline` to be present on the same function. `optnone` may now
  be combined with `alwaysinline`, in which case `alwaysinline` takes
  precedence and the function is inlined. Use `Function::isNoInline()` or
  `CallBase::isNoInline()` to query whether a function or call should not be
  inlined.

* LLVM now assigns persistent print IDs to metadata nodes. Reusing these IDs
  avoids repeated module-wide scans to rebuild metadata numbering, which can
  significantly speed up debug and pass printing on large modules. Keeping
  the IDs stable also makes repeated output easier to compare: unchanged
  metadata keeps the same number as passes modify the module. The numbering
  and definition order can differ from earlier releases, so tests of
  intermediate output may need updated expectations.

  LLVM's standard final-output paths renumber metadata in canonical order.
  This gives consecutive IDs with no gaps and makes the final IR easier to
  read. C++ clients that call `Module::print()` directly do not renumber
  automatically. For final IR output, these clients should call
  `Module::renumberMetadataForAssembly()` immediately before printing. Keep
  persistent IDs for intermediate dumps so their numbering remains stable.

  Standalone metadata printing now uses numbered definitions such as
  `!1 = !DIFile(...)` instead of pointer-based forms such as
  `<0x...> = !DIFile(...)`. Tools and tests that compare such output may need
  updating.

* Added `llvm.vector.reduce.fmaximumnum` and `llvm.vector.reduce.fminimumnum`
  intrinsics, the reduction variants of `llvm.maximumnum` and
  `llvm.minimumnum`.
* Added `llvm.smulh` and `llvm.umulh` intrinsics for signed and unsigned
  multiply returning the high-order half of the 2N-bit product of iN operands.
* Added `nofreeobj` attribute for attributes and returns, which forbids
  freeing the underlying object (as opposed to only frees through that specific
  pointer). Renamed `!nofree` metadata to `!nofreeobj`, as it has the same
  semantics.
* The following VP intrinsics have been removed:
  * `llvm.vp.select.*`
  * `llvm.vp.add.*`
  * `llvm.vp.sub.*`
  * `llvm.vp.mul.*`
  * `llvm.vp.ashr.*`
  * `llvm.vp.lshr.*`
  * `llvm.vp.shl.*`
  * `llvm.vp.or.*`
  * `llvm.vp.and.*`
  * `llvm.vp.xor.*`
  * `llvm.vp.abs.*`
  * `llvm.vp.smax.*`
  * `llvm.vp.smin.*`
  * `llvm.vp.umax.*`
  * `llvm.vp.umin.*`
  * `llvm.vp.copysign.*`
  * `llvm.vp.minnum.*`
  * `llvm.vp.maxnum.*`
  * `llvm.vp.minimum.*`
  * `llvm.vp.maximum.*`
  * `llvm.vp.fadd.*`
  * `llvm.vp.fsub.*`
  * `llvm.vp.fmul.*`
  * `llvm.vp.fdiv.*`
  * `llvm.vp.frem.*`
  * `llvm.vp.fneg.*`
  * `llvm.vp.fabs.*`
  * `llvm.vp.sqrt.*`
  * `llvm.vp.fma.*`
  * `llvm.vp.fmuladd.*`
  * `llvm.vp.trunc.*`
  * `llvm.vp.zext.*`
  * `llvm.vp.sext.*`
  * `llvm.vp.fptrunc.*`
  * `llvm.vp.fpext.*`
  * `llvm.vp.fptoui.*`
  * `llvm.vp.fptosi.*`
  * `llvm.vp.uitofp.*`
  * `llvm.vp.sitofp.*`
  * `llvm.vp.ptrtoint.*`
  * `llvm.vp.inttoptr.*`
  * `llvm.vp.fcmp.*`
  * `llvm.vp.icmp.*`
  * `llvm.vp.ceil.*`
  * `llvm.vp.floor.*`
  * `llvm.vp.rint.*`
  * `llvm.vp.nearbyint.*`
  * `llvm.vp.round.*`
  * `llvm.vp.roundeven.*`
  * `llvm.vp.roundtozero.*`
  * `llvm.vp.lrint.*`
  * `llvm.vp.llrint.*`
  * `llvm.vp.bitreverse.*`
  * `llvm.vp.bswap.*`
  * `llvm.vp.ctpop.*`
  * `llvm.vp.ctlz.*`
  * `llvm.vp.cttz.*`
  * `llvm.vp.sadd.sat.*`
  * `llvm.vp.uadd.sat.*`
  * `llvm.vp.ssub.sat.*`
  * `llvm.vp.usub.sat.*`
  * `llvm.vp.fshl.*`
  * `llvm.vp.fshr.*`
  * `llvm.vp.is.fpclass.*`

  These intrinsics previously only set masked-off lanes to poison, and will be
  automatically upgraded to their non-VP equivalent.  On RISC-V the VL optimizer
  should automatically infer `vl` in most cases from a store or reduction
  instruction, so passing around an explicit EVL operand shouldn't be required.
  If needed a "root" EVL can be synthesized with `llvm.vp.merge`, e.g:

  ```llvm
  %x = add <vscale x 2 x i32> %y, %z
  %res = call <vscale x 2 x i32> @llvm.vp.merge(<vscale x 2 x i32> %x, <vscale x 2 x i32> poison, <vscale x 2 x i1> splat (i1 true), i32 %evl)
  ```

  The `llvm.vp.merge` will be folded away but the `%evl` will be propagated to
  the add instruction.

* The `llvm.strip.invariant.group` intrinsic has been removed. It existed to
  work around a bug relating to replacement of pointers with different
  provenance based on dominating equality conditions, and is no longer needed.

* Introduced the generic `!atomic.ignore.denormal.mode` metadata for
  floating-point `atomicrmw` instructions, generalizing the previously
  AMDGPU-specific `!amdgpu.ignore.denormal.mode`.

* Added the `bitinsert` and `bitextract` instructions for bit-range
  manipulation on byte type values.

* The verifier now rejects a `"wchar_size"` module flag whose value is not
  positive.

### Changes to LLVM infrastructure

* `cl::ParseCommandLineOptions` no longer recognizes library options declared in TableGen, which include most CodeGen, MC, and target options.
  A tool that passes them, such as through `-mllvm`, parses them with `cl::parseCommandLineOptions` into a `cl::LibraryOptionsContext`, assigns it to each `LLVMContext` with `getLibraryOptions().assign()`, and sets `MCTargetOptions::LibraryOptions` to it.

* Removed `mc::RegisterMCTargetOptionsFlags` and `codegen::RegisterCodeGenFlags`.
  A tool that created either now passes `mc::getToolOptions()` or `codegen::getToolOptions()` to `cl::parseCommandLineOptions`.

* Removed `TargetOptions::FloatABIType`. The soft float ABI should be
  controlled by setting the `"float-abi"` module flag.

* Removed `TargetOptions::ExceptionModel`. The exception model should
  be controlled by setting the `"exception-model"` module flag.

* Removed `TargetOptions::EABIVersion` and the `llc`/`opt` `-meabi` flag. The
  GNU-vs-EABI distinction is now derived entirely from the target triple's
  environment (e.g. `arm-none-gnueabi` vs `arm-none-eabi`).

* Removed `TargetOptions::DebuggerTuning` and the `llc`/`opt`
  `-debugger-tune=` flag. The debugger to tune debug info for is now
  controlled by setting the `"debugger-tuning"` module flag.

* Replaced `TargetOptions::EnableMachineFunctionSplitter` with
  `TargetOptions::FunctionSplitting`, and the `-split-machine-functions` and
  `-enable-split-machine-functions` flags with
  `-function-splitting={none,bbsections,all}`.
  * Backend tools (`llc`, `opt`, LTO plugin options and libLTO debug options):
    use `-function-splitting=all` for the previous behavior.
  * Clang and Flang: `-fsplit-machine-functions` is unchanged and remains the
    recommended spelling. `-mllvm -enable-split-machine-functions` should be
    replaced with `-fsplit-machine-functions` or
    `-mllvm -function-splitting=all`.

* Merged the `MachineFunctionSplitter` pass into the `BasicBlockSections`
  pass, which now performs all function splitting: it uses the basic block
  sections profile where available, and the PGO/AutoFDO profile elsewhere (with
  `-function-splitting=all`). `createMachineFunctionSplitterPass()` and the
  `machine-function-splitter` pass name are removed;
  `createBasicBlockSectionsPass()` takes a `SplitWithPGO` argument instead.

* Removed the legacy pass manager's `RegionPass` and `RGPassManager` classes,
  which no longer had any users.

* Removed `LiveVariables` analysis

* Removed `MemorySSA::ensureOptimizedUses()`, which no longer had any users.
  Query `MemorySSAWalker::getClobberingMemoryAccess()` instead; it optimizes
  each `MemoryUse` on demand and caches the result. `print<memoryssa>` no
  longer optimizes uses before printing, and its `<no-ensure-optimized-uses>`
  option is removed; use `print<memoryssa-walker>` to print clobbers.

* `IRBuilder::CreateGEP()` and similar methods will now convert the GEP into a
  ptradd-compatible representation, using a sequence of `getelementptr i8` and
  `getelementptr [N x i8]` instructions. The `disableGEPCanonicalization()`
  method can be used to temporarily disable this behavior. This method exists
  only to allow incremental migration of LLVM IR tests, and will be removed in
  the near future.

### Changes to building LLVM

* The minimum required CMake version to build LLVM has been raised from 3.20.0
  to 3.31.0.

* A new `LLVM_ENABLE_LZMA` option (`ON`, `OFF` or `FORCE_ON`; default `ON`)
  controls whether LLVM links liblzma for xz decompression. It replaces LLDB's
  `LLDB_ENABLE_LZMA`, which is deprecated: a monorepo build maps it onto
  `LLVM_ENABLE_LZMA`, and it has no effect in a standalone LLDB build.

* The `tablegen()` CMake function has been renamed to `tablegen_internal()`.
  Projects invoking `llvm-tblgen` should use the new `llvm_tablegen(ofn ...)`
  in place of `tablegen(LLVM ofn ...)`, and projects invoking
  `mlir-src-sharder` the new `mlir_src_sharder(ofn ...)`.

* The DirectX backend is now an official target and has moved from
  `LLVM_ALL_EXPERIMENTAL_TARGETS` to `LLVM_ALL_TARGETS`. It is now built by
  default and no longer requires `LLVM_EXPERIMENTAL_TARGETS_TO_BUILD`.

* Clang and MLIR projects enabled implicitly as Flang dependencies now omit
  unrelated build and test targets. Installation retains the dependency
  libraries, headers, resources, and CMake targets needed by Flang. Explicitly
  enabling Clang or MLIR retains the project's complete build, test, and
  install behavior.

* With `CLANG_ENABLE_CIR=ON` and `mlir` in `LLVM_ENABLE_PROJECTS`,
  `find_package(Clang)` now looks for the associated MLIR CMake package
  before importing Clang's targets, so consumers no longer need to call
  `find_package(MLIR)` themselves and can do so in either order.
  As a consequence the consumer's project also sees the `MLIR_*` variables and
  targets, as it already does for Flang. When MLIR is only an implicit ClangIR
  dependency, its build-tree `MLIRConfig.cmake` now reports the package as not
  found with an explanatory message instead of succeeding with no targets;
  such a build never provided a usable MLIR SDK.

* When Clang is in the `LLVM_ENABLE_PROJECTS` list, it now compiles the
  experimental MLIR-Generator ClangIR by default. This functionality can
  increase the compile time and binary size of Clang significantly.  This can be
  disabled with `CLANG_ENABLE_CIR=OFF`, which wil disable the `-fclangir` flag
  in Clang.

* LLVM's documentation has largely been rewritten from [reStructuredText] to
  Markdown, and our Sphinx documentation build now has a hard dependency on the
  [`myst-parser` package]. Vendors packaging LLVM will need to install
  `myst-parser` to generate HTML or man page documentation. For convenience, we
  now release a `llvm_man_pages-${VER}.tar.xz` tarball if you need man page
  docs on a minimal system without Sphinx or `myst-parser`.

[reStructuredText]: https://devguide.python.org/documentation/markup/
[myst-parser package]: https://pypi.org/project/myst-parser/

### Changes to the Windows installer

* The project has migrated to MSI installers. Previous installations of LLVM,
  prior (and including) 23.1.0, must be manually uninstalled first, before
  installing this new release.

### Changes to TableGen

* `!cond` operator short-circuits at the first `true` condition.  Subsequent
  `condition : value` pairs, along with their corresponding side effects,
  are left unresolved.
* HwMode type expansion has been removed from CodeGenDAGPatterns. SelectionDAG
  and GlobalISel handle HwModes during instruction selection. FastISel does not
  support HwModes and will skip any patterns that use HwMode based types.

### Changes to Interprocedural Optimizations

- Interprocedural passes no longer rewrite the signature of functions marked
  `optnone`, so their argument list, return type, and calling convention are
  preserved. Interprocedural analysis and transformation of such functions is
  otherwise unaffected.

- The IR Outliner has been removed, due to lack of a maintainer and the presence
  of correctness issues.

- Added `-pgo-treat-zero-mismatch-as-cold` (off by default) to opt in to
  marking functions with hash mismatches whose recorded profile counters are
  all zero as cold (`entry_count = 0` and `cold` attribute) during PGO profile
  use.

- Added `-pgo-treat-missing-func={none,cold,hot}` (default `none`) to control
  how PGO profile use annotates instrumentable functions missing from the
  profile (`cold` sets `entry_count = 0` and `cold`; `hot` sets `hot`).

### Changes to Vectorizers

* The SLP vectorizer skips functions that have the new `llvm.slp.disable`
  metadata.

### Changes to the AArch64 Backend

* Added support for C2-Pro, C2-Ultra and Neoverse N4 CPUs.

* Added support for hardening return address signing against PACMAN attacks.
  Functions with the `"sign-return-address-harden"="load-return-address"`
  attribute perform a load from the return address before returning, reducing the
  cache side channel used to guess pointer authentication codes.

* The SelectionDAG Darwin ABI lowering of function arguments which are
  aggregates passed by value containing small integers less than 32 bits in
  size has been made consistent with the GlobalISel lowering of such arguments.
  This is an ABI-breaking change but is unlikely to have any observable effect
  from higher-level languages compiled through clang.

* Assembler/disassembler support has been added for Armv9.8-A (2026)
  architecture extensions.

* Added support for the `aarch64-unknown-uefi` target. It follows the Windows
  ARM64 ABI (calling convention, callee saved registers, stack probing and SEH
  unwind information) and produces PE/COFF objects.

* Added support for the Apple M6, A20 Pro, and S11 CPUs (exposed as,
  respectively, `apple-m6`, `apple-a20`, and `apple-s11`)

### Changes to the AMDGPU Backend

* Initial support for gfx1260

* Added a compiler workaround for async barrier arrivals on gfx1250 and gfx1251
  unless XNACK is explicitly disabled.

* Replaced `xnack` and `sramecc` target features with `amdgpu.xnack`
  and `amdgpu.sramecc` module flags.
* `llvm.amdgcn.make.buffer.rsrc` now accepts any integer width for its
  `numRecords` argument to account for targets that use 32-bit and 45-bit
  `numRecords` widths more accurately. If an integer of the incorrect width
  is used, it will be zero-extended or truncated as needed.

* These intrinsics have been removed in favour of `llvm.amdgcn.ballot`:
  * `llvm.amdgcn.icmp`
  * `llvm.amdgcn.fcmp`

* The AMDGPU buffer intrinsics that take their buffer resource (rsrc/V#)
  argument as a `<4 x i32>` are deprecated and will be removed in a future
  LLVM release.

  They all have `.ptr.` equivalents that take a `ptr addrspace(8)`, produced by
  `llvm.amdgcn.make.buffer.rsrc`, loaded directly from memory, or, if
  necessary, converted from an existing descriptor with
  `bitcast <4 x i32> %rsrc to i128` followed by `inttoptr i128 %i to ptr
  addrspace(8)`. To migrate, insert `ptr` after the `raw`/`struct` component of
  the intrinsic name; `llvm.amdgcn.s.buffer.load` is the sole exception and
  becomes `llvm.amdgcn.ptr.s.buffer.load`.

  ```llvm
  ; Before
  %v = call float @llvm.amdgcn.raw.buffer.load.f32(<4 x i32> %rsrc, i32 %off, i32 0, i32 0)

  ; After
  %p = call ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p1.i32(ptr addrspace(1) %base, i16 0, i32 %numrecords, i32 %flags)
  %v = call float @llvm.amdgcn.raw.ptr.buffer.load.f32(ptr addrspace(8) %p, i32 %off, i32 0, i32 0)
  ```

  This migration enables future flexibility in resource size and usage and
  allows for more accurate analysis of memory usage.

  Note that when emitting `llvm.amdgcn.ptr.s.buffer.load`, you must tag the intrinsic with `!invariant.load` metadata in order to recover the merging and loop hoisting behavior that `llvm.amdgcn.s.buffer.load` had because it lied about 'not reading memory'. Explicitly tagging these buffer loads as invariant will teach LLVM's general infrastructure about the property that users of the old ``s.buffer.load`` intrinsic were already asserting.

  While we do intend to autoupgrade the old intrinsics when they are removed, this upgrade will have to use `inttoptr` to convert buffer resources, losing pointer provenance. Therefore, we strongly encourage users to migrate to the new forms (which have been available for years) before this removal.

### Changes to the ARM Backend

* Using the hard-float procedure call standard without floating-point registers
  is now an error. Previously this would fall back to the soft-float PCS while
  still emitting the hard-float ABI attribute tag.
* The `hlt` instruction is now supported on A/R-profile architectures earlier
  than Armv8, where it is undefined. This is required by the Arm semihosting
  specification v2.0 and supported in GNU binutils since v2.33.

### Changes to the AVR Backend

### Changes to the BPF Backend

* Added `-mcpu=v5`, which includes the v4 instruction set and enables unsigned
  and signed high-half multiply instructions (`UHMUL` and `SHMUL`). Use
  `-bpf-hmul=false` to disable their generation.

* Added `-mattr=+func-table`: a pointer to a function is an index into
  a read-only table of functions, and an indirect call is `callx` through
  the table. It is for programs that keep pointers to functions in arena.

### Changes to the DirectX Backend

* The DirectX backend has been promoted from experimental to an official,
  fully supported LLVM target.

### Changes to the Hexagon Backend

- The HMX extensions (Hexagon Matrix eXtensions) are now supported, up to
  the version 85. HMX is used to accelerate machine learning workloads by
  implementing matrix multiplication and convolution operations. HMX can
  be programmed using builtins/intrinsics/inline assembly blocks.
  HMX is enabled with the `-mhmx` command line option or the `+hmx` feature.

### Changes to the LoongArch Backend

* A `preserve_most` function no longer preserves the registers it uses to
  return a value. Restoring R4 and R5 in the epilogue could clobber the return
  value.

### Changes to the MIPS Backend

* Many fixes for MIPS I and other CPUs before MIPS32, covering f64 loads,
  stores and spills, FP to integer conversions, `sqrt`, use of odd FPRs for
  single precision, and the load delay slot, FPU delay slot and HI/LO hazards.
  Fewer nops are put after FPU moves and between `lwl` and `lwr`. The
  assembler also accepts more of the GNU as instruction forms and macros for
  these CPUs, including `rol`/`ror` and `drol`/`dror`, and the `.l` rounding
  instructions now require MIPS III or MIPS32r2.
* In `.set reorder` mode, the integrated assembler now inserts the nops that
  load delay slots, coprocessor moves, FP compares and HI/LO hazards need
  before MIPS32, as GNU as does. This also applies to inline assembly.
* O32 now defaults to 32-bit FPRs before MIPS32r2, as GCC does. With
  `-mcpu=mips3`, `mips4` or `mips64`, O32 code previously used 64-bit FPRs.
  `-mattr=-fp64` (Clang's `-mfp32`) and `.module fp=32` no longer turn
  MIPS III, MIPS IV and MIPS64 into MIPS II or MIPS32, and are now an error
  instead of an assertion failure on MIPS32r6 and MIPS64r6. `-gp64` no longer
  does this either. `+fp64` is now rejected on MIPS I and MIPS II, and
  `+fpxx` on MIPS I.
* Added the `llsc` feature (Clang's `-mllsc`), which uses `ll` and `sc` for
  atomic operations and `sync` for fences, also on MIPS I and the R5900.
  Without it, atomic operations are library calls.
* Added the `forced-atomics` feature, which makes native-width atomics
  lock-free on CPUs without `ll` and `sc`. Atomic loads and stores are then
  plain loads and stores, and the other atomic operations become `__sync`
  library calls.
* On the R5900, FP compares that may see a NaN now use the soft-float library
  calls, since the FPU has no NaN.
* `llvm.trap` now uses `teq $0, $0` on MIPS II and later.
* On MIPS64, unsigned i32 to FP conversions now use `cvt.s.l` and `cvt.d.l`.
* The signed `div`, `rem`, `ddiv` and `drem` macros check for overflow again.
* `musttail` calls are now always made as tail calls, not only with
  `-mips-tail-calls`. Tail calls to functions that may be preempted are now
  only ruled out in N32 and N64 PIC code.
* Interrupt handlers now save `$ac1`-`$ac3` with the DSP ASE.
* The assembler now accepts numeric targets in the conditional branch macros,
  and odd FPRs in single-precision loads, stores and moves with
  `-mno-odd-spreg` and 32-bit FPRs.
* In FP32 mode, 4-byte aligned f64 loads and stores now use two `lwc1` or
  `swc1` instead of going through the stack.
* `llvm.eh.return` is now supported in MIPS16 mode.
* Inline `memcpy` and `memset` now use 64-bit loads and stores on MIPS III
  and MIPS IV with N32 and N64.
* Improved support for constrained floating point, including compares,
  conversions, and arithmetic on microMIPS, MIPS16 and R5900.
  `llvm.get.rounding` and `llvm.set.rounding` are now supported. Constrained
  operations without a matching instruction are no longer turned into
  non-strict ones.
* FP compares on MIPS R6 now produce 0/1 booleans like integer compares,
  fixing wrong results from inverted compares.
* `-mips-compact-branches=never` (Clang's `-mcompact-branches=never`) is now
  honored for calls on R6.
* In PIC code, the integrated assembler now uses the local GOT sequence for
  `la` and `jal` of a local symbol defined later in the file, as GNU as does.
* Fixed miscompiles and crashes in atomic min/max before MIPS IV, double-word
  shifts, O32 f32 stack arguments, MSA constant splats on big-endian, inline
  asm operands bound to `$0`-`$31`, `fneg` in legacy abs mode, branch
  expansion, microMIPS tail call delay slots, `llvm.is.fpclass` on microMIPS
  R6, the `%a` inline asm modifier on a register, MSA selects with a constant
  arm, MSA f64 to f16 conversions, the R5900 `sqrt.s` encoding and short loop
  check, the EPC, Status, HI and LO saves in interrupt handlers, `ctc1` and
  the FP condition codes, double arguments with FastISel and 64-bit FPRs,
  microMIPS FP64 copies and spills, indirect variadic calls with GlobalISel,
  and the `li.d` constant after a `li.s`.
* The disassembler now decodes the microMIPS `ldc1`, `sdc1` and `c.cond.d`
  with 64-bit FPRs.
* GlobalISel now falls back to SelectionDAG with soft-float.

### Changes to the PowerPC Backend

### Changes to the RISC-V Backend

* Added support for processor aliases.
* Added `-mcpu=xt-c9501fdvt` and `-mcpu=xt-c9501fdvkt` for the XuanTie C950 processor.
* Added `-mcpu=xt-c9101fdt`, `-mcpu=xt-c9202fdt`, `-mcpu=xt-c9202fdvt`, `-mcpu=xt-c9203fd`, `-mcpu=xt-c9203fdt`, `-mcpu=xt-c9203fdv` and `-mcpu=xt-c9203fdvt` for the XuanTie C910/C920 processor.
* Added `-mcpu=xt-c9081t`, `-mcpu=xt-c9081fdt`, `-mcpu=xt-c9081fdvt`, `-mcpu=xt-c9081fdt-rv32`, `-mcpu=xt-c9081fdvt-rv32`, `-mcpu=xt-c9082`, `-mcpu=xt-c9082t`, `-mcpu=xt-c9082fd`, `-mcpu=xt-c9082fdt`, `-mcpu=xt-c9082fdv`, `-mcpu=xt-c9082fdvk`, `-mcpu=xt-c9082fdvt`, `-mcpu=xt-c9082fdvkt`, `-mcpu=xt-c9082fd-rv32`, `-mcpu=xt-c9082fdt-rv32`, `-mcpu=xt-c9082fdv-rv32`, `-mcpu=xt-c9082fdvk-rv32`, `-mcpu=xt-c9082fdvt-rv32` and `-mcpu=xt-c9082fdvkt-rv32` for the XuanTie C908 processor.
* Added `-mcpu=xt-c908x1fdv` and `-mcpu=xt-c908x1fdvt` for the XuanTie C908X processor.
* Added `-mcpu=xt-c9061t` and `-mcpu=xt-c9061fdt` for the XuanTie C906 processor.
* Added `-mcpu=xt-c9071t`, `-mcpu=xt-c9071fdt`, `-mcpu=xt-c9071fdvt`, `-mcpu=xt-c9071t-rv32`, `-mcpu=xt-c9071fdt-rv32` and `-mcpu=xt-c9071fdvt-rv32` for the XuanTie C907 processor.
* Added `-mcpu=xt-c9251fdt`, `-mcpu=xt-c9251fdvt`, `-mcpu=xt-c9251fdvkt`, `-mcpu=xt-c9301fdt` and `-mcpu=xt-c9301fdvkt` for the XuanTie C925/C930 processor.
* `-mcpu=xt-c910v2` and `-mcpu=xt-c920v2` are deprecated in favor of `-mcpu=xt-c9202fdt` and `-mcpu=xt-c9202fdvt`; they are retained as aliases.
* Added experimental MC support for the ACLIC v0.21 extensions: `Smidctrl`,
  `Ssidctrl`, `Smnip`, `Ssnip`, `Smijt`, `Ssijt`, `Smehv`, `Ssehv`, `Smcsps`,
  `Sscsps`, `Smip`, and `Ssip`.
* Added experimental MC support for the Worlds extensions: `Smwid`,
  `Smlwid`, `Smlwidlist`, `Smwiddeleg`, and `Sswid`.
* Adds experimental assembler/CodeGen support for the `Zilx` (Indexed Integer
  Load) extension.
* Bump Svukte extension to 1.0.
* Remove experimental from Zicfiss.
* Remove experimental from Zibi and bump it to 1.0.
* Added support for `Sspmp`, `Sspmpen` and `Smpmpdeleg` extensions.
* Removed veyron-v1 processor definition and tuning model.
* Removed support for the `Ventana Conditional Operations` extension.
* Added support for `tail symbol, rt` form that takes an address (materialisation)
  register, that is used when software guarded branch is needed.
* Updated the experimental `Zvzip` extension to the v0.3 draft specification.
* Added the `RVA23P1S64` and `RVB23P1S64` profiles (version 1.0).
* Updated the canonical order of one-letter RISC-V extensions to match the
  latest specification, placing ``p`` after ``v`` and removing unused ``n``.
* Adds experimental assembler support for the `Xqccmi` (Qualcomm 16-bit Instruction Lookup Table) vendor extension.
* Added `-mcpu=gaisler-gr765` for the 64-bit GR765 processor.
* Added `-mcpu=tt-ascalon-xg` for the Tenstorrent Ascalon XG processor, the
  global variant of Ascalon X without `Zvkng` and with reduced vector FP64
  throughput.
* Removed X5 from the preserve_most register list.
* A `preserve_most` function no longer preserves the registers it uses to
  return a value. Restoring X10 and X11 in the epilogue could clobber the
  return value.
* Added `-mcpu=chipsalliance-veer-eh1` for the CHIPS Alliance VeeR EH1
  processor, with a scheduling model.
* The behavior of i128 arguments with the LP64E ABI now matches gcc.

### Changes to the SPARC Backend

* Added support for constrained floating point, with FSR use and FP
  exceptions modeled on FP instructions.
* Added 64-bit atomics for 32-bit V9 code in V8+ mode, matching GCC.
* Integer vectors are now passed and returned like a `float` or `double` of
  the same size, matching GCC, instead of one register per element. This
  breaks compatibility with objects built by earlier versions of LLVM.
* With soft-float on 32-bit SPARC, `long double` is now passed by reference
  and returned in memory, and the fp128 library calls are now the `_Q_*`
  routines, as with an FPU. This breaks compatibility with objects built by
  earlier versions of LLVM.
* Added a `v8` feature, which the V8 and V9 CPUs have. Without it, as on `v7`,
  the V8-only instructions are rejected, integer multiply and divide become
  library calls, and a nop is put between an FP instruction and an FBfcc that
  follows it. The SPARClite and SPARClet CPUs have the V8 multiply
  instructions but not divide. The `soft-mul-div` feature is deprecated.
* Added the `cypress`, `f930` and `leon3v7` CPUs.
* Added the IMA and FJFMAU instructions, the rest of the VIS 3 instructions,
  and the SPARClite and SPARClet instructions.
* Single-thread fences, such as `atomic_signal_fence`, are now only a
  compiler barrier, as in GCC.
* Without VIS3, 64-bit overflow multiplies and 64 to 128-bit widening
  multiplies are now expanded inline instead of calling `__multi3`, as GCC
  does.
* On V8, there are now three instructions between a write to `%y` and the
  next instruction that reads it, as GCC does.
* Inline asm operands and clobbers of `%f32`-`%f62` now work. They are
  rejected on V8. The `f` and `e` constraints are now rejected with
  soft-float, as GCC does, instead of crashing.
* PIC code now uses GOTDATA_OP relocations for address loads, as GCC does.
  This fixes glibc's `ld.so` built with Clang on Linux sparc64.
* Non-PIC code with `-mcmodel=medany` or `large` now uses `%lm` for the low
  32 bits of an address, as GCC does, so links no longer fail for data above
  4 GiB.
* The DWARF location of thread-local variables now uses a DTP-relative
  offset, so gdb can read them.
* Fixed miscompiles in 32-bit returns of values demoted to sret (such as
  fp128), underaligned i64 loads and stores, leaf procedure CFI and live-ins,
  leaf procedures with reserved `%l` registers, unsigned to FP conversions of
  0 when rounding down, and strict fp128 compares. Fixed a crash on a byte
  swap or bit reverse of v2i32.
* The assembler now emits relocations for symbolic immediates instead of
  crashing. Register names are now case-sensitive like GNU as, out-of-range
  `%rN` names are rejected, and bad register names get clearer errors. On V8,
  the V9-only register names and the `%fcc` forms of the FP compares are now
  rejected, as GNU as does. Added the `%r_disp8`, `%r_disp16`, `%r_disp64`,
  `%r_plt32`, `%r_plt64`, `%h34` and `%l34` relocation specifiers.
  `%lo(sym)+N` now gives `R_SPARC_OLO10` instead of `%lo(sym+N)`. Addresses
  and trap numbers can now be written with the immediate first, as in
  `[10+%o0]`. Out-of-range trap numbers and branch displacements are now
  errors, and `%asr1`-`%asr31` are rejected on V7. Trap numbers are now
  printed in full, `wrpr` is printed in its short forms, and the immediates
  of `movr` and `movcc` are now disassembled as signed. The reserved register
  conditions are now invalid encodings instead of crashing the disassembler.
* The CPU and feature tables are now generated from TableGen into a SPARC
  TargetParser, which Clang also uses.

### Changes to the WebAssembly Backend

* Added support for emitting common symbols (.comm) using the WASM_SYMBOL_BINDING_COMMON
  flag (see https://github.com/WebAssembly/tool-conventions/pull/267)
* Added `@llvm.wasm.memory.copy` and `@llvm.wasm.memory.fill` intrinsics for
  the WebAssembly `memory.copy` and `memory.fill` instructions.

### Changes to the Windows Target

* On 32-bit Arm, a trap now follows a noreturn call that would otherwise end
  a function or funclet, so the unwinder finds the right frame.

### Changes to the X86 Backend

* Added assembler and code generation support for the `AVX10_V2_AUX`
  instruction set.
* Added assembler and code generation support for ACE FP16/FP32 outer product instructions (`TOP2PHPS`, `TOP1PS`).
* Added `avx10.3` target feature and assembler and code generation support for
  the AVX10.3 `VPINTERLEAVE` instructions.
* Added assembler and code generation support for the `AVX10_VPMLDSABFLYDQ`
  instruction set.
* AMD Bulldozer CPUs (bdver1/2/3/4) now only vectorize to 128-bit vector widths
  by default to improve multi-threaded performance.
* The AMX intrinsics that name tile registers (`llvm.x86.tileloadd64`,
  `llvm.x86.tdpbssd` and the others outside the `_internal` forms) now declare
  their memory effects: they read or write the tile state as `target_mem0`,
  and the memory operations access only memory through their pointer
  argument. Before, each one could read and write any memory, so loads of
  loop-invariant values weren't hoisted out of loops of tile operations.
* `-mcpu=razorlake` is now supported.

* Non-temporal stores (`!nontemporal` metadata) now have the same
  memory-ordering semantics as normal stores, as is required by the LLVM IR
  specification. In order to guarantee this behavior, the backend now
  automatically inserts `sfence` instructions after a non-temporal stores and
  before function return or potential synchronization points, such as calls to
  unknown functions (post-inlining).

  Note that if this causes an `sfence` inside of an inner loop (e.g. because of
  an unknown call in the loop), that may have extremely high overhead, but
  typical block-copy loops will not be impacted.

### Changes to the OCaml bindings

* The minimum supported OCaml version is now 4.08.0.

* Removed the `size_of` and `align_of` functions. Create a constant based on
  the result of `DataLayout.abi_size` or `DataLayout.abi_align` instead.

* `DataLayout` has been moved from `Llvm_target` to `Llvm`.

* `data_layout` now returns a `DataLayout` instead of a `string`. Similarly
  `set_data_layout` now accepts a `DataLayout` instead of a `string`. You can
  use `DataLayout.of_string` and `DataLayout.as_string` to convert between them.

* `const_gep` and `const_in_bounds_gep` have been removed in favor of
  `const_ptradd` and `const_ptradd_from_indices`. Both create `getelementptr i8`
  constant expressions, the former using an integer offset, and the latter using
  a data layout, base type and index sequence. The latter API returns an option,
  as it may fail if the indices cannot be converted into ptradd representation.

* The `llcontext` argument of `builder_at`, `builder_before` and
  `builder_at_end` has been removed. These functions now take only an insertion
  point, instruction, or block, respectively. The context is implied by the
  insertion point.

* `builder` now takes an `llmodule` argument, instead of `llcontext`.

### Changes to the Python bindings

### Changes to the C API

* `LLVMAlignOf()` and `LLVMSizeOf()` have been deprecated. Create a constant
  based on the result of `LLVMABIAlignmentOfType()` or `LLVMABISizeOfType()`
  instead.

* Bindings operating on data layout (`LLVMTargetDataRef`) have been moved
  from `Target.h` (`Target` library) to `Core.h` (`IR` library).

* `LLVMConstGEP2()`, `LLVMConstInBoundsGEP2()` and
  `LLVMConstGEPWithNoWrapFlags()` have been deprecated.
  `LLVMConstPtrAdd()` and `LLVMConstPtrAddFromIndices()` can be used instead.
  Both create `getelementptr i8` constant expressions, the former using an
  integer offset, and the latter using a data layout, base type and index
  sequence. The latter API may fail if the indices cannot be converted into
  ptradd representation.

* Added `LLVMBuildPtrAdd()` and `LLVMBuildScaledPtrAdd()`, which can be used
  to create `ptradd` instructions. These are currently represented using
  `getelementptr i8` and `getelementptr [Scale x i8]`.

* `LLVMBuildGEP2()`, `LLVMBuildInBoundsGEP2()`, `LLVMBuildGEPWithNoWrapFlags()`,
  and `LLVMBuildStructGEP2()` will now convert the GEP into a ptradd-compatible
  representation, using a sequence of `getelementptr i8` and
  `getelementptr [N x i8]` instructions.

* Added `LLVMIsDSOLocal()` and `LLVMSetDSOLocal()` to query and set the
  `dso_local` runtime preemption specifier on global values (global variables,
  functions and aliases).

* Deprecated `LLVMCreateBuilderInContext()` in favor of
  `LLVMCreateBuilderForModule()`, which takes a `LLVMModuleRef` instead of
  `LLVMContextRef`. When using the old API, an insertion point (connected to a
  module) must be set using a `LLVMPositionBuilder*()` API before building any
  instructions, otherwise an error will be generated.

* The new `LLVMParseCommandLineOptionsWithError()` function provides an
  alternative to `LLVMParseCommandLineOptions()` that also captures any error
  during parsing.

* Added `LLVMPrintMetadataToString()` to obtain a `LLVMMetadataRef`'s string
  representation without having to convert it to a `LLVMValueRef` first.

* Added `LLVMOrcThreadSafeContextWithContextDo()` to provide locked access to
  the `LLVMContext` wrapped by an `LLVMOrcThreadSafeContextRef`. This replaces
  the `LLVMOrcThreadSafeContextGetContext()` function removed in LLVM 21.

### Changes to the CodeGen infrastructure

* `tracksRegLiveness` is now assumed true by default in all MIR functions. MIR
  tests which wish to opt out of liveness tracking should set
  `tracksRegLiveness: false` explicitly.
* Fixed a crash
  ([#214750](https://github.com/llvm/llvm-project/issues/214750)) when
  compiling a function containing a static alloca of `(size_t)-1` bytes, whose
  size collided with the sentinel value MachineFrameInfo used to mark dead
  stack objects.
* Fixed a crash
  ([#204079](https://github.com/llvm/llvm-project/issues/204079)) in the
  SelectionDAG pre-RA schedulers when they tried to unfold a load-folded
  instruction to break a physical register dependency and the unfolded load
  already existed in the DAG.
* Fixed a crash
  ([#220959](https://github.com/llvm/llvm-project/issues/220959)) when
  compiling a `landingpad` whose result type is not a struct of an exception
  pointer and an integer selector (for example `{}`). Such a landingpad is now
  rejected with a clean "unsupported" diagnostic instead of an assertion
  failure.
* SelectionDAG and GlobalISel now emit optimization remarks for tail calls.
  Calls lowered as tail calls get a `TailCall` remark (`-pass-remarks=sdagisel`
  or `-pass-remarks=gisel-ir-translator`; `-Rpass=isel` in Clang). Calls
  marked `tail` that are in tail position but could not be lowered as tail
  calls get a `NoTailCall` missed-optimization remark.

### Changes to the Metadata Info

### Changes to the Debug Info

### Changes to the LLVM tools

* `llvm-mc` now supports `--verify[=<prefixes>]` to check diagnostics against `<prefix>-<kind> {{...}}` comments in the input instead of printing them.

* `opt` and `llc` load `-load-pass-plugin` plugins after parsing the command line, so a loaded plugin's options are no longer accepted as ordinary options.
  Pass them with `-plugin-arg=<plugin>,<arg>` (see below).

* `opt` and `llc` accept `-plugin-arg=<plugin>,<arg>`, which passes `<arg>` to the new `PassPluginLibraryInfo::ParseArguments` callback of the pass plugin named `<plugin>`.
  A plugin that defines `cl::opt` has to call `cl::ParseCommandLineOptions` itself inside `ParseArguments`.
  `LLVM_PLUGIN_API_VERSION` is now 3.

* `PassPluginLibraryInfo::PreCodeGenCallback` now matches the parameters of the
  new `llvm::runCodeGenPipeline()`.
  This is also covered by the `LLVM_PLUGIN_API_VERSION` bump to 3.

* llvm-offload-binary can now compress packaged binaries using zstd or zlib.

* llvm-mca no longer defaults -mcpu to "native"

* The `llvm-mc --validate-cfi` option and the `DWARFCFIChecker` library have been removed.

* llvm-rc now supports `/showIncludes` to report header and resource-file
  dependencies in a format compatible with Ninja's `deps = msvc` mode.

* llvm-rc and llvm-windres now support the `MESSAGETABLE` resource type. It
  was previously stored as a user-defined type named "MESSAGETABLE" instead of
  `RT_MESSAGETABLE` (11), so `FormatMessage` could not find the messages.

* llvm-dwarfutil now supports `--compress-debug-sections[=<format>]` to compress
  the output debug sections. Previously, the debug sections were always written
  uncompressed after garbage collection and deduplication, even if the input
  debug sections were compressed. They are now compressed using the input
  format by default.

* llvm-strings now supports the `-e` (`--encoding`) option and by default prints
  non-ASCII strings it finds, using the system's configured character set. The
  prior behavior can be restored by specifying `-es` (`--encoding=s`), which is
  mostly useful on large files when the searched-for strings are known ahead of
  time to be ASCII, as it searches faster and gives the user fewer results to
  sift through. The `-eutf8` is also available to search for UTF-8 strings,
  which is mostly useful on Windows where configuring the system to use UTF-8 is
  more involved than setting an environment variable. In addition, llvm-strings
  now supports the `-U` (`--unicode`) option to control how non-ASCII strings
  are handled.

* `llvm-readobj --unwind` now decodes only the part of `.pdata` covered by the
  exception directory for ARM and ARM64 PE images, instead of the whole
  section. Previously, other data merged into `.pdata` was decoded as unwind
  entries, which could cause a fatal error.

* llvm-cov now excludes coverage associated with `LCOV_EXCL_LINE` and
  `LCOV_EXCL_START`/`LCOV_EXCL_STOP` source markers. The markers apply to all
  llvm-cov report metrics and formats, including text and HTML views,
  summaries, and JSON and LCOV exports. Missing source files produce a warning
  and do not contribute exclusion markers. Use
  `--respect-coverage-exclusion-markers=false` to ignore all markers and report
  all instrumented coverage.

* `llvm-size` now supports the GNU output format via `-G` / `--format=gnu`
  (including `--totals` and `--common`).

* `llvm-exegesis` now uses `memfd_create` in subprocess mode for creating
  memory-backed files rather than shm_open. This means subprocess mode now
  requires Linux 3.17 or newer.

* `llvm-profgen` now supports ARM Instrumentation Trace Macrocell (ITM) data
  trace decoding using the OpenCSD library. The minimum required OpenCSD version
  has been updated from 1.5.4 to 1.8.4.

* `llvm-objdump` now infers V9 and VIS features from the SPARC ELF header, so
  it can disassemble those instructions in 32-bit objects without `--mcpu` or
  `--mattr`. It likewise infers the R5900 feature from the MIPS ELF header, and
  no longer aborts on MIPS objects with `e_flags` values it does not know.

* `llvm-readobj` and `llvm-readelf` now print the SPARC `STT_REGISTER` symbol
  type and name the `R_SPARC_JMP_IREL` relocation.

### Changes to LLDB

* `platform.plugin.wasm.runtime-args` now precede the port argument on the Wasm
  runtime's command line instead of following it. A runtime that dispatches on a
  leading subcommand can therefore name that subcommand through this setting,
  rather than needing a wrapper script.
* MiniDebugInfo (the ELF `.gnu_debugdata` section) is now decompressed by LLVM
  rather than by LLDB's own liblzma binding, and is enabled with
  `LLVM_ENABLE_LZMA` instead of the deprecated `LLDB_ENABLE_LZMA`.
* The pre-DIL implementation of `frame variable` has been removed, together with
  the `target.experimental.use-DIL` setting that selected it. Path expressions
  are now always evaluated by the Data Inspection Language (DIL).
* LLDB now uses its own XML parser instead of libxml2, so XML support is always
  available. Features that rely on XML, such as reading target descriptions,
  memory maps and library lists from GDB remote stubs, no longer depend on how
  LLDB was built. The `LLDB_ENABLE_LIBXML2` and `LLDB_LIBXML2_VERSION` CMake
  options have been removed and are now ignored.
* LLDB now supports native user-space debugging on OpenBSD for i386, x86_64,
  ARM, AArch64, PPC, PPC64 and RISCV64.
* The libedit based readline module for the embedded Python interpreter is now
  enabled on OpenBSD. GNU readline is no longer loaded together with libedit,
  which fixes the symbol size mismatch warnings printed when LLDB starts.

#### SBAPI

* A [bug](https://github.com/llvm/llvm-project/issues/211787) involving SBValues
  representing a register set was fixed. The methods `GetIndexOfChildWithName`
  and `GetChildMemberWithName` were incorrectly looking up values in all
  register sets. This meant that `GetIndexOfChildWithName` could return an index
  greater than the size of the set, and that `GetChildMemberWithName` could
  return values that were actually in a different set. Both methods are now fixed
  so that they are limited to the registers within the register set. Scripts
  using these methods may have to be updated as a result.
* `SBInitializationOptions` carries process-wide options to a new
  `SBDebugger::Initialize` overload.

#### Windows

* When using the MSVC ABI, dynamic values are now resolved.
* Python 3.11 or later is now required for building LLDB 24 on Windows.
* For better performance, LLDB now turns off the Windows debug heap by default when debugging.
  If you need the debug heap enabled, set `platform.plugin.windows.disable-debug-heap` to `false`.
* The DIA PDB symbol file reader has been removed. All PDBs now use the native 
  reader, which became the default in LLDB 22. With this, support for the
  `LLDB_USE_NATIVE_PDB_READER` environment variable and `plugin.symbol-file.pdb.reader` has been
  removed.
* `lldb-server` is now used for debugging on Windows regardless of how LLDB was built.
  Previously this was only the case when LLDB was built with libxml2. To use the in-process
  debugger, set the `LLDB_USE_LLDB_SERVER` environment variable to `1`.

### Changes to BOLT

### Changes to Sanitizers

### Other Changes

* `cas::ObjectStore::getMemoryBuffer()` was documented as returning a buffer
  whose lifetime is independent of the CAS, but the buffer it returns may alias
  storage the CAS owns and so cannot outlive it. The documentation now matches
  the behavior, and the new `getStandaloneMemoryBuffer()` provides a buffer that
  does stay valid after the `ObjectStore` is destroyed.

## External Open Source Projects Using LLVM {{env.config.release}}

## Additional Information

A wide variety of additional information is available on the
[LLVM web page](https://llvm.org/), in particular in the
[documentation](index.md) section.  The web page also contains
versions of the API documentation which is up-to-date with the Git version of
the source code.  You can access versions of these documents specific to this
release by going into the `llvm/docs/` directory in the LLVM tree.

If you have any questions or comments about LLVM, please feel free to contact
us via the [Discourse forums](https://discourse.llvm.org).
