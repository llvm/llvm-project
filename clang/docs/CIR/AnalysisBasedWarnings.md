# ClangIR Analysis-Based Warnings


## Introduction

This document describes how ClangIR issues analysis-based warnings instead of
Clang's CFG, and what is left to do.

Sema issues several warnings from analyses it runs on a CFG built for each
function body, in `clang/lib/Sema/AnalysisBasedWarnings.cpp`: -Wreturn-type,
-Wunreachable-code, -Wimplicit-fallthrough, -Wuninitialized, -Wconsumed and
thread safety, among others. CIR keeps structured control flow and more of
the C and C++ semantics than the CFG does, and its analyses run on MLIR, can
run on functions in parallel, and can be shared with the optimizations. The
long term goal is to issue these warnings from ClangIR, and stop building the
CFG for them under `-fclangir`.

The work is in an early stage. Warnings move one at a time, each behind a
flag, and Sema's CFG-based check stays the default. -Wreturn-type is the
first one. The last part of this document lists what is missing and what is
expected to come next.

## How It Works

`clang/include/clang/Options/ClangIRAnalysisWarnings.td` lists the warnings
ClangIR can issue. Each one is a value of `-fclangir-analysis-warnings=`:

```
clang -fclangir -fclangir-analysis-warnings=return-type -c f.c
```

`-fclangir-analysis-warnings` alone selects all of them, and
`-fno-clangir-analysis-warnings` drops the ones given before it. The flags
only take effect with `-fclangir` and an action that runs CIRGen, such as
`-emit-cir`, `-emit-llvm` or `-c`. They do nothing under `-fsyntax-only`.

`CIRGenConsumer`, which runs CIRGen, tells Sema which warnings it issues, and
Sema stops issuing them from the CFG. Other warnings from the same CFG-based
check are still issued by Sema. After CIRGen, and before any CIR pass
rewrites the module, `CIRGenConsumer` runs the matching CIR analysis and
issues the warning with the same diagnostic and text Sema would. Nothing is
analyzed when Sema reported errors.

An analysis returns an explicit `Unknown` for a construct it can't classify
the way Sema does, and no warning is issued for it. Missing a warning is
better than issuing a wrong one, and the tests pin each `Unknown` case so that
supporting it shows up as a test change.

## -Wreturn-type

The analysis is `cir::analyzeFunctionExits`, in
`clang/lib/CIR/Dialect/Analysis/CIRFunctionExitAnalysis.cpp`. It is the CIR
counterpart of Sema's `CheckFallThrough`, and classifies how control can
leave each function: return only, no return, may reach the end or must reach
the end, mirroring Sema's `ControlFlowKind`.

- CIRGen marks the terminator it emits at the end of a body as `implicit`, so
  the analysis can tell reaching the end from an explicit return.
- Structured operations are walked through `RegionBranchOpInterface`.
  Noreturn calls, traps and throws end a path, and gotos are followed, as in
  the CFG.
- Constant conditions are folded through CIR's folders and integer or
  boolean `cir.cmp`.
- For a coroutine, only its written body is analyzed, with `cir.co_return`
  as the return.
- Functions are analyzed in parallel when the module is large enough.

Like Sema, only the functions that can get the warning are analyzed: those
that must return a value (`cir::mustReturnValue`), where the warning is not
ignored, and that don't end in a call Sema inferred to always throw. The
warning is issued where `FunctionExitResult::mayReachEndWithoutValue()` holds,
with the instantiation note for templates.

For example:

```c
int f(int x) {
  if (x)
    return 1;
}
```

```
f.c:4:1: warning: non-void function does not return a value in all control paths [-Wreturn-type]
```

The `-test-cir-function-exit-analysis` pass of `cir-opt` reports the
classification with `--remarks-filter=function-exit`:

```
f.c:1:1: remark: [Analysis] function-exit | Category:function-exit | Kind=may_reach_end, Remark="control reaches the end of the body on some paths", RemarkId=1
```

The analysis itself costs less than Sema's check, but CIRGen costs more than
building the CFG, so this only pays off when CIR is generated anyway. The
numbers are in the description of
[#239774](https://github.com/llvm/llvm-project/pull/239774).

## Testing

The existing Sema tests for a warning also run with the flag when ClangIR is
built, through `%if cir-enabled` RUN lines. This covers more than tests
written for ClangIR would. Where ClangIR differs from the CFG,
the test says so with a `TODO(cir)` and checks both with `cfg-` and `cir-`
prefixes, so that closing a gap shows up as a test change.

The analyses are also tested on their own, through `cir-opt` test passes that
report their results as remarks. These tests are in `clang/test/CIR/Analysis/`.

## Current Limitations and Next Steps

The following are expected to be addressed, each as its own change.

Functions ClangIR doesn't analyze:

- Functions CIRGen doesn't emit: unused inline and static functions,
  functions only used in constant evaluation and lambdas that are never
  called. The plan is to support `-fsyntax-only`, where CIRGen emits only the
  bodies Sema analyzes, on demand for each warning.
- Functions the analysis classifies as `Unknown`: a switch on a constant
  condition and a call through a pointer whose values are all noreturn
  functions. Until the analysis handles them, they could fall back to Sema's
  check.
- Files with errors. Sema's check still runs after an error, CIRGen doesn't.
- Blocks and ObjC methods, which CIRGen doesn't support yet. Sema's check
  still handles them, and the ObjC tests are not run with the flag yet.

Differences from the CFG:

- Constant conditions the CFG evaluates but CIR doesn't fold, such as
  `while (alwaysTrue())` with a constexpr call, give a false positive.
- CIRGen drops the handlers of a try block that can't throw, so they are not
  analyzed.
- A temporary with a noreturn destructor created on one side of `?:`, `&&` or
  `||` is destroyed under a cleanup flag the analysis doesn't track.
- CIRGen doesn't mark calls to virtual `[[noreturn]]` methods and to
  `analyzer_noreturn` functions as noreturn.
- CIR doesn't record functions Sema inferred to always throw, so that check
  still reads the AST.
- Only the innermost instantiation note is printed, since the instantiation
  stack is gone once CIRGen finishes.
- Warnings are issued at the end of the translation unit, not after each
  function, so they can come out in a different order.

Not a difference, but the analysis can improve on the CFG here: a switch on a
`bool` that covers both values is not treated as exhaustive by either.

Next warnings:

- -Winvalid-noreturn and the -Wmissing-noreturn suggestions, which Sema's
  fall-through check issues together with -Wreturn-type. They can be issued
  from the same analysis result.
- -Wunreachable-code, -Wimplicit-fallthrough and -Wconsumed.
- The remaining CFG-based warnings, until Sema doesn't need to build the CFG
  under `-fclangir`.

Sema's check stays the default until ClangIR matches it on the tests and
measurements justify the switch, which will go through an RFC first.
