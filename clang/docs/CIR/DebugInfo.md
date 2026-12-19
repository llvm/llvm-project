# ClangIR Debug Info Design Document

## Introduction

Debug info lets a debugger map machine code back to the source program.  That
mapping covers the line and column each instruction came from, the function and
lexical scope it belongs to, where each variable lives, and the shape of each
type.  Clang emits it as DWARF on Linux and macOS and as CodeView on Windows.
This document describes how ClangIR (CIR) emits debug info.  We build it from
the AST during CIRGen, in `CIRGenDebugInfo`, because the AST holds the source
facts debug info needs: names, typedefs, qualifiers, and template arguments.
The CIR passes carry it through the pipeline, and a conversion hands it to
MLIR's LLVM dialect.  From there, MLIR's `DebugTranslation` produces LLVM debug
metadata.

### Design Goals

The central goal is parity.  For C and C++, CIR emits the same line table,
scopes, variables, and types as classic CodeGen, so a debugger cannot tell the
two programs apart.  Parity makes classic CodeGen's output the reference for
every policy in this document.

Debug info also changes no code: the `.text` section is identical with and
without `-g`, as it is for classic CodeGen, so the program a developer debugs is
the program they ship.  The design covers both debug info formats, with Linux
x86-64 and AArch64 on DWARF 5 and Windows x64 and ARM64 on CodeView (see Open
Questions).

## Background and Context

### What Debug Info Does Clang Emit?

Classic CodeGen builds LLVM debug metadata through `CGDebugInfo`, a layer on top
of `llvm::DIBuilder`, and each kind of information listed in the
[Introduction](#introduction) has its own metadata.  A `DICompileUnit` describes
the translation unit, and a `DISubprogram` describes each function.  Each
instruction gets a `DILocation`, a single line and column within a scope, and
each nested scope gets a `DILexicalBlock`.  Together these let a debugger stop
on a source line and show only the variables in scope there.  Each local
variable is bound to its stack slot with `#dbg_declare`, so the debugger knows
where to read its value.  Types are described with basic, derived, and composite
type nodes (see [Source Level Debugging with
LLVM](https://llvm.org/docs/SourceLevelDebugging.html)).  Not every build wants
all of this, so the debug info kind sets how much is emitted, with kinds
including `DebugLineTablesOnly`, `LimitedDebugInfo`, and `FullDebugInfo`.

### Existing Implementations

#### Classic Clang CodeGen

Classic CodeGen implements debug info in the `CGDebugInfo` class.  CodeGen calls
into it when a function starts (`emitFunctionStart`), when the source location
changes (`EmitLocation`), when a lexical block opens (`EmitLexicalBlockStart`),
and when a variable is declared (`EmitDeclareOfAutoVariable`).  Other entry
points include `getOrCreateStandaloneType`.  The `ApplyDebugLocation` RAII
helper sets the location for compiler-generated code, including artificial
locations: line 0 locations with a valid scope.

C++ type homing keeps debug info small by emitting a class's full definition
only in the translation unit that needs it, e.g. where its key function or
constructor is emitted.  To find that translation unit, it depends on AST facts
and Sema callbacks such as `HandleTagDeclRequiredDefinition`.  `CGDebugInfo`
also supports CodeView and Key Instructions.  Key Instructions mark the
instructions that best represent a source statement, for better stepping in
optimized code.  CIR matches its policies.  However, `CGDebugInfo` is tied to
`llvm::DIBuilder` and LLVM IR, so CIR reproduces its policies, not its code.

#### Flang

Flang's `add-debug-info` pass, described in [Debug
Generation](https://flang.llvm.org/docs/DebugGeneration.html), runs late in the
FIR codegen pipeline and emits `#llvm.di_*` attributes directly.  Each
function's location becomes a `FusedLoc` that carries its `DISubprogramAttr`.
Variables declared on `fircg.ext_declare` (`fir::cg::XDeclareOp`) become
`llvm.intr.dbg.declare`, and recursive derived types use a `DistinctAttr`
`recId`.  This works for Flang because FIR carries enough source information for
Fortran.  However, a late pass needs the IR to carry every such fact, and CIR
types do not (see Alternatives Considered).

#### MLIR LLVM Dialect

MLIR has no generic debug info layer upstream, only the `#llvm.di_*` attributes
in `LLVMAttrDefs.td` and their translation in
`mlir/lib/Target/LLVMIR/DebugTranslation.cpp`.  The attributes cover compile
units, subprograms, lexical blocks, variables, types, namespaces, imported
entities, and labels.  The `DIScopeForLLVMFuncOp` pass
(`ensure-debug-info-scope-on-llvm-func`) gives a module enough for a line table
by synthesizing a compile unit and line-tables-only subprograms, with
`DILexicalBlockFile` scopes for call sites and code from other files.  However,
it creates no `DILexicalBlock` scopes, variables, or types, and its description
says it does not replace frontends.

Three rules in `DebugTranslation` shape how CIR hands over locations.  First, it
attaches a subprogram to a function only when the function's location is a
`FusedLoc` whose metadata is a `DISubprogramAttr`.  Second, an op's location
takes its scope from a `FusedLoc` that carries a `DILocalScopeAttr`.  An op
without one inherits the function's subprogram, and a location with no scope
translates to nothing.  Third, a single-element `FusedLoc` translates exactly,
but a multi-element one is merged with `DILocation::getMergedLocation`.  That
merge yields line 0 when the lines differ and column 0 when the columns differ.
`DebugTranslation` also adds the `Debug Info Version` module flag and, for MSVC
triples, the `CodeView` flag, when they are absent.

Parity also needs some fields that classic CodeGen emits, so we rely on the LLVM
dialect to carry them.  For C as well as C++, these are the `DISubprogram`
flags, including `DIFlagPrototyped` and `DIFlagArtificial`, and the checksum of
a `DIFile`.  For C++, they also include the containing type, virtual index,
declaration, and template parameters of a `DISubprogram`, as well as the vtable
holder of a `DICompositeType`.

### Requirements for CIR Debug Info

Debug info is built at the start of the pipeline and translated at the end.  The
representation must therefore carry scopes and a location on each operation
through every CIR pass, from CIRGen to LowerToLLVM.  Types must be built from
the AST.  Each record member's offset, size, and alignment come from the CIR
record layout, so that the debugger's view of a record matches the generated
code.  Variable markers must not change the generated code, so that `-g` leaves
the `.text` section unchanged.  They must also lower to a `#dbg_declare` record
on the existing alloca with no extra storage.  Functions that LoweringPrepare
creates, such as `__cxx_global_var_init`, are compiler-generated, so they must
have artificial locations and subprograms.  Finally, everything must lower to
the upstream LLVM dialect debug info attributes.

## Proposed Solution

Our approach follows classic CodeGen closely: `CIRGenDebugInfo` plays the role
in CIRGen that `CGDebugInfo` plays in classic CodeGen.  It builds debug info
from the AST, and we emit it in an MLIR debug info dialect that is proposed
separately for upstreaming.  We depend on only a few of its properties.  The
dialect describes the compile unit, scopes, types, and variables, and binds
variables to their storage.  It also says how each variable's value is found, as
a location expression, and it represents those expressions as SSA operations so
that passes, the inliner, and the folder can update them.

After CIRGen, the CIR passes carry this debug info to a conversion that lowers
it to the LLVM dialect's `#llvm.di_*` attributes and `llvm.intr.dbg.*`
operations, linearizing location expressions into `DIExpression`.  MLIR's
`DebugTranslation` then turns those into LLVM debug metadata.  In short, CIRGen
decides what the debug info says, and the conversion and upstream MLIR decide
how it is encoded.

### Alternatives Considered

We considered two alternatives to this design.

**A late pass.**  A pass could emit `#llvm.di_*` from CIR, as Flang's
`add-debug-info` does from FIR.  However, it would need CIR types to carry
source facts they do not carry: names, typedefs, qualifiers, access, methods,
enumerators, and template arguments.  CIR types also erase `long` versus `long
long` and map references to `!cir.ptr`, and CXXABILowering and CallConvLowering
rewrite them before a late pass would see them.  For the same reason, a DI type
interface implemented by CIR types cannot describe C++ types on its own.

**Direct emission from CIRGen.**  `CIRGenDebugInfo` could instead emit
`#llvm.di_*` directly from CIRGen, with the same access to the AST, no external
dependency, no new type model, and the same output at `-O0`.  However, we chose
the debug info dialect for three reasons.  First, its location expressions are
SSA operations that optimizations can update, where direct emission is limited
to what `DIExpression` can state.  Second, it is one frontend-neutral
representation, not one specific to CIR.  Third, it keeps debug info handling
for type and signature rewrites in one place rather than in each CIR pass.

The costs are a dependency on the debug info dialect and the work of describing
C++ types, either as types in that dialect or through an interface on CIR types.
SSA location expressions pay off in optimized code, not at `-O0`, so we accept
these costs for the sake of optimized output.  Both approaches rely on the same
LLVM dialect attribute parameters (see MLIR LLVM Dialect).

## Design Overview

### Architecture Diagram

The following diagram shows the flow from the Clang AST to object-file debug
info.  At the top, CIRGen and `CIRGenDebugInfo`, the only layer that reads the
AST, give CIR ops scoped locations and debug info.  In the middle, the CIR
passes rewrite the IR and preserve that debug info.  At the bottom, the debug
info conversion and LowerToLLVM produce `#llvm.di_*` attributes, and
`DebugTranslation` turns the LLVM dialect into LLVM IR with debug metadata.

```text
┌──────────────────────────────────────────────────────────────────┐
│  Clang AST  ──►  CIRGen + CIRGenDebugInfo                        │
│  types from the AST, location policy, variable markers           │
│  CIR ops carry scoped locations and debug info                   │
└──────────────────────────────────────────────────────────────────┘
                                 ▼
┌──────────────────────────────────────────────────────────────────┐
│  CIR passes: canonicalize, CIRSimplify, TargetLowering,          │
│  CXXABILowering, LoweringPrepare, CallConvLowering,              │
│  HoistAllocas, FlattenCFG, ... (all preserve debug info)         │
└──────────────────────────────────────────────────────────────────┘
                                 ▼
┌──────────────────────────────────────────────────────────────────┐
│  Debug info conversion + LowerToLLVM                             │
│  #llvm.di_* attributes, llvm.intr.dbg.declare                    │
└──────────────────────────────────────────────────────────────────┘
                                 ▼
┌──────────────────────────────────────────────────────────────────┐
│  LLVM dialect  ──►  DebugTranslation                             │
│  LLVM IR with debug metadata  ──►  DWARF / CodeView              │
└──────────────────────────────────────────────────────────────────┘
```

### Key Components

#### CIRGenDebugInfo

`CIRGenModule` owns `CIRGenDebugInfo` and does not create it when `-g` is off,
so a build without `-g` pays nothing for debug info.  `CIRGenModule` and
`CIRGenFunction` call it at the points where classic CodeGen calls
`CGDebugInfo`, so the two stay easy to compare.  It creates the compile unit and
its file, a subprogram with its flags for each function, and a lexical block for
each nested scope.  For DWARF 5 and CodeView, the file carries a checksum of its
contents, MD5 by default and chosen by `-gsrc-hash=`, as in classic CodeGen.  It
also keeps the stack of open lexical blocks, and that stack gives each op its
scope.  It follows the debug info kind, so line tables only means no variables
or types.  Compiler-generated code gets artificial locations through an RAII
helper like `ApplyDebugLocation`.

#### Location Policy

The debug location of an op decides where a debugger can stop and which line it
reports.  We choose one per op, as classic CodeGen does.  An expression uses
`getExprLoc()`, the operator's column for a binary operator, and a statement
uses its begin location.  A variable's declaration and its initializing store
use the location of the variable's name (4:7 for `total`), not the start of the
statement.  Prologue allocas and parameter spills get no location, and the
return gets the closing brace.  Columns are emitted only when `DebugColumnInfo`
is set.

Each op's debug location is a single point, not a source range, because
`DebugTranslation` merges a range stored as a two-element `FusedLoc` into line 0
or column 0.  The `+` in `sq.c` below, which spans 4:15 to 4:23, therefore gets
the operator at 4:19 as its debug location.  The scope travels with the
location: an op inside a nested lexical block carries a scope that converts to a
`DILocalScopeAttr` in a single-element `FusedLoc`, and other ops inherit the
function's subprogram.

#### Type Description

`CIRGenDebugInfo` builds basic, derived, composite, and subroutine types from
the AST, taking each record member's offset, size, and alignment from the CIR
record layout.  Recursive and incomplete types are the hard case, because they
refer to a type before it is complete.  Classic CodeGen handles this with
replaceable temporaries that it completes in `finalize`.  CIR instead refers to
the type either by identifier or through the `recId` and `isRecSelf` mechanism
of `DIRecursiveTypeAttrInterface`, depending on the type model (see Open
Questions).

#### Variable Markers

A variable marker tells the debugger where to find a variable, and it comes in
two styles.  A declare-style marker is bound to the variable's memory and lowers
to a `#dbg_declare` record.  A value-style marker is bound to an SSA value and
lowers to a `#dbg_value` record.  CIR at `-O0` is alloca-based, so each variable
gets a declare-style marker.  The marker names the variable's own `cir.alloca`,
never the temporary that receives a coerced argument.  A parameter with no
alloca of its own, such as an indirect parameter used in place, gets its marker
on the incoming pointer, as classic CodeGen does.  Each variable gets exactly
one marker, at its declaration, and records its own lexical scope, because
HoistAllocas moves allocas (see Preservation Through CIR Passes).  Its scope
therefore does not depend on where the marker or alloca sits.

#### Preservation Through CIR Passes

Every CIR pass between CIRGen and lowering carries scoped locations and variable
markers, following `llvm/docs/HowToUpdateDebugInfo.md`, the rules LLVM passes
follow when they create, move, or delete instructions.  Rewrites are the simple
case: when CXXABILowering and CallConvLowering rewrite an op or a signature,
they carry over the debug info they do not interpret.

Passes that move or remove storage need more care.  A pass that erases or
replaces an alloca drops or rewrites the markers on it, as MLIR's promotion does
for `llvm.intr.dbg.declare` through `PromotableOpInterface`.  HoistAllocas moves
a nested variable's alloca to the function entry, and the variable keeps its own
scope.  FlattenCFG leaves variable markers in place.  Constants the folder
creates keep the location of the op they replace.  A constant it deduplicates or
moves to the function entry block gets an unknown location, and
`DebugTranslation` emits it without a `!dbg`.

LoweringPrepare also creates functions of its own: `__cxx_global_var_init` and
`_GLOBAL__sub_I_*`.  It gives them artificial subprograms (`DIFlagArtificial`)
and a line 0 default location, while the initializer's own operations keep their
source locations, as classic CodeGen does.

#### Lowering

Lowering is where the design meets upstream MLIR, so the conversion produces
exactly the `#llvm.di_*` forms that `DebugTranslation` expects.  A function's
location becomes a `FusedLoc` carrying its `DISubprogramAttr`, because
`DebugTranslation` attaches a subprogram only to a function located that way.
LowerToLLVM keeps that metadata on the `llvm.func`, and location expressions are
linearized into `DIExpression`.  Each variable marker becomes an
`llvm.intr.dbg.declare` op, which MLIR's translation to LLVM IR emits as a
`#dbg_declare` debug record.  LowerToLLVM also sets module flags such as
`frame-pointer` and `Dwarf Version`, plus `CodeView` when `CodeGenOpts` requests
it, so the module flags match classic CodeGen.

### Debug Info Flow: How the Pieces Fit Together

This section follows one C function, in `sq.c`, from source to LLVM IR.  It is
small but covers the cases that matter: a struct parameter, a nested scope with
its own variable, and binary operators whose debug location is not the start of
the expression.

```c
struct point { int x, y; };

int sum(struct point p, int scale) {
  int total = p.x + p.y;
  if (scale > 1) {
    int tmp = total * scale;
    return tmp;
  }
  return total;
}
```

#### Step 1: CIRGen

`CIRGenDebugInfo` creates a C11 compile unit, a subprogram for `sum` marked
`DIFlagPrototyped`, and a record type for `point`.  For the `if` it opens two
nested lexical blocks, as classic CodeGen does: one for the `if` statement at
5:7 and one for its compound body at 5:18.  Only the inner block holds `tmp`.
The allocas of `p`, `scale`, `total`, and `tmp` each get a declare-style marker.
Each op gets a single location: 4:17 for the load of `p.x`, 4:19 for the `+`,
and 6:21 for the `*`, rather than 4:15 and 6:15, where each expression starts.
The declaration store of `total` uses its name location, 4:7.  Every
source-level decision for `sum` is made at this step.

#### Step 2: CIR Passes

HoistAllocas moves the alloca for `tmp` to the entry block, and FlattenCFG then
lowers `cir.scope` and `cir.if` to blocks and branches.  Neither change loses
the inner lexical block.  The `if` body's ops name it in their locations, and
the variable `tmp` records it as its scope, so both keep it after `cir.scope`
and `cir.if` are gone.

#### Step 3: Conversion to the LLVM Dialect

The conversion makes the scope of each op in a nested block part of its
location, and each marker becomes `llvm.intr.dbg.declare`:

```mlir
#sp = #llvm.di_subprogram<..., name = "sum", file = #file, line = 3, ...>
#if = #llvm.di_lexical_block<scope = #sp, ..., line = 5, column = 7>
#body = #llvm.di_lexical_block<scope = #if, ..., line = 5, column = 18>
#total = #llvm.di_local_variable<scope = #sp, name = "total", ...>
llvm.intr.dbg.declare #total = %5 : !llvm.ptr loc("sq.c":4:7)
%11 = llvm.add %8, %10 overflow<nsw> : i32 loc("sq.c":4:19)
%16 = llvm.mul %14, %15 overflow<nsw> : i32 loc(fused<#body>["sq.c":6:21])
```

The load of `scale` at 5:7, the compare, and the branch of the `if` condition
carry the outer block, `#if`.  The `mul` is in the `if` body, so its location is
`#body` in a single-element `FusedLoc`, the form that translates exactly.  The
`add` is in function scope, so it keeps a plain location, and the declare of
`total` sits at the variable's name, 4:7.

#### Step 4: LLVM IR

`DebugTranslation` produces the debug metadata that classic CodeGen emits for
`sq.c`:

```llvm
define dso_local i32 @sum(i64 %p.coerce, i32 noundef %scale) #0 !dbg !5 {
  #dbg_declare(ptr %total, !19, !DIExpression(), !20)
  %add = add nsw i32 %0, %1, !dbg !23
...
!23 = !DILocation(line: 4, column: 19, scope: !5)
```

The `add` gets `!23`, line 4 column 19 in the subprogram's scope, the same
location classic CodeGen gives it.  This is the parity goal on a small scale.

## Testing

Each test checks a design goal at the level where it can fail.  `-g` invariance
tests compile each input with and without `-g` and compare the `.text` sections,
to show that debug info changes no code.  `cir-opt` tests round-trip debug info
through textual CIR, so printing and parsing lose nothing.  FileCheck tests
check the CIR, the LLVM IR produced from CIR, and the classic CodeGen output for
the same source, so a departure from classic CodeGen fails a test.  Under `-g`,
a check confirms that every op in a function with a subprogram has a scoped
location, so a pass that drops one fails a test.  Because `llvm-dwarfdump
--verify` does not catch a wrong layout, debugger checks with Dexter in
`cross-project-tests` confirm what a debugger sees.

## Open Questions

The following items are open for discussion.  This section may be revised,
shortened, or removed before final merge.

### How are C++ types modeled?

Three options are under consideration.

1. A DI type interface implemented by CIR types.  It cannot describe C++ types
   on its own (see Alternatives Considered).
2. Types defined in the debug info dialect.
3. `#llvm.di_*` attributes, the fallback that the last question describes.

Every option must handle classes, inheritance, virtual functions, templates, and
recursive and incomplete types (see Type Description).  The choice affects how
types are emitted and converted, not how they are built from the AST.

### Value-style or declare-style variable markers?

Declare-style markers match classic CodeGen at `-O0`, where CIR is alloca-based.
Optimized code needs value-style markers whose location expressions passes, the
inliner, and the folder can update.  That raises three questions: when CIR needs
them, which CIR passes must then rewrite markers rather than carry them, and how
location expressions that `DIExpression` cannot represent are handled.  We lean
toward declare-style markers until CIR produces optimized code, since at `-O0`
they already match classic CodeGen.

### How do the LLVM dialect attributes gain the fields the design relies on?

`DISubprogramAttr`, `DICompositeTypeAttr`, and `DIFileAttr` have no parameters
for these fields upstream (see MLIR LLVM Dialect), and `DebugTranslation` sets
the subprogram's `DIFlags` to zero.  One option is new parameters on the
existing attributes with matching import and translation.  The other is a
translation hook that sets the fields on the LLVM metadata after
`DebugTranslation`.  New parameters keep the LLVM dialect a complete description
of the metadata, so we favor them.

### How does CIR support Key Instructions?

The driver enables Key Instructions for C and C++ with DWARF above `-O0`.  They
need an atom group and rank on each `DILocation`, so the location form must
carry them, and nothing under `mlir/` models them.  Because the driver enables
them by default only above `-O0`, we lean toward deferring them until CIR
produces optimized code.

### What does CodeView on Windows require?

CodeView output depends on CIR's support for MSVC targets.  CodeView describes a
variable as a register or frame slot plus an offset with at most one
dereference, and it keys C++ types on `identifier`.  Its file checksums are MD5
by default, and SHA1 and SHA256 are also accepted.  The question is whether
these constraints stay in `CIRGenDebugInfo`, as in classic CodeGen, or also
limit the location expressions CIR may produce.

### What if the debug info dialect is not available upstream when CIR needs it?

`CIRGenDebugInfo` would emit `#llvm.di_*` attributes in the meantime.  The
migration cost is small: the AST-to-debug-info logic in `CIRGenDebugInfo` stays
the same, and only the emission and the conversion change.
