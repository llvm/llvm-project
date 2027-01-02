---
myst:
  enable_extensions:
    - attrs_block
    - colon_fence
    - substitution
---

% If you want to modify sections/contents permanently, you should modify both
% ReleaseNotes.md and ReleaseNotesTemplate.txt.

{#extra-clang-tools-release-releasenotestitle}
# Extra Clang Tools {{env.config.release}} {{ (('(In-Progress) ' if env.app.tags.has('PreRelease') else '') ~ 'Release Notes') }}


Written by the [LLVM Team](https://llvm.org/)

::::{only} PreRelease

:::{warning}
These are in-progress notes for the upcoming Extra Clang Tools {{env.config.version}} release.
Release notes for previous releases can be found on
[the Download Page](https://releases.llvm.org/download.html).
:::
::::

## Introduction

This document contains the release notes for the Extra Clang Tools, part of the
Clang release {{env.config.release}}. Here we describe the status of the Extra Clang Tools in
some detail, including major improvements from the previous release and new
feature work. All LLVM releases may be downloaded from the [LLVM releases web
site](https://llvm.org/releases/).

For more information about Clang or LLVM, including information about
the latest release, please see the [Clang Web Site](https://clang.llvm.org) or
the [LLVM Web Site](https://llvm.org).

Note that if you are reading this file from a Git checkout or the
main Clang web page, this document applies to the *next* release, not
the current one. To see the release notes for a specific release, please
see the [releases page](https://llvm.org/releases/).

{#what-s-new-in-extra-clang-tools-release}
## What's New in Extra Clang Tools {{env.config.release}}?

Some of the major new features and improvements to Extra Clang Tools are listed
here. Generic improvements to Extra Clang Tools as a whole or to its underlying
infrastructure are described first, followed by tool-specific sections.

### Major New Features

### Potentially Breaking Changes

- The deprecated `zircon` clang-tidy module has been removed. Users of
  `zircon-temporary-objects` should migrate to {doc}`fuchsia-temporary-objects
  <clang-tidy/checks/fuchsia/temporary-objects>`.

- In 22nd release, The `clang-tidy/ClangTidyModuleRegistry.h` header was deprecated.
  All of the symbols it used to define were moved into `clang-tidy/ClangTidyModule.h`.
  The deprecated header has been removed in this release.

- The hidden `-dataflow-log` option has been replaced by the `CLANG_DATAFLOW_LOG` environment variable.
  `CLANG_DATAFLOW_LOG=-` writes a textual dataflow log to stderr, and `CLANG_DATAFLOW_LOG=<dir>` writes HTML logs under `<dir>`.

### Improvements to clangd

#### Inlay hints

- Structured bindings to data members now show which member each binding
  refers to, e.g. `auto [.name=n, .age=a] = person;`. The hint is omitted when
  the binding has the same name as the member. It is controlled by the
  `InlayHints.Designators` configuration option.

- Designator hints in C struct initializers are now shown for every field,
  e.g. `struct Point p = {.x=1, .y=2};`. Before, some of them could be
  missing. They are controlled by the `InlayHints.Designators` configuration
  option.

#### Diagnostics

- Query-based custom clang-tidy checks can now be enabled with the
  `Diagnostics.ClangTidy.ExperimentalCustomChecks` clangd configuration option.
  Custom checks are subject to `FastCheckFilter`, and therefore require
  `FastCheckFilter: Loose` or `None` to run.

#### Semantic Highlighting

#### Compile flags

#### Hover

- The type a `decltype` resolves to is now also shown for composite types,
  e.g. `decltype(x)&` is displayed as `int&`. Qualifiers applied to a
  `decltype` are no longer dropped, so `const decltype(x)` is displayed as
  `const int` rather than `int`.

#### Code completion

- Parameters declared with a `decltype` are now displayed as the type the
  `decltype` resolves to, e.g. `set_x(int val)` rather than
  `set_x(decltype(x) val)`.

#### Code actions

- clangd now applies clang-tidy fix-it post-processing before exposing fixes.

- The `Extract to function` tweak is now offered for selections consisting of
  a single expression-statement (e.g. a lone function call or an overloaded
  operator call such as `stream << 42;`), which it previously refused to
  extract.

- The `Extract to function` tweak is now also available in C files, where
  it previously always refused to apply. Captured variables are passed by
  value when possible, and otherwise via a pointer parameter, since C has
  no references.

- The `Define outline` tweak no longer copies attributes (`[[...]]`,
  `__attribute__((...))` and `__declspec(...)`) from the declaration to the
  generated out-of-line definition.

- The `Add using-declaration` tweak now removes redundant namespace qualifiers
  from all unshadowed occurrences of the symbol within the target scope, rather
  than only the selected occurrence.

#### Signature help

- Parameters declared with a `decltype` are now displayed as the type the
  `decltype` resolves to, as for code completion.

#### Cross-references

#### Objective-C

#### Miscellaneous

- Fixed `clangd-indexer --format=yaml` emitting invalid YAML when indexing
  C++20 concepts.
  ([#206875](https://github.com/llvm/llvm-project/issues/206875))

- `clangd-indexer` now reads clangd configuration files (`.clangd` and the
  user config) by default. Pass `--enable-config=false` to restore the previous
  behavior.

- Added support for loading dynamic plugins via the `-load` command-line
  option.

### Improvements to clang-doc

### Improvements to clang-query

### Improvements to clang-tidy

- Improved {program}`check_clang_tidy.py` by adding support of
  `-std=cXX-or-earlier` values, mirroring the existing `-std=cXX-or-later`.
  New construct expands to the given standard and every earlier one.

- On Windows, {program}`clang-tidy` will now better match mixes of forwards and
  backwards slashes when using the `--line-filter` option. This also improves
  piping from {program}`git` to {program}`clang-tidy-diff.py`, where slashes
  will now be automatically normalized.

- Fixed a crash in {program}`clang-tidy` when `HeaderFileExtensions` or
  `ImplementationFileExtensions` contains an invalid entry, such as one with a
  leading dot. The invalid option is now reported as a warning.

- {program}`clang-tidy` now recognizes files without an extension as
  headers when `HeaderFileExtensions` includes the empty string. This fixes
  false positives in {doc}`misc-use-internal-linkage
  <clang-tidy/checks/misc/use-internal-linkage>`.

- Added a new {program}`clang-tidy` command line option `-sarif-export=<file>`
  in which clang-tidy diagnostics are exported in the [SARIF](https://sarifweb.azurewebsites.net/)
  format.

#### New checks

- New {doc}`bugprone-macro-condition
  <clang-tidy/checks/bugprone/macro-condition>` check.

  Warns about inconsistent macro usage in preprocessor conditions.

- New {doc}`bugprone-unchecked-expected-access
  <clang-tidy/checks/bugprone/unchecked-expected-access>` check.

  Identifies unsafe accesses to values and errors contained in
  `std::expected<T, E>` or `tl::expected<T, E>` objects.

- New {doc}`bugprone-unsafe-format-string
  <clang-tidy/checks/bugprone/unsafe-format-string>` check.

  Detects usage of vulnerable `printf` and `scanf`-like format string
  functions with unbounded `%s` specifiers that can cause buffer overflows.

- New {doc}`llvm-invalid-regex-pattern
  <clang-tidy/checks/llvm/invalid-regex-pattern>` check.

  Detects malformed regex patterns defined in a single string literal.

- New {doc}`modernize-use-if-consteval
  <clang-tidy/checks/modernize/use-if-consteval>` check.

  Replaces direct `std::is_constant_evaluated()` checks in `if` statements
  with C++23's `if consteval` syntax.

- New {doc}`modernize-use-to-underlying
  <clang-tidy/checks/modernize/use-to-underlying>` check.

  Finds casts from a scoped enumeration (`enum class`) to an integer type and
  replaces them with a call to `std::to_underlying` (introduced in C++23).

- New {doc}`performance-expensive-value-or
  <clang-tidy/checks/performance/expensive-value-or>` check.

  Finds calls to `value_or` (and alternative spellings `valueOr`,
  `ValueOr`) on optional types where the return type is expensive to copy.

- New {doc}`portability-avoid-pragma-comment
  <clang-tidy/checks/portability/avoid-pragma-comment>` check.

  Finds uses of `#pragma comment` and, for `lib` or `linker` comments, suggests
  using the build system for improved portability.

- New {doc}`readability-redundant-zero-initializer
  <clang-tidy/checks/readability/redundant-zero-initializer>` check.

  Finds explicit zero initializers of arrays that can be replaced with empty
  braces.

#### New check aliases

- Renamed {doc}`fuchsia-virtual-inheritance
  <clang-tidy/checks/fuchsia/virtual-inheritance>` to
  {doc}`misc-virtual-inheritance
  <clang-tidy/checks/misc/virtual-inheritance>`
  keeping initial check as an alias to the new one.

- Renamed {doc}`google-global-names-in-headers
  <clang-tidy/checks/google/global-names-in-headers>` to
  {doc}`misc-global-using-in-header
  <clang-tidy/checks/misc/global-using-in-header>`
  keeping initial check as an alias to the new one.

- Renamed {doc}`google-readability-namespace-comments
  <clang-tidy/checks/google/readability-namespace-comments>` to
  {doc}`readability-namespace-comment
  <clang-tidy/checks/readability/namespace-comment>`
  keeping initial check as an alias to the new one.

- Renamed {doc}`google-runtime-operator
  <clang-tidy/checks/google/runtime-operator>` to
  {doc}`bugprone-overloaded-address-of-operator
  <clang-tidy/checks/bugprone/overloaded-address-of-operator>`
  keeping initial check as an alias to the new one.

- Renamed {doc}`llvm-namespace-comment
  <clang-tidy/checks/llvm/namespace-comment>` to
  {doc}`readability-namespace-comment
  <clang-tidy/checks/readability/namespace-comment>`
  keeping initial check as an alias to the new one.

#### Changes in existing checks

- Improved {doc}`bugprone-argument-comment
  <clang-tidy/checks/bugprone/argument-comment>` check by adding the
  {option}`IgnoreMacros <bugprone-argument-comment IgnoreMacros>`,
  {option}`IgnoredParameterNames <bugprone-argument-comment IgnoredParameterNames>`,
  {option}`NullPtrMacros <bugprone-argument-comment NullPtrMacros>` and
  {option}`BoolLiteralMacros <bugprone-argument-comment BoolLiteralMacros>` options.
  The `ZeroOnly` value of {option}`CommentIntegerLiterals <bugprone-argument-comment CommentIntegerLiterals>`
  adds comments only to integer literals with the value zero. The option still accepts `true` and `false`.

- Improved {doc}`bugprone-assignment-in-if-condition
  <clang-tidy/checks/bugprone/assignment-in-if-condition>` check by ignoring
  assignments inside GNU statement expressions unless they form the value of
  the statement expression.

- Fixed a crash in {doc}`bugprone-crtp-constructor-accessibility
  <clang-tidy/checks/bugprone/crtp-constructor-accessibility>` when a
  constructor begins with a macro, and fix-its that inserted `private:` into
  the preceding token, comment or macro argument.

- Improved {doc}`bugprone-easily-swappable-parameters
  <clang-tidy/checks/bugprone/easily-swappable-parameters>` check by no longer
  emitting empty notes for type aliases when {option}`ModelImplicitConversions
  <bugprone-easily-swappable-parameters ModelImplicitConversions>` is enabled.

- Improved {doc}`bugprone-implicit-widening-of-multiplication-result
  <clang-tidy/checks/bugprone/implicit-widening-of-multiplication-result>` check
  by suggesting a wider type of the same signedness as the original operands,
  instead of forcing a signed type, when a multiplication of two unsigned
  operands narrower than `int` is only signed due to integer promotion.

- Improved {doc}`bugprone-macro-parentheses
  <clang-tidy/checks/bugprone/macro-parentheses>` by fixing invalid fixes
  for macro arguments used as names in alias declarations, and correcting
  diagnostic and fix-it locations for tokens containing escaped newlines.

- Fixed a crash in {doc}`bugprone-misplaced-operator-in-strlen-in-alloc
  <clang-tidy/checks/bugprone/misplaced-operator-in-strlen-in-alloc>` when
  checking an array new expression without a size expression.

- Fixed a crash in {doc}`bugprone-misplaced-pointer-arithmetic-in-alloc
  <clang-tidy/checks/bugprone/misplaced-pointer-arithmetic-in-alloc>` when
  pointer arithmetic is applied to a non-array `new` expression whose
  constructor has no arguments.

- Fixed a crash in {doc}`bugprone-pointer-arithmetic-on-polymorphic-object
  <clang-tidy/checks/bugprone/pointer-arithmetic-on-polymorphic-object>` when
  the pointer points to an incomplete (forward-declared) type.

- Improved {doc}`bugprone-redundant-branch-condition
  <clang-tidy/checks/bugprone/redundant-branch-condition>` check:

    - Fixed false positives when the condition variable is changed later in a loop that
      encloses the inner `if`.

    - Fixed false negatives when a nested `if` checks the second operand
      of an outer `&&` condition, as in `if (x && y) { if (y) ... }`.

- Fixed a crash in {doc}`bugprone-std-namespace-modification
  <clang-tidy/checks/bugprone/std-namespace-modification>` when checking
  lambda closure types used as template arguments.

- Improved {doc}`bugprone-string-literal-with-embedded-nul
  <clang-tidy/checks/bugprone/string-literal-with-embedded-nul>` to also check
  `std::basic_string_view` construction and `std::basic_string` construction
  with an explicit allocator.

- Improved {doc}`bugprone-unchecked-optional-access
  <clang-tidy/checks/bugprone/unchecked-optional-access>` check:

  - Fixed false positives on `bsl::optional` and `bdlb::NullableValue`
    constructed from a value or returned by `bsl::make_optional`.

  - Added the {option}`BoolSolverModel
    <bugprone-unchecked-optional-access BoolSolverModel>` option to allow use of
    a "Simple" Boolean model that avoids relying on a SAT solver. Previously,
    only SAT was available. This leads to faster analysis, but the trade-off is
    more false positives (when has value checks involve correlated variables or
    ORs).

  - Fixed a crash and false positives when `ASSERT_TRUE` or `ASSERT_FALSE` is
    given a temporary optional, such as `ASSERT_TRUE(std::optional<int>(opt))`.

- Fixed false positives in {doc}`concurrency-mt-unsafe
  <clang-tidy/checks/concurrency/mt-unsafe>` when calling functions with
  internal linkage (such as those in anonymous namespaces or declared `static`)
  that share a name with an unsafe library function.

- Improved {doc}`cppcoreguidelines-missing-std-forward
  <clang-tidy/checks/cppcoreguidelines/missing-std-forward>` check by diagnosing
  unforwarded `auto&&` parameters in C++20 abbreviated function templates.

- Improved {doc}`cppcoreguidelines-pro-type-member-init
  <clang-tidy/checks/cppcoreguidelines/pro-type-member-init>` check by treating
  `std::array` the same as built-in arrays when `IgnoreArrays` option is enabled.

- Improved {doc}`cppcoreguidelines-use-enum-class
  <clang-tidy/checks/cppcoreguidelines/use-enum-class>` check by omitting unnamed enums from the `enum class` requirement, as previously the check suggested users an ill-formed fix.

- Improved {doc}`cppcoreguidelines-virtual-class-destructor
  <clang-tidy/checks/cppcoreguidelines/virtual-class-destructor>` check by
  emitting the diagnostic and its fix-it notes at the destructor's location
  instead of the class name, whenever the destructor is user-declared. The
  diagnostics are still emitted at the class name for implicitly declared
  destructors.

- Improved {doc}`google-build-explicit-make-pair
  <clang-tidy/checks/google/build-explicit-make-pair>` check by fixing a
  fix-it that changed the type of the pair when an argument is implicitly
  converted to a class type, e.g. from a string literal to `std::string`.

- Improved {doc}`google-default-arguments
  <clang-tidy/checks/google/default-arguments>` check by no longer warning on
  out-of-line method definitions that only inherit default arguments from the
  declaration in the class.

- Improved {doc}`llvm-header-guard
  <clang-tidy/checks/llvm/header-guard>` check by no longer requiring a header
  guard in precompiled headers named `pch.h`.

- Fixed a crash in {doc}`llvmlibc-callee-namespace
  <clang-tidy/checks/llvmlibc/callee-namespace>` when referencing implicitly
  declared global allocation or deallocation functions without a source location.

- Improved {doc}`misc-const-correctness
  <clang-tidy/checks/misc/const-correctness>` check:

  - Fixed false positives when the pointee is written through a pointer that
    is incremented, decremented or adjusted with `+=` or `-=`, such as
    `*p++ = 0`.

  - Fixed false positives when the pointee is written through a pointer
    assignment, such as `*(p = q) = 0`.

  - No longer diagnoses variables declared with `decltype(auto)`, where the
    suggested `const` does not compile.

  - No longer diagnoses parameters of `main`, whose signature is fixed by the
    standard.

  - No longer diagnoses variables used as operands of `std::move` in template
    instantiations, where the suggested `const` would break the move for
    instantiations with real move semantics.

- Improved {doc}`misc-explicit-constructor
  <clang-tidy/checks/misc/explicit-constructor>` check to respect C++20
  `explicit(false)` and dependent `explicit` specifiers on conversion
  operators, matching its handling of constructors.

- Improved {doc}`misc-include-cleaner
  <clang-tidy/checks/misc/include-cleaner>` check:

  - Match {option}`IgnoreHeaders <misc-include-cleaner IgnoreHeaders>` patterns
    containing `/` against header paths on Windows.

  - Fix a crash when a `.clang-format` file contains invalid configuration, such 
    as duplicate keys.

- Fixed an infinite loop in {doc}`misc-multiple-inheritance
  <clang-tidy/checks/misc/multiple-inheritance>` when checking a class that
  inherits from itself or has a circular inheritance graph.

- Fixed a crash in {doc}`misc-no-recursion
  <clang-tidy/checks/misc/no-recursion>` when Objective-C methods or blocks are
  part of a recursive call chain.

- Improved {doc}`misc-redundant-expression
  <clang-tidy/checks/misc/redundant-expression>` by fixing false positives in
  nested expressions involving different macros or a mix of macro and
  non-macro operands.

- Improved {doc}`misc-static-assert
  <clang-tidy/checks/misc/static-assert>` check:

  - Fixed false positives on every `assert` call when the `assert` macro
    itself contains a conditional with a constant condition, as in glibc 2.44
    and later.

  - Fixed false positives when the `assert` argument contains a conditional
    with a constant condition, such as `assert(Flag ? X > 0 : true)`.

- Improved {doc}`misc-static-initialization-cycle
  <clang-tidy/checks/misc/static-initialization-cycle>` check by fixing a
  crash while using it with {program}`clangd` when the initializer of a
  variable is defined in an included file.

- Fixed false positive in {doc}`modernize-make-unique
  <clang-tidy/checks/modernize/make-unique>` in presence of private, protected
  or deleted destructor.

- Fixed a crash in {doc}`modernize-raw-string-literal
  <clang-tidy/checks/modernize/raw-string-literal>` on synthetic string
  literals created for raw user-defined literal operators, such as `12_w`.

- Improved {doc}`modernize-return-braced-init-list
  <clang-tidy/checks/modernize/return-braced-init-list>` check:

  - No longer rewrites the return value when the constructed type has a
    `std::initializer_list` constructor, as the braced form could select a
    different constructor.

  - Fixed a crash when a returned constructor call passes arguments through
    an ellipsis.

- Fixed a crash in {doc}`modernize-use-designated-initializers
  <clang-tidy/checks/modernize/use-designated-initializers>` when analyzing
  malformed code with nested classes and ambiguous initializer.

- Fixed false positive in {doc}`modernize-use-emplace
  <clang-tidy/checks/modernize/use-emplace>` check when a constructor argument
  is `0` or `NULL` used as a null pointer, which an `emplace`-like method would
  forward as an integer.

- Improved {doc}`modernize-use-equals-default
  <clang-tidy/checks/modernize/use-equals-default>` check:

  - Also capture default constructors with explicit default-initialization of
    parents.

  - Fixed fix-its for constructors with member-initializer lists to remove the
    leading `:` and separating `,` tokens instead of relying on post-fix
    cleanup (e.g. when using `--export-fixes`).

- Fixed a crash in {doc}`modernize-use-noexcept
  <clang-tidy/checks/modernize/use-noexcept>` when analyzing malformed template
  code with an unparsed exception specification.

- Extend {doc}`modernize-use-nullptr
  <clang-tidy/checks/modernize/use-nullptr>` to turn `decltype(nullptr)` into
  `std::nullptr_t` from `<cstdef>`.

- Improved {doc}`modernize-use-nullptr
  <clang-tidy/checks/modernize/use-nullptr>` check to avoid replacing `0`
  with `nullptr` in comparisons with ordering types such as
  `std::strong_ordering`.

- Improved {doc}`modernize-use-ranges
  <clang-tidy/checks/modernize/use-ranges>` check by preserving used output
  iterator results when replacing output algorithms such as `std::copy`.

  - Preserved used callable results when replacing `std::for_each` and
    structured binding results when replacing algorithms such as
    `std::equal_range`.

  - Kept diagnostics but suppressed unsafe fix-its when no safe
    result-preserving rewrite is available.

  - Fixed incorrect fix-its for raw pointers to containers.

- Improved {doc}`modernize-use-using
  <clang-tidy/checks/modernize/use-using>` check by preserving leading
  qualifiers, such as `const` in `typedef const int *P;`, which were dropped
  from the aliased type.

- Improved {doc}`performance-inefficient-algorithm
  <clang-tidy/checks/performance/inefficient-algorithm>` check to no longer
  produce a fix with the container or the searched-for value missing, such as
  `.find(43)` or `s.find()`, when either comes from a macro. The value is
  copied as written rather than with its parentheses stripped, and no fix is
  offered when an argument covers only part of a macro expansion, as it then
  has no source text of its own.

- Improved {doc}`performance-inefficient-vector-operation
  <clang-tidy/checks/performance/inefficient-vector-operation>` by adding the
  {option}`ForRangeLoopClasses <performance-inefficient-vector-operation ForRangeLoopClasses>`
  to configure container classes that can be used as sources in range-based `for` loops.

- Improved {doc}`performance-no-automatic-move
  <clang-tidy/checks/performance/no-automatic-move>` check by no longer
  warning when returning a variable captured by a lambda or a block, which is
  never implicitly moved from.

- Improved {doc}`performance-noexcept-move-constructor
  <clang-tidy/checks/performance/noexcept-move-constructor>` check by fixing
  false negatives for implicitly `noexcept(false)` move operations.

- Improved {doc}`performance-prefer-single-char-overloads
  <clang-tidy/checks/performance/prefer-single-char-overloads>` check to
  avoid offering fix-its for string literals originating from macro
  expansions.

- Improved {doc}`performance-unnecessary-copy-initialization
  <clang-tidy/checks/performance/unnecessary-copy-initialization>` check to
  no longer suggest removing unused variables marked `[[maybe_unused]]`. It
  suggests a const reference instead.

- Improved {doc}`readability-braces-around-statements
  <clang-tidy/checks/readability/braces-around-statements>` check by fixing a
  crash when a line splice precedes whitespace after a statement.

- Improved {doc}`readability-convert-member-functions-to-static
  <clang-tidy/checks/readability/convert-member-functions-to-static>` check by
  fixing a crash when checking a const-qualified method declared with the
  `lifetimebound` attribute.

- Improved {doc}`readability-enum-initial-value
  <clang-tidy/checks/readability/enum-initial-value>` check by adding
  the {option}`AllowReferencedInitialValues <readability-enum-initial-value AllowReferencedInitialValues>`
  to support the `INT09-C-EX1` exception, allowing enumerators initialized by referencing
  another enumerator in the same enum (e.g., `last = first`).

- Improved {doc}`readability-function-cognitive-complexity
  <clang-tidy/checks/readability/function-cognitive-complexity>` check by fixing
  a crash when checking a function declared with the `alias` attribute.

- Improved {doc}`readability-identifier-naming
  <clang-tidy/checks/readability/identifier-naming>` check:

  - Fixed a crash when a class inherits from a forward-declared base class.

  - Fixed a crash when checking forward-declared classes with
    {option}`DefaultHungarianPrefix <readability-identifier-naming DefaultHungarianPrefix>` enabled.

  - Fixed {option}`DefaultHungarianPrefix <readability-identifier-naming DefaultHungarianPrefix>`
    being incorrectly diagnosed as an invalid option.

  - Fixed invalid fixes when renaming parameter packs used in `sizeof...`
    expressions.

  - Added the {option}`TypedefInheritAnonTagConfig
    <readability-identifier-naming TypedefInheritAnonTagConfig>`, which checks a
    typedef or type alias that provides the only name of an otherwise unnamed
    tag, such as `typedef enum {} MyEnum;`, against the style configured for
    that tag kind instead of the typedef or type alias style.

  - Added support for naming lambda init-captures (e.g. `[Captured = Var]`) via
    the new `LambdaCapture` options. Simple, non-init captures continue to follow
    the naming style of the variable they capture.

  - Added the {option}`AllowTrailingUnderscore
    <readability-identifier-naming AllowTrailingUnderscore>`, which permits a
    single trailing underscore on any identifier.

- Improved {doc}`readability-named-parameter
  <clang-tidy/checks/readability/named-parameter>` check by ignoring
  standard tag types (e.g. `std::in_place_t`, `std::allocator_arg_t`,
  `std::nothrow_t`, iterator tags, lock tags, etc.) that are used
  exclusively for overload resolution. Added the {option}`IgnoredTypes
  <readability-named-parameter IgnoredTypes>` option to allow customizing the
  set of ignored types.

- Improved {doc}`readability-non-const-parameter
  <clang-tidy/checks/readability/non-const-parameter>` check by fixing false
  positives on pointers passed to atomic builtins, whose operands may be
  written to, such as the `expected` parameter of
  `atomic_compare_exchange_strong()`.

- Improved {doc}`readability-redundant-parentheses
  <clang-tidy/checks/readability/redundant-parentheses>` check:

  - Fixed a false positive on the required parentheses of `typeof` and
    `typeof_unqual` operands.

  - Fixed false positives and incorrect fixes caused by synthetic parentheses
    in reference non-type template parameter uses, `__builtin_dump_struct` calls,
    and OpenMP `linear` clauses.

  - Fixed false positives on parentheses that determine the deduced type in
    `decltype((x))` and in the initializers and return statements of
    `decltype(auto)` declarations.

- Improved {doc}`readability-redundant-smartptr-get
  <clang-tidy/checks/readability/redundant-smartptr-get>` check by diagnosing
  redundant `get()` calls on smart pointers returned through type aliases.

- Improved {doc}`readability-simplify-boolean-expr
  <clang-tidy/checks/readability/simplify-boolean-expr>` check:

  - Fixed invalid fixes when applying De Morgan's theorem to overloaded
    comparison operators.

  - No longer offers fixes that remove a left operand with side effects, such
    as `f()` in `f() || true`.

- Improved {doc}`readability-suspicious-call-argument
  <clang-tidy/checks/readability/suspicious-call-argument>` check by fixing the
  default `dist` and `dst` abbreviations of `distance` not being recognized.

- Improved {doc}`readability-trailing-comma
  <clang-tidy/checks/readability/trailing-comma>` check:

  - Fixed false positives on designated initializers, where initializer lists
    synthesized for intermediate subobjects caused the trailing comma of the
    enclosing list to be incorrectly rewritten.

  - Ignored preprocessor directives such as `#endif` that appear immediately
    before an enum's closing brace, which previously produced a false positive
    and a fix-it that inserted a comma after the directive.

  - Fixed a false positive on empty brace initializers of types with default
    member initializers.

  - Fixed false positives on brace initializers and enums with a single
    element that spans multiple lines, such as an expression or a concatenated
    string literal broken across lines.

- Improved {doc}`readability-use-std-min-max
  <clang-tidy/checks/readability/use-std-min-max>` check by fixing spurious
  trailing semicolons and lost comments when the `if` body has no braces.

#### Removed checks

- Removed the deprecated `zircon-temporary-objects` check. Users should migrate to
  {doc}`fuchsia-temporary-objects <clang-tidy/checks/fuchsia/temporary-objects>`.

#### Miscellaneous

- Fixed {program}`clang-tidy` adding an unwanted blank line when automatically
  inserting a missing `#include`, which stopped {program}`clang-format` and
  the `llvm-include-order` check from being able to sort it correctly afterwards.

### Improvements to include-fixer

### Improvements to clang-include-fixer

### Improvements to modularize

### Improvements to pp-trace

### Clang-tidy Visual Studio plugin
