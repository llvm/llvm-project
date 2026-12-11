//===- Format.h - Utilities for String Format -------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares utilities for formatting strings. They are specially
// tailored to the needs of TableGen'ing op definitions and rewrite rules,
// so they are not expected to be used as widely applicable utilities.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_TABLEGEN_FORMAT_H_
#define MLIR_TABLEGEN_FORMAT_H_

#include "mlir/Support/LLVM.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/SMLoc.h"
#include <array>

namespace mlir {
namespace tblgen {
/// An owned snapshot of a binding. Names omit the leading '$'.
struct FmtBinding {
  std::string name;
  std::string replacement;
};

/// Source context attached to a formatting failure. Location arrays retain
/// Record::getLoc() ordering: the definition followed by multiclass locations.
/// Source buffers must outlive diagnostic emission; the arrays and descriptions
/// themselves are owned.
struct FmtSite {
  SmallVector<llvm::SMLoc, 1> locations;
  std::string description;
};

/// A note emitted when the exact placeholder, including '$', is unbound.
struct FmtMissingBindingNote {
  std::string placeholder;
  std::string note;
};

/// An owned definition and its use sites, attached as an error propagates.
class FmtOrigin {
public:
  static FmtOrigin at(ArrayRef<llvm::SMLoc> locations,
                      const Twine &description);
  static FmtOrigin describe(const Twine &description) {
    return at({}, description);
  }
  FmtOrigin &withUse(ArrayRef<llvm::SMLoc> locations, const Twine &description);
  /// Add a note to emit if the exact placeholder, including '$', is unbound.
  /// Adding the same placeholder again replaces its note.
  FmtOrigin &withMissingBindingNote(StringRef placeholder, StringRef note);
  const FmtSite &getDefinition() const { return definition; }
  ArrayRef<FmtSite> getUses() const { return uses; }
  ArrayRef<FmtMissingBindingNote> getMissingBindingNotes() const {
    return missingBindingNotes;
  }

private:
  FmtSite definition;
  SmallVector<FmtSite, 1> uses;
  SmallVector<FmtMissingBindingNote, 0> missingBindingNotes;
};

/// Why a placeholder could not be expanded in a formatting invocation.
enum class FmtIssueKind {
  MissingNamedBinding,
  PositionalOutOfRange,
  RangeStartOutOfRange,
  InvalidPositionalIndex
};

/// One failed occurrence. Offsets count bytes in the original template.
struct FmtIssue {
  FmtIssueKind kind;
  std::string placeholder;
  size_t offset;
};

/// A failed invocation, including all failed occurrences in template order.
/// All textual data is owned, independently of the template and context.
class FmtError : public llvm::ErrorInfo<FmtError> {
public:
  static char ID;
  FmtError(StringRef format, SmallVector<FmtIssue> issues,
           SmallVector<FmtBinding> bindings, size_t numPositionalArgs);
  StringRef getTemplate() const { return format; }
  ArrayRef<FmtIssue> getIssues() const { return issues; }
  ArrayRef<FmtBinding> getBindings() const { return bindings; }
  size_t getNumPositionalArgs() const { return numPositionalArgs; }
  ArrayRef<FmtOrigin> getOrigins() const { return origins; }
  void appendOrigin(const FmtOrigin &origin) { origins.push_back(origin); }
  void printBindings(raw_ostream &os) const;
  void log(raw_ostream &os) const override;
  std::error_code convertToErrorCode() const override {
    return llvm::inconvertibleErrorCode();
  }

private:
  std::string format;
  SmallVector<FmtIssue> issues;
  SmallVector<FmtBinding> bindings;
  size_t numPositionalArgs;
  SmallVector<FmtOrigin> origins;
};

/// An owned diagnostic message, independent of the error payload. Complete
/// location arrays retain TableGen's multiclass instantiation notes.
struct FmtDiagnostic {
  bool isError;
  SmallVector<llvm::SMLoc, 1> locations;
  std::string message;
};

/// Render a typed formatting failure without printing or terminating. Nonfatal
/// consumers may adapt these messages to their own diagnostic engine.
SmallVector<FmtDiagnostic> getFmtDiagnostics(const FmtError &error);

/// Append owned context without changing the error's type. Other errors pass
/// through unchanged, including non-formatting leaves in an ErrorList.
llvm::Error addFmtOrigin(llvm::Error error, const FmtOrigin &origin);

/// Format context containing substitutions for special placeholders.
///
/// Builtin placeholders have convenience setters and share storage and lookup
/// with custom placeholders. They can be used in all dialects. Their names
/// follow the convention of `$_<name>`. The rationale of the leading underscore
/// is to avoid confusion and name collision: op arguments/attributes/results
/// are named as $<name>, and we can potentially support referencing those
/// entities directly in the format template in the future.
///
/// Custom placeholders are registered by dialect-specific TableGen backends.
/// Registration and lookup names omit the leading '$'.
class FmtContext {
public:
  FmtContext() = default;

  // Create a format context with a list of substitutions.
  FmtContext(ArrayRef<std::pair<StringRef, StringRef>> subs);

  // Setter for custom placeholders
  FmtContext &addSubst(StringRef placeholder, const Twine &subst);

  // Setters for builtin placeholders
  FmtContext &withBuilder(Twine subst);
  FmtContext &withSelf(Twine subst);

  std::optional<StringRef> getSubstFor(StringRef placeholder) const;

  /// Sorted, owned snapshots, including builtin bindings and empty
  /// replacements.
  SmallVector<FmtBinding> getBindings() const;
  void printBindings(raw_ostream &os) const;

private:
  llvm::StringMap<std::string> substMap;
};

namespace detail {
llvm::Expected<std::string> formatWithPositionalArgs(
    StringRef fmt, const FmtContext &ctx, size_t numArgs,
    llvm::function_ref<void(size_t, raw_ostream &)> emitArg);
} // namespace detail

/// Formats text by substituting placeholders in format string with replacement
/// parameters.
///
/// There are two categories of placeholders accepted, both led by a '$' sign:
///
/// 1.a Positional placeholder: $[0-9]+
/// 1.b Positional range placeholder: $[0-9]+...
/// 2. Special placeholder:    $[a-zA-Z_][a-zA-Z0-9_]*
///
/// Replacement parameters for positional placeholders are supplied as the
/// `vals` parameter pack with 1:1 mapping. That is, $0 will be replaced by the
/// first parameter in `vals`, $1 by the second one, and so on. Note that you
/// can use the positional placeholders in any order and repeat any times, for
/// example, "$2 $1 $1 $0" is accepted.
///
/// Replace parameters for positional range placeholders are supplied as if
/// positional placeholders were specified with commas separating them.
///
/// Replacement parameters for special placeholders are supplied using the `ctx`
/// format context.
///
/// To print a '$' literally, escape it with '$$'.
///
/// Eager formatting that validates every placeholder before invoking positional
/// formatting providers. Returns FmtError if:
/// - a named placeholder has no binding in ctx;
/// - a decimal positional index cannot be represented as size_t;
/// - a positional placeholder's index is at least the argument count; or
/// - a positional range starts at or beyond the argument count, including an
///   empty range.
///
/// Empty replacements and unused bindings or arguments are allowed. Replacement
/// text is emitted literally, without recursive expansion. Failures inside
/// positional formatting providers are outside this validation.
///
/// On failure, FmtError owns the template, all failed occurrences and their
/// byte offsets, a snapshot of named bindings, and the positional argument
/// count. No partial output is returned on validation failure. Successful
/// results own their text; neither result nor error borrows the input template,
/// context, or arguments.
template <typename... Ts>
llvm::Expected<std::string> tgfmt(StringRef fmt, const FmtContext &ctx,
                                  Ts &&...vals) {
  auto parameters = std::make_tuple(
      llvm::support::detail::FormatFunctor<Ts>(std::forward<Ts>(vals))...);
  auto adapters = std::apply(
      [](auto &...params) {
        return std::array<llvm::support::detail::FormatFunctorRef,
                          sizeof...(Ts)>{params...};
      },
      parameters);
  return detail::formatWithPositionalArgs(
      fmt, ctx, adapters.size(),
      [&](size_t index, raw_ostream &os) { adapters[index](os, ""); });
}

/// Checked array form, with the same validation and ownership as tgfmt.
llvm::Expected<std::string> tgfmtv(StringRef fmt, const FmtContext &ctx,
                                   ArrayRef<std::string> params);

/// Alias for the reference-taking tgfmt overload, with the same placeholder
/// validation and FmtError conditions documented above.
template <typename... Ts>
llvm::Expected<std::string> tgfmtChecked(StringRef fmt, const FmtContext &ctx,
                                         Ts &&...vals) {
  return tgfmt(fmt, ctx, std::forward<Ts>(vals)...);
}

/// Array form of tgfmtChecked, with the same validation and ownership.
inline llvm::Expected<std::string> tgfmtvChecked(StringRef fmt,
                                                 const FmtContext &ctx,
                                                 ArrayRef<std::string> params) {
  return tgfmtv(fmt, ctx, params);
}
} // namespace tblgen
} // namespace mlir

#endif // MLIR_TABLEGEN_FORMAT_H_
