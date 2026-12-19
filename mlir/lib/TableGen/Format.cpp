//===- Format.cpp - Utilities for String Format ---------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines utilities for formatting strings. They are specially
// tailored to the needs of TableGen'ing op definitions and rewrite rules,
// so they are not expected to be used as widely applicable utilities.
//
//===----------------------------------------------------------------------===//

#include "mlir/TableGen/Format.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/Twine.h"

using namespace mlir;
using namespace mlir::tblgen;

char FmtError::ID;

FmtOrigin FmtOrigin::at(ArrayRef<llvm::SMLoc> locations,
                        const Twine &description) {
  FmtOrigin result;
  result.definition = {{locations.begin(), locations.end()}, description.str()};
  return result;
}

FmtOrigin &FmtOrigin::withUse(ArrayRef<llvm::SMLoc> locations,
                              const Twine &description) {
  uses.push_back({{locations.begin(), locations.end()}, description.str()});
  return *this;
}

FmtOrigin &FmtOrigin::withMissingBindingNote(StringRef placeholder,
                                             StringRef note) {
  for (FmtMissingBindingNote &existing : missingBindingNotes) {
    if (existing.placeholder == placeholder) {
      existing.note = note.str();
      return *this;
    }
  }
  missingBindingNotes.push_back({placeholder.str(), note.str()});
  return *this;
}

FmtError::FmtError(StringRef format, SmallVector<FmtIssue> issues,
                   SmallVector<FmtBinding> bindings, size_t numPositionalArgs)
    : format(format.str()), issues(std::move(issues)),
      bindings(std::move(bindings)), numPositionalArgs(numPositionalArgs) {
  assert(!this->issues.empty() &&
         "formatting error without failed occurrences");
}

static void printBindingList(raw_ostream &os, ArrayRef<FmtBinding> bindings) {
  for (const FmtBinding &binding : bindings) {
    os << '$' << binding.name << " = \"";
    os.write_escaped(binding.replacement, /*UseHexEscapes=*/true) << "\"\n";
  }
}

void FmtError::printBindings(raw_ostream &os) const {
  printBindingList(os, bindings);
}

static StringRef getIssueDescription(const FmtIssue &issue) {
  switch (issue.kind) {
  case FmtIssueKind::MissingNamedBinding:
    return "missing named binding";
  case FmtIssueKind::PositionalOutOfRange:
    return "positional argument out of range";
  case FmtIssueKind::RangeStartOutOfRange:
    return "positional range starts out of range";
  case FmtIssueKind::InvalidPositionalIndex:
    return "invalid positional index";
  }
  llvm_unreachable("unknown formatting issue kind");
}

void FmtError::log(raw_ostream &os) const {
  llvm::interleave(
      getFmtDiagnostics(*this), os,
      [&](const FmtDiagnostic &message) { os << message.message; }, "\n");
}

SmallVector<FmtDiagnostic>
mlir::tblgen::getFmtDiagnostics(const FmtError &error) {
  assert(!error.getIssues().empty() && "formatting error without issues");
  SmallVector<FmtDiagnostic> messages;
  auto add = [&](bool isError, ArrayRef<llvm::SMLoc> locations,
                 const Twine &message) {
    messages.push_back(
        {isError, {locations.begin(), locations.end()}, message.str()});
  };

  // The headline names the innermost origin, but is anchored at the innermost
  // origin that has a valid location, since inner origins may be synthesized.
  const FmtSite *anchor = nullptr;
  for (const FmtOrigin &origin : error.getOrigins()) {
    const FmtSite &site = origin.getDefinition();
    if (!site.locations.empty() && site.locations.front().isValid()) {
      anchor = &site;
      break;
    }
  }
  ArrayRef<llvm::SMLoc> locations =
      anchor ? ArrayRef<llvm::SMLoc>(anchor->locations)
             : ArrayRef<llvm::SMLoc>{};
  StringRef purpose = "template";
  if (!error.getOrigins().empty())
    purpose = error.getOrigins().front().getDefinition().description;
  const FmtIssue &first = error.getIssues().front();
  add(true, locations,
      "cannot substitute '" + first.placeholder + "' while formatting " +
          purpose + ": " + getIssueDescription(first));
  for (const FmtIssue &issue : error.getIssues().drop_front())
    add(false, {},
        "cannot substitute '" + issue.placeholder +
            "' at template byte offset " + Twine(issue.offset) + ": " +
            getIssueDescription(issue));

  std::string escaped;
  llvm::raw_string_ostream(escaped).write_escaped(error.getTemplate(), true);
  add(false, {}, "template: " + escaped);
  add(false, {},
      "failed occurrence of '" + first.placeholder +
          "' starts at template byte offset " + Twine(first.offset));
  for (const auto &[index, origin] : llvm::enumerate(error.getOrigins())) {
    const FmtSite &definition = origin.getDefinition();
    if (index != 0)
      add(false, definition.locations,
          "while formatting " + definition.description);
    for (const FmtSite &use : origin.getUses())
      add(false, use.locations, "while expanding " + use.description);
  }

  std::string available;
  llvm::raw_string_ostream availableStream(available);
  availableStream << "available named substitutions: ";
  if (error.getBindings().empty())
    availableStream << "(none)";
  else
    llvm::interleaveComma(error.getBindings(), availableStream,
                          [&](const FmtBinding &binding) {
                            availableStream << '$' << binding.name;
                          });
  add(false, {}, available);
  size_t count = error.getNumPositionalArgs();
  if (!count)
    add(false, {}, "no positional substitutions were supplied");
  else
    add(false, {},
        "positional substitutions supplied: " + Twine(count) +
            " (available indices: $0 through $" + Twine(count - 1) + ")");
  for (const FmtOrigin &origin : error.getOrigins()) {
    for (const FmtMissingBindingNote &bindingNote :
         origin.getMissingBindingNotes()) {
      if (llvm::any_of(error.getIssues(), [&](const FmtIssue &issue) {
            return issue.kind == FmtIssueKind::MissingNamedBinding &&
                   issue.placeholder == bindingNote.placeholder;
          }))
        add(false, {}, bindingNote.note);
    }
  }
  return messages;
}

llvm::Error mlir::tblgen::addFmtOrigin(llvm::Error error,
                                       const FmtOrigin &origin) {
  return llvm::handleErrors(
      std::move(error), [&](std::unique_ptr<FmtError> payload) -> llvm::Error {
        payload->appendOrigin(origin);
        return llvm::Error(std::move(payload));
      });
}

FmtContext::FmtContext(ArrayRef<std::pair<StringRef, StringRef>> subs) {
  for (auto &sub : subs)
    addSubst(sub.first, sub.second);
}

FmtContext &FmtContext::addSubst(StringRef placeholder, const Twine &subst) {
  substMap[placeholder] = subst.str();
  return *this;
}

FmtContext &FmtContext::withBuilder(Twine subst) {
  return addSubst("_builder", subst);
}

FmtContext &FmtContext::withSelf(Twine subst) {
  return addSubst("_self", subst);
}

std::optional<StringRef> FmtContext::getSubstFor(StringRef placeholder) const {
  auto it = substMap.find(placeholder);
  if (it == substMap.end())
    return {};
  return StringRef(it->second);
}

SmallVector<FmtBinding> FmtContext::getBindings() const {
  SmallVector<FmtBinding> bindings;
  bindings.reserve(substMap.size());
  for (const auto &entry : substMap)
    bindings.push_back({entry.getKey().str(), entry.getValue()});
  llvm::sort(bindings, [](const FmtBinding &lhs, const FmtBinding &rhs) {
    return lhs.name < rhs.name;
  });
  return bindings;
}

void FmtContext::printBindings(raw_ostream &os) const {
  printBindingList(os, getBindings());
}

namespace {
struct Segment {
  enum Kind { Literal, Named, Positional, Range, InvalidIndex };

  Kind kind;
  StringRef text;
  size_t index = 0;
};
} // namespace

static Segment takeSegment(StringRef &remaining) {
  size_t dollar = remaining.find('$');
  if (dollar != 0) {
    StringRef literal = remaining.take_front(dollar);
    remaining = remaining.drop_front(literal.size());
    return {Segment::Literal, literal};
  }

  StringRef original = remaining;
  remaining = remaining.drop_front();
  if (remaining.consume_front('$'))
    return {Segment::Literal, original.take_front()};

  StringRef digits = remaining.take_while(llvm::isDigit);
  if (!digits.empty()) {
    remaining = remaining.drop_front(digits.size());
    bool isRange = remaining.consume_front("...");
    StringRef token = original.drop_back(remaining.size());
    size_t index = 0;
    if (digits.getAsInteger(10, index))
      return {Segment::InvalidIndex, token};
    return {isRange ? Segment::Range : Segment::Positional, token, index};
  }

  StringRef name =
      remaining.take_while([](char c) { return llvm::isAlnum(c) || c == '_'; });
  remaining = remaining.drop_front(name.size());
  return {name.empty() ? Segment::Literal : Segment::Named,
          original.drop_back(remaining.size())};
}

llvm::Expected<std::string> mlir::tblgen::detail::formatWithPositionalArgs(
    StringRef fmt, const FmtContext &ctx, size_t numArgs,
    llvm::function_ref<void(size_t, raw_ostream &)> emitArg) {
  SmallVector<Segment> segments;
  SmallVector<FmtIssue> issues;
  // Resolve named bindings before invoking any user-supplied format providers.
  SmallVector<std::string, 0> namedValues;
  StringRef remaining = fmt;
  while (!remaining.empty()) {
    Segment segment = takeSegment(remaining);
    std::optional<FmtIssueKind> issue;
    switch (segment.kind) {
    case Segment::Literal:
      break;
    case Segment::Named:
      if (auto value = ctx.getSubstFor(segment.text.drop_front()))
        namedValues.push_back(value->str());
      else
        issue = FmtIssueKind::MissingNamedBinding;
      break;
    case Segment::Positional:
      if (segment.index >= numArgs)
        issue = FmtIssueKind::PositionalOutOfRange;
      break;
    case Segment::Range:
      if (segment.index >= numArgs)
        issue = FmtIssueKind::RangeStartOutOfRange;
      break;
    case Segment::InvalidIndex:
      issue = FmtIssueKind::InvalidPositionalIndex;
      break;
    }
    if (issue)
      issues.push_back({*issue, segment.text.str(),
                        static_cast<size_t>(segment.text.data() - fmt.data())});
    segments.push_back(segment);
  }
  if (!issues.empty())
    return llvm::make_error<FmtError>(fmt, std::move(issues), ctx.getBindings(),
                                      numArgs);

  std::string result;
  llvm::raw_string_ostream os(result);
  auto named = namedValues.begin();
  for (const Segment &segment : segments) {
    switch (segment.kind) {
    case Segment::Literal:
      os << segment.text;
      break;
    case Segment::Named:
      os << *named++;
      break;
    case Segment::Positional:
      emitArg(segment.index, os);
      break;
    case Segment::Range:
      emitArg(segment.index, os);
      for (size_t i = segment.index + 1; i < numArgs; ++i) {
        os << ", ";
        emitArg(i, os);
      }
      break;
    case Segment::InvalidIndex:
      llvm_unreachable("invalid segments were rejected before rendering");
    }
  }
  return result;
}

llvm::Expected<std::string> mlir::tblgen::tgfmtv(StringRef fmt,
                                                 const FmtContext &ctx,
                                                 ArrayRef<std::string> params) {
  return detail::formatWithPositionalArgs(
      fmt, ctx, params.size(),
      [&](size_t index, raw_ostream &os) { os << params[index]; });
}
