//===-- ResourceScriptCppFilter.cpp ----------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===---------------------------------------------------------------------===//
//
// This file implements an interface defined in ResourceScriptCppFilter.h.
//
//===---------------------------------------------------------------------===//

#include "ResourceScriptCppFilter.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"

#include <vector>

using namespace llvm;
using namespace llvm::rc;

static Error createError(const Twine &Message) {
  return make_error<StringError>(Message, inconvertibleErrorCode());
}

namespace {

class Filter {
public:
  Filter(StringRef Input, int DefaultCodePage, CodePageTable &CodePages)
      : Data(Input), DataLength(Input.size()), DefaultCodePage(DefaultCodePage),
        CodePages(CodePages), ActiveCodePage(DefaultCodePage) {}

  Expected<std::string> run();

private:
  // Parse the line, returning whether the line should be included in
  // the output. OutputOffset is the offset, in the output built so far, at
  // which the content following this line will start.
  Expected<bool> parseLine(StringRef Line, size_t OutputOffset);

  // Interpret `#pragma code_page( [ DEFAULT | <n> ] )`. Directive is the
  // contents of the line following the leading '#'. Directives that aren't
  // this pragma are left alone.
  Error parseCodePagePragma(StringRef Directive, size_t OutputOffset);

  bool streamEof() const;

  StringRef Data;
  size_t DataLength;
  int DefaultCodePage;
  CodePageTable &CodePages;
  int ActiveCodePage;
  // The code pages to restore when returning from each included file.
  SmallVector<int, 4> IncludeCodePages;

  size_t Pos = 0;
  bool Outputting = true;
};

Expected<std::string> Filter::run() {
  std::vector<StringRef> Output;
  size_t OutputLength = 0;

  while (!streamEof() && Pos != StringRef::npos) {
    size_t LineStart = Pos;
    Pos = Data.find_first_of("\r\n", Pos);
    Pos = Data.find_first_not_of("\r\n", Pos);
    StringRef Line = Data.take_front(Pos).drop_front(LineStart);

    Expected<bool> KeepLine = parseLine(Line, OutputLength);
    if (!KeepLine)
      return KeepLine.takeError();

    if (*KeepLine) {
      Output.push_back(Line);
      OutputLength += Line.size();
    }
  }

  return llvm::join(Output, "");
}

Expected<bool> Filter::parseLine(StringRef Line, size_t OutputOffset) {
  Line = Line.ltrim();

  if (!Line.consume_front("#")) {
    // A normal content line, filtered according to the current mode.
    return Outputting;
  }

  // Found a preprocessing directive line. From here on, we always return
  // false since the preprocessing directives should be filtered out.

  // Interpret `#pragma code_page` before dropping the line, but only where
  // the surrounding content is being kept: rc.exe doesn't honor the pragma in
  // the files whose contribution it discards.
  //
  // rc.exe additionally ignores the pragma in an *included* .rc file, which it
  // documents as a limitation to work around rather than as intended behavior.
  // We honor it there instead, up to the end of that file: silently discarding
  // a pragma that the author wrote is the very bug this handling exists to fix.
  if (Outputting)
    if (Error Err = parseCodePagePragma(Line, OutputOffset))
      return std::move(Err);

  Line.consume_front("line");
  if (!Line.starts_with(" "))
    return false; // Not a line directive (pragma etc).

  // #line 123 "path/file.h"
  // # 123 "path/file.h" 1

  Line =
      Line.ltrim(); // There could be multiple spaces after the #line directive

  size_t N;
  if (Line.consumeInteger(10, N)) // Returns true to signify an error
    return false;

  Line = Line.ltrim();

  if (!Line.consume_front("\""))
    return false; // Malformed line, no quote found.

  // Split the string at the last quote (in case the path name had
  // escaped quotes as well).
  auto [File, Flags] = Line.rsplit('"');

  StringRef Ext = File.rsplit('.').second;

  if (Ext.equals_insensitive("h") || Ext.equals_insensitive("c")) {
    Outputting = false;
  } else {
    Outputting = true;
  }

  // A GNU-style line marker has flag 1 when entering an included file and
  // flag 2 when returning from it. Restore the includer's code page on return,
  // so that a pragma in an included file doesn't leak out of it.
  StringRef Flag = Flags.ltrim().take_until(isSpace);
  if (Flag == "1") {
    IncludeCodePages.push_back(ActiveCodePage);
  } else if (Flag == "2" && !IncludeCodePages.empty()) {
    ActiveCodePage = IncludeCodePages.pop_back_val();
    CodePages.add(OutputOffset, ActiveCodePage);
  }

  return false;
}

Error Filter::parseCodePagePragma(StringRef Directive, size_t OutputOffset) {
  // rc.exe requires '#' and 'pragma' to be adjacent and quietly ignores the
  // directive otherwise. A preprocessor normalizes the spelling long before we
  // see it, so honoring that quirk would only make llvm-rc treat the same file
  // differently with and without -no-preprocess.
  StringRef Rest = Directive.ltrim();
  if (!Rest.consume_front_insensitive("pragma"))
    return Error::success();

  // Require a separator, so that a directive such as `#pragmatic` isn't
  // mistaken for a pragma.
  if (Rest.empty() || !isSpace(Rest.front()))
    return Error::success();

  Rest = Rest.ltrim();
  if (!Rest.consume_front_insensitive("code_page"))
    return Error::success();

  // rc.exe matches this pragma's name by prefix and then insists on the
  // argument list, so `#pragma code_pages(1)` is an error there (RC4210)
  // rather than some unrelated pragma. Match that.
  Rest = Rest.ltrim();
  if (!Rest.consume_front("("))
    return createError("Missing left parenthesis in code_page #pragma");

  size_t Close = Rest.find(')');
  if (Close == StringRef::npos)
    return createError("Unterminated #pragma code_page directive");

  StringRef Arg = Rest.substr(0, Close).trim();

  int CodePage;
  if (Arg.equals_insensitive("DEFAULT")) {
    // Revert to whatever was in effect before any pragma was seen.
    CodePage = DefaultCodePage;
  } else if (Arg.getAsInteger(10, CodePage) || CodePage <= 0) {
    // rc.exe accepts a positive decimal number here and nothing else; notably,
    // 0, a hexadecimal code page or an empty argument list is an error
    // (RC4212).
    return createError("Invalid #pragma code_page argument '" + Arg +
                       "'; expected a decimal code page number or DEFAULT");
  }

  ActiveCodePage = CodePage;
  CodePages.add(OutputOffset, CodePage);
  return Error::success();
}

bool Filter::streamEof() const { return Pos == DataLength; }

} // anonymous namespace

namespace llvm {
namespace rc {

int CodePageTable::lookup(size_t Offset, int Default) const {
  // The last transition at or before Offset is the one in effect.
  auto It = llvm::upper_bound(
      Transitions, Offset, [](size_t Offset, const std::pair<size_t, int> &T) {
        return Offset < T.first;
      });
  if (It == Transitions.begin())
    return Default;
  return std::prev(It)->second;
}

Expected<std::string> filterCppOutput(StringRef Input, int DefaultCodePage,
                                      CodePageTable &CodePages) {
  // Drop a UTF-8 BOM before looking for directives, so that one written on the
  // very first line is still recognized as a directive rather than passed
  // through as content. The tokenizer doesn't require the BOM to be present.
  Input.consume_front("\xef\xbb\xbf");
  return Filter(Input, DefaultCodePage, CodePages).run();
}

} // namespace rc
} // namespace llvm
