//===-- SpecialCaseList.cpp - special case list for sanitizers ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This is a utility class for instrumentation passes (like AddressSanitizer
// or ThreadSanitizer) to avoid instrumenting some functions or global
// variables, or to instrument some functions or global variables in a specific
// way, based on a user-supplied list.
//
//===----------------------------------------------------------------------===//

#include "llvm/Support/SpecialCaseList.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/RadixTree.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/iterator_range.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/GlobPattern.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Regex.h"
#include "llvm/Support/VirtualFileSystem.h"
#include "llvm/Support/WithColor.h"
#include <assert.h>
#include <memory>
#include <mutex>
#include <stdio.h>
#include <string>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

namespace llvm {

namespace {

/// Equivalent to `Line.trim()`, but without building a character set on every
/// call; lines in large lists rarely have any whitespace to strip.
StringRef trimLine(StringRef Line) {
  auto IsSpace = [](char C) {
    return C == ' ' || C == '\t' || C == '\n' || C == '\v' || C == '\f' ||
           C == '\r';
  };
  while (!Line.empty() && IsSpace(Line.front()))
    Line = Line.drop_front();
  while (!Line.empty() && IsSpace(Line.back()))
    Line = Line.drop_back();
  return Line;
}

// Lagacy v1 matcher.
class RegexMatcher {
public:
  Error insert(StringRef Pattern, unsigned LineNumber, bool SlashAgnostic);
  unsigned match(StringRef Query) const;
  StringRef findRule(unsigned LineNo) const;

private:
  struct Reg {
    Reg(StringRef Name, unsigned LineNo, Regex &&Rg)
        : Name(Name), LineNo(LineNo), Rg(std::move(Rg)) {}
    StringRef Name;
    unsigned LineNo;
    Regex Rg;
  };

  std::vector<Reg> RegExes;
};

class GlobMatcher {
public:
  Error insert(StringRef Pattern, unsigned LineNumber, bool SlashAgnostic);
  unsigned match(StringRef Query) const;
  StringRef findRule(unsigned LineNo) const;

private:
  struct Glob {
    Glob(StringRef Name, unsigned LineNo, unsigned Order, GlobPattern &&Pattern)
        : Name(Name), LineNo(LineNo), Order(Order),
          Pattern(std::move(Pattern)) {}
    StringRef Name;
    unsigned LineNo;
    /// Position among all patterns inserted into this matcher, literals
    /// included. When several patterns match, the latest one wins.
    unsigned Order;
    GlobPattern Pattern;
  };

  /// A pattern without metacharacters matches exactly one string, and a
  /// pattern of the form `prefix*` (with no other metacharacters) matches any
  /// string starting with that prefix. Together these are the vast majority of
  /// entries in large lists, so they are kept out of `Globs` and matched
  /// without compiling a `GlobPattern`: literals by hash lookup and prefixes by
  /// a walk over a radix tree that needs no per-pattern match.
  struct SimplePattern {
    StringRef Name;
    unsigned LineNo;
    unsigned Order;
  };

  void LazyInit() const;

  std::vector<Glob> Globs;
  std::vector<SimplePattern> Literals;
  std::vector<SimplePattern> Prefixes;
  unsigned NumPatterns = 0;

  /// Maps each literal to the index in `Literals` of its latest occurrence.
  mutable DenseMap<StringRef, unsigned> LiteralIndex;

  /// Maps each prefix to the indices in `Prefixes` of the patterns with that
  /// prefix, in insertion order.
  mutable RadixTree<iterator_range<StringRef::const_iterator>,
                    SmallVector<int, 1>>
      PrefixToPattern;

  mutable RadixTree<iterator_range<StringRef::const_iterator>,
                    RadixTree<iterator_range<StringRef::const_reverse_iterator>,
                              SmallVector<int, 1>>>
      PrefixSuffixToGlob;

  mutable RadixTree<iterator_range<StringRef::const_iterator>,
                    SmallVector<int, 1>>
      SubstrToGlob;

  mutable bool Initialized = false;
};

struct QueryOptions {
  bool UseGlobs = true;
  bool RemoveDotSlash = false;
  bool WarnDotSlashMatch = false;
  bool SlashAgnostic = false;
};

/// Represents a set of patterns and their line numbers
class Matcher {
public:
  explicit Matcher(QueryOptions QOpts);

  Error insert(StringRef Pattern, unsigned LineNumber);
  unsigned match(StringRef Query) const;

  bool matchAny(StringRef Query) const { return match(Query); }

private:
  unsigned matchInternal(StringRef Query) const;
  StringRef findRule(unsigned LineNo) const;

  std::variant<RegexMatcher, GlobMatcher> M;
  QueryOptions Options;
  mutable std::once_flag Warned;
};

Error RegexMatcher::insert(StringRef Pattern, unsigned LineNumber,
                           bool SlashAgnostic) {
  if (Pattern.empty())
    return createStringError(errc::invalid_argument,
                             "Supplied regex was blank");

  // Replace * with .*
  auto Regexp = Pattern.str();
  for (size_t pos = 0; (pos = Regexp.find('*', pos)) != std::string::npos;
       pos += strlen(".*")) {
    Regexp.replace(pos, strlen("*"), ".*");
  }

  Regexp = (Twine("^(") + StringRef(Regexp) + ")$").str();

  // Check that the regexp is valid.
  Regex CheckRE(Regexp);
  std::string REError;
  if (!CheckRE.isValid(REError))
    return createStringError(errc::invalid_argument, REError);

  RegExes.emplace_back(Pattern, LineNumber, std::move(CheckRE));
  return Error::success();
}

unsigned RegexMatcher::match(StringRef Query) const {
  for (const auto &R : reverse(RegExes))
    if (R.Rg.match(Query))
      return R.LineNo;
  return 0;
}

StringRef RegexMatcher::findRule(unsigned LineNo) const {
  for (const auto &R : RegExes)
    if (R.LineNo == LineNo)
      return R.Name;
  llvm_unreachable("`findRule` should be called only with correct `LineNo`");
  return {};
}

Error GlobMatcher::insert(StringRef Pattern, unsigned LineNumber,
                          bool SlashAgnostic) {
  if (Pattern.empty())
    return createStringError(errc::invalid_argument, "Supplied glob was blank");

  if (GlobPattern::isPlainLiteral(Pattern, SlashAgnostic)) {
    Literals.push_back({Pattern, LineNumber, NumPatterns++});
    return Error::success();
  }
  if (Pattern.size() > 1 && Pattern.back() == '*' &&
      GlobPattern::isPlainLiteral(Pattern.drop_back(), SlashAgnostic)) {
    Prefixes.push_back({Pattern, LineNumber, NumPatterns++});
    return Error::success();
  }

  auto Res =
      GlobPattern::create(Pattern, /*MaxSubPatterns=*/1024, SlashAgnostic);
  if (auto Err = Res.takeError())
    return Err;
  Globs.emplace_back(Pattern, LineNumber, NumPatterns++, std::move(Res.get()));
  return Error::success();
}

void GlobMatcher::LazyInit() const {
  if (LLVM_LIKELY(Initialized))
    return;
  Initialized = true;

  LiteralIndex.reserve(Literals.size());
  for (const auto &[Idx, L] : enumerate(Literals))
    LiteralIndex[L.Name] = Idx;

  for (const auto &[Idx, P] : enumerate(Prefixes)) {
    auto &V = PrefixToPattern.emplace(P.Name.drop_back()).first->second;
    V.emplace_back(Idx);
  }

  for (const auto &[Idx, G] : enumerate(Globs)) {
    StringRef Prefix = G.Pattern.prefix();
    StringRef Suffix = G.Pattern.suffix();

    if (Suffix.empty() && Prefix.empty()) {
      // If both prefix and suffix are empty put into special tree to search by
      // substring in a middle.
      StringRef Substr = G.Pattern.longest_substr();
      if (!Substr.empty()) {
        // But only if substring is not empty. Searching this tree is more
        // expensive.
        auto &V = SubstrToGlob.emplace(Substr).first->second;
        V.emplace_back(Idx);
        continue;
      }
    }

    auto &SToGlob = PrefixSuffixToGlob.emplace(Prefix).first->second;
    auto &V = SToGlob.emplace(reverse(Suffix)).first->second;
    V.emplace_back(Idx);
  }
}

unsigned GlobMatcher::match(StringRef Query) const {
  LazyInit();

  // Insertion order and line number of the best match so far. Among all
  // matching patterns the one inserted last wins.
  int Best = -1;
  unsigned BestLineNo = 0;

  if (!Literals.empty()) {
    auto It = LiteralIndex.find(Query);
    if (It != LiteralIndex.end()) {
      const SimplePattern &L = Literals[It->second];
      Best = L.Order;
      BestLineNo = L.LineNo;
    }
  }

  if (!PrefixToPattern.empty()) {
    // Every prefix reached by `find_prefixes` matches; within one prefix the
    // last inserted pattern wins.
    for (const auto &[_, V] : PrefixToPattern.find_prefixes(Query)) {
      const SimplePattern &P = Prefixes[V.back()];
      if (Best < static_cast<int>(P.Order)) {
        Best = P.Order;
        BestLineNo = P.LineNo;
      }
    }
  }

  if (!PrefixSuffixToGlob.empty()) {
    for (const auto &[_, SToGlob] : PrefixSuffixToGlob.find_prefixes(Query)) {
      for (const auto &[_, V] : SToGlob.find_prefixes(reverse(Query))) {
        for (int Idx : reverse(V)) {
          const GlobMatcher::Glob &G = Globs[Idx];
          if (Best > static_cast<int>(G.Order))
            break;
          if (G.Pattern.match(Query)) {
            Best = G.Order;
            BestLineNo = G.LineNo;
            // As soon as we find a match in the vector, we can break for this
            // vector, since the globs are already sorted by priority within the
            // prefix group. However, we continue searching other prefix groups
            // in the map, as they may contain a better match overall.
            break;
          }
        }
      }
    }
  }

  if (!SubstrToGlob.empty()) {
    // As we don't know when substring exactly starts, we will try all
    // possibilities. In most cases search will fail on first characters.
    for (StringRef Q = Query; !Q.empty(); Q = Q.drop_front()) {
      for (const auto &[_, V] : SubstrToGlob.find_prefixes(Q)) {
        for (int Idx : reverse(V)) {
          const GlobMatcher::Glob &G = Globs[Idx];
          if (Best > static_cast<int>(G.Order))
            break;
          if (G.Pattern.match(Query)) {
            Best = G.Order;
            BestLineNo = G.LineNo;
            // As soon as we find a match in the vector, we can break for this
            // vector, since the globs are already sorted by priority within the
            // prefix group. However, we continue searching other prefix groups
            // in the map, as they may contain a better match overall.
            break;
          }
        }
      }
    }
  }
  return BestLineNo;
}

StringRef GlobMatcher::findRule(unsigned LineNo) const {
  for (const auto &G : Globs)
    if (G.LineNo == LineNo)
      return G.Name;
  for (const auto &L : Literals)
    if (L.LineNo == LineNo)
      return L.Name;
  for (const auto &P : Prefixes)
    if (P.LineNo == LineNo)
      return P.Name;
  llvm_unreachable("`findRule` should be called only with correct `LineNo`");
  return {};
}

Matcher::Matcher(QueryOptions QOpts) : Options(QOpts) {
  if (Options.UseGlobs)
    M.emplace<GlobMatcher>();
  else
    M.emplace<RegexMatcher>();
}

Error Matcher::insert(StringRef Pattern, unsigned LineNumber) {
  return std::visit(
      [&](auto &V) {
        return V.insert(Pattern, LineNumber, Options.SlashAgnostic);
      },
      M);
}

/// Matches Query against the patterns. The behavior is controlled by
/// `#!special-case-list` version.
//
// - Version 1 and 2: Path is matched as-is, regardless of presence of "./".
// - Version 3, 5 and higher: Paths with leading dot-slash are canonicalized
//   to paths without dot-slash before matching. This means that a rule
//   like `src=./foo` will never match, and `src=foo` will match both
//   `foo` and `./foo`. (Version 3 never became default but has this behavior).
// - Version 4: Transitionary version. Paths are matched both ways
//   (canonicalized and non-canonicalized) to maintain backward compatibility.
//   If a match only works with the old behavior (non-canonicalized), a warning
//   is emitted.
unsigned Matcher::match(StringRef Query) const {
  if (!Options.RemoveDotSlash)
    return matchInternal(Query);

  if (!Options.WarnDotSlashMatch)
    return matchInternal(llvm::sys::path::remove_leading_dotslash(Query));

  StringRef FixedQuery = llvm::sys::path::remove_leading_dotslash(Query);
  unsigned FixedMatched = matchInternal(FixedQuery);
  if (FixedQuery == Query)
    return FixedMatched;

  unsigned OriginalMatch = matchInternal(Query);
  if (OriginalMatch > FixedMatched) {
    std::call_once(Warned, [&]() {
      WithColor::warning() << "Deprecated behaviour: pattern '"
                           << findRule(OriginalMatch) << "' matches '" << Query
                           << "', update it to match '" << FixedQuery
                           << "' instead (further warnings suppressed).\n";
    });
  }
  return std::max(OriginalMatch, FixedMatched);
}

unsigned Matcher::matchInternal(StringRef Query) const {
  return std::visit([&](auto &V) -> unsigned { return V.match(Query); }, M);
}

StringRef Matcher::findRule(unsigned LineNo) const {
  return std::visit([&](auto &V) -> StringRef { return V.findRule(LineNo); },
                    M);
}
} // namespace

class SpecialCaseList::Section::SectionImpl {
public:
  const Matcher *findMatcher(StringRef Prefix, StringRef Category) const;

  using SectionEntries = StringMap<StringMap<Matcher>>;

  explicit SectionImpl(QueryOptions QOpts) : SectionMatcher(QOpts) {}

  Matcher SectionMatcher;
  SectionEntries Entries;
};

// TODO: Refactor this to return Expected<...>
std::unique_ptr<SpecialCaseList>
SpecialCaseList::create(const std::vector<std::string> &Paths,
                        llvm::vfs::FileSystem &FS, std::string &Error) {
  std::unique_ptr<SpecialCaseList> SCL(new SpecialCaseList());
  if (SCL->createInternal(Paths, FS, Error))
    return SCL;
  return nullptr;
}

std::unique_ptr<SpecialCaseList> SpecialCaseList::create(const MemoryBuffer *MB,
                                                         std::string &Error) {
  std::unique_ptr<SpecialCaseList> SCL(new SpecialCaseList());
  if (SCL->createInternal(MB, Error))
    return SCL;
  return nullptr;
}

std::unique_ptr<SpecialCaseList>
SpecialCaseList::createOrDie(const std::vector<std::string> &Paths,
                             llvm::vfs::FileSystem &FS) {
  std::string Error;
  if (auto SCL = create(Paths, FS, Error))
    return SCL;
  report_fatal_error(Twine(Error));
}

bool SpecialCaseList::createInternal(const std::vector<std::string> &Paths,
                                     vfs::FileSystem &VFS, std::string &Error) {
  for (size_t i = 0; i < Paths.size(); ++i) {
    const auto &Path = Paths[i];
    ErrorOr<std::unique_ptr<MemoryBuffer>> FileOrErr =
        VFS.getBufferForFile(Path);
    if (std::error_code EC = FileOrErr.getError()) {
      Error = (Twine("can't open file '") + Path + "': " + EC.message()).str();
      return false;
    }
    std::string ParseError;
    if (!parse(i, FileOrErr.get().get(), ParseError)) {
      Error = (Twine("error parsing file '") + Path + "': " + ParseError).str();
      return false;
    }
  }
  return true;
}

bool SpecialCaseList::createInternal(const MemoryBuffer *MB,
                                     std::string &Error) {
  if (!parse(0, MB, Error))
    return false;
  return true;
}

Expected<SpecialCaseList::Section *>
SpecialCaseList::addSection(StringRef SectionStr, unsigned FileNo,
                            unsigned LineNo, bool UseGlobs) {
  SectionStr = SectionStr.copy(StrAlloc);
  Sections.emplace_back(SectionStr, FileNo, UseGlobs);
  auto &Section = Sections.back();

  if (auto Err = Section.Impl->SectionMatcher.insert(SectionStr, LineNo)) {
    return createStringError(errc::invalid_argument,
                             "malformed section at line " + Twine(LineNo) +
                                 ": '" + SectionStr +
                                 "': " + toString(std::move(Err)));
  }

  return &Section;
}

bool SpecialCaseList::parse(unsigned FileIdx, const MemoryBuffer *MB,
                            std::string &Error) {
  unsigned long long Version = 2;

  StringRef Header = MB->getBuffer();
  if (Header.consume_front("#!special-case-list-v"))
    consumeUnsignedInteger(Header, 10, Version);

  auto MinVersion = [&](unsigned V) { return Version >= V; };

  // In https://reviews.llvm.org/D154014 we added glob support and planned
  // to remove regex support in patterns. We temporarily support the
  // original behavior using regexes if "#!special-case-list-v1" is the
  // first line of the file. For more details, see
  // https://discourse.llvm.org/t/use-glob-instead-of-regex-for-specialcaselists/71666
  bool UseGlobs = MinVersion(2);
  bool RemoveDotSlash = MinVersion(3);
  bool WarnDotSlash = MinVersion(4) && !MinVersion(5);
  // TODO: Improve efficiency on Windows.
  // `SlashAgnostic` makes `GlobMatcher` lookup inefficient by reducing the part
  // of the pattern handled by the RadixTree. This was already the case even
  // before `SlashAgnostic` because `GlobMatcher` pessimizes on escape sequences
  // needed to represent Windows backslashes. A possible, but not unique,
  // solution is to assume (or convert Windows query) backslashes, and
  // preprocess the Glob pattern to use different escape sequences.
  bool SlashAgnostic = MinVersion(4) && llvm::sys::path::is_style_windows(
                                            llvm::sys::path::Style::native);
  bool AllowImplicitSection = !MinVersion(6);

  Section::SectionImpl *CurrentImpl = nullptr;
  if (AllowImplicitSection) {
    auto ErrOrSection = addSection("*", FileIdx, 1, true);
    if (auto Err = ErrOrSection.takeError()) {
      Error = toString(std::move(Err));
      return false;
    }
    CurrentImpl = ErrOrSection.get()->Impl.get();
  }

  // This is the current list of prefixes for all existing users matching file
  // path. We may need parametrization in constructor in future.
  constexpr StringRef PathPrefixes[] = {"src", "!src", "mainfile", "source"};

  // Consecutive entries almost always share their prefix and category, so
  // remember the matcher of the previous entry instead of looking it up again.
  Section::SectionImpl *LastImpl = nullptr;
  StringRef LastPrefix, LastCategory;
  Matcher *LastMatcher = nullptr;

  // Walk the buffer line by line. Like `line_iterator` with blank skipping and
  // '#' as the comment marker: a NUL byte ends the input, "\r\n" and "\n" both
  // end a line, and empty lines and lines starting with '#' are skipped while
  // still counting towards the line number.
  StringRef Rest = MB->getBuffer();
  Rest = Rest.substr(0, Rest.find('\0'));
  for (unsigned LineNo = 1; !Rest.empty(); ++LineNo) {
    size_t EOL = Rest.find('\n');
    StringRef Line = Rest.substr(0, EOL);
    if (EOL == StringRef::npos) {
      Rest = StringRef();
    } else {
      Rest = Rest.substr(EOL + 1);
      Line.consume_back("\r");
    }
    if (Line.empty() || Line.front() == '#')
      continue;

    Line = trimLine(Line);
    if (Line.empty())
      continue;

    // Save section names
    if (Line.starts_with("[")) {
      if (!Line.ends_with("]")) {
        Error =
            ("malformed section header on line " + Twine(LineNo) + ": " + Line)
                .str();
        return false;
      }

      auto ErrOrSection =
          addSection(Line.drop_front().drop_back(), FileIdx, LineNo, UseGlobs);
      if (auto Err = ErrOrSection.takeError()) {
        Error = toString(std::move(Err));
        return false;
      }
      CurrentImpl = ErrOrSection.get()->Impl.get();
      continue;
    }

    // Get our prefix and unparsed glob.
    auto [Prefix, Postfix] = Line.split(":");
    if (Postfix.empty()) {
      // Missing ':' in the line.
      Error = ("malformed line " + Twine(LineNo) + ": '" + Line + "'").str();
      return false;
    }

    if (!CurrentImpl) {
      Error = ("entry without section header on line " + Twine(LineNo) + ": '" +
               Line + "'")
                  .str();
      return false;
    }

    auto [Pattern, Category] = Postfix.split("=");
    if (!LastMatcher || CurrentImpl != LastImpl || Prefix != LastPrefix ||
        Category != LastCategory) {
      QueryOptions QOpts;
      QOpts.UseGlobs = UseGlobs;
      if (llvm::is_contained(PathPrefixes, Prefix)) {
        QOpts.RemoveDotSlash = RemoveDotSlash;
        QOpts.WarnDotSlashMatch = WarnDotSlash;
        QOpts.SlashAgnostic = SlashAgnostic;
      }
      auto [It, _] = CurrentImpl->Entries[Prefix].try_emplace(Category, QOpts);
      LastImpl = CurrentImpl;
      LastPrefix = Prefix;
      LastCategory = Category;
      LastMatcher = &It->second;
    }
    Pattern = Pattern.copy(StrAlloc);
    if (auto Err = LastMatcher->insert(Pattern, LineNo)) {
      Error =
          (Twine("malformed ") + (UseGlobs ? "glob" : "regex") + " in line " +
           Twine(LineNo) + ": '" + Pattern + "': " + toString(std::move(Err)))
              .str();
      return false;
    }
  }

  return true;
}

SpecialCaseList::~SpecialCaseList() = default;

bool SpecialCaseList::inSection(StringRef Section, StringRef Prefix,
                                StringRef Query, StringRef Category) const {
  auto [FileIdx, LineNo] = inSectionBlame(Section, Prefix, Query, Category);
  return LineNo;
}

std::pair<unsigned, unsigned>
SpecialCaseList::inSectionBlame(StringRef Section, StringRef Prefix,
                                StringRef Query, StringRef Category) const {
  for (const auto &S : reverse(Sections)) {
    if (S.Impl->SectionMatcher.matchAny(Section)) {
      unsigned Blame = S.getLastMatch(Prefix, Query, Category);
      if (Blame)
        return {S.FileIdx, Blame};
    }
  }
  return NotFound;
}

SpecialCaseList::Section::Section(StringRef Str, unsigned FileIdx,
                                  bool UseGlobs)
    : Name(Str), FileIdx(FileIdx),
      Impl(std::make_unique<SectionImpl>(
          QueryOptions{UseGlobs, /*RemoveDotSlash=*/false})) {}

SpecialCaseList::Section::Section(Section &&) = default;

SpecialCaseList::Section::~Section() = default;

bool SpecialCaseList::Section::matchName(StringRef Name) const {
  return Impl->SectionMatcher.matchAny(Name);
}

const Matcher *
SpecialCaseList::Section::SectionImpl::findMatcher(StringRef Prefix,
                                                   StringRef Category) const {
  SectionEntries::const_iterator I = Entries.find(Prefix);
  if (I == Entries.end())
    return nullptr;
  StringMap<Matcher>::const_iterator II = I->second.find(Category);
  if (II == I->second.end())
    return nullptr;

  return &II->second;
}

unsigned SpecialCaseList::Section::getLastMatch(StringRef Prefix,
                                                StringRef Query,
                                                StringRef Category) const {
  if (const Matcher *M = Impl->findMatcher(Prefix, Category))
    return M->match(Query);
  return 0;
}

bool SpecialCaseList::Section::hasPrefix(StringRef Prefix) const {
  return Impl->Entries.contains(Prefix);
}

} // namespace llvm
