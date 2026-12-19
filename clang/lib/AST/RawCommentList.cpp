//===--- RawCommentList.cpp - Processing raw comments -----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/AST/RawCommentList.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/Comment.h"
#include "clang/AST/CommentBriefParser.h"
#include "clang/AST/CommentCommandTraits.h"
#include "clang/AST/CommentLexer.h"
#include "clang/AST/CommentParser.h"
#include "clang/AST/CommentSema.h"
#include "clang/Basic/CharInfo.h"
#include "clang/Basic/Diagnostic.h"
#include "clang/Basic/DiagnosticIDs.h"
#include "clang/Basic/DiagnosticOptions.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Allocator.h"
#include <optional>

using namespace clang;

namespace {
/// Get comment kind and bool describing if it is a trailing comment.
std::pair<RawComment::CommentKind, bool> getCommentKind(StringRef Comment,
                                                        bool ParseAllComments) {
  const size_t MinCommentLength = ParseAllComments ? 2 : 3;
  if ((Comment.size() < MinCommentLength) || Comment[0] != '/')
    return std::make_pair(RawComment::RCK_Invalid, false);

  RawComment::CommentKind K;
  if (Comment[1] == '/') {
    if (Comment.size() < 3)
      return std::make_pair(RawComment::RCK_OrdinaryBCPL, false);

    if (Comment[2] == '/')
      K = RawComment::RCK_BCPLSlash;
    else if (Comment[2] == '!')
      K = RawComment::RCK_BCPLExcl;
    else
      return std::make_pair(RawComment::RCK_OrdinaryBCPL, false);
  } else {
    assert(Comment.size() >= 4);

    // Comment lexer does not understand escapes in comment markers, so pretend
    // that this is not a comment.
    if (Comment[1] != '*' ||
        Comment[Comment.size() - 2] != '*' ||
        Comment[Comment.size() - 1] != '/')
      return std::make_pair(RawComment::RCK_Invalid, false);

    if (Comment[2] == '*')
      K = RawComment::RCK_JavaDoc;
    else if (Comment[2] == '!')
      K = RawComment::RCK_Qt;
    else
      return std::make_pair(RawComment::RCK_OrdinaryC, false);
  }
  const bool TrailingComment = (Comment.size() > 3) && (Comment[3] == '<');
  return std::make_pair(K, TrailingComment);
}

bool mergedCommentIsTrailingComment(StringRef Comment) {
  return (Comment.size() > 3) && (Comment[3] == '<');
}

/// Returns true if R1 and R2 both have valid locations that start on the same
/// column.
bool commentsStartOnSameColumn(const SourceManager &SM, const RawComment &R1,
                               const RawComment &R2) {
  SourceLocation L1 = R1.getBeginLoc();
  SourceLocation L2 = R2.getBeginLoc();
  bool Invalid = false;
  unsigned C1 = SM.getPresumedColumnNumber(L1, &Invalid);
  if (!Invalid) {
    unsigned C2 = SM.getPresumedColumnNumber(L2, &Invalid);
    return !Invalid && (C1 == C2);
  }
  return false;
}
} // unnamed namespace

/// Determines whether there is only whitespace in `Buffer` between `P`
/// and the previous line.
/// \param Buffer The buffer to search in.
/// \param P The offset from the beginning of `Buffer` to start from.
/// \return true if all of the characters in `Buffer` ranging from the closest
/// line-ending character before `P` (or the beginning of `Buffer`) to `P - 1`
/// are whitespace.
static bool onlyWhitespaceOnLineBefore(const char *Buffer, unsigned P) {
  // Search backwards until we see linefeed or carriage return.
  for (unsigned I = P; I != 0; --I) {
    char C = Buffer[I - 1];
    if (isVerticalWhitespace(C))
      return true;
    if (!isHorizontalWhitespace(C))
      return false;
  }
  // We hit the beginning of the buffer.
  return true;
}

/// Returns whether `K` is an ordinary comment kind.
static bool isOrdinaryKind(RawComment::CommentKind K) {
  return (K == RawComment::RCK_OrdinaryBCPL) ||
         (K == RawComment::RCK_OrdinaryC);
}

/// If `Text`, the raw text of a comment, contains nothing but a Doxygen group
/// marker ("@{" or "@}", optionally surrounded by whitespace), returns the
/// offset of the "@" in `Text`.
static std::optional<size_t> findDocGroupMarker(StringRef Text) {
  StringRef Body;
  if (Text.starts_with("//"))
    Body = Text.drop_front(2);
  else if (Text.size() >= 4 && Text.starts_with("/*") && Text.ends_with("*/"))
    Body = Text.drop_front(2).drop_back(2);
  else
    return std::nullopt;

  StringRef Marker = Body.trim();
  if (Marker != "@{" && Marker != "@}")
    return std::nullopt;
  return Marker.data() - Text.data();
}

bool RawComment::isOrdinaryDocGroupMarker(
    const SourceManager &SourceMgr) const {
  return isOrdinary() && findDocGroupMarker(getRawText(SourceMgr));
}

RawComment::RawComment(const SourceManager &SourceMgr, SourceRange SR,
                       const CommentOptions &CommentOpts, bool Merged) :
    Range(SR), RawTextValid(false), BriefTextValid(false),
    IsAttached(false), IsTrailingComment(false),
    IsAlmostTrailingComment(false) {
  // Extract raw comment text, if possible.
  if (SR.getBegin() == SR.getEnd() || getRawText(SourceMgr).empty()) {
    Kind = RCK_Invalid;
    return;
  }

  // Guess comment kind.
  std::pair<CommentKind, bool> K =
      getCommentKind(RawText, CommentOpts.ParseAllComments);

  // Guess whether an ordinary comment is trailing.
  if (CommentOpts.ParseAllComments && isOrdinaryKind(K.first)) {
    FileID BeginFileID;
    unsigned BeginOffset;
    std::tie(BeginFileID, BeginOffset) =
        SourceMgr.getDecomposedLoc(Range.getBegin());
    if (BeginOffset != 0) {
      bool Invalid = false;
      const char *Buffer =
          SourceMgr.getBufferData(BeginFileID, &Invalid).data();
      IsTrailingComment |=
          (!Invalid && !onlyWhitespaceOnLineBefore(Buffer, BeginOffset));
    }
  }

  if (!Merged) {
    Kind = K.first;
    IsTrailingComment |= K.second;

    IsAlmostTrailingComment =
        RawText.starts_with("//<") || RawText.starts_with("/*<");
  } else {
    Kind = RCK_Merged;
    IsTrailingComment =
        IsTrailingComment || mergedCommentIsTrailingComment(RawText);
  }
}

StringRef RawComment::getRawTextSlow(const SourceManager &SourceMgr) const {
  FileID BeginFileID;
  FileID EndFileID;
  unsigned BeginOffset;
  unsigned EndOffset;

  std::tie(BeginFileID, BeginOffset) =
      SourceMgr.getDecomposedLoc(Range.getBegin());
  std::tie(EndFileID, EndOffset) = SourceMgr.getDecomposedLoc(Range.getEnd());

  const unsigned Length = EndOffset - BeginOffset;
  if (Length < 2)
    return StringRef();

  // The comment can't begin in one file and end in another.
  assert(BeginFileID == EndFileID);

  bool Invalid = false;
  const char *BufferStart = SourceMgr.getBufferData(BeginFileID,
                                                    &Invalid).data();
  if (Invalid)
    return StringRef();

  return StringRef(BufferStart + BeginOffset, Length);
}

const char *RawComment::extractBriefText(const ASTContext &Context) const {
  // Lazily initialize RawText using the accessor before using it.
  (void)getRawText(Context.getSourceManager());

  // Since we will be copying the resulting text, all allocations made during
  // parsing are garbage after resulting string is formed.  Thus we can use
  // a separate allocator for all temporary stuff.
  llvm::BumpPtrAllocator Allocator;

  comments::Lexer L(Allocator, Context.getDiagnostics(),
                    Context.getCommentCommandTraits(),
                    Range.getBegin(),
                    RawText.begin(), RawText.end());
  comments::BriefParser P(L, Context.getCommentCommandTraits());

  const std::string Result = P.Parse();
  const unsigned BriefTextLength = Result.size();
  char *BriefTextPtr = new (Context) char[BriefTextLength + 1];
  memcpy(BriefTextPtr, Result.c_str(), BriefTextLength + 1);
  BriefText = BriefTextPtr;
  BriefTextValid = true;

  return BriefTextPtr;
}

comments::FullComment *RawComment::parse(const ASTContext &Context,
                                         const Preprocessor *PP,
                                         const Decl *D) const {
  if (D->isInvalidDecl())
    return nullptr;

  // Lazily initialize RawText using the accessor before using it.
  (void)getRawText(Context.getSourceManager());

  comments::Lexer L(Context.getAllocator(), Context.getDiagnostics(),
                    Context.getCommentCommandTraits(),
                    getSourceRange().getBegin(),
                    RawText.begin(), RawText.end());
  comments::Sema S(Context.getAllocator(), Context.getSourceManager(),
                   Context.getDiagnostics(),
                   Context.getCommentCommandTraits(),
                   PP);
  S.setDecl(D);
  comments::Parser P(L, S, Context.getAllocator(), Context.getSourceManager(),
                     Context.getDiagnostics(),
                     Context.getCommentCommandTraits());

  return P.parseFullComment();
}

static bool onlyWhitespaceBetween(SourceManager &SM,
                                  SourceLocation Loc1, SourceLocation Loc2,
                                  unsigned MaxNewlinesAllowed) {
  FileIDAndOffset Loc1Info = SM.getDecomposedLoc(Loc1);
  FileIDAndOffset Loc2Info = SM.getDecomposedLoc(Loc2);

  // Question does not make sense if locations are in different files.
  if (Loc1Info.first != Loc2Info.first)
    return false;

  bool Invalid = false;
  const char *Buffer = SM.getBufferData(Loc1Info.first, &Invalid).data();
  if (Invalid)
    return false;

  unsigned NumNewlines = 0;
  assert(Loc1Info.second <= Loc2Info.second && "Loc1 after Loc2!");
  // Look for non-whitespace characters and remember any newlines seen.
  for (unsigned I = Loc1Info.second; I != Loc2Info.second; ++I) {
    switch (Buffer[I]) {
    default:
      return false;
    case ' ':
    case '\t':
    case '\f':
    case '\v':
      break;
    case '\r':
    case '\n':
      ++NumNewlines;

      // Check if we have found more than the maximum allowed number of
      // newlines.
      if (NumNewlines > MaxNewlinesAllowed)
        return false;

      // Collapse \r\n and \n\r into a single newline.
      if (I + 1 != Loc2Info.second &&
          (Buffer[I + 1] == '\n' || Buffer[I + 1] == '\r') &&
          Buffer[I] != Buffer[I + 1])
        ++I;
      break;
    }
  }

  return true;
}

void RawCommentList::addComment(const RawComment &RC,
                                const CommentOptions &CommentOpts,
                                llvm::BumpPtrAllocator &Allocator) {
  if (RC.isInvalid())
    return;

  // Ordinary comments are not interesting for us, except for Doxygen group
  // markers such as //@{, which Doxygen also accepts in ordinary comments.
  const bool IsGroupMarker = RC.isOrdinaryDocGroupMarker(SourceMgr);
  if (RC.isOrdinary() && !CommentOpts.ParseAllComments && !IsGroupMarker)
    return;

  FileIDAndOffset Loc = SourceMgr.getDecomposedLoc(RC.getBeginLoc());

  const FileID CommentFile = Loc.first;
  const unsigned CommentOffset = Loc.second;

  // If this is the first Doxygen comment, save it (because there isn't
  // anything to merge it with).
  auto &OC = OrderedComments[CommentFile];
  if (OC.empty()) {
    OC[CommentOffset] = new (Allocator) RawComment(RC);
    return;
  }

  const RawComment &C1 = *OC.rbegin()->second;
  const RawComment &C2 = RC;

  // Merge comments only if there is only whitespace between them.
  // Can't merge trailing and non-trailing comments unless the second is
  // non-trailing ordinary in the same column, as in the case:
  //   int x; // documents x
  //          // more text
  // versus:
  //   int x; // documents x
  //   int y; // documents y
  // or:
  //   int x; // documents x
  //   // documents y
  //   int y;
  // Merge comments if they are on same or consecutive lines.
  // Group markers in ordinary comments are never merged: a merged comment is a
  // documentation comment and would document the next declaration.
  if (!IsGroupMarker && !C1.isOrdinaryDocGroupMarker(SourceMgr) &&
      (C1.isTrailingComment() == C2.isTrailingComment() ||
       (C1.isTrailingComment() && !C2.isTrailingComment() &&
        isOrdinaryKind(C2.getKind()) &&
        commentsStartOnSameColumn(SourceMgr, C1, C2))) &&
      onlyWhitespaceBetween(SourceMgr, C1.getEndLoc(), C2.getBeginLoc(),
                            /*MaxNewlinesAllowed=*/1)) {
    SourceRange MergedRange(C1.getBeginLoc(), C2.getEndLoc());
    *OrderedComments[CommentFile].rbegin()->second =
        RawComment(SourceMgr, MergedRange, CommentOpts, true);
  } else {
    OrderedComments[CommentFile][CommentOffset] =
        new (Allocator) RawComment(RC);
  }
}

const std::map<unsigned, RawComment *> *
RawCommentList::getCommentsInFile(FileID File) const {
  auto CommentsInFile = OrderedComments.find(File);
  if (CommentsInFile == OrderedComments.end())
    return nullptr;

  return &CommentsInFile->second;
}

bool RawCommentList::empty() const { return OrderedComments.empty(); }

unsigned RawCommentList::getCommentBeginLine(RawComment *C, FileID File,
                                             unsigned Offset) const {
  auto Cached = CommentBeginLine.find(C);
  if (Cached != CommentBeginLine.end())
    return Cached->second;
  const unsigned Line = SourceMgr.getLineNumber(File, Offset);
  CommentBeginLine[C] = Line;
  return Line;
}

unsigned RawCommentList::getCommentEndOffset(RawComment *C) const {
  auto Cached = CommentEndOffset.find(C);
  if (Cached != CommentEndOffset.end())
    return Cached->second;
  const unsigned Offset =
      SourceMgr.getDecomposedLoc(C->getSourceRange().getEnd()).second;
  CommentEndOffset[C] = Offset;
  return Offset;
}

StringRef DocCommentGroup::getKindName() const {
  switch (Kind) {
  case GK_Unnamed:
    return "unnamed";
  case GK_Member:
    return "name";
  case GK_DefGroup:
    return "defgroup";
  case GK_AddToGroup:
    return "addtogroup";
  case GK_WeakGroup:
    return "weakgroup";
  }
  llvm_unreachable("unknown DocCommentGroup kind");
}

/// Maps a grouping command to the kind of group an opening marker after it
/// creates.
static std::optional<DocCommentGroup::GroupKind>
getGroupKindForCommand(StringRef CommandName) {
  return llvm::StringSwitch<std::optional<DocCommentGroup::GroupKind>>(
             CommandName)
      .Case("name", DocCommentGroup::GK_Member)
      .Case("defgroup", DocCommentGroup::GK_DefGroup)
      .Case("addtogroup", DocCommentGroup::GK_AddToGroup)
      .Case("weakgroup", DocCommentGroup::GK_WeakGroup)
      .Default(std::nullopt);
}

SmallVector<const DocCommentGroup *, 0> RawCommentList::computeDocCommentGroups(
    FileID File, const comments::CommandTraits &Traits,
    llvm::BumpPtrAllocator &Allocator) const {
  SmallVector<const DocCommentGroup *, 0> Groups;
  const std::map<unsigned, RawComment *> *CommentsInFile =
      getCommentsInFile(File);
  if (!CommentsInFile)
    return Groups;

  // The scan lexes comments that are not attached to any declaration, so
  // their diagnostics (for example, unknown commands) would be new. Send them
  // to a private engine that drops them.
  DiagnosticOptions DiagOpts;
  DiagnosticsEngine Diags(DiagnosticIDs::create(), DiagOpts,
                          new IgnoringDiagConsumer());
  llvm::BumpPtrAllocator ScratchAllocator;

  SmallVector<DocCommentGroup *, 4> OpenGroups;

  // Opens a group at the marker at Loc, named by a pending grouping command.
  auto OpenGroup = [&](SourceLocation Loc,
                       std::optional<DocCommentGroup::GroupKind> PendingKind,
                       StringRef PendingText) {
    DocCommentGroup::GroupKind Kind = DocCommentGroup::GK_Unnamed;
    StringRef Name, Title;
    if (PendingKind) {
      Kind = *PendingKind;
      if (Kind == DocCommentGroup::GK_Member) {
        Name = PendingText;
      } else {
        size_t IdEnd = PendingText.find_first_of(" \t");
        Name = PendingText.substr(0, IdEnd);
        Title = PendingText.substr(Name.size()).trim();
      }
    }
    auto *G = new (Allocator)
        DocCommentGroup(Kind, Name.copy(Allocator), Title.copy(Allocator), Loc,
                        OpenGroups.empty() ? nullptr : OpenGroups.back());
    Groups.push_back(G);
    OpenGroups.push_back(G);
  };

  // A grouping command that a comment ends with, without an opening marker
  // after it. Doxygen applies it to an opening marker in the next comment, as
  // in "/// \name Accessors" followed by "//@{" on the next line.
  std::optional<DocCommentGroup::GroupKind> CarriedKind;
  StringRef CarriedText;
  SourceLocation PrevCommentEnd;

  for (const auto &[Offset, RC] : *CommentsInFile) {
    // The most recent grouping command that no opening marker used yet.
    std::optional<DocCommentGroup::GroupKind> PendingKind;
    StringRef PendingText;
    if (CarriedKind && PrevCommentEnd.isValid() &&
        onlyWhitespaceBetween(SourceMgr, PrevCommentEnd, RC->getBeginLoc(),
                              /*MaxNewlinesAllowed=*/~0U)) {
      PendingKind = CarriedKind;
      PendingText = CarriedText;
    }
    CarriedKind.reset();
    PrevCommentEnd = RC->getEndLoc();

    StringRef RawText = RC->getRawText(SourceMgr);

    // A group marker in an ordinary comment, such as //@{.
    if (!RC->isDocumentation()) {
      if (!RC->isOrdinary())
        continue;
      std::optional<size_t> MarkerOffset = findDocGroupMarker(RawText);
      if (!MarkerOffset)
        continue;
      SourceLocation Loc = RC->getBeginLoc().getLocWithOffset(*MarkerOffset);
      if (RawText[*MarkerOffset + 1] == '{')
        OpenGroup(Loc, PendingKind, PendingText);
      else if (!OpenGroups.empty())
        OpenGroups.pop_back_val()->setCloseLoc(Loc);
      continue;
    }

    // Skip comments without markers and grouping commands.
    if (RawText.find_first_of("{}") == StringRef::npos &&
        !RawText.contains("name") && !RawText.contains("group"))
      continue;

    comments::Lexer L(ScratchAllocator, Diags, Traits, RC->getBeginLoc(),
                      RawText.begin(), RawText.end());

    bool ExpectGroupText = false;

    // A one-character "\" or "@" text token directly before the current
    // token. The lexer produces one when a backslash or at sign is not
    // followed by a command name, as in "\{" and "@}". Escaped backslashes
    // ("\\") produce a two-character token and are not markers.
    std::optional<SourceLocation> MarkerLoc;

    comments::Token Tok;
    do {
      L.lex(Tok);
      std::optional<SourceLocation> PrevMarkerLoc = MarkerLoc;
      MarkerLoc.reset();

      switch (Tok.getKind()) {
      case comments::tok::verbatim_line_name:
        // Other verbatim line commands, such as \ingroup, leave a pending
        // grouping command in place.
        ExpectGroupText = false;
        if (auto Kind = getGroupKindForCommand(
                Traits.getCommandInfo(Tok.getVerbatimLineID())->Name)) {
          PendingKind = Kind;
          PendingText = StringRef();
          ExpectGroupText = true;
        }
        continue;

      case comments::tok::verbatim_line_text:
        if (ExpectGroupText)
          PendingText = Tok.getVerbatimLineText().trim();
        ExpectGroupText = false;
        continue;

      case comments::tok::text: {
        StringRef Text = Tok.getText();
        if (Tok.getLength() == 1 && (Text == "\\" || Text == "@")) {
          MarkerLoc = Tok.getLocation();
          continue;
        }
        if (!PrevMarkerLoc || Text.empty())
          continue;

        if (Text.front() == '{') {
          OpenGroup(*PrevMarkerLoc, PendingKind, PendingText);
          PendingKind.reset();
        } else if (Text.front() == '}' && !OpenGroups.empty()) {
          OpenGroups.pop_back_val()->setCloseLoc(*PrevMarkerLoc);
        }
        continue;
      }

      default:
        ExpectGroupText = false;
        continue;
      }
    } while (Tok.isNot(comments::tok::eof));

    CarriedKind = PendingKind;
    CarriedText = PendingText;
  }

  return Groups;
}

std::string RawComment::getFormattedText(const SourceManager &SourceMgr,
                                         DiagnosticsEngine &Diags) const {
  llvm::StringRef CommentText = getRawText(SourceMgr);
  if (CommentText.empty())
    return "";

  std::string Result;
  for (const RawComment::CommentLine &Line :
       getFormattedLines(SourceMgr, Diags))
    Result += Line.Text + "\n";

  auto LastChar = Result.find_last_not_of('\n');
  Result.erase(LastChar + 1, Result.size());

  return Result;
}

std::vector<RawComment::CommentLine>
RawComment::getFormattedLines(const SourceManager &SourceMgr,
                              DiagnosticsEngine &Diags) const {
  llvm::StringRef CommentText = getRawText(SourceMgr);
  if (CommentText.empty())
    return {};

  llvm::BumpPtrAllocator Allocator;
  // We do not parse any commands, so CommentOptions are ignored by
  // comments::Lexer. Therefore, we just use default-constructed options.
  CommentOptions DefOpts;
  comments::CommandTraits EmptyTraits(Allocator, DefOpts);
  comments::Lexer L(Allocator, Diags, EmptyTraits, getSourceRange().getBegin(),
                    CommentText.begin(), CommentText.end(),
                    /*ParseCommands=*/false);

  std::vector<RawComment::CommentLine> Result;
  // A column number of the first non-whitespace token in the comment text.
  // We skip whitespace up to this column, but keep the whitespace after this
  // column. IndentColumn is calculated when lexing the first line and reused
  // for the rest of lines.
  unsigned IndentColumn = 0;

  // Record the line number of the last processed comment line.
  // For block-style comments, an extra newline token will be produced after
  // the end-comment marker, e.g.:
  //   /** This is a multi-line comment block.
  //       The lexer will produce two newline tokens here > */
  // previousLine will record the line number when we previously saw a newline
  // token and recorded a comment line. If we see another newline token on the
  // same line, don't record anything in between.
  unsigned PreviousLine = 0;

  // Processes one line of the comment and adds it to the result.
  // Handles skipping the indent at the start of the line.
  // Returns false when eof is reached and true otherwise.
  auto LexLine = [&](bool IsFirstLine) -> bool {
    comments::Token Tok;
    // Lex the first token on the line. We handle it separately, because we to
    // fix up its indentation.
    L.lex(Tok);
    if (Tok.is(comments::tok::eof))
      return false;
    if (Tok.is(comments::tok::newline)) {
      PresumedLoc Loc = SourceMgr.getPresumedLoc(Tok.getLocation());
      if (Loc.getLine() != PreviousLine) {
        Result.emplace_back("", Loc, Loc);
        PreviousLine = Loc.getLine();
      }
      return true;
    }
    SmallString<124> Line;
    llvm::StringRef TokText = L.getSpelling(Tok, SourceMgr);
    bool LocInvalid = false;
    unsigned TokColumn =
        SourceMgr.getSpellingColumnNumber(Tok.getLocation(), &LocInvalid);
    assert(!LocInvalid && "getFormattedText for invalid location");

    // Amount of leading whitespace in TokText.
    size_t WhitespaceLen = TokText.find_first_not_of(" \t");
    if (WhitespaceLen == StringRef::npos)
      WhitespaceLen = TokText.size();
    // Remember the amount of whitespace we skipped in the first line to remove
    // indent up to that column in the following lines.
    if (IsFirstLine)
      IndentColumn = TokColumn + WhitespaceLen;

    // Amount of leading whitespace we actually want to skip.
    // For the first line we skip all the whitespace.
    // For the rest of the lines, we skip whitespace up to IndentColumn.
    unsigned SkipLen =
        IsFirstLine
            ? WhitespaceLen
            : std::min<size_t>(
                  WhitespaceLen,
                  std::max<int>(static_cast<int>(IndentColumn) - TokColumn, 0));
    llvm::StringRef Trimmed = TokText.drop_front(SkipLen);
    Line += Trimmed;
    // Get the beginning location of the adjusted comment line.
    PresumedLoc Begin =
        SourceMgr.getPresumedLoc(Tok.getLocation().getLocWithOffset(SkipLen));

    // Lex all tokens in the rest of the line.
    for (L.lex(Tok); Tok.isNot(comments::tok::eof); L.lex(Tok)) {
      if (Tok.is(comments::tok::newline)) {
        // Get the ending location of the comment line.
        PresumedLoc End = SourceMgr.getPresumedLoc(Tok.getLocation());
        if (End.getLine() != PreviousLine) {
          Result.emplace_back(Line, Begin, End);
          PreviousLine = End.getLine();
        }
        return true;
      }
      Line += L.getSpelling(Tok, SourceMgr);
    }
    PresumedLoc End = SourceMgr.getPresumedLoc(Tok.getLocation());
    Result.emplace_back(Line, Begin, End);
    // We've reached the end of file token.
    return false;
  };

  // Process first line separately to remember indent for the following lines.
  if (!LexLine(/*IsFirstLine=*/true))
    return Result;
  // Process the rest of the lines.
  while (LexLine(/*IsFirstLine=*/false))
    ;
  return Result;
}
