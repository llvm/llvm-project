//===--- TextDiagnosticPrinter.cpp - Diagnostic Printer -------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This diagnostic client prints out their diagnostic messages.
//
//===----------------------------------------------------------------------===//

#include "clang/Frontend/TextDiagnosticPrinter.h"
#include "clang/Basic/DiagnosticOptions.h"
#include "clang/Basic/SourceManager.h"
#include "clang/Frontend/TextDiagnostic.h"
#include "clang/Lex/Lexer.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"
using namespace clang;

/// A form of output stream used to generate a RenderedTextDiagnostic.
/// It also includes helper functions to distinguish the different sections.
class TextDiagnosticPrinter::DiagnosticRenderBuffer : public raw_ostream,
                                                      public HeaderMarker {
  SmallString<64> StrBuf;
  std::optional<raw_ostream *> DirectOS;
  RenderedTextDiagnostic Buffer;
  bool NextLineIsHeader = false, SecondaryHeader = false;
  bool HasColor = false;

  uint64_t current_pos() const override { return StrBuf.size(); }

  void pushLine() {
    if (NextLineIsHeader) {
      if (SecondaryHeader)
        Buffer.addNoteHeader(StrBuf);
      else
        Buffer.addHeader(StrBuf);
      SecondaryHeader = true;
      NextLineIsHeader = false;
    } else
      Buffer.addBody(StrBuf);
    StrBuf.clear();
  }

  void write_impl(const char *aPtr, size_t Size) override {
    if (DirectOS) {
      DirectOS.value()->write(aPtr, Size);
      return;
    }

    for (size_t i = 0; i < Size; i++) {
      StrBuf.push_back(aPtr[i]);
      if (aPtr[i] == '\n')
        pushLine();
    }
  }

public:
  explicit DiagnosticRenderBuffer(bool HasColor) {
    SetUnbuffered();
    enable_colors(HasColor);
    this->HasColor = HasColor;
  }

  bool is_displayed() const override { return false; }
  bool has_colors() const override { return HasColor; }

  RenderedTextDiagnostic endDiagnostic() {
    if (!StrBuf.empty())
      pushLine();
    return Buffer;
  }
  void beginDiagnostic() {
    NextLineIsHeader = false;
    SecondaryHeader = false;
    Buffer.clear();
    DirectOS.reset();
  }

  void setDirect(raw_ostream *OS) { DirectOS = OS; }

  void headerStart() override { NextLineIsHeader = true; }
};

TextDiagnosticPrinter::TextDiagnosticPrinter(raw_ostream &os,
                                             DiagnosticOptions &DiagOpts,
                                             bool _OwnsOutputStream)
    : OS(os), DiagOpts(DiagOpts), OwnsOutputStream(_OwnsOutputStream) {
  DiagRenderBuffer.reset(
      new DiagnosticRenderBuffer(DiagOpts.showColors(OS.has_colors())));
}

TextDiagnosticPrinter::~TextDiagnosticPrinter() {
  FlushGroup();
  if (OwnsOutputStream)
    delete &OS;
}

void TextDiagnosticPrinter::clear() {
  DiagnosticConsumer::clear();
  FlushGroup();
}

void TextDiagnosticPrinter::BeginSourceFile(const LangOptions &LO,
                                            const Preprocessor *PP) {
  // Build the TextDiagnostic utility.
  FlushGroup();
  TextDiag.reset(new TextDiagnostic(*DiagRenderBuffer, LO, DiagOpts, PP,
                                    DiagRenderBuffer.get()));
}

void TextDiagnosticPrinter::EndSourceFile() {
  FlushGroup();
  TextDiag.reset();
}

/// Print any diagnostic option information to a raw_ostream.
///
/// This implements all of the logic for adding diagnostic options to a message
/// (via OS). Each relevant option is comma separated and all are enclosed in
/// the standard bracketing: " [...]".
static void printDiagnosticOptions(raw_ostream &OS,
                                   DiagnosticsEngine::Level Level,
                                   const Diagnostic &Info,
                                   const DiagnosticOptions &DiagOpts) {
  bool Started = false;
  if (DiagOpts.ShowOptionNames) {
    // Handle special cases for non-warnings early.
    if (Info.getID() == diag::fatal_too_many_errors) {
      OS << " [-ferror-limit=]";
      return;
    }

    // The code below is somewhat fragile because we are essentially trying to
    // report to the user what happened by inferring what the diagnostic engine
    // did. Eventually it might make more sense to have the diagnostic engine
    // include some "why" information in the diagnostic.

    // If this is a warning which has been mapped to an error by the user (as
    // inferred by checking whether the default mapping is to an error) then
    // flag it as such. Note that diagnostics could also have been mapped by a
    // pragma, but we don't currently have a way to distinguish this.
    if (Level == DiagnosticsEngine::Error &&
        Info.getDiags()->getDiagnosticIDs()->isWarningOrExtension(
            Info.getID()) &&
        !Info.getDiags()->getDiagnosticIDs()->isDefaultMappingAsError(
            Info.getID())) {
      OS << " [-Werror";
      Started = true;
    }

    StringRef Opt =
        Info.getDiags()->getDiagnosticIDs()->getWarningOptionForDiag(
            Info.getID());
    if (!Opt.empty()) {
      OS << (Started ? "," : " [")
         << (Level == DiagnosticsEngine::Remark ? "-R" : "-W") << Opt;
      StringRef OptValue = Info.getFlagValue();
      if (!OptValue.empty())
        OS << "=" << OptValue;
      Started = true;
    }
  }

  // If the user wants to see category information, include it too.
  if (DiagOpts.ShowCategories) {
    unsigned DiagCategory =
      DiagnosticIDs::getCategoryNumberForDiag(Info.getID());
    if (DiagCategory) {
      OS << (Started ? "," : " [");
      Started = true;
      if (DiagOpts.ShowCategories == 1)
        OS << DiagCategory;
      else {
        assert(DiagOpts.ShowCategories == 2 && "Invalid ShowCategories value");
        OS << DiagnosticIDs::getCategoryNameFromID(DiagCategory);
      }
    }
  }
  if (Started)
    OS << ']';
}

void TextDiagnosticPrinter::HandleDiagnostic(DiagnosticsEngine::Level Level,
                                             const Diagnostic &Info) {
  // Default implementation (Warnings/errors count).
  DiagnosticConsumer::HandleDiagnostic(Level, Info);

  // Render the diagnostic directly without any buffering.
  // This is the case when either:
  //   - -fno-diagnostics-graph is passed; or
  //   - when a note is reported without a prior error/warning; or
  //   - when it has no source location (driver diagnostic)
  if (!DiagOpts.ShowGraph ||
      (Level == DiagnosticsEngine::Level::Note && !GroupParent) ||
      !Info.getLocation().isValid()) {
    FlushGroup();
    DiagRenderBuffer->setDirect(&OS);
    RenderDiagnostic(OS, Level, Info);
    return;
  }

  if (Level != DiagnosticsEngine::Level::Note)
    FlushGroup();

  DiagRenderBuffer->beginDiagnostic();
  RenderDiagnostic(*DiagRenderBuffer, Level, Info);
  DiagRenderBuffer->endDiagnostic();

  if (Level == DiagnosticsEngine::Level::Note)
    GroupSupplementaryDiags.push_back(DiagRenderBuffer->endDiagnostic());
  else {
    GroupLevel = Level;
    GroupParent = DiagRenderBuffer->endDiagnostic();
  }
}

void TextDiagnosticPrinter::FlushGroup() {
  if (!GroupParent)
    return;
  bool ShowColor = DiagOpts.showColors(OS.has_colors());
  GroupParent->emit(OS, GroupLevel, ShowColor, true,
                    GroupSupplementaryDiags.empty());
  for (size_t i = 0; i < GroupSupplementaryDiags.size(); i++) {
    bool IsLast = i + 1 == GroupSupplementaryDiags.size();
    GroupSupplementaryDiags[i].emit(OS, GroupLevel, ShowColor, false, IsLast);
  }
  GroupParent.reset();
  GroupSupplementaryDiags.clear();
}

void TextDiagnosticPrinter::RenderDiagnostic(raw_ostream &Stream,
                                             DiagnosticsEngine::Level Level,
                                             const Diagnostic &Info) {
  // Render the diagnostic message into a temporary buffer eagerly. We'll use
  // this later as we print out the diagnostic to the terminal.
  SmallString<100> OutStr;
  Info.FormatDiagnostic(OutStr);

  llvm::raw_svector_ostream DiagMessageStream(OutStr);
  printDiagnosticOptions(DiagMessageStream, Level, Info, DiagOpts);

  // Keeps track of the starting position of the location
  // information (e.g., "foo.c:10:4:") that precedes the error
  // message. We use this information to determine how long the
  // file+line+column number prefix is.
  uint64_t StartOfLocationInfo = Stream.tell();

  if (!Prefix.empty())
    Stream << Prefix << ": ";

  // Use a dedicated, simpler path for diagnostics without a valid location.
  // This is important as if the location is missing, we may be emitting
  // diagnostics in a context that lacks language options, a source manager, or
  // other infrastructure necessary when emitting more rich diagnostics.
  if (!Info.getLocation().isValid()) {
    if (DiagOpts.ShowLevel)
      TextDiagnostic::printDiagnosticLevel(
          Stream, Level, DiagOpts.showColors(Stream.has_colors()));
    TextDiagnostic::printDiagnosticMessage(
        Stream, /*IsSupplemental=*/Level == DiagnosticsEngine::Note,
        DiagMessageStream.str(), Stream.tell() - StartOfLocationInfo,
        DiagOpts.MessageLength, DiagOpts.showColors(Stream.has_colors()));
    Stream.flush();
    return;
  }

  // Assert that the rest of our infrastructure is setup properly.
  assert(Info.hasSourceManager() &&
         "Unexpected diagnostic with no source manager");
  assert(TextDiag && "Unexpected diagnostic outside source file processing");

  TextDiag->emitDiagnostic(
      FullSourceLoc(Info.getLocation(), Info.getSourceManager()), Level,
      DiagMessageStream.str(), Info.getRanges(), Info.getFixItHints());

  Stream.flush();
}

void RenderedTextDiagnostic::emit(raw_ostream &OS,
                                  DiagnosticsEngine::Level Level,
                                  bool ShowColor, bool IsFirst,
                                  bool IsLast) const {
  raw_ostream::Colors Color = TextDiagnostic::getColorForDiagnosticLevel(Level);

  if (IsFirst) {
    bool FoundHeader = false;
    unsigned int NumNotesRemaining = NumNotes;
    for (const Section &S : Sections) {
      if (S.Type != SectionType::Body)
        FoundHeader = true;
      if (ShowColor)
        OS.changeColor(Color);
      if (S.String.back() == '\n')
        switch (S.Type) {
        case SectionType::Body:
          if (!FoundHeader)
            break; // Don't indent body when not below a header
          if (!IsLast)
            OS << " ┃  ";
          else if (NumNotesRemaining > 0)
            OS << " │  ";
          else
            OS << "";
          break;
        case SectionType::Header:
          break;
        case SectionType::NoteHeader:
          NumNotesRemaining--;
          if (!IsLast)
            OS << " ┠─ ";
          else if (NumNotesRemaining > 0)
            OS << " ├─ ";
          else
            OS << " └─ ";
          break;
        }
      if (ShowColor)
        OS.resetColor();
      OS << S.String;
    }
    return;
  }

  unsigned int NumNotesRemaining = NumNotes;
  for (const Section &S : Sections) {
    if (ShowColor)
      OS.changeColor(Color);
    if (S.String.back() == '\n')
      switch (S.Type) {
      case SectionType::Body:
        if (!IsLast)
          OS << " ┃  ";
        else if (NumNotesRemaining > 0)
          OS << " │  ";
        else
          OS << "    ";
        break;
      case SectionType::Header:
        if (!IsLast)
          OS << " ┣━ ";
        else if (NumNotesRemaining > 0)
          OS << " ┡━ ";
        else
          OS << " ┗━ ";
        break;
      case SectionType::NoteHeader:
        NumNotesRemaining--;
        if (!IsLast)
          OS << " ┠─ ";
        else if (NumNotesRemaining > 0)
          OS << " ├─ ";
        else
          OS << " └─ ";
        break;
      }
    if (ShowColor)
      OS.resetColor();
    OS << S.String;
  }
}
