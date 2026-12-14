//===--- TextDiagnosticPrinter.h - Text Diagnostic Client -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This is a concrete diagnostic client, which prints the diagnostics to
// standard error.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_FRONTEND_TEXTDIAGNOSTICPRINTER_H
#define LLVM_CLANG_FRONTEND_TEXTDIAGNOSTICPRINTER_H

#include "clang/Basic/Diagnostic.h"
#include "clang/Basic/LLVM.h"
#include "llvm/ADT/IntrusiveRefCntPtr.h"
#include <memory>

namespace clang {
class DiagnosticOptions;
class LangOptions;
class TextDiagnostic;

/// Represents a rendered diagnostic.
///
/// It is subdivided into "sections", each with their own type.
/// This is then used to print a graph that connects each of
/// the sections of the diagnostic message.
class RenderedTextDiagnostic {
  enum SectionType {
    Body,
    Header,
    NoteHeader,
  };
  struct Section {
    SectionType Type;
    std::string String;

    Section(SectionType Type, StringRef &String) : Type(Type) {
      this->String.assign(String.data(), String.size());
    }
  };

  SmallVector<Section, 4> Sections;
  unsigned int NumNotes = 0;

public:
  void emit(raw_ostream &OS, DiagnosticsEngine::Level Level, bool ShowColor,
            bool IsFirst, bool IsLast) const;
  void clear() {
    Sections.clear();
    NumNotes = 0;
  }
  void addNoteHeader(StringRef Line) {
    NumNotes++;
    Sections.emplace_back(SectionType::NoteHeader, Line);
  }
  void addHeader(StringRef Line) {
    Sections.emplace_back(SectionType::Header, Line);
  }
  void addBody(StringRef Line) {
    Sections.emplace_back(SectionType::Body, Line);
  }
};

class TextDiagnosticPrinter : public DiagnosticConsumer {
  class DiagnosticRenderBuffer;

  raw_ostream &OS;
  DiagnosticOptions &DiagOpts;
  std::unique_ptr<DiagnosticRenderBuffer> DiagRenderBuffer;

  /// Handle to the currently active text diagnostic emitter.
  std::unique_ptr<TextDiagnostic> TextDiag;

  /// Parent of a diagnostic group.
  std::optional<RenderedTextDiagnostic> GroupParent;

  /// All supplementary diagnostics of a diagnostic group.
  llvm::SmallVector<RenderedTextDiagnostic, 4> GroupSupplementaryDiags;

  /// Diagnostic level of the group.
  ///
  /// This is used to color the lines of the graph.
  DiagnosticsEngine::Level GroupLevel;

  /// A string to prefix to error messages.
  std::string Prefix;

  LLVM_PREFERRED_TYPE(bool)
  unsigned OwnsOutputStream : 1;

  void FlushGroup();
  void RenderDiagnostic(raw_ostream &Stream, DiagnosticsEngine::Level Level,
                        const Diagnostic &Info);

public:
  TextDiagnosticPrinter(raw_ostream &os, DiagnosticOptions &DiagOpts,
                        bool OwnsOutputStream = false);
  ~TextDiagnosticPrinter() override;

  /// setPrefix - Set the diagnostic printer prefix string, which will be
  /// printed at the start of any diagnostics. If empty, no prefix string is
  /// used.
  void setPrefix(std::string Value) { Prefix = std::move(Value); }

  void clear() override;
  void BeginSourceFile(const LangOptions &LO, const Preprocessor *PP) override;
  void EndSourceFile() override;
  void HandleDiagnostic(DiagnosticsEngine::Level Level,
                        const Diagnostic &Info) override;
};

} // end namespace clang

#endif
