//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TOOLS_DSYMUTIL_LINKDIAGNOSTICS_H
#define LLVM_TOOLS_DSYMUTIL_LINKDIAGNOSTICS_H

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/Twine.h"
#include "llvm/DWARFLinker/DWARFLinkerBase.h"
#include "llvm/Support/Chrono.h"
#include "llvm/Support/WithColor.h"
#include "llvm/Support/raw_ostream.h"
#include <mutex>

namespace llvm {
namespace dsymutil {

/// All architectures in one link share a single diagnostic destination.
class LinkDiagnostics {
public:
  LinkDiagnostics(raw_ostream &Out, bool Verbose)
      : Out(Out), Verbose(Verbose), HasColors(Out.has_colors()),
        ColorsEnabled(Out.colors_enabled()) {}

  using MessageHandlerTy = dwarf_linker::DWARFLinkerBase::MessageHandlerTy;
  const MessageHandlerTy ErrorHandler =
      [this](const Twine &Message, StringRef Context, const DWARFDie *DIE) {
        emit(Level::Error, Message, Context, DIE);
      };
  const MessageHandlerTy WarningHandler =
      [this](const Twine &Message, StringRef Context, const DWARFDie *DIE) {
        emit(Level::Warning, Message, Context, DIE);
      };

  bool error(const Twine &Message, StringRef Context = {}) {
    ErrorHandler(Message, Context, nullptr);
    return false;
  }

  void warning(const Twine &Message, StringRef Context = {}) {
    WarningHandler(Message, Context, nullptr);
  }

  void note(const Twine &Message) { emit(Level::Note, Message); }
  void log(const Twine &Message) { emit(Level::Plain, Message); }

  void inputVerificationFailed(StringRef File, StringRef Output) {
    emit(Level::Warning, "input verification failed", File, nullptr,
         Verbose ? Output : StringRef());
  }

  void outputVerificationFailed(StringRef Arch, StringRef Output) {
    emit(Level::Error, "output verification failed for " + Arch, {}, nullptr,
         Output);
  }

  void warnTimestampMismatch(StringRef File, StringRef Kind,
                             sys::TimePoint<> Actual,
                             sys::TimePoint<> Expected) {
    SmallString<128> Buffer;
    raw_svector_ostream OS(Buffer);
    OS << File << ": timestamp mismatch between " << Kind << " (" << Actual
       << ") and debug map (" << Expected << ")";
    warning(OS.str());
  }

private:
  // WithColor uses has_colors() for automatic terminal detection even
  // when the stream permits explicit color changes.
  class MessageStream final : public raw_svector_ostream {
  public:
    MessageStream(SmallVectorImpl<char> &Buffer, const LinkDiagnostics &Handler)
        : raw_svector_ostream(Buffer), HasColors(Handler.HasColors) {
      enable_colors(Handler.ColorsEnabled);
    }
    bool has_colors() const override { return HasColors; }

  private:
    bool HasColors;
  };

  raw_ostream &Out;
  const bool Verbose;
  const bool HasColors;
  const bool ColorsEnabled;
  std::mutex Mutex;

  enum class Level { Error, Warning, Note, Plain };

  void emit(Level Kind, const Twine &Message, StringRef Context = {},
            const DWARFDie *DIE = nullptr, StringRef Details = {}) {
    // Dumping a DIE can itself trigger diagnostics. Format outside the lock
    // and publish the entire message, including any notes, in one write.
    SmallString<128> Buffer;
    MessageStream OS(Buffer, *this);
    OS << Details;
    switch (Kind) {
    case Level::Error:
      WithColor::error(OS);
      break;
    case Level::Warning:
      WithColor::warning(OS);
      break;
    case Level::Note:
      WithColor::note(OS);
      break;
    case Level::Plain:
      break;
    }
    OS << Message << '\n';
    if (!Context.empty())
      WithColor::note(OS) << "while processing " << Context << '\n';
    if (DIE && Verbose) {
      DIDumpOptions DumpOpts;
      DumpOpts.ChildRecurseDepth = 0;
      DumpOpts.Verbose = true;
      WithColor::note(OS) << "    in DIE:\n";
      DIE->dump(OS, 6 /* Indent */, DumpOpts);
    }
    std::lock_guard<std::mutex> Lock(Mutex);
    Out << OS.str();
  }
};

} // end namespace dsymutil
} // end namespace llvm

#endif // LLVM_TOOLS_DSYMUTIL_LINKDIAGNOSTICS_H
