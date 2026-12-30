//===-- ErrorHandling.h - Error handler -------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TOOLS_LLVM_PROFGEN_ERRORHANDLING_H
#define LLVM_TOOLS_LLVM_PROFGEN_ERRORHANDLING_H

#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/WithColor.h"
#include <cassert>
#include <string>
#include <system_error>

namespace llvm {

class ProfgenError : public ErrorInfo<ProfgenError> {
public:
  inline static char ID = 0;

  ProfgenError(const Twine &Message, StringRef Whence = StringRef(),
               StringRef Hint = StringRef())
      : Message(Message.str()), Whence(Whence.str()), Hint(Hint.str()) {}

  void log(raw_ostream &OS) const override {
    if (!Whence.empty())
      OS << Whence << ": ";
    OS << Message;
  }

  void print() const {
    WithColor::error(errs(), "llvm-profgen");
    log(errs());
    errs() << "\n";
    if (!Hint.empty())
      WithColor::note() << Hint << "\n";
  }

  std::error_code convertToErrorCode() const override {
    return inconvertibleErrorCode();
  }

private:
  std::string Message;
  std::string Whence;
  std::string Hint;
};

inline Error makeProfgenError(const Twine &Message,
                              StringRef Whence = StringRef(),
                              StringRef Hint = StringRef()) {
  return make_error<ProfgenError>(Message, Whence, Hint);
}

inline Error makeProfgenError(std::error_code EC,
                              StringRef Whence = StringRef()) {
  assert(EC && "Cannot create ProfgenError from success error_code.");
  return makeProfgenError(EC.message(), Whence);
}

inline Error makeProfgenError(Error E, StringRef Whence) {
  assert(E && "Cannot create ProfgenError from Error success value.");
  return makeProfgenError(toString(std::move(E)), Whence);
}

inline void reportError(Error E) {
  handleAllErrors(
      std::move(E), [](const ProfgenError &PE) { PE.print(); },
      [](const ErrorInfoBase &EIB) {
        WithColor::error(errs(), "llvm-profgen") << EIB.message() << "\n";
      });
}

[[noreturn]] inline void exitWithError(const Twine &Message,
                                       StringRef Whence = StringRef(),
                                       StringRef Hint = StringRef()) {
  reportError(makeProfgenError(Message, Whence, Hint));
  ::exit(EXIT_FAILURE);
}

[[noreturn]] inline void exitWithError(std::error_code EC,
                                       StringRef Whence = StringRef()) {
  reportError(makeProfgenError(EC, Whence));
  ::exit(EXIT_FAILURE);
}

[[noreturn]] inline void exitWithError(Error E, StringRef Whence) {
  reportError(makeProfgenError(std::move(E), Whence));
  ::exit(EXIT_FAILURE);
}

template <typename T, typename... Ts>
T unwrapOrError(Expected<T> EO, Ts &&... Args) {
  if (EO)
    return std::move(*EO);
  exitWithError(EO.takeError(), std::forward<Ts>(Args)...);
}

inline void emitWarningSummary(uint64_t Num, uint64_t Total, StringRef Msg) {
  if (!Total || !Num)
    return;
  WithColor::warning() << format("%.2f", static_cast<double>(Num) * 100 / Total)
                       << "%(" << Num << "/" << Total << ") " << Msg << "\n";
}

} // end namespace llvm

#endif
