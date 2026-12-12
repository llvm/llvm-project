//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines a thread-safe wrapper around clang::DiagnosticsEngine for
// concurrent diagnostic emission.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_TOOLS_EXTRA_CLANG_DOC_THREADSAFEDIAGNOSTICSENGINE_H
#define LLVM_CLANG_TOOLS_EXTRA_CLANG_DOC_THREADSAFEDIAGNOSTICSENGINE_H

#include "clang/Basic/Diagnostic.h"
#include "llvm/Support/Mutex.h"
#include <memory>
#include <mutex>
#include <utility>

namespace clang::doc {

class ThreadSafeDiagnosticsEngine {
public:
  class ScopedBuilder {
    std::unique_lock<llvm::sys::Mutex> Lock;
    DiagnosticBuilder Builder;

  public:
    ScopedBuilder(llvm::sys::Mutex &M, DiagnosticsEngine &Diags, unsigned ID)
        : Lock(M), Builder(Diags.Report(ID)) {}

    template <typename T> const ScopedBuilder &operator<<(T &&V) const {
      Builder << std::forward<T>(V);
      return *this;
    }
  };

  explicit ThreadSafeDiagnosticsEngine(DiagnosticsEngine &Diags)
      : Diags(Diags), Mutex(std::make_shared<llvm::sys::Mutex>()) {}

  template <unsigned N>
  unsigned getCustomDiagID(DiagnosticsEngine::Level Level,
                           const char (&FormatStr)[N]) const {
    std::lock_guard<llvm::sys::Mutex> Guard(*Mutex);
    return Diags.getCustomDiagID(Level, FormatStr);
  }

  ScopedBuilder Report(unsigned ID) const {
    return ScopedBuilder(*Mutex, Diags, ID);
  }

  operator DiagnosticsEngine &() const { return Diags; }

private:
  DiagnosticsEngine &Diags;
  std::shared_ptr<llvm::sys::Mutex> Mutex;
};

} // namespace clang::doc

#endif // LLVM_CLANG_TOOLS_EXTRA_CLANG_DOC_THREADSAFEDIAGNOSTICSENGINE_H
