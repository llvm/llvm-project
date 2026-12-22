//===-- CopyProfReader.h ----------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file declares the CopyProf profile data reader interface, used by LLVM
/// tooling to parse and inspect binary copy profile data files.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_PROFILEDATA_COPYPROFREADER_H
#define LLVM_PROFILEDATA_COPYPROFREADER_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace llvm::symbolize {
class SymbolizableModule;
} // namespace llvm::symbolize

namespace llvm::copyprof {

/// A single symbolized stack frame.
struct Frame {
  std::string SymbolName;
  std::string FileName;
  uint32_t Line = 0;
  uint32_t Column = 0;
  bool IsInlineFrame = false;
};

/// Reads and symbolizes raw CopyProf profile files.
///
/// The raw profile contains a header, a sequence of Report entries, memory
/// segment mappings, and stack traces. Use `create()` to parse and symbolize a
/// profile, then inspect the results via `getReports()` or `printYAML()`.
class RawCopyProfReader {
public:
  struct SymbolizedReport {
    uint64_t CopyNumBytes = 0;
    /// Symbolized frames, or empty if no stack trace was captured or no frames
    /// could be symbolized. Valid for the lifetime of the owning
    /// `RawCopyProfReader`.
    ArrayRef<Frame> CallStack;
  };

  RawCopyProfReader(const RawCopyProfReader &) = delete;
  RawCopyProfReader &operator=(const RawCopyProfReader &) = delete;
  LLVM_ABI ~RawCopyProfReader();

  /// Parses and symbolizes the raw CopyProf profile at \p ProfilePath against
  /// \p ProfiledBinary. The profile is validated before \p ProfiledBinary is
  /// opened.
  LLVM_ABI static Expected<std::unique_ptr<RawCopyProfReader>>
  create(const Twine &ProfilePath, StringRef ProfiledBinary);

  /// Parses and symbolizes the raw CopyProf profile in \p ProfileBuffer against
  /// \p ProfiledBinary. The profile is validated before \p ProfiledBinary is
  /// opened.
  LLVM_ABI static Expected<std::unique_ptr<RawCopyProfReader>>
  create(std::unique_ptr<MemoryBuffer> ProfileBuffer, StringRef ProfiledBinary);

  /// Parses and symbolizes the raw CopyProf profile in \p ProfileBuffer using
  /// the caller-supplied \p BuildId and \p Symbolizer instead of opening a
  /// binary from disk.
  LLVM_ABI static Expected<std::unique_ptr<RawCopyProfReader>>
  create(std::unique_ptr<MemoryBuffer> ProfileBuffer, ArrayRef<uint8_t> BuildId,
         const symbolize::SymbolizableModule &Symbolizer);

  /// Returns the symbolized reports in profile order.
  ArrayRef<SymbolizedReport> getReports() const { return SymbolizedReports; }

  /// Outputs the symbolized reports as YAML.
  LLVM_ABI void printYAML(raw_ostream &OS, bool Demangle = false) const;

private:
  RawCopyProfReader() = default;

  // Symbolized call stacks stored once per unique stack trace ID. Never
  // mutated after create() returns, so ArrayRefs in SymbolizedReports remain
  // valid for the lifetime of this reader.
  std::vector<std::vector<Frame>> SymbolizedStacks;

  // Symbolized reports referencing entries in SymbolizedStacks.
  std::vector<SymbolizedReport> SymbolizedReports;
};

} // namespace llvm::copyprof

#endif // LLVM_PROFILEDATA_COPYPROFREADER_H
