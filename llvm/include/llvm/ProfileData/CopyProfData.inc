//===-- CopyProfData.inc ----------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// This file defines the common binary profile data format structures and magic
/// numbers shared between the CopyProf runtime and LLVM profile readers.
///
/// This file has two identical copies: the primary copy lives in
/// llvm/include/llvm/ProfileData/CopyProfData.inc and the other in
/// compiler-rt/include/profile/CopyProfData.inc. Keep both copies in sync
/// (enforced by compiler-rt/test/profile/check-same-common-code.test).
///
/// Raw profile layout (all integer fields are encoded little-endian):
///   Header
///   Report[Header.NumReports]        (at Header.ReportOffset)
///   SegmentEntry[Header.NumSegments] (at Header.SegmentOffset)
///   Header.NumStacks stack entries   (at Header.StackOffset), each:
///     uint64_t StackTraceId
///     uint64_t NumPCs
///     uint64_t PCs[NumPCs]
///
//===----------------------------------------------------------------------===//

#ifndef COPYPROF_DATA_INC
#define COPYPROF_DATA_INC

#include <stdint.h>

namespace llvm::copyprof {

/// A 64-bit magic number to uniquely identify a raw binary CopyProf profile.
inline constexpr uint64_t RawMagic64 =
    (uint64_t{255} << 56 | uint64_t{'c'} << 48 | uint64_t{'p'} << 40 |
     uint64_t{'r'} << 32 | uint64_t{'o'} << 24 | uint64_t{'f'} << 16 |
     uint64_t{'r'} << 8 | uint64_t{129});
inline constexpr uint64_t RawVersion = 1;
inline constexpr uint64_t BuildIdMaxSize = 32;

// The structs below are naturally aligned with no implicit padding.

/// The header at the start of a raw CopyProf profile file.
struct Header {
  /// Must match `RawMagic64`, otherwise the file is rejected.
  uint64_t Magic = 0;
  /// The format version of this profile file.
  uint64_t Version = 0;
  /// Total size of the raw profile in bytes, including this header.
  uint64_t TotalSize = 0;
  /// Byte offset from the start of the file to the report section.
  uint64_t ReportOffset = 0;
  /// Number of `Report` entries in the report section.
  uint64_t NumReports = 0;
  /// Byte offset from the start of the file to the segment section.
  uint64_t SegmentOffset = 0;
  /// Number of `SegmentEntry` entries in the segment section.
  uint64_t NumSegments = 0;
  /// Byte offset from the start of the file to the stack trace section.
  uint64_t StackOffset = 0;
  /// Number of stack entries in the stack trace section.
  uint64_t NumStacks = 0;
};
static_assert(sizeof(Header) == 72, "unexpected padding in Header");

/// Describes an executable memory segment loaded at runtime. Used during
/// symbolization to map runtime virtual addresses back to the binary.
struct SegmentEntry {
  /// Runtime start address (inclusive) of the executable segment.
  uint64_t Start = 0;
  /// Runtime end address (exclusive) of the executable segment.
  uint64_t End = 0;
  /// Base address (load bias) at which the containing module was loaded,
  /// matching `LoadedModule::base_address()` and MemProf's `SegmentEntry`.
  uint64_t Offset = 0;
  /// Number of valid bytes in `BuildId`.
  uint64_t BuildIdSize = 0;
  /// Build ID of the module, used to match segments to binaries.
  uint8_t BuildId[BuildIdMaxSize] = {0};
};
static_assert(sizeof(SegmentEntry) == 64, "unexpected padding in SegmentEntry");

/// A single report of an unnecessary copy detected at runtime.
struct Report {
  /// ID into the stack trace section identifying the call stack where the
  /// unnecessary copy was destroyed, or 0 if no stack trace was captured (no
  /// entry is written for ID 0). Every non-zero ID has a corresponding entry in
  /// the stack trace section.
  uint64_t StackTraceId = 0;
  /// Transitive size in bytes of the unnecessary copy (static size plus any
  /// dynamic allocations made during the copy).
  uint64_t CopyNumBytes = 0;
};
static_assert(sizeof(Report) == 16, "unexpected padding in Report");

} // namespace llvm::copyprof

#endif // COPYPROF_DATA_INC
