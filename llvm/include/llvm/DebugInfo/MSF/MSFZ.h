//===- MSFZ.h - Compressed Multi-Stream File support ------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// MSFZ format specification:
// https://github.com/microsoft/pdb-rs/blob/main/docs/pdb/msfz.md

#ifndef LLVM_DEBUGINFO_MSF_MSFZ_H
#define LLVM_DEBUGINFO_MSF_MSFZ_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/Support/Allocator.h"
#include "llvm/Support/BinaryStream.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/Error.h"
#include <cstdint>
#include <cstring>
#include <memory>

namespace llvm {
namespace msf {

struct MSFLayout;

inline constexpr uint8_t MSFZMagic[32] = {
    'M', 'i', 'c',  'r',  'o',    's', 'o', 'f', 't',  ' ', 'M',
    'S', 'F', 'Z',  ' ',  'C',    'o', 'n', 't', 'a',  'i', 'n',
    'e', 'r', '\r', '\n', '\x1a', 'A', 'L', 'D', '\0', '\0'};

enum class MSFZCompression : uint32_t {
  None = 0,
  Zstd = 1,
  Deflate = 2,
};

struct MSFZHeader {
  uint8_t Magic[sizeof(MSFZMagic)];
  support::ulittle64_t Version;
  support::ulittle64_t StreamDirectoryOffset;
  support::ulittle64_t ChunkTableOffset;
  support::ulittle32_t NumStreams;
  support::ulittle32_t StreamDirectoryCompression;
  support::ulittle32_t StreamDirectorySizeCompressed;
  support::ulittle32_t StreamDirectorySizeUncompressed;
  support::ulittle32_t NumChunks;
  support::ulittle32_t ChunkTableSize;
};

struct MSFZChunkEntry {
  support::ulittle64_t FileOffset;
  support::ulittle32_t Compression;
  support::ulittle32_t CompressedSize;
  support::ulittle32_t UncompressedSize;
};

static_assert(sizeof(MSFZHeader) == 80);
static_assert(sizeof(MSFZChunkEntry) == 20);

inline bool isMSFZMagic(ArrayRef<uint8_t> Data) {
  return Data.size() >= sizeof(MSFZMagic) &&
         std::memcmp(Data.data(), MSFZMagic, sizeof(MSFZMagic)) == 0;
}

#if LLVM_ENABLE_ZSTD

/// A read-only MSFZ container. The container owns stream metadata but borrows
/// the underlying file stream and allocator, both of which must outlive it.
class LLVM_ABI MSFZFile {
public:
  /// Parse an MSFZ container from \p File.
  ///
  /// The returned object borrows \p File and \p Allocator; both must outlive
  /// the MSFZFile and every stream created from it. Malformed or unsupported
  /// containers are reported as errors.
  static Expected<std::unique_ptr<MSFZFile>>
  create(BinaryStream &File, BumpPtrAllocator &Allocator);
  ~MSFZFile();

  MSFZFile(const MSFZFile &) = delete;
  MSFZFile &operator=(const MSFZFile &) = delete;

  /// Return the number of entries in the logical stream directory.
  uint32_t getNumStreams() const;

  /// Return the byte size of stream \p StreamIndex.
  ///
  /// \p StreamIndex must be less than getNumStreams(). Nil streams have size
  /// zero; use isNilStream() to distinguish them from empty non-nil streams.
  uint64_t getStreamByteSize(uint32_t StreamIndex) const;

  /// Return whether \p StreamIndex denotes a nil stream.
  ///
  /// \p StreamIndex must be less than getNumStreams().
  bool isNilStream(uint32_t StreamIndex) const;

  /// Create a read-only view of logical stream \p StreamIndex.
  ///
  /// Invalid indices and nil streams are reported as errors. The returned
  /// stream borrows storage owned by this file and its allocator and must not
  /// outlive them.
  Expected<std::unique_ptr<BinaryStream>>
  createStream(uint32_t StreamIndex) const;

private:
  class Impl;
  explicit MSFZFile(std::unique_ptr<Impl> Impl);

  std::unique_ptr<Impl> PImpl;
};

#endif

} // namespace msf
} // namespace llvm

#endif
