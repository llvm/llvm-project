//===- MSFZ.cpp - Compressed Multi-Stream File support --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/DebugInfo/MSF/MSFZ.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Allocator.h"
#include "llvm/Support/Compression.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace llvm;
using namespace llvm::msf;

namespace {

constexpr uint32_t NilStreamMarker = std::numeric_limits<uint32_t>::max();
constexpr uint64_t MaxChunks = uint64_t{1} << 31;
constexpr uint64_t CompressedFragmentBit = uint64_t{1} << 63;
constexpr uint64_t ChunkIndexMask = MaxChunks - 1;
constexpr uint64_t UncompressedFragmentOffsetMask = (uint64_t{1} << 48) - 1;
constexpr uint32_t MaxDirectorySize = 64 * 1024 * 1024;
constexpr uint32_t MaxCompressedChunkSize = 1U << 30;

Error streamError(const Twine &Message) {
  return createStringError(inconvertibleErrorCode(), Message);
}

} // namespace

class MSFZFile::Impl {
  struct FileRange {
    uint64_t Offset = 0;
    uint64_t Size = 0;
  };

  struct Fragment {
    uint64_t StreamOffset = 0;
    uint32_t Size = 0;
    uint64_t FileOffset = 0;
    uint32_t FirstChunk = 0;
    uint32_t ChunkOffset = 0;
    bool IsCompressed = false;
  };

  struct Stream {
    uint64_t Size = 0;
    SmallVector<Fragment, 1> Fragments;
    bool IsNil = false;
  };

  class StreamReader;

public:
  Impl(BinaryStream &File, BumpPtrAllocator &Allocator)
      : File(File), Allocator(Allocator) {}

  Error parse() {
    if (File.getLength() < sizeof(MSFZHeader))
      return streamError("MSFZ file is too small for its header");

    ArrayRef<uint8_t> HeaderBytes;
    if (Error E = File.readBytes(0, sizeof(MSFZHeader), HeaderBytes))
      return E;

    MSFZHeader Header;
    std::memcpy(&Header, HeaderBytes.data(), sizeof(Header));
    if (!isMSFZMagic(Header.Magic))
      return streamError("MSFZ file has an invalid magic");
    if (Header.Version != 0)
      return streamError("MSFZ file has an unsupported version");
    if (Header.NumStreams == 0)
      return streamError("MSFZ file does not contain a stream");
    if (Header.StreamDirectorySizeUncompressed > MaxDirectorySize)
      return streamError("MSFZ stream directory exceeds the supported size");
    if (uint64_t(Header.NumStreams) * sizeof(support::ulittle32_t) >
        Header.StreamDirectorySizeUncompressed)
      return streamError(
          "MSFZ stream count does not fit in the stream directory");

    if (Header.NumChunks > MaxChunks)
      return streamError("MSFZ file has too many chunks");
    uint64_t ExpectedChunkTableSize =
        uint64_t(Header.NumChunks) * sizeof(MSFZChunkEntry);
    if (Header.ChunkTableSize != ExpectedChunkTableSize)
      return streamError("MSFZ file has an invalid chunk table size");

    if (Error E = checkFileRange(Header.StreamDirectoryOffset,
                                 Header.StreamDirectorySizeCompressed,
                                 "stream directory"))
      return E;
    if (Error E = checkFileRange(Header.ChunkTableOffset, Header.ChunkTableSize,
                                 "chunk table"))
      return E;

    OccupiedRanges.push_back({0, sizeof(MSFZHeader)});
    OccupiedRanges.push_back(
        {Header.StreamDirectoryOffset, Header.StreamDirectorySizeCompressed});
    if (Header.ChunkTableSize != 0)
      OccupiedRanges.push_back(
          {Header.ChunkTableOffset, Header.ChunkTableSize});

    if (Error E = parseChunkTable(Header))
      return E;
    if (Error E = parseDirectory(Header))
      return E;
    return validateFileRanges();
  }

  uint32_t getNumStreams() const { return Streams.size(); }

  uint64_t getStreamByteSize(uint32_t StreamIndex) const {
    assert(StreamIndex < Streams.size() && "MSFZ stream index out of range");
    return Streams[StreamIndex].Size;
  }

  bool isNilStream(uint32_t StreamIndex) const {
    assert(StreamIndex < Streams.size() && "MSFZ stream index out of range");
    return Streams[StreamIndex].IsNil;
  }

  Expected<std::unique_ptr<BinaryStream>>
  createStream(uint32_t StreamIndex) const;

private:
  Error checkFileRange(uint64_t Offset, uint64_t Size,
                       StringRef Description) const {
    uint64_t FileSize = File.getLength();
    if (Offset > FileSize || Size > FileSize - Offset)
      return streamError(Twine("MSFZ file has an out-of-range ") + Description);
    return Error::success();
  }

  Error parseChunkTable(const MSFZHeader &Header) {
    if (Header.NumChunks == 0)
      return Error::success();

    ArrayRef<uint8_t> TableBytes;
    if (Error E = File.readBytes(Header.ChunkTableOffset, Header.ChunkTableSize,
                                 TableBytes))
      return E;
    Chunks.reserve(Header.NumChunks);
    for (uint32_t I = 0; I != Header.NumChunks; ++I) {
      MSFZChunkEntry Entry;
      std::memcpy(&Entry, TableBytes.data() + I * sizeof(Entry), sizeof(Entry));

      if (Entry.CompressedSize == 0 || Entry.UncompressedSize == 0)
        return streamError("MSFZ file has a zero-sized chunk");
      switch (uint32_t(Entry.Compression)) {
      case uint32_t(MSFZCompression::None):
        if (Entry.CompressedSize != Entry.UncompressedSize)
          return streamError(
              "MSFZ file has an uncompressed chunk with mismatched sizes");
        break;
      case uint32_t(MSFZCompression::Zstd):
        if (Entry.UncompressedSize > MaxCompressedChunkSize)
          return streamError(
              "MSFZ compressed chunk exceeds the supported size");
        break;
      case uint32_t(MSFZCompression::Deflate):
        return streamError("MSFZ DEFLATE chunk compression is unsupported");
      default:
        return streamError("MSFZ file uses an unknown chunk compression");
      }
      if (Error E = checkFileRange(Entry.FileOffset, Entry.CompressedSize,
                                   "chunk payload"))
        return E;
      OccupiedRanges.push_back({Entry.FileOffset, Entry.CompressedSize});
      Chunks.push_back(Entry);
    }
    CachedChunks.resize(Chunks.size());
    return Error::success();
  }

  Error parseDirectory(const MSFZHeader &Header) {
    ArrayRef<uint8_t> CompressedDirectory;
    if (Error E = File.readBytes(Header.StreamDirectoryOffset,
                                 Header.StreamDirectorySizeCompressed,
                                 CompressedDirectory))
      return E;

    SmallVector<uint8_t, 0> DirectoryStorage;
    ArrayRef<uint8_t> Directory;
    switch (uint32_t(Header.StreamDirectoryCompression)) {
    case uint32_t(MSFZCompression::None):
      if (Header.StreamDirectorySizeCompressed !=
          Header.StreamDirectorySizeUncompressed)
        return streamError(
            "MSFZ file has an uncompressed directory with mismatched sizes");
      Directory = CompressedDirectory;
      break;
    case uint32_t(MSFZCompression::Zstd):
      if (Error E = compression::zstd::decompress(
              CompressedDirectory, DirectoryStorage,
              Header.StreamDirectorySizeUncompressed))
        return E;
      if (DirectoryStorage.size() != Header.StreamDirectorySizeUncompressed)
        return streamError("MSFZ file has an invalid decompressed directory");
      Directory = DirectoryStorage;
      break;
    case uint32_t(MSFZCompression::Deflate):
      return streamError("MSFZ DEFLATE directory compression is unsupported");
    default:
      return streamError("MSFZ file uses an unknown directory compression");
    }

    uint64_t Offset = 0;
    Streams.reserve(Header.NumStreams);
    for (uint32_t StreamIndex = 0; StreamIndex != Header.NumStreams;
         ++StreamIndex) {
      Stream S;
      uint64_t StreamSize = 0;
      while (true) {
        uint32_t FragmentSize;
        if (!readU32(Directory, Offset, FragmentSize))
          return streamError("MSFZ stream directory is truncated");

        if (FragmentSize == NilStreamMarker) {
          if (StreamSize != 0 || !S.Fragments.empty())
            return streamError(
                "MSFZ stream directory has an invalid nil stream");
          S.IsNil = true;
          break;
        }
        if (FragmentSize == 0) {
          S.Size = StreamSize;
          break;
        }

        uint64_t FragmentLocation;
        if (!readU64(Directory, Offset, FragmentLocation))
          return streamError("MSFZ stream directory is truncated");
        if (FragmentSize > std::numeric_limits<uint64_t>::max() - StreamSize)
          return streamError("MSFZ logical stream size overflows");

        Fragment F = {};
        F.StreamOffset = StreamSize;
        F.Size = FragmentSize;
        F.IsCompressed = (FragmentLocation & CompressedFragmentBit) != 0;
        if (F.IsCompressed) {
          F.FirstChunk =
              static_cast<uint32_t>((FragmentLocation >> 32) & ChunkIndexMask);
          F.ChunkOffset = static_cast<uint32_t>(FragmentLocation);
          if (Error E = validateCompressedFragment(F))
            return E;
        } else {
          if (FragmentLocation & ~UncompressedFragmentOffsetMask)
            return streamError(
                "MSFZ uncompressed fragment has non-zero reserved bits");
          F.FileOffset = FragmentLocation & UncompressedFragmentOffsetMask;
          if (Error E = checkFileRange(F.FileOffset, F.Size, "stream fragment"))
            return E;
          OccupiedRanges.push_back({F.FileOffset, F.Size});
        }
        StreamSize += FragmentSize;
        S.Fragments.push_back(F);
      }
      Streams.push_back(std::move(S));
    }

    if (Offset != Directory.size())
      return streamError("MSFZ stream directory has trailing data");
    return Error::success();
  }

  Error validateFileRanges() {
    llvm::sort(OccupiedRanges, [](const FileRange &L, const FileRange &R) {
      return L.Offset < R.Offset;
    });
    for (size_t I = 1; I != OccupiedRanges.size(); ++I) {
      const FileRange &Previous = OccupiedRanges[I - 1];
      const FileRange &Current = OccupiedRanges[I];
      if (Current.Offset < Previous.Offset + Previous.Size)
        return streamError("MSFZ file has overlapping file regions");
    }
    return Error::success();
  }

  Error validateCompressedFragment(const Fragment &F) const {
    if (F.FirstChunk >= Chunks.size())
      return streamError("MSFZ compressed fragment has an invalid chunk index");

    uint64_t Remaining = F.Size;
    uint32_t ChunkIndex = F.FirstChunk;
    uint32_t ChunkOffset = F.ChunkOffset;
    while (Remaining != 0) {
      if (ChunkIndex >= Chunks.size())
        return streamError(
            "MSFZ compressed fragment extends past the chunk table");
      uint32_t ChunkSize = Chunks[ChunkIndex].UncompressedSize;
      if (ChunkOffset > ChunkSize)
        return streamError("MSFZ compressed fragment has an invalid offset");
      uint64_t Available = ChunkSize - ChunkOffset;
      if (Available == 0)
        return streamError(
            "MSFZ compressed fragment references an empty chunk");
      uint64_t Bytes = std::min(Remaining, Available);
      Remaining -= Bytes;
      ++ChunkIndex;
      ChunkOffset = 0;
    }
    return Error::success();
  }

  Expected<ArrayRef<uint8_t>> getChunk(uint32_t ChunkIndex) const {
    assert(ChunkIndex < Chunks.size() && "MSFZ chunk index out of range");
    if (CachedChunks[ChunkIndex])
      return *CachedChunks[ChunkIndex];

    const MSFZChunkEntry &Entry = Chunks[ChunkIndex];
    ArrayRef<uint8_t> Compressed;
    if (Error E =
            File.readBytes(Entry.FileOffset, Entry.CompressedSize, Compressed))
      return std::move(E);

    MSFZCompression Compression =
        static_cast<MSFZCompression>(uint32_t(Entry.Compression));
    if (Compression == MSFZCompression::None) {
      CachedChunks[ChunkIndex] = Compressed;
      return Compressed;
    }

    SmallVector<uint8_t, 0> Decompressed;
    if (Error E = compression::zstd::decompress(Compressed, Decompressed,
                                                Entry.UncompressedSize))
      return std::move(E);
    if (Decompressed.size() != Entry.UncompressedSize)
      return streamError("MSFZ file has an invalid decompressed chunk");

    uint8_t *Data = Allocator.Allocate<uint8_t>(Decompressed.size());
    std::memcpy(Data, Decompressed.data(), Decompressed.size());
    ArrayRef<uint8_t> Stable(Data, Decompressed.size());
    CachedChunks[ChunkIndex] = Stable;
    return Stable;
  }

  static bool readU32(ArrayRef<uint8_t> Data, uint64_t &Offset,
                      uint32_t &Value) {
    if (Offset > Data.size() ||
        sizeof(support::ulittle32_t) > Data.size() - Offset)
      return false;
    support::ulittle32_t LE;
    std::memcpy(&LE, Data.data() + Offset, sizeof(LE));
    Value = LE;
    Offset += sizeof(LE);
    return true;
  }

  static bool readU64(ArrayRef<uint8_t> Data, uint64_t &Offset,
                      uint64_t &Value) {
    if (Offset > Data.size() ||
        sizeof(support::ulittle64_t) > Data.size() - Offset)
      return false;
    support::ulittle64_t LE;
    std::memcpy(&LE, Data.data() + Offset, sizeof(LE));
    Value = LE;
    Offset += sizeof(LE);
    return true;
  }

  class StreamReader : public BinaryStream {
  public:
    StreamReader(const Impl &File, const Stream &Stream)
        : File(File), S(Stream) {}

    llvm::endianness getEndian() const override {
      return llvm::endianness::little;
    }

    Error readBytes(uint64_t Offset, uint64_t Size,
                    ArrayRef<uint8_t> &Buffer) override {
      if (Offset > S.Size || Size > uint64_t(S.Size) - Offset)
        return streamError("MSFZ read is outside a logical stream");
      if (Size == 0) {
        Buffer = {};
        return Error::success();
      }

      const Fragment *F = findFragment(Offset);
      assert(F && "validated MSFZ stream has a fragment for every byte");
      uint64_t FragmentOffset = Offset - F->StreamOffset;
      if (Size <= uint64_t(F->Size) - FragmentOffset)
        return readFragment(*F, FragmentOffset, Size, Buffer);

      uint8_t *Data = File.Allocator.Allocate<uint8_t>(Size);
      uint64_t Remaining = Size;
      uint64_t OutputOffset = 0;
      while (Remaining != 0) {
        uint64_t Bytes =
            std::min<uint64_t>(Remaining, F->Size - FragmentOffset);
        ArrayRef<uint8_t> FragmentData;
        if (Error E = readFragment(*F, FragmentOffset, Bytes, FragmentData))
          return E;
        std::memcpy(Data + OutputOffset, FragmentData.data(), Bytes);
        OutputOffset += Bytes;
        Remaining -= Bytes;
        if (Remaining != 0) {
          ++F;
          FragmentOffset = 0;
        }
      }
      Buffer = ArrayRef<uint8_t>(Data, Size);
      return Error::success();
    }

    Error readLongestContiguousChunk(uint64_t Offset,
                                     ArrayRef<uint8_t> &Buffer) override {
      if (Offset >= S.Size)
        return streamError("MSFZ read is outside a logical stream");
      const Fragment *F = findFragment(Offset);
      assert(F && "validated MSFZ stream has a fragment for every byte");
      uint64_t FragmentOffset = Offset - F->StreamOffset;
      if (!F->IsCompressed)
        return File.File.readBytes(F->FileOffset + FragmentOffset,
                                   F->Size - FragmentOffset, Buffer);

      uint32_t ChunkIndex;
      uint32_t ChunkOffset;
      locateChunk(*F, FragmentOffset, ChunkIndex, ChunkOffset);
      Expected<ArrayRef<uint8_t>> Chunk = File.getChunk(ChunkIndex);
      if (!Chunk)
        return Chunk.takeError();
      Buffer = Chunk->drop_front(ChunkOffset)
                   .take_front(std::min<uint64_t>(F->Size - FragmentOffset,
                                                  Chunk->size() - ChunkOffset));
      return Error::success();
    }

    uint64_t getLength() override { return S.Size; }

  private:
    const Fragment *findFragment(uint64_t Offset) const {
      auto It = llvm::partition_point(S.Fragments, [Offset](const Fragment &F) {
        return F.StreamOffset <= Offset;
      });
      if (It == S.Fragments.begin())
        return nullptr;
      --It;
      return Offset - It->StreamOffset < It->Size ? &*It : nullptr;
    }

    void locateChunk(const Fragment &F, uint64_t FragmentOffset,
                     uint32_t &ChunkIndex, uint32_t &ChunkOffset) const {
      ChunkIndex = F.FirstChunk;
      ChunkOffset = F.ChunkOffset;
      while (FragmentOffset >=
             uint64_t(File.Chunks[ChunkIndex].UncompressedSize) - ChunkOffset) {
        FragmentOffset -=
            File.Chunks[ChunkIndex].UncompressedSize - ChunkOffset;
        ++ChunkIndex;
        ChunkOffset = 0;
      }
      ChunkOffset += FragmentOffset;
    }

    Error readFragment(const Fragment &F, uint64_t FragmentOffset,
                       uint64_t Size, ArrayRef<uint8_t> &Buffer) {
      if (!F.IsCompressed)
        return File.File.readBytes(F.FileOffset + FragmentOffset, Size, Buffer);

      uint32_t ChunkIndex;
      uint32_t ChunkOffset;
      locateChunk(F, FragmentOffset, ChunkIndex, ChunkOffset);
      Expected<ArrayRef<uint8_t>> Chunk = File.getChunk(ChunkIndex);
      if (!Chunk)
        return Chunk.takeError();
      if (Size <= Chunk->size() - ChunkOffset) {
        Buffer = Chunk->slice(ChunkOffset, Size);
        return Error::success();
      }

      uint8_t *Data = File.Allocator.Allocate<uint8_t>(Size);
      uint64_t Remaining = Size;
      uint64_t OutputOffset = 0;
      while (Remaining != 0) {
        Chunk = File.getChunk(ChunkIndex);
        if (!Chunk)
          return Chunk.takeError();
        uint64_t Bytes =
            std::min<uint64_t>(Remaining, Chunk->size() - ChunkOffset);
        std::memcpy(Data + OutputOffset, Chunk->data() + ChunkOffset, Bytes);
        Remaining -= Bytes;
        OutputOffset += Bytes;
        ++ChunkIndex;
        ChunkOffset = 0;
      }
      Buffer = ArrayRef<uint8_t>(Data, Size);
      return Error::success();
    }

    const Impl &File;
    const Stream &S;
  };

  BinaryStream &File;
  BumpPtrAllocator &Allocator;
  SmallVector<MSFZChunkEntry, 16> Chunks;
  mutable SmallVector<std::optional<ArrayRef<uint8_t>>, 16> CachedChunks;
  SmallVector<Stream, 32> Streams;
  SmallVector<FileRange, 32> OccupiedRanges;
};

Expected<std::unique_ptr<BinaryStream>>
MSFZFile::Impl::createStream(uint32_t StreamIndex) const {
  if (StreamIndex >= Streams.size() || isNilStream(StreamIndex))
    return streamError("MSFZ stream does not exist");
  return std::unique_ptr<BinaryStream>(
      std::make_unique<StreamReader>(*this, Streams[StreamIndex]));
}

MSFZFile::MSFZFile(std::unique_ptr<Impl> Impl) : PImpl(std::move(Impl)) {}

MSFZFile::~MSFZFile() = default;

Expected<std::unique_ptr<MSFZFile>>
MSFZFile::create(BinaryStream &File, BumpPtrAllocator &Allocator) {
  std::unique_ptr<MSFZFile> Result(
      new MSFZFile(std::make_unique<Impl>(File, Allocator)));
  if (Error E = Result->PImpl->parse())
    return std::move(E);
  return Result;
}

uint32_t MSFZFile::getNumStreams() const { return PImpl->getNumStreams(); }

uint64_t MSFZFile::getStreamByteSize(uint32_t StreamIndex) const {
  return PImpl->getStreamByteSize(StreamIndex);
}

bool MSFZFile::isNilStream(uint32_t StreamIndex) const {
  return PImpl->isNilStream(StreamIndex);
}

Expected<std::unique_ptr<BinaryStream>>
MSFZFile::createStream(uint32_t StreamIndex) const {
  return PImpl->createStream(StreamIndex);
}
