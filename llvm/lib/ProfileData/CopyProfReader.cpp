//===-- CopyProfReader.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file implements the CopyProf profile data reader, parsing raw binary
/// profile files and resolving stack frames via DWARF debug information.
///
//===----------------------------------------------------------------------===//

#include "llvm/ProfileData/CopyProfReader.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/DebugInfo/DIContext.h"
#include "llvm/DebugInfo/DWARF/DWARFContext.h"
#include "llvm/DebugInfo/Symbolize/SymbolizableModule.h"
#include "llvm/DebugInfo/Symbolize/SymbolizableObjectFile.h"
#include "llvm/Demangle/Demangle.h"
#include "llvm/Object/Binary.h"
#include "llvm/Object/BuildID.h"
#include "llvm/Object/ELFObjectFile.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/ProfileData/CopyProfData.inc"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/YAMLTraits.h"
#include <cassert>
#include <cstddef>
#include <cstring>
#include <optional>
#include <string>
#include <system_error>
#include <utility>

namespace {

using DemangleCache = llvm::DenseMap<llvm::StringRef, std::string>;

// Output-only wrapper structs defining the CopyProf YAML schema without
// specializing yaml::MappingTraits for public types.
struct YAMLFrame {
  llvm::StringRef SymbolName;
  llvm::StringRef FileName;
  uint32_t Line = 0;
  uint32_t Column = 0;
  bool Inline = false;
};

struct YAMLReport {
  const llvm::copyprof::RawCopyProfReader::SymbolizedReport *Report = nullptr;
  const DemangleCache *DemangledNames = nullptr;
};

struct YAMLProfileBody {
  llvm::SmallVector<YAMLReport> Reports;
};

struct YAMLProfile {
  YAMLProfileBody CopyProfProfile;
};

} // namespace

LLVM_YAML_IS_SEQUENCE_VECTOR(YAMLFrame)
LLVM_YAML_IS_SEQUENCE_VECTOR(YAMLReport)

namespace llvm::yaml {

template <> struct MappingTraits<YAMLFrame> {
  static void mapping(IO &IO, YAMLFrame &F) {
    IO.mapRequired("SymbolName", F.SymbolName);
    IO.mapRequired("FileName", F.FileName);
    IO.mapRequired("Line", F.Line);
    IO.mapRequired("Column", F.Column);
    IO.mapRequired("Inline", F.Inline);
  }
};

template <> struct MappingTraits<YAMLReport> {
  static void mapping(IO &IO, YAMLReport &R) {
    assert(IO.outputting() && "YAMLReport is output-only");
    uint64_t CopyNumBytes = R.Report->CopyNumBytes;
    SmallVector<YAMLFrame, 8> CallStack;
    CallStack.reserve(R.Report->CallStack.size());
    for (const copyprof::Frame &F : R.Report->CallStack) {
      StringRef SymName = F.SymbolName;
      if (R.DemangledNames) {
        auto It = R.DemangledNames->find(F.SymbolName);
        assert(It != R.DemangledNames->end() &&
               "missing cached demangled symbol name");
        SymName = It->second;
      }
      CallStack.push_back(
          {SymName, F.FileName, F.Line, F.Column, F.IsInlineFrame});
    }
    IO.mapRequired("CopyNumBytes", CopyNumBytes);
    IO.mapRequired("CallStack", CallStack);
  }
};

template <> struct MappingTraits<YAMLProfileBody> {
  static void mapping(IO &IO, YAMLProfileBody &Body) {
    IO.mapRequired("Reports", Body.Reports);
  }
};

template <> struct MappingTraits<YAMLProfile> {
  static void mapping(IO &IO, YAMLProfile &Profile) {
    IO.mapRequired("CopyProfProfile", Profile.CopyProfProfile);
  }
};

} // namespace llvm::yaml

namespace llvm::copyprof {
namespace {

Header readHeader(const char *Ptr) {
  using support::endian::readNext;
  Header Hdr;
  Hdr.Magic = readNext<uint64_t, endianness::little>(Ptr);
  Hdr.Version = readNext<uint64_t, endianness::little>(Ptr);
  Hdr.TotalSize = readNext<uint64_t, endianness::little>(Ptr);
  Hdr.ReportOffset = readNext<uint64_t, endianness::little>(Ptr);
  Hdr.NumReports = readNext<uint64_t, endianness::little>(Ptr);
  Hdr.SegmentOffset = readNext<uint64_t, endianness::little>(Ptr);
  Hdr.NumSegments = readNext<uint64_t, endianness::little>(Ptr);
  Hdr.StackOffset = readNext<uint64_t, endianness::little>(Ptr);
  Hdr.NumStacks = readNext<uint64_t, endianness::little>(Ptr);
  return Hdr;
}

Expected<SmallVector<SegmentEntry>>
readSegmentEntries(const char *Ptr, const char *End, uint64_t NumItemsToRead) {
  using support::endian::readNext;
  if (NumItemsToRead > static_cast<size_t>(End - Ptr) / sizeof(SegmentEntry))
    return createStringError("truncated CopyProf segment entries");
  SmallVector<SegmentEntry> Items;
  Items.reserve(NumItemsToRead);
  for (uint64_t I = 0; I < NumItemsToRead; I++) {
    SegmentEntry Entry;
    Entry.Start = readNext<uint64_t, endianness::little>(Ptr);
    Entry.End = readNext<uint64_t, endianness::little>(Ptr);
    Entry.Offset = readNext<uint64_t, endianness::little>(Ptr);
    Entry.BuildIdSize = readNext<uint64_t, endianness::little>(Ptr);
    std::memcpy(Entry.BuildId, Ptr, BuildIdMaxSize);
    Ptr += BuildIdMaxSize;
    if (Entry.Start >= Entry.End)
      return createStringError("invalid address range in CopyProf segment");
    if (Entry.Offset > Entry.Start)
      return createStringError("invalid load offset in CopyProf segment");
    if (Entry.BuildIdSize > BuildIdMaxSize)
      return createStringError("invalid build ID size in CopyProf segment");
    Items.push_back(Entry);
  }
  return Items;
}

Expected<DenseMap<uint64_t, SmallVector<uint64_t>>>
readStackInfo(const char *&Ptr, const char *End, uint64_t NumItemsToRead) {
  using support::endian::readNext;
  DenseMap<uint64_t, SmallVector<uint64_t>> Items;

  for (uint64_t I = 0; I < NumItemsToRead; I++) {
    if (static_cast<size_t>(End - Ptr) < 2 * sizeof(uint64_t))
      return createStringError("truncated CopyProf stack trace header");
    const uint64_t StackId = readNext<uint64_t, endianness::little>(Ptr);
    if (StackId == 0)
      return createStringError(
          "invalid zero stack trace ID in CopyProf profile");
    const uint64_t NumPCs = readNext<uint64_t, endianness::little>(Ptr);
    if (NumPCs > static_cast<size_t>(End - Ptr) / sizeof(uint64_t))
      return createStringError("truncated CopyProf stack trace frames");

    auto [It, Inserted] = Items.try_emplace(StackId);
    if (!Inserted)
      return createStringError(
          "duplicate stack trace ID in CopyProf profile: " + Twine(StackId));
    SmallVector<uint64_t> &CallStack = It->second;
    CallStack.reserve(NumPCs);
    for (uint64_t J = 0; J < NumPCs; J++)
      CallStack.push_back(readNext<uint64_t, endianness::little>(Ptr));
  }
  return Items;
}

struct RawProfile {
  SmallVector<SegmentEntry> SegmentInfo;
  DenseMap<uint64_t, SmallVector<uint64_t>> StackMap;
  std::vector<Report> Reports;
};

Expected<RawProfile> readRawProfile(const MemoryBuffer &ProfileBuffer) {
  const char *Ptr = ProfileBuffer.getBufferStart();
  const char *End = ProfileBuffer.getBufferEnd();
  const size_t BufSize = ProfileBuffer.getBufferSize();

  if (BufSize < sizeof(Header))
    return createStringError("truncated CopyProf profile header");

  const Header Hdr = readHeader(Ptr);

  if (Hdr.Magic != RawMagic64)
    return createStringError("bad magic number");

  if (Hdr.Version != RawVersion)
    return createStringError("unsupported CopyProf profile version: " +
                             Twine(Hdr.Version));

  if (Hdr.TotalSize != BufSize)
    return createStringError("CopyProf profile size mismatch");

  auto IsValidOffset = [BufSize](uint64_t Offset) {
    return Offset >= sizeof(Header) && Offset <= BufSize;
  };
  if (!IsValidOffset(Hdr.ReportOffset) || !IsValidOffset(Hdr.SegmentOffset) ||
      !IsValidOffset(Hdr.StackOffset))
    return createStringError("CopyProf section offset out of bounds");

  if (Hdr.NumReports > (BufSize - Hdr.ReportOffset) / sizeof(Report))
    return createStringError("truncated CopyProf report section");
  const uint64_t ReportEnd = Hdr.ReportOffset + Hdr.NumReports * sizeof(Report);

  if (Hdr.NumSegments > (BufSize - Hdr.SegmentOffset) / sizeof(SegmentEntry))
    return createStringError("truncated CopyProf segment entries");
  const uint64_t SegmentEnd =
      Hdr.SegmentOffset + Hdr.NumSegments * sizeof(SegmentEntry);

  // Reject overlaps we can detect before parsing the variable-length stack
  // section so we do not misreport another section's bytes as a stack error.
  auto Contains = [](uint64_t Start, uint64_t Stop, uint64_t Pos) {
    return Pos >= Start && Pos < Stop;
  };
  if ((Hdr.ReportOffset < SegmentEnd && Hdr.SegmentOffset < ReportEnd) ||
      (Hdr.NumStacks > 0 &&
       (Contains(Hdr.ReportOffset, ReportEnd, Hdr.StackOffset) ||
        Contains(Hdr.SegmentOffset, SegmentEnd, Hdr.StackOffset))))
    return createStringError("overlapping CopyProf sections");

  const char *StackPtr = Ptr + Hdr.StackOffset;
  auto StacksOr = readStackInfo(StackPtr, End, Hdr.NumStacks);
  if (!StacksOr)
    return StacksOr.takeError();
  const uint64_t StackEnd = static_cast<size_t>(StackPtr - Ptr);

  // Verify the three sections exactly partition [sizeof(Header), BufSize).
  std::pair<uint64_t, uint64_t> Sections[] = {
      {Hdr.ReportOffset, ReportEnd},
      {Hdr.SegmentOffset, SegmentEnd},
      {Hdr.StackOffset, StackEnd},
  };
  llvm::sort(Sections);
  uint64_t Cursor = sizeof(Header);
  for (const auto &[Start, Stop] : Sections) {
    if (Start < Cursor)
      return createStringError("overlapping CopyProf sections");
    if (Start > Cursor)
      return createStringError("unexpected gap in CopyProf profile");
    Cursor = Stop;
  }
  if (Cursor != BufSize)
    return createStringError("unexpected trailing bytes in CopyProf profile");

  auto SegmentsOr =
      readSegmentEntries(Ptr + Hdr.SegmentOffset, End, Hdr.NumSegments);
  if (!SegmentsOr)
    return SegmentsOr.takeError();
  RawProfile Raw;
  Raw.SegmentInfo = std::move(*SegmentsOr);
  Raw.StackMap = std::move(*StacksOr);

  const char *ReportPtr = Ptr + Hdr.ReportOffset;
  Raw.Reports.reserve(Hdr.NumReports);
  for (uint64_t I = 0; I < Hdr.NumReports; ++I) {
    Report R;
    R.StackTraceId =
        support::endian::readNext<uint64_t, endianness::little>(ReportPtr);
    R.CopyNumBytes =
        support::endian::readNext<uint64_t, endianness::little>(ReportPtr);
    if (R.StackTraceId != 0 && !Raw.StackMap.contains(R.StackTraceId))
      return createStringError(
          "CopyProf report references unknown stack trace ID: " +
          Twine(R.StackTraceId));
    Raw.Reports.push_back(R);
  }

  return Raw;
}

Expected<SmallVector<SegmentEntry, 2>>
matchSegments(ArrayRef<uint8_t> BuildId, ArrayRef<SegmentEntry> SegmentInfo) {
  if (BuildId.empty())
    return createStringError("no build ID found in binary");

  SmallVector<SegmentEntry, 2> MatchedSegments;
  for (const auto &Entry : SegmentInfo) {
    ArrayRef<uint8_t> SegmentId(Entry.BuildId, Entry.BuildIdSize);
    if (BuildId == SegmentId)
      MatchedSegments.push_back(Entry);
  }

  if (MatchedSegments.empty())
    return createStringError("no matching executable segments found in binary");

  return MatchedSegments;
}

Expected<SmallVector<SegmentEntry, 2>>
setupForSymbolization(const object::Binary &Binary,
                      ArrayRef<SegmentEntry> SegmentInfo) {
  const auto *Object = dyn_cast<object::ObjectFile>(&Binary);
  if (!Object)
    return createStringError("not an object file");

  // Note that the current implementation only supports 64-bit little-endian ELF
  // files for symbolization.
  const auto *ElfObject = dyn_cast<object::ELFObjectFileBase>(Object);
  if (!ElfObject)
    return createStringError("not an ELF file");
  if (!isa<object::ELF64LEObjectFile>(ElfObject))
    return createStringError(
        "only 64-bit little-endian ELF binaries are supported");

  return matchSegments(object::getBuildID(Object), SegmentInfo);
}

std::optional<object::SectionedAddress>
getModuleOffset(ArrayRef<SegmentEntry> MatchedSegments,
                uint64_t VirtualAddress) {
  for (const SegmentEntry &Entry : MatchedSegments) {
    if (VirtualAddress >= Entry.Start && VirtualAddress < Entry.End) {
      // Subtract the module's load bias to map the runtime virtual address back
      // to the link-time ELF virtual address.
      return object::SectionedAddress{VirtualAddress - Entry.Offset};
    }
  }
  return std::nullopt;
}

Error symbolizeAndFilterStackFrames(
    const symbolize::SymbolizableModule &Symbolizer,
    ArrayRef<SegmentEntry> MatchedSegments,
    const DenseMap<uint64_t, SmallVector<uint64_t>> &StackMap,
    std::vector<std::vector<Frame>> &SymbolizedStacks,
    DenseMap<uint64_t, size_t> &StackIdToIndex) {
  const DILineInfoSpecifier Specifier(
      DILineInfoSpecifier::FileLineInfoKind::RawValue,
      DILineInfoSpecifier::FunctionNameKind::LinkageName);

  // Cache symbolization results and unresolvable addresses per unique PC.
  DenseMap<uint64_t, SmallVector<Frame>> SymbolizedFrame;
  DenseSet<uint64_t> AllVAddrsToDiscard;
  SymbolizedStacks.reserve(StackMap.size());

  for (const auto &[StackId, PCs] : StackMap) {
    std::vector<Frame> ResolvedStack;
    for (const uint64_t VAddr : PCs) {
      if (AllVAddrsToDiscard.contains(VAddr))
        continue;

      auto FrameIt = SymbolizedFrame.find(VAddr);
      if (FrameIt == SymbolizedFrame.end()) {
        std::optional<object::SectionedAddress> ModuleOffset =
            getModuleOffset(MatchedSegments, VAddr);
        if (!ModuleOffset) {
          AllVAddrsToDiscard.insert(VAddr);
          continue;
        }

        DIInliningInfo DI = Symbolizer.symbolizeInlinedCode(
            *ModuleOffset, Specifier, /*UseSymbolTable=*/false);
        // Drop frames which we can't symbolize.
        if (DI.getNumberOfFrames() == 0 ||
            DI.getFrame(0).FunctionName == DILineInfo::BadString) {
          AllVAddrsToDiscard.insert(VAddr);
          continue;
        }

        const size_t NumFrames = DI.getNumberOfFrames();
        SmallVector<Frame> Frames;
        Frames.reserve(NumFrames);
        for (size_t I = 0; I < NumFrames; ++I) {
          const auto &DIFrame = DI.getFrame(I);
          Frames.push_back({DIFrame.FunctionName, DIFrame.FileName,
                            DIFrame.Line, DIFrame.Column, I != NumFrames - 1});
        }
        FrameIt = SymbolizedFrame.try_emplace(VAddr, std::move(Frames)).first;
      }

      llvm::append_range(ResolvedStack, FrameIt->second);
    }

    if (!ResolvedStack.empty()) {
      StackIdToIndex.try_emplace(StackId, SymbolizedStacks.size());
      SymbolizedStacks.push_back(std::move(ResolvedStack));
    }
  }

  // Allow empty profiles and stacks without PCs, but fail if every recorded PC
  // failed to symbolize (e.g., a stripped binary or missing debug info).
  if (SymbolizedStacks.empty() && !AllVAddrsToDiscard.empty())
    return createStringError("no entries in callstack map after symbolization");
  return Error::success();
}

Error symbolizeProfile(
    const RawProfile &Raw, ArrayRef<SegmentEntry> MatchedSegments,
    const symbolize::SymbolizableModule &Symbolizer,
    std::vector<std::vector<Frame>> &SymbolizedStacks,
    std::vector<RawCopyProfReader::SymbolizedReport> &SymbolizedReports) {
  DenseMap<uint64_t, size_t> StackIdToIndex;
  if (Error E = symbolizeAndFilterStackFrames(Symbolizer, MatchedSegments,
                                              Raw.StackMap, SymbolizedStacks,
                                              StackIdToIndex))
    return E;

  SymbolizedReports.reserve(Raw.Reports.size());
  for (const Report &R : Raw.Reports) {
    if (auto It = StackIdToIndex.find(R.StackTraceId);
        It != StackIdToIndex.end())
      SymbolizedReports.push_back(
          {R.CopyNumBytes, SymbolizedStacks[It->second]});
    else
      SymbolizedReports.push_back({R.CopyNumBytes, {}});
  }
  return Error::success();
}

} // namespace

RawCopyProfReader::~RawCopyProfReader() = default;

Expected<std::unique_ptr<RawCopyProfReader>>
RawCopyProfReader::create(const Twine &ProfilePath, StringRef ProfiledBinary) {
  auto ProfileBufferOr = MemoryBuffer::getFileOrSTDIN(ProfilePath);
  if (std::error_code EC = ProfileBufferOr.getError())
    return createFileError(ProfilePath, EC);
  return create(std::move(*ProfileBufferOr), ProfiledBinary);
}

Expected<std::unique_ptr<RawCopyProfReader>>
RawCopyProfReader::create(std::unique_ptr<MemoryBuffer> ProfileBuffer,
                          StringRef ProfiledBinary) {
  assert(ProfileBuffer && "ProfileBuffer must not be null");
  const std::string ProfileName = ProfileBuffer->getBufferIdentifier().str();

  // Parse and validate the raw profile before opening the binary so malformed
  // profiles fail fast without mapping a potentially large executable.
  auto RawOr = readRawProfile(*ProfileBuffer);
  if (!RawOr)
    return createFileError(ProfileName, RawOr.takeError());
  ProfileBuffer.reset();

  auto BinaryOr = object::createBinary(ProfiledBinary);
  if (!BinaryOr)
    return createFileError(ProfiledBinary, BinaryOr.takeError());

  const object::Binary &Bin = *BinaryOr->getBinary();
  StringRef BinaryPath = Bin.getFileName();
  auto MatchedSegmentsOr = setupForSymbolization(Bin, RawOr->SegmentInfo);
  if (!MatchedSegmentsOr)
    return createFileError(BinaryPath, MatchedSegmentsOr.takeError());

  const auto *Object = cast<object::ObjectFile>(&Bin);
  auto SymbolizerOr = symbolize::SymbolizableObjectFile::create(
      Object,
      DWARFContext::create(*Object,
                           DWARFContext::ProcessDebugRelocations::Process),
      /*UntagAddresses=*/false);
  if (!SymbolizerOr)
    return createFileError(BinaryPath, SymbolizerOr.takeError());

  std::unique_ptr<RawCopyProfReader> Reader(new RawCopyProfReader());
  if (Error E =
          symbolizeProfile(*RawOr, *MatchedSegmentsOr, **SymbolizerOr,
                           Reader->SymbolizedStacks, Reader->SymbolizedReports))
    return createFileError(ProfileName, std::move(E));

  return std::move(Reader);
}

Expected<std::unique_ptr<RawCopyProfReader>>
RawCopyProfReader::create(std::unique_ptr<MemoryBuffer> ProfileBuffer,
                          ArrayRef<uint8_t> BuildId,
                          const symbolize::SymbolizableModule &Symbolizer) {
  assert(ProfileBuffer && "ProfileBuffer must not be null");
  const std::string ProfileName = ProfileBuffer->getBufferIdentifier().str();

  auto RawOr = readRawProfile(*ProfileBuffer);
  if (!RawOr)
    return createFileError(ProfileName, RawOr.takeError());
  ProfileBuffer.reset();

  auto MatchedSegmentsOr = matchSegments(BuildId, RawOr->SegmentInfo);
  if (!MatchedSegmentsOr)
    return MatchedSegmentsOr.takeError();

  std::unique_ptr<RawCopyProfReader> Reader(new RawCopyProfReader());
  if (Error E =
          symbolizeProfile(*RawOr, *MatchedSegmentsOr, Symbolizer,
                           Reader->SymbolizedStacks, Reader->SymbolizedReports))
    return createFileError(ProfileName, std::move(E));

  return std::move(Reader);
}

void RawCopyProfReader::printYAML(raw_ostream &OS, bool Demangle) const {
  // Populate the demangle cache upfront so StringRefs into its std::string
  // values cannot be invalidated by rehashing during YAML emission.
  DemangleCache DemangledNames;
  if (Demangle) {
    for (const std::vector<Frame> &Stack : SymbolizedStacks) {
      for (const Frame &F : Stack) {
        if (auto [It, Inserted] = DemangledNames.try_emplace(F.SymbolName);
            Inserted)
          It->second = demangle(F.SymbolName);
      }
    }
  }

  const DemangleCache *CachePtr = Demangle ? &DemangledNames : nullptr;
  YAMLProfile Profile;
  Profile.CopyProfProfile.Reports.reserve(SymbolizedReports.size());
  for (const SymbolizedReport &R : SymbolizedReports)
    Profile.CopyProfProfile.Reports.push_back({&R, CachePtr});
  yaml::Output Yout(OS);
  Yout << Profile;
}

} // namespace llvm::copyprof
