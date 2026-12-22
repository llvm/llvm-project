//===- CopyProfTest.cpp ---------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ProfileData/CopyProfReader.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/DebugInfo/DIContext.h"
#include "llvm/DebugInfo/Symbolize/SymbolizableModule.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/ProfileData/CopyProfData.inc"
#include "llvm/Support/Endian.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Testing/Support/Error.h"
#include "llvm/Testing/Support/SupportHelpers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

using namespace llvm;
using namespace llvm::copyprof;

namespace {

using llvm::object::SectionedAddress;
using llvm::symbolize::SymbolizableModule;
using ::testing::_;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::HasSubstr;
using ::testing::Property;
using ::testing::Return;
using ::testing::StrictMock;

constexpr uint8_t TestBuildId[] = {0x01, 0x02, 0x03, 0x04,
                                   0x05, 0x06, 0x07, 0x08};
constexpr uint8_t ForeignBuildId[] = {0xaa, 0xbb, 0xcc, 0xdd};
constexpr uint64_t U64Max = std::numeric_limits<uint64_t>::max();
constexpr uint64_t HeaderSize = sizeof(Header);
constexpr uint64_t ReportSize = sizeof(Report);
constexpr uint64_t SegmentSize = sizeof(SegmentEntry);

class MockSymbolizer : public SymbolizableModule {
public:
  MOCK_METHOD(DIInliningInfo, symbolizeInlinedCode,
              (SectionedAddress, DILineInfoSpecifier, bool), (const, override));

  DILineInfo symbolizeCode(SectionedAddress, DILineInfoSpecifier,
                           bool) const override {
    llvm_unreachable("unused");
  }
  DIGlobal symbolizeData(SectionedAddress) const override {
    llvm_unreachable("unused");
  }
  std::vector<DILocal> symbolizeFrame(SectionedAddress) const override {
    llvm_unreachable("unused");
  }
  std::vector<SectionedAddress> findSymbol(StringRef, uint64_t) const override {
    llvm_unreachable("unused");
  }
  bool isWin32Module() const override { llvm_unreachable("unused"); }
  uint64_t getModulePreferredBase() const override {
    llvm_unreachable("unused");
  }
};

struct MockFrame {
  StringRef FunctionName;
  StringRef FileName;
  uint32_t Line;
  uint32_t Column;
};

DIInliningInfo makeInliningInfo(std::initializer_list<MockFrame> Frames) {
  DIInliningInfo Result;
  for (const MockFrame &MF : Frames) {
    DILineInfo Info;
    Info.FunctionName = MF.FunctionName.str();
    Info.FileName = MF.FileName.str();
    Info.Line = MF.Line;
    Info.Column = MF.Column;
    Result.addFrame(Info);
  }
  return Result;
}

MATCHER_P5(FrameIs, SymbolName, FileName, Line, Column, IsInline, "") {
  if (arg.SymbolName == SymbolName && arg.FileName == FileName &&
      arg.Line == Line && arg.Column == Column && arg.IsInlineFrame == IsInline)
    return true;
  *result_listener << "got {" << arg.SymbolName << ", " << arg.FileName << ":"
                   << arg.Line << ":" << arg.Column
                   << ", inline=" << arg.IsInlineFrame << "}";
  return false;
}

auto failedOnProfile(StringRef MsgSubstr) {
  return Failed<FileError>(
      AllOf(Property(&FileError::getFileName, Eq("test.profraw")),
            Property(&FileError::messageWithoutFileInfo,
                     HasSubstr(MsgSubstr.str()))));
}

void appendU64(std::string &Out, uint64_t Val) {
  char Buf[sizeof(uint64_t)];
  support::endian::write64le(Buf, Val);
  Out.append(Buf, sizeof(Buf));
}

std::string packHeader(uint64_t TotalSize, uint64_t ReportOffset,
                       uint64_t NumReports, uint64_t SegmentOffset,
                       uint64_t NumSegments, uint64_t StackOffset,
                       uint64_t NumStacks, uint64_t Magic = RawMagic64,
                       uint64_t Version = RawVersion) {
  std::string Out;
  Out.reserve(HeaderSize);
  appendU64(Out, Magic);
  appendU64(Out, Version);
  appendU64(Out, TotalSize);
  appendU64(Out, ReportOffset);
  appendU64(Out, NumReports);
  appendU64(Out, SegmentOffset);
  appendU64(Out, NumSegments);
  appendU64(Out, StackOffset);
  appendU64(Out, NumStacks);
  return Out;
}

struct SegmentSpec {
  uint64_t Start;
  uint64_t End;
  uint64_t Offset;
  ArrayRef<uint8_t> BuildId;
  std::optional<uint64_t> BuildIdSizeOverride = std::nullopt;
};

struct StackSpec {
  uint64_t Id;
  std::vector<uint64_t> PCs;
};

std::string packReport(uint64_t StackTraceId, uint64_t CopyNumBytes) {
  std::string Out;
  appendU64(Out, StackTraceId);
  appendU64(Out, CopyNumBytes);
  return Out;
}

std::string packSegment(const SegmentSpec &S) {
  std::string Out;
  Out.reserve(SegmentSize);
  appendU64(Out, S.Start);
  appendU64(Out, S.End);
  appendU64(Out, S.Offset);
  appendU64(Out, S.BuildIdSizeOverride.value_or(S.BuildId.size()));
  const size_t CopyLen = std::min<size_t>(S.BuildId.size(), BuildIdMaxSize);
  if (CopyLen > 0)
    Out.append(reinterpret_cast<const char *>(S.BuildId.data()), CopyLen);
  Out.append(BuildIdMaxSize - CopyLen, '\0');
  return Out;
}

std::string packStack(const StackSpec &S) {
  std::string Out;
  appendU64(Out, S.Id);
  appendU64(Out, S.PCs.size());
  for (uint64_t PC : S.PCs)
    appendU64(Out, PC);
  return Out;
}

std::string makeProfile(ArrayRef<Report> Reports,
                        ArrayRef<SegmentSpec> Segments,
                        ArrayRef<StackSpec> Stacks) {
  std::string RepBytes, SegBytes, StkBytes;
  for (const Report &R : Reports)
    RepBytes += packReport(R.StackTraceId, R.CopyNumBytes);
  for (const SegmentSpec &S : Segments)
    SegBytes += packSegment(S);
  for (const StackSpec &S : Stacks)
    StkBytes += packStack(S);

  const uint64_t RepOff = HeaderSize;
  const uint64_t SegOff = RepOff + RepBytes.size();
  const uint64_t StkOff = SegOff + SegBytes.size();
  const uint64_t Total = StkOff + StkBytes.size();
  return packHeader(Total, RepOff, Reports.size(), SegOff, Segments.size(),
                    StkOff, Stacks.size()) +
         RepBytes + SegBytes + StkBytes;
}

Expected<std::unique_ptr<RawCopyProfReader>>
createFromBytes(StringRef Bytes, StringRef BinaryPath = "does-not-exist.bin") {
  return RawCopyProfReader::create(
      MemoryBuffer::getMemBuffer(Bytes, "test.profraw",
                                 /*RequiresNullTerminator=*/false),
      BinaryPath);
}

Expected<std::unique_ptr<RawCopyProfReader>>
createWithSymbolizer(StringRef Bytes, ArrayRef<uint8_t> BuildId,
                     const SymbolizableModule &Symbolizer) {
  return RawCopyProfReader::create(
      MemoryBuffer::getMemBuffer(Bytes, "test.profraw",
                                 /*RequiresNullTerminator=*/false),
      BuildId, Symbolizer);
}

TEST(CopyProfTest, RejectsInvalidHeaderBeforeOpeningBinary) {
  unittest::TempDir Dir("copyprof-hdr", /*Unique=*/true);
  SmallString<128> MissingBin = Dir.path("must-not-open.bin");

  EXPECT_THAT_EXPECTED(createFromBytes("", MissingBin),
                       failedOnProfile("truncated"));
  EXPECT_THAT_EXPECTED(
      createFromBytes(std::string(HeaderSize - 1, '\0'), MissingBin),
      failedOnProfile("truncated"));
  EXPECT_THAT_EXPECTED(
      createFromBytes(packHeader(HeaderSize, HeaderSize, 0, HeaderSize, 0,
                                 HeaderSize, 0, /*Magic=*/0),
                      MissingBin),
      failedOnProfile("magic"));
  EXPECT_THAT_EXPECTED(
      createFromBytes(packHeader(HeaderSize, HeaderSize, 0, HeaderSize, 0,
                                 HeaderSize, 0, RawMagic64, /*Version=*/0),
                      MissingBin),
      failedOnProfile("version"));
  EXPECT_THAT_EXPECTED(
      createFromBytes(packHeader(HeaderSize, HeaderSize, 0, HeaderSize, 0,
                                 HeaderSize, 0, RawMagic64, RawVersion + 1),
                      MissingBin),
      failedOnProfile("version"));
  EXPECT_THAT_EXPECTED(createFromBytes(packHeader(HeaderSize - 1, HeaderSize, 0,
                                                  HeaderSize, 0, HeaderSize, 0),
                                       MissingBin),
                       failedOnProfile("size mismatch"));
  EXPECT_THAT_EXPECTED(createFromBytes(packHeader(HeaderSize + 8, HeaderSize, 0,
                                                  HeaderSize, 0, HeaderSize, 0),
                                       MissingBin),
                       failedOnProfile("size mismatch"));
}

TEST(CopyProfTest, RejectsOutOfBoundsAndTruncatedSections) {
  EXPECT_THAT_EXPECTED(
      createFromBytes(packHeader(HeaderSize, HeaderSize - 1, 0, HeaderSize, 0,
                                 HeaderSize, 0)),
      failedOnProfile("out of bounds"));
  EXPECT_THAT_EXPECTED(createFromBytes(packHeader(HeaderSize, HeaderSize, 0, 0,
                                                  0, HeaderSize, 0)),
                       failedOnProfile("out of bounds"));
  EXPECT_THAT_EXPECTED(
      createFromBytes(packHeader(HeaderSize, HeaderSize, 0, HeaderSize, 0,
                                 HeaderSize - sizeof(uint64_t), 0)),
      failedOnProfile("out of bounds"));
  EXPECT_THAT_EXPECTED(
      createFromBytes(packHeader(HeaderSize, HeaderSize + 1, 0, HeaderSize, 0,
                                 HeaderSize, 0)),
      failedOnProfile("out of bounds"));

  // Overflow-sized counts.
  EXPECT_THAT_EXPECTED(
      createFromBytes(packHeader(HeaderSize, HeaderSize, U64Max, HeaderSize, 0,
                                 HeaderSize, 0)),
      failedOnProfile("report"));
  EXPECT_THAT_EXPECTED(
      createFromBytes(packHeader(HeaderSize, HeaderSize, 0, HeaderSize, U64Max,
                                 HeaderSize, 0)),
      failedOnProfile("segment"));

  // Truncated stack header and overflow-sized frame count.
  EXPECT_THAT_EXPECTED(
      createFromBytes(packHeader(HeaderSize + sizeof(uint64_t), HeaderSize, 0,
                                 HeaderSize, 0, HeaderSize, 1) +
                      std::string(sizeof(uint64_t), '\0')),
      failedOnProfile("stack trace header"));
  std::string BadStackHdr;
  appendU64(BadStackHdr, 1);
  appendU64(BadStackHdr, U64Max);
  EXPECT_THAT_EXPECTED(
      createFromBytes(packHeader(HeaderSize + BadStackHdr.size(), HeaderSize, 0,
                                 HeaderSize, 0, HeaderSize, 1) +
                      BadStackHdr),
      failedOnProfile("stack trace frames"));
}

TEST(CopyProfTest, RejectsOverlappingSectionsGapsAndTrailingBytes) {
  const std::string Seg = packSegment({0x1000, 0x2000, 0, TestBuildId});
  const std::string Stk = packStack({1, {0x1000}});
  constexpr uint64_t SegEnd = HeaderSize + SegmentSize;

  // Report and segment sections overlap.
  constexpr uint64_t OverlapSegOff = HeaderSize + ReportSize / 2;
  constexpr uint64_t OverlapTotal = OverlapSegOff + SegmentSize;
  EXPECT_THAT_EXPECTED(
      createFromBytes(packHeader(OverlapTotal, HeaderSize, 1, OverlapSegOff, 1,
                                 OverlapTotal, 0) +
                      std::string(OverlapTotal - HeaderSize, '\0')),
      failedOnProfile("overlapping"));

  // Non-empty stack starts inside the segment section.
  EXPECT_THAT_EXPECTED(
      createFromBytes(
          packHeader(SegEnd, HeaderSize, 0, HeaderSize, 1, HeaderSize + 8, 1) +
          Seg),
      failedOnProfile("overlapping"));

  // Stack starts before the report section and overruns into it.
  const std::string TwoPCStack = packStack({1, {0x1000, 0x2000}});
  const uint64_t TwoPCEnd = HeaderSize + TwoPCStack.size();
  EXPECT_THAT_EXPECTED(
      createFromBytes(packHeader(TwoPCEnd, TwoPCEnd - ReportSize, 1, TwoPCEnd,
                                 0, HeaderSize, 1) +
                      TwoPCStack),
      failedOnProfile("overlapping"));

  // Empty section placed strictly inside a non-empty section.
  EXPECT_THAT_EXPECTED(createFromBytes(packHeader(SegEnd, HeaderSize + 8, 0,
                                                  HeaderSize, 1, SegEnd, 0) +
                                       Seg),
                       failedOnProfile("overlapping"));

  // Gap between sections.
  constexpr uint64_t Gap = 8;
  EXPECT_THAT_EXPECTED(
      createFromBytes(packHeader(SegEnd + Gap + Stk.size(), HeaderSize, 0,
                                 HeaderSize, 1, SegEnd + Gap, 1) +
                      Seg + std::string(Gap, '\0') + Stk),
      failedOnProfile("gap"));

  // Unparsed trailing bytes inside TotalSize.
  constexpr uint64_t Trailing = 4;
  EXPECT_THAT_EXPECTED(createFromBytes(packHeader(SegEnd + Trailing, HeaderSize,
                                                  0, HeaderSize, 1, SegEnd, 0) +
                                       Seg + std::string(Trailing, '\0')),
                       failedOnProfile("trailing"));
}

TEST(CopyProfTest, RejectsInvalidSegments) {
  EXPECT_THAT_EXPECTED(createFromBytes(makeProfile(
                           {}, {{0x2000, 0x2000, 0x1000, TestBuildId}}, {})),
                       failedOnProfile("address range"));
  EXPECT_THAT_EXPECTED(createFromBytes(makeProfile(
                           {}, {{0x3000, 0x2000, 0x1000, TestBuildId}}, {})),
                       failedOnProfile("address range"));
  EXPECT_THAT_EXPECTED(createFromBytes(makeProfile(
                           {}, {{0x2000, 0x3000, 0x2001, TestBuildId}}, {})),
                       failedOnProfile("offset"));
  EXPECT_THAT_EXPECTED(
      createFromBytes(makeProfile(
          {}, {{0x2000, 0x3000, 0x1000, TestBuildId, BuildIdMaxSize + 1}}, {})),
      failedOnProfile("build ID"));
}

TEST(CopyProfTest, RejectsInvalidStackIds) {
  const SegmentSpec Seg{0x1000, 0x2000, 0, TestBuildId};
  EXPECT_THAT_EXPECTED(createFromBytes(makeProfile({}, {Seg}, {{0, {0x1000}}})),
                       failedOnProfile("zero stack trace ID"));
  EXPECT_THAT_EXPECTED(
      createFromBytes(makeProfile({}, {Seg}, {{5, {0x1000}}, {5, {}}})),
      failedOnProfile("duplicate"));
  EXPECT_THAT_EXPECTED(
      createFromBytes(makeProfile({{99, 64}}, {Seg}, {{1, {0x1000}}})),
      failedOnProfile("unknown stack trace ID"));
}

TEST(CopyProfTest, EmptyProfileLayoutsAndBuildIdChecks) {
  StrictMock<MockSymbolizer> Symbolizer;

  // All three sections empty at offset sizeof(Header).
  EXPECT_THAT_EXPECTED(
      createWithSymbolizer(makeProfile({}, {}, {}), TestBuildId, Symbolizer),
      FailedWithMessage(HasSubstr("no matching executable segments")));

  const SegmentSpec Seg{0x1000, 0x1100, 0, TestBuildId};
  const std::string SegOnly = makeProfile({}, {Seg}, {});
  EXPECT_THAT_EXPECTED(createWithSymbolizer(SegOnly, {}, Symbolizer),
                       FailedWithMessage(HasSubstr("no build ID")));

  // A valid zero-report profile with a matching segment succeeds.
  auto EmptyOr = createWithSymbolizer(SegOnly, TestBuildId, Symbolizer);
  ASSERT_THAT_EXPECTED(EmptyOr, Succeeded());
  EXPECT_TRUE((*EmptyOr)->getReports().empty());

  // Reports with StackTraceId == 0 or zero-PC stacks succeed with empty
  // CallStacks.
  auto NoPCsOr =
      createWithSymbolizer(makeProfile({{0, 32}, {1, 64}}, {Seg}, {{1, {}}}),
                           TestBuildId, Symbolizer);
  ASSERT_THAT_EXPECTED(NoPCsOr, Succeeded());
  ArrayRef<RawCopyProfReader::SymbolizedReport> NoPCReports =
      (*NoPCsOr)->getReports();
  ASSERT_EQ(NoPCReports.size(), 2u);
  EXPECT_EQ(NoPCReports[0].CopyNumBytes, 32u);
  EXPECT_TRUE(NoPCReports[0].CallStack.empty());
  EXPECT_EQ(NoPCReports[1].CopyNumBytes, 64u);
  EXPECT_TRUE(NoPCReports[1].CallStack.empty());

  // When recorded PCs exist and none symbolize, return an error.
  EXPECT_THAT_EXPECTED(
      createWithSymbolizer(makeProfile({{1, 64}}, {Seg}, {{1, {0x9000}}}),
                           TestBuildId, Symbolizer),
      failedOnProfile("no entries in callstack map"));
  EXPECT_CALL(Symbolizer, symbolizeInlinedCode(SectionedAddress{0x1080}, _, _))
      .WillOnce(Return(makeInliningInfo({{DILineInfo::BadString, "", 0, 0}})));
  EXPECT_THAT_EXPECTED(
      createWithSymbolizer(makeProfile({{1, 64}}, {Seg}, {{1, {0x1080}}}),
                           TestBuildId, Symbolizer),
      failedOnProfile("no entries in callstack map"));
}

TEST(CopyProfTest, SymbolizesPIEFiltersPCsAndSharesCallStacks) {
  StrictMock<MockSymbolizer> Symbolizer;
  constexpr uint64_t Bias = 0x555555554000ULL;

  // Foreign-DSO and unbiased PCs must never reach the symbolizer (enforced by
  // StrictMock), and each in-range PC is queried only once.
  EXPECT_CALL(Symbolizer, symbolizeInlinedCode(SectionedAddress{0x1000}, _, _))
      .WillOnce(Return(makeInliningInfo({
          {"_ZN2ns6calleeEi", "test.cpp", 10, 7},
          {"_ZN2ns6callerEi", "test.cpp", 20, 5},
      })));
  EXPECT_CALL(Symbolizer, symbolizeInlinedCode(SectionedAddress{0x1010}, _, _))
      .WillOnce(Return(makeInliningInfo({
          {"_ZN2ns3barEv", "test.cpp", 30, 3},
      })));
  EXPECT_CALL(Symbolizer, symbolizeInlinedCode(SectionedAddress{0x1080}, _, _))
      .WillOnce(Return(makeInliningInfo({
          {DILineInfo::BadString, "", 0, 0},
      })));

  // Use Offset == Start (as when p_vaddr == 0) and include a foreign segment.
  const SegmentSpec MainSeg{Bias, Bias + 0x1100, Bias, TestBuildId};
  const SegmentSpec ForeignSeg{0x7fff00000000ULL, 0x7fff00010000ULL,
                               0x7fff00000000ULL, ForeignBuildId};
  const std::string Profile = makeProfile(
      {{1, 64}, {0, 77}, {2, 128}, {1, 256}}, {MainSeg, ForeignSeg},
      {
          {1, {Bias + 0x1000, 0x7fff00001234ULL, 0x1010, Bias + 0x1080}},
          {2, {Bias + 0x1010, Bias + 0x1080}},
      });

  // Pass a deliberately unaligned buffer to verify unaligned LE reads.
  const std::string Padded = "x" + Profile;
  auto ReaderOr = createWithSymbolizer(StringRef(Padded).drop_front(1),
                                       TestBuildId, Symbolizer);
  ASSERT_THAT_EXPECTED(ReaderOr, Succeeded());
  const RawCopyProfReader &Reader = **ReaderOr;

  ArrayRef<RawCopyProfReader::SymbolizedReport> Reports = Reader.getReports();
  ASSERT_EQ(Reports.size(), 4u);

  EXPECT_EQ(Reports[0].CopyNumBytes, 64u);
  EXPECT_THAT(
      Reports[0].CallStack,
      ElementsAre(FrameIs("_ZN2ns6calleeEi", "test.cpp", 10u, 7u, true),
                  FrameIs("_ZN2ns6callerEi", "test.cpp", 20u, 5u, false)));

  // StackTraceId == 0 is preserved with an empty CallStack.
  EXPECT_EQ(Reports[1].CopyNumBytes, 77u);
  EXPECT_TRUE(Reports[1].CallStack.empty());

  EXPECT_EQ(Reports[2].CopyNumBytes, 128u);
  EXPECT_THAT(Reports[2].CallStack,
              ElementsAre(FrameIs("_ZN2ns3barEv", "test.cpp", 30u, 3u, false)));

  // Reports referencing the same StackTraceId share the same Frame storage.
  EXPECT_EQ(Reports[3].CopyNumBytes, 256u);
  EXPECT_EQ(Reports[3].CallStack.data(), Reports[0].CallStack.data());
  EXPECT_EQ(Reports[3].CallStack.size(), Reports[0].CallStack.size());

  std::string Demangled;
  raw_string_ostream OS(Demangled);
  Reader.printYAML(OS, /*Demangle=*/true);
  EXPECT_THAT(Demangled, HasSubstr("ns::callee(int)"));
}

TEST(CopyProfTest, ReadsReorderedSections) {
  StrictMock<MockSymbolizer> Symbolizer;
  EXPECT_CALL(Symbolizer, symbolizeInlinedCode(SectionedAddress{0x1010}, _, _))
      .WillOnce(Return(makeInliningInfo({
          {"_ZN2ns3barEv", "test.cpp", 30, 3},
      })));

  // Store sections in non-canonical order: Stack, Segment, Report.
  const std::string Stk = packStack({7, {0x1010}});
  const std::string Seg =
      packSegment({0x1000, 0x1100, /*Offset=*/0, TestBuildId});
  const std::string Rep = packReport(7, 96);
  const uint64_t StkOff = HeaderSize;
  const uint64_t SegOff = StkOff + Stk.size();
  const uint64_t RepOff = SegOff + Seg.size();
  const uint64_t Total = RepOff + Rep.size();
  const std::string Profile =
      packHeader(Total, RepOff, 1, SegOff, 1, StkOff, 1) + Stk + Seg + Rep;

  auto ReaderOr = createWithSymbolizer(Profile, TestBuildId, Symbolizer);
  ASSERT_THAT_EXPECTED(ReaderOr, Succeeded());

  ArrayRef<RawCopyProfReader::SymbolizedReport> Reports =
      (*ReaderOr)->getReports();
  ASSERT_EQ(Reports.size(), 1u);
  EXPECT_EQ(Reports[0].CopyNumBytes, 96u);
  EXPECT_THAT(Reports[0].CallStack,
              ElementsAre(FrameIs("_ZN2ns3barEv", "test.cpp", 30u, 3u, false)));
}

TEST(CopyProfTest, ReportsMissingProfileFromCompoundTwine) {
  unittest::TempDir Dir("copyprof-file", /*Unique=*/true);
  SmallString<128> MissingProf = Dir.path("missing.profraw");
  StringRef P = MissingProf.str();
  EXPECT_THAT_EXPECTED(
      RawCopyProfReader::create(Twine(P.take_front(1)) + P.drop_front(1),
                                "unused.bin"),
      Failed<FileError>(
          AllOf(Property(&FileError::getFileName, Eq(P.str())),
                Property(&FileError::convertToErrorCode,
                         Eq(std::make_error_code(
                             std::errc::no_such_file_or_directory))))));
}

} // namespace
