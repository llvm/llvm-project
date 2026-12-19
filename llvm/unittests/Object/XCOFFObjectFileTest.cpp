//===- XCOFFObjectFileTest.cpp - Tests for XCOFFObjectFile ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Object/ELFObjectFile.h"
#include "llvm/Object/XCOFFObjectFile.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

using namespace llvm;
using namespace llvm::object;
using namespace llvm::XCOFF;

TEST(XCOFFObjectFileTest, XCOFFObjectType) {
  // Create an arbitrary object of a non-XCOFF type and test that
  // dyn_cast<XCOFFObjectFile> returns null for it.
  char Buf[sizeof(ELF64LE::Ehdr)] = {};
  memcpy(Buf, "\177ELF", 4);

  auto *EHdr = reinterpret_cast<ELF64LE::Ehdr *>(Buf);
  EHdr->e_ident[llvm::ELF::EI_CLASS] = llvm::ELF::ELFCLASS64;
  EHdr->e_ident[llvm::ELF::EI_DATA] = llvm::ELF::ELFDATA2LSB;

  MemoryBufferRef Source(StringRef(Buf, sizeof(Buf)), "non-XCOFF");
  Expected<std::unique_ptr<ObjectFile>> ObjOrErr =
      ObjectFile::createObjectFile(Source);
  ASSERT_THAT_EXPECTED(ObjOrErr, Succeeded());

  EXPECT_TRUE(dyn_cast<XCOFFObjectFile>((*ObjOrErr).get()) == nullptr);
}

TEST(XCOFFObjectFileTest, doesXCOFFTracebackTableBegin) {
  EXPECT_TRUE(doesXCOFFTracebackTableBegin({0, 0, 0, 0}));
  EXPECT_TRUE(doesXCOFFTracebackTableBegin({0, 0, 0, 0, 1}));
  EXPECT_FALSE(doesXCOFFTracebackTableBegin({0, 0, 0, 1}));
  EXPECT_FALSE(doesXCOFFTracebackTableBegin({0, 0, 0}));
}

TEST(XCOFFObjectFileTest, XCOFFTracebackTableAPIGeneral) {
  uint8_t V[] = {0x00, 0x00, 0x22, 0x40, 0x80, 0x00, 0x01, 0x05, 0x58, 0x00,
                 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x07, 0x61, 0x64,
                 0x64, 0x5f, 0x61, 0x6c, 0x6c, 0x00, 0x00, 0x00};
  uint64_t Size = sizeof(V);
  Expected<XCOFFTracebackTable> TTOrErr = XCOFFTracebackTable::create(V, Size);
  ASSERT_THAT_EXPECTED(TTOrErr, Succeeded());
  XCOFFTracebackTable TT = *TTOrErr;

  EXPECT_EQ(TT.getVersion(), 0);

  EXPECT_EQ(TT.getLanguageID(), 0);

  EXPECT_FALSE(TT.isGlobalLinkage());
  EXPECT_FALSE(TT.isOutOfLineEpilogOrPrologue());
  EXPECT_TRUE(TT.hasTraceBackTableOffset());
  EXPECT_FALSE(TT.isInternalProcedure());
  EXPECT_FALSE(TT.hasControlledStorage());
  EXPECT_FALSE(TT.isTOCless());
  EXPECT_TRUE(TT.isFloatingPointPresent());
  EXPECT_FALSE(TT.isFloatingPointOperationLogOrAbortEnabled());

  EXPECT_FALSE(TT.isInterruptHandler());
  EXPECT_TRUE(TT.isFuncNamePresent());
  EXPECT_FALSE(TT.isAllocaUsed());
  EXPECT_EQ(TT.getOnConditionDirective(), 0);
  EXPECT_FALSE(TT.isCRSaved());
  EXPECT_FALSE(TT.isLRSaved());

  EXPECT_TRUE(TT.isBackChainStored());
  EXPECT_FALSE(TT.isFixup());
  EXPECT_EQ(TT.getNumOfFPRsSaved(), 0);

  EXPECT_FALSE(TT.hasExtensionTable());
  EXPECT_FALSE(TT.hasVectorInfo());
  EXPECT_EQ(TT.getNumOfGPRsSaved(), 0);

  EXPECT_EQ(TT.getNumberOfFixedParms(), 1);

  EXPECT_EQ(TT.getNumberOfFPParms(), 2);
  EXPECT_TRUE(TT.hasParmsOnStack());

  ASSERT_TRUE(TT.getParmsType());
  EXPECT_EQ(*TT.getParmsType(), "i, f, d");

  ASSERT_TRUE(TT.getTraceBackTableOffset());
  EXPECT_EQ(*TT.getTraceBackTableOffset(), 64u);

  EXPECT_FALSE(TT.getHandlerMask());

  ASSERT_TRUE(TT.getFunctionName());
  EXPECT_EQ(*TT.getFunctionName(), "add_all");
  EXPECT_EQ(TT.getFunctionName()->size(), 7u);

  EXPECT_FALSE(TT.getAllocaRegister());
  EXPECT_EQ(Size, 25u);
}

TEST(XCOFFObjectFileTest, XCOFFTracebackTableAPIParmsType) {
  uint8_t V[] = {0x01, 0x02, 0xA2, 0x40, 0x80, 0x00, 0x02, 0x07, 0x2B, 0x00,
                 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x07, 0x61, 0x64,
                 0x64, 0x5f, 0x61, 0x6c, 0x6c, 0x00, 0x00, 0x00};
  uint64_t Size = sizeof(V);
  Expected<XCOFFTracebackTable> TTOrErr = XCOFFTracebackTable::create(V, Size);

  ASSERT_THAT_EXPECTED(TTOrErr, Succeeded());
  XCOFFTracebackTable TT = *TTOrErr;
  EXPECT_EQ(TT.getVersion(), 1);
  EXPECT_EQ(TT.getLanguageID(), 2);

  EXPECT_TRUE(TT.isGlobalLinkage());
  EXPECT_EQ(TT.getNumberOfFixedParms(), 2);

  EXPECT_EQ(TT.getNumberOfFPParms(), 3);

  ASSERT_TRUE(TT.getParmsType());
  EXPECT_EQ(*TT.getParmsType(), "i, i, f, f, d");

  V[8] = 0xAC;
  Size = sizeof(V);
  Expected<XCOFFTracebackTable> TTOrErr1 = XCOFFTracebackTable::create(V, Size);
  ASSERT_THAT_EXPECTED(TTOrErr1, Succeeded());
  XCOFFTracebackTable TT1 = *TTOrErr1;
  ASSERT_TRUE(TT1.getParmsType());
  EXPECT_EQ(*TT1.getParmsType(), "f, f, d, i, i");

  V[8] = 0xD4;
  Size = sizeof(V);
  Expected<XCOFFTracebackTable> TTOrErr2 = XCOFFTracebackTable::create(V, Size);
  ASSERT_THAT_EXPECTED(TTOrErr2, Succeeded());
  XCOFFTracebackTable TT2 = *TTOrErr2;
  ASSERT_TRUE(TT2.getParmsType());
  EXPECT_EQ(*TT2.getParmsType(), "d, i, f, f, i");

  V[6] = 0x01;
  Size = sizeof(V);
  Expected<XCOFFTracebackTable> TTOrErr3 = XCOFFTracebackTable::create(V, Size);
  ASSERT_THAT_EXPECTED(TTOrErr3, Succeeded());
  XCOFFTracebackTable TT3 = *TTOrErr3;
  ASSERT_TRUE(TT3.getParmsType());
  EXPECT_EQ(*TT3.getParmsType(), "d, i, f, f");

  V[6] = 0x04;
  V[7] = 0x1E;
  V[8] = 0xAC;
  V[9] = 0xAA;
  V[10] = 0xAA;
  V[11] = 0xAA;
  Size = sizeof(V);
  Expected<XCOFFTracebackTable> TTOrErr4 = XCOFFTracebackTable::create(V, Size);
  ASSERT_THAT_EXPECTED(TTOrErr4, Succeeded());
  XCOFFTracebackTable TT4 = *TTOrErr4;
  ASSERT_TRUE(TT4.getParmsType());
  EXPECT_EQ(*TT4.getParmsType(),
            "f, f, d, i, i, f, f, f, f, f, f, f, f, f, f, f, f, ...");
}

const uint8_t TBTableData[] = {
    0x00, 0x00, 0x2A, 0x60, 0x80, 0xc0, 0x03, 0x05, 0x48, 0xc4,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x02,
    0x05, 0x05, 0x00, 0x00, 0x06, 0x06, 0x00, 0x00, 0x00, 0x07,
    0x61, 0x64, 0x64, 0x5f, 0x61, 0x6c, 0x6c, 0x1f, 0x02, 0x05,
    0xf0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00};

TEST(XCOFFObjectFileTest, XCOFFTracebackTableAPIControlledStorageInfoDisp) {
  uint64_t Size = sizeof(TBTableData);
  Expected<XCOFFTracebackTable> TTOrErr =
      XCOFFTracebackTable::create(TBTableData, Size);
  ASSERT_THAT_EXPECTED(TTOrErr, Succeeded());
  XCOFFTracebackTable TT = *TTOrErr;
  EXPECT_TRUE(TT.hasControlledStorage());
  ASSERT_TRUE(TT.getNumOfCtlAnchors());
  EXPECT_EQ(*TT.getNumOfCtlAnchors(), 2u);

  ASSERT_TRUE(TT.getControlledStorageInfoDisp());

  SmallVector<uint32_t, 8> Disp = *TT.getControlledStorageInfoDisp();

  ASSERT_EQ(Disp.size(), 2UL);
  EXPECT_EQ(Disp[0], 0x05050000u);
  EXPECT_EQ(Disp[1], 0x06060000u);
  EXPECT_EQ(Size, 47u);
}

TEST(XCOFFObjectFileTest, XCOFFTracebackTableAPIAllocaRegister) {
  uint64_t Size = sizeof(TBTableData);
  Expected<XCOFFTracebackTable> TTOrErr =
      XCOFFTracebackTable::create(TBTableData, Size);
  ASSERT_THAT_EXPECTED(TTOrErr, Succeeded());
  XCOFFTracebackTable TT = *TTOrErr;
  ASSERT_TRUE(TT.getAllocaRegister());
  EXPECT_EQ(*TT.getAllocaRegister(), 31u);
}

TEST(XCOFFObjectFileTest, XCOFFTracebackTableAPIHasVectorInfo) {

  uint64_t Size = sizeof(TBTableData);
  Expected<XCOFFTracebackTable> TTOrErr =
      XCOFFTracebackTable::create(TBTableData, Size);
  ASSERT_THAT_EXPECTED(TTOrErr, Succeeded());
  XCOFFTracebackTable TT = *TTOrErr;

  EXPECT_EQ(TT.getNumberOfFixedParms(), 3);
  EXPECT_EQ(TT.getNumberOfFPParms(), 2);
  EXPECT_TRUE(TT.hasVectorInfo());
  EXPECT_TRUE(TT.hasExtensionTable());

  ASSERT_TRUE(TT.getParmsType());
  EXPECT_EQ(*TT.getParmsType(), "v, i, f, i, d, i, v");

  ASSERT_TRUE(TT.getVectorExt());
  TBVectorExt VecExt = *TT.getVectorExt();

  EXPECT_EQ(VecExt.getNumberOfVRSaved(), 0);
  EXPECT_TRUE(VecExt.isVRSavedOnStack());
  EXPECT_FALSE(VecExt.hasVarArgs());

  EXPECT_EQ(VecExt.getNumberOfVectorParms(), 2u);
  EXPECT_TRUE(VecExt.hasVMXInstruction());

  EXPECT_EQ(VecExt.getVectorParmsInfo(), "vf, vf");

  ASSERT_TRUE(TT.getExtensionTable());
  EXPECT_EQ(*TT.getExtensionTable(), ExtendedTBTableFlag::TB_SSP_CANARY);

  EXPECT_EQ(Size, 47u);
}

TEST(XCOFFObjectFileTest, XCOFFTracebackTableAPIHasVectorInfo1) {
  const uint8_t TBTableData[] = {
      0x00, 0x00, 0x2A, 0x40, 0x80, 0xc0, 0x03, 0x05, 0x48, 0xc5,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x02,
      0x05, 0x05, 0x00, 0x00, 0x06, 0x06, 0x00, 0x00, 0x00, 0x07,
      0x61, 0x64, 0x64, 0x5f, 0x61, 0x6c, 0x6c, 0x11, 0x07, 0x90,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00};
  uint64_t Size = sizeof(TBTableData);
  Expected<XCOFFTracebackTable> TTOrErr =
      XCOFFTracebackTable::create(TBTableData, Size);
  ASSERT_THAT_EXPECTED(TTOrErr, Succeeded());
  XCOFFTracebackTable TT = *TTOrErr;

  ASSERT_TRUE(TT.getParmsType());
  EXPECT_EQ(*TT.getParmsType(), "v, i, f, i, d, i, v, v");

  ASSERT_TRUE(TT.getVectorExt());
  TBVectorExt VecExt = *TT.getVectorExt();

  EXPECT_EQ(VecExt.getNumberOfVRSaved(), 4);
  EXPECT_FALSE(VecExt.isVRSavedOnStack());
  EXPECT_TRUE(VecExt.hasVarArgs());

  EXPECT_EQ(VecExt.getNumberOfVectorParms(), 3u);
  EXPECT_TRUE(VecExt.hasVMXInstruction());

  EXPECT_EQ(VecExt.getVectorParmsInfo(), "vi, vs, vc");

  ASSERT_TRUE(TT.getExtensionTable());
  EXPECT_EQ(*TT.getExtensionTable(), ExtendedTBTableFlag::TB_SSP_CANARY);

  EXPECT_EQ(Size, 46u);
}

TEST(XCOFFObjectFileTest, XCOFFTracebackTableTruncatedAtMandatory) {
  uint64_t Size = 6;
  Expected<XCOFFTracebackTable> TTOrErr =
      XCOFFTracebackTable::create(TBTableData, Size);
  EXPECT_THAT_ERROR(
      TTOrErr.takeError(),
      FailedWithMessage(
          "unexpected end of data at offset 0x6 while reading [0x0, 0x8)"));
  EXPECT_EQ(Size, 0u);
}

TEST(XCOFFObjectFileTest, XCOFFTracebackTableTruncatedAtParmsType) {
  uint64_t Size = 9;
  Expected<XCOFFTracebackTable> TTOrErr =
      XCOFFTracebackTable::create(TBTableData, Size);
  EXPECT_THAT_ERROR(
      TTOrErr.takeError(),
      FailedWithMessage(
          "unexpected end of data at offset 0x9 while reading [0x8, 0xc)"));
  EXPECT_EQ(Size, 8u);
}

TEST(XCOFFObjectFileTest, XCOFFTracebackTableTruncatedAtTBOffset) {
  uint64_t Size = 14;
  Expected<XCOFFTracebackTable> TTOrErr =
      XCOFFTracebackTable::create(TBTableData, Size);
  EXPECT_THAT_ERROR(
      TTOrErr.takeError(),
      FailedWithMessage(
          "unexpected end of data at offset 0xe while reading [0xc, 0x10)"));
  EXPECT_EQ(Size, 12u);
}

TEST(XCOFFObjectFileTest, XCOFFTracebackTableTruncatedAtHandlerMask) {
  uint8_t V[] = {0x00, 0x00, 0x22, 0xC0, 0x80, 0x00, 0x01, 0x05, 0x58,
                 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x07};
  uint64_t Size = sizeof(V);
  Expected<XCOFFTracebackTable> TTOrErr = XCOFFTracebackTable::create(V, Size);
  EXPECT_THAT_ERROR(
      TTOrErr.takeError(),
      FailedWithMessage(
          "unexpected end of data at offset 0x12 while reading [0x10, 0x14)"));
  EXPECT_EQ(Size, 16u);
}

TEST(XCOFFObjectFileTest, XCOFFTracebackTableTruncatedAtNumOfCtlAnchors) {
  uint64_t Size = 19;
  Expected<XCOFFTracebackTable> TTOrErr =
      XCOFFTracebackTable::create(TBTableData, Size);
  EXPECT_THAT_ERROR(
      TTOrErr.takeError(),
      FailedWithMessage(
          "unexpected end of data at offset 0x13 while reading [0x10, 0x14)"));
  EXPECT_EQ(Size, 16u);
}

TEST(XCOFFObjectFileTest,
     XCOFFTracebackTableTruncatedAtControlledStorageInfoDisp) {
  uint64_t Size = 21;
  Expected<XCOFFTracebackTable> TTOrErr =
      XCOFFTracebackTable::create(TBTableData, Size);
  EXPECT_THAT_ERROR(
      TTOrErr.takeError(),
      FailedWithMessage(
          "unexpected end of data at offset 0x15 while reading [0x14, 0x18)"));
  EXPECT_EQ(Size, 20u);
}

TEST(XCOFFObjectFileTest, XCOFFTracebackTableTruncatedAtNameLen) {
  uint64_t Size = 29;
  Expected<XCOFFTracebackTable> TTOrErr =
      XCOFFTracebackTable::create(TBTableData, Size);
  EXPECT_THAT_ERROR(
      TTOrErr.takeError(),
      FailedWithMessage(
          "unexpected end of data at offset 0x1d while reading [0x1c, 0x1e)"));
  EXPECT_EQ(Size, 28u);
}

TEST(XCOFFObjectFileTest, XCOFFTracebackTableTruncatedAtFunctionName) {
  uint64_t Size = 36;
  Expected<XCOFFTracebackTable> TTOrErr =
      XCOFFTracebackTable::create(TBTableData, Size);
  EXPECT_THAT_ERROR(
      TTOrErr.takeError(),
      FailedWithMessage(
          "unexpected end of data at offset 0x24 while reading [0x1e, 0x25)"));
  EXPECT_EQ(Size, 30u);
}

TEST(XCOFFObjectFileTest, XCOFFTracebackTableTruncatedAtAllocaUsed) {
  uint64_t Size = 37;
  Expected<XCOFFTracebackTable> TTOrErr =
      XCOFFTracebackTable::create(TBTableData, Size);
  EXPECT_THAT_ERROR(
      TTOrErr.takeError(),
      FailedWithMessage(
          "unexpected end of data at offset 0x25 while reading [0x25, 0x26)"));
  EXPECT_EQ(Size, 37u);
}

TEST(XCOFFObjectFileTest, XCOFFTracebackTableTruncatedAtVectorInfoData) {
  uint64_t Size = 39;
  Expected<XCOFFTracebackTable> TTOrErr =
      XCOFFTracebackTable::create(TBTableData, Size);

  EXPECT_THAT_ERROR(
      TTOrErr.takeError(),
      FailedWithMessage(
          "unexpected end of data at offset 0x27 while reading [0x26, 0x2c)"));
  EXPECT_EQ(Size, 38u);
}

TEST(XCOFFObjectFileTest, XCOFFTracebackTableTruncatedAtVectorInfoParmsInfo) {
  uint64_t Size = 43;
  Expected<XCOFFTracebackTable> TTOrErr =
      XCOFFTracebackTable::create(TBTableData, Size);

  EXPECT_THAT_ERROR(
      TTOrErr.takeError(),
      FailedWithMessage(
          "unexpected end of data at offset 0x2b while reading [0x26, 0x2c)"));
  EXPECT_EQ(Size, 38u);
}

TEST(XCOFFObjectFileTest, XCOFFTracebackTableTruncatedAtExtLongTBTable) {
  uint64_t Size = 46;
  Expected<XCOFFTracebackTable> TTOrErr =
      XCOFFTracebackTable::create(TBTableData, Size);

  EXPECT_THAT_ERROR(
      TTOrErr.takeError(),
      FailedWithMessage(
          "unexpected end of data at offset 0x2e while reading [0x2e, 0x2f)"));
  EXPECT_EQ(Size, 46u);
}

TEST(XCOFFObjectFileTest, XCOFFGetCsectAuxRef32) {
  uint8_t XCOFF32Binary[] = {
      // File header.
      0x01, 0xdf, 0x00, 0x01, 0x5f, 0x58, 0xf8, 0x95, 0x00, 0x00, 0x00, 0x3c,
      0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00,

      // Section header for empty .data section.
      0x2e, 0x64, 0x61, 0x74, 0x61, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x40,

      // Start of symbol table.
      // C_File symbol.
      0x2e, 0x66, 0x69, 0x6c, 0x65, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0xff, 0xfe, 0x00, 0x03, 0x67, 0x01,
      // File Auxiliary Entry.
      0x61, 0x2e, 0x63, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00,

      // Csect symbol.
      0x2e, 0x64, 0x61, 0x74, 0x61, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x01, 0x00, 0x00, 0x6b, 0x01,
      // Csect auxiliary entry.
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x21, 0x05,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00};

  ArrayRef<uint8_t> XCOFF32Ref(XCOFF32Binary, sizeof(XCOFF32Binary));
  Expected<std::unique_ptr<ObjectFile>> XCOFFObjOrErr =
      object::ObjectFile::createObjectFile(
          MemoryBufferRef(toStringRef(XCOFF32Ref), "dummyXCOFF"),
          file_magic::xcoff_object_32);
  ASSERT_THAT_EXPECTED(XCOFFObjOrErr, Succeeded());

  const XCOFFObjectFile &File = *cast<XCOFFObjectFile>((*XCOFFObjOrErr).get());
  DataRefImpl Ref;
  Ref.p = File.getSymbolEntryAddressByIndex(2);
  XCOFFSymbolRef SymRef = File.toSymbolRef(Ref);
  Expected<XCOFFCsectAuxRef> CsectRefOrErr = SymRef.getXCOFFCsectAuxRef();
  ASSERT_THAT_EXPECTED(CsectRefOrErr, Succeeded());

  // Set csect symbol's auxiliary entry count to 0.
  XCOFF32Binary[113] = 0;
  Expected<XCOFFCsectAuxRef> ExpectErr = SymRef.getXCOFFCsectAuxRef();
  EXPECT_THAT_ERROR(
      ExpectErr.takeError(),
      FailedWithMessage(
          "csect symbol \".data\" with index 2 contains no auxiliary entry"));
}

TEST(XCOFFObjectFileTest, XCOFFGetCsectAuxRef64) {
  uint8_t XCOFF64Binary[] = {
      // File header.
      0x01, 0xf7, 0x00, 0x01, 0x5f, 0x59, 0x25, 0xeb, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x60, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04,

      // Section header for empty .data section.
      0x2e, 0x64, 0x61, 0x74, 0x61, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x00,

      // Start of symbol table.
      // C_File symbol.
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04,
      0xff, 0xfe, 0x00, 0x02, 0x67, 0x01,
      // File Auxiliary Entry.
      0x61, 0x2e, 0x63, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0xfc,

      // Csect symbol.
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0a,
      0x00, 0x01, 0x00, 0x00, 0x6b, 0x01,
      // Csect auxiliary entry.
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x21, 0x05,
      0x00, 0x00, 0x00, 0x00, 0x00, 0xfb,

      // String table.
      0x00, 0x00, 0x00, 0x10, 0x2e, 0x66, 0x69, 0x6c, 0x65, 0x00, 0x2e, 0x64,
      0x61, 0x74, 0x61, 0x00};

  ArrayRef<uint8_t> XCOFF64Ref(XCOFF64Binary, sizeof(XCOFF64Binary));
  Expected<std::unique_ptr<ObjectFile>> XCOFFObjOrErr =
      object::ObjectFile::createObjectFile(
          MemoryBufferRef(toStringRef(XCOFF64Ref), "dummyXCOFF"),
          file_magic::xcoff_object_64);
  ASSERT_THAT_EXPECTED(XCOFFObjOrErr, Succeeded());

  const XCOFFObjectFile &File = *cast<XCOFFObjectFile>((*XCOFFObjOrErr).get());
  DataRefImpl Ref;
  Ref.p = File.getSymbolEntryAddressByIndex(2);
  XCOFFSymbolRef SymRef = File.toSymbolRef(Ref);
  Expected<XCOFFCsectAuxRef> CsectRefOrErr = SymRef.getXCOFFCsectAuxRef();
  ASSERT_THAT_EXPECTED(CsectRefOrErr, Succeeded());

  // Inject incorrect auxiliary type value.
  XCOFF64Binary[167] = static_cast<uint8_t>(XCOFF::AUX_SYM);
  Expected<XCOFFCsectAuxRef> NotFoundErr = SymRef.getXCOFFCsectAuxRef();
  EXPECT_THAT_ERROR(
      NotFoundErr.takeError(),
      FailedWithMessage("a csect auxiliary entry has not been found for symbol "
                        "\".data\" with index 2"));

  // Set csect symbol's auxiliary entry count to 0.
  XCOFF64Binary[149] = 0;
  Expected<XCOFFCsectAuxRef> ExpectErr = SymRef.getXCOFFCsectAuxRef();
  EXPECT_THAT_ERROR(
      ExpectErr.takeError(),
      FailedWithMessage(
          "csect symbol \".data\" with index 2 contains no auxiliary entry"));
}

TEST(XCOFFObjectFileTest, XCOFFTracebackTableErrorAtParameterType) {
  const uint8_t TBTableData[] = {0x00, 0x00, 0x22, 0x40, 0x80, 0x00, 0x01,
                                 0x05, 0x58, 0x00, 0x10, 0x00, 0x00, 0x00,
                                 0x00, 0x40, 0x00, 0x07, 0x61, 0x64, 0x64,
                                 0x5f, 0x61, 0x6c, 0x6c, 0x00, 0x00, 0x00};
  uint64_t Size = 28;
  Expected<XCOFFTracebackTable> TTOrErr =
      XCOFFTracebackTable::create(TBTableData, Size);

  EXPECT_THAT_ERROR(
      TTOrErr.takeError(),
      FailedWithMessage("ParmsType encodes can not map to ParmsNum parameters "
                        "in parseParmsType."));
}

TEST(XCOFFObjectFileTest, XCOFFTracebackTableErrorAtParameterTypeWithVecInfo) {
  const uint8_t TBTableData[] = {
      0x00, 0x00, 0x2A, 0x40, 0x80, 0xc0, 0x03, 0x05, 0x48, 0xc0,
      0x00, 0x10, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x02,
      0x05, 0x05, 0x00, 0x00, 0x06, 0x06, 0x00, 0x00, 0x00, 0x07,
      0x61, 0x64, 0x64, 0x5f, 0x61, 0x6c, 0x6c, 0x11, 0x07, 0x90,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00};
  uint64_t Size = 46;
  Expected<XCOFFTracebackTable> TTOrErr =
      XCOFFTracebackTable::create(TBTableData, Size);

  EXPECT_THAT_ERROR(
      TTOrErr.takeError(),
      FailedWithMessage("ParmsType encodes can not map to ParmsNum parameters "
                        "in parseParmsTypeWithVecInfo."));
}

TEST(XCOFFObjectFileTest, XCOFFTracebackTableErrorAtVecParameterType) {
  const uint8_t TBTableData[] = {
      0x00, 0x00, 0x2A, 0x40, 0x80, 0xc0, 0x03, 0x05, 0x48, 0xc0,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x02,
      0x05, 0x05, 0x00, 0x00, 0x06, 0x06, 0x00, 0x00, 0x00, 0x07,
      0x61, 0x64, 0x64, 0x5f, 0x61, 0x6c, 0x6c, 0x11, 0x07, 0x90,
      0x00, 0x00, 0x20, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00};
  uint64_t Size = 46;
  Expected<XCOFFTracebackTable> TTOrErr =
      XCOFFTracebackTable::create(TBTableData, Size);

  EXPECT_THAT_ERROR(TTOrErr.takeError(),
                    FailedWithMessage("ParmsType encodes more than ParmsNum "
                                      "parameters in parseVectorParmsType."));
}

TEST(XCOFFObjectFileTest, XCOFFTracebackTableHasVectorInfoWithoutVectorParms) {
  const uint8_t TBTableData[] = {
      // Mandatory fields (8 bytes)
      0x00, 0x00, 0x22, 0x40, // Version=0, Lang=C, +hasTBOffset, +isFP = 0x22,
                              // +isFuncNamePresent = 0x40
      0x00, 0x45, 0x07, 0x03, // +hasVectorInfo, GPRSaved=5 (0x45), FixedParms=7
                              // (0x07), FPParms=1, +hasParmsOnStack (0x03)
      // Optional fields
      0x10, 0x00, 0x00,
      0x00, // ParmsType (0x10000000: 'i', 'i', 'i', 'f', 'i', 'i', 'i', 'i')
      0x00, 0x00, 0x03, 0xd8,                   // TraceBackTableOffset = 0x3d8
      0x00, 0x07,                               // FunctionNameLen = 7
      0x73, 0x73, 0x77, 0x61, 0x70, 0x5f, 0x6b, // FunctionName = "sswap_k"
      // Vector info (6 bytes)
      0x00, 0x01, // VRSaved=0, -isVRSavedOnStack, -hasVarArgs, VectorParms=0,
                  // +hasVMXInstruction
      0x00, 0x00, 0x00, 0x00, // VecParmsInfo
      0x00, 0x00              // Padding (2 bytes)
  };
  uint64_t Size = sizeof(TBTableData);
  Expected<XCOFFTracebackTable> TTOrErr =
      XCOFFTracebackTable::create(TBTableData, Size);
  ASSERT_THAT_EXPECTED(TTOrErr, Succeeded());
  XCOFFTracebackTable TT = *TTOrErr;

  EXPECT_EQ(TT.getNumberOfFixedParms(), 7);
  EXPECT_EQ(TT.getNumberOfFPParms(), 1);
  EXPECT_TRUE(TT.hasVectorInfo());

  // Parameter types must be decoded using parseParmsType() rather than
  // parseParmsTypeWithVecInfo() since there are no vector parameters.
  ASSERT_TRUE(TT.getParmsType());
  EXPECT_EQ(*TT.getParmsType(), "i, i, i, f, i, i, i, i");

  ASSERT_TRUE(TT.getVectorExt());
  TBVectorExt VecExt = *TT.getVectorExt();
  EXPECT_EQ(VecExt.getNumberOfVectorParms(), 0u);
  EXPECT_TRUE(VecExt.hasVMXInstruction());
  EXPECT_EQ(VecExt.getNumberOfVRSaved(), 0);
}

TEST(XCOFFObjectFileTest, RejectOutOfBoundsAuxEntriesInCreate64) {
  auto MakeSingleSym64 = [](uint8_t StorageClass, uint8_t NumAux) {
    // 24-byte XCOFF64 header (f_symptr=24, f_nsyms=1) + 18-byte symbol +
    // 4-byte empty string table.
    std::vector<uint8_t> Buf = {
        0x01,         0xf7,   0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,         0x00,   0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x00,
        0x00,         0x00,   0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,         0x00,   0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        StorageClass, NumAux, 0x00, 0x00, 0x00, 0x04};
    return Buf;
  };

  // Off-by-one (NumAux=1), mid-range (NumAux=63), and max uint8_t (NumAux=255).
  for (uint8_t NumAux : {uint8_t(1), uint8_t(63), uint8_t(255)}) {
    std::vector<uint8_t> Buf = MakeSingleSym64(XCOFF::C_EXT, NumAux);
    MemoryBufferRef MBR(toStringRef(Buf), "xcoff64-oob");
    Expected<std::unique_ptr<ObjectFile>> ObjOrErr =
        ObjectFile::createObjectFile(MBR, file_magic::xcoff_object_64);
    EXPECT_THAT_ERROR(
        ObjOrErr.takeError(),
        FailedWithMessage(
            ("symbol at index 0 has " + Twine(static_cast<uint32_t>(NumAux)) +
             " auxiliary entries, which exceeds the remaining symbol table "
             "entries (0)")
                .str()));

    Expected<std::unique_ptr<Binary>> BinOrErr = createBinary(MBR);
    EXPECT_THAT_ERROR(
        BinOrErr.takeError(),
        FailedWithMessage(
            ("symbol at index 0 has " + Twine(static_cast<uint32_t>(NumAux)) +
             " auxiliary entries, which exceeds the remaining symbol table "
             "entries (0)")
                .str()));
  }

  // Non-csect storage classes must also be rejected at creation time.
  for (uint8_t SC :
       {uint8_t(XCOFF::C_FILE), uint8_t(XCOFF::C_STAT), uint8_t(XCOFF::C_DWARF),
        uint8_t(XCOFF::C_BLOCK), uint8_t(XCOFF::C_FCN), uint8_t(0xff)}) {
    std::vector<uint8_t> Buf = MakeSingleSym64(SC, 1);
    MemoryBufferRef MBR(toStringRef(Buf), "xcoff64-noncsect-oob");
    Expected<std::unique_ptr<Binary>> BinOrErr = createBinary(MBR);
    EXPECT_THAT_ERROR(
        BinOrErr.takeError(),
        FailedWithMessage("symbol at index 0 has 1 auxiliary entries, which "
                          "exceeds the remaining symbol table entries (0)"));
  }

  // Multi-symbol table where symbol 0 (NumAux=1) is valid, but symbol 2
  // declares NumAux=2 with only 1 entry remaining (off-by-one: 2 + 2 >= 4).
  uint8_t MultiSym64[] = {
      // File header (f_symptr=24, f_nsyms=4).
      0x01, 0xf7, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04,
      // Symbol 0: C_FILE, NumAux=1.
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0xff, 0xfe, 0x00, 0x02, 0x67, 0x01,
      // Slot 1: File aux entry.
      0x61, 0x2e, 0x63, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0xfc,
      // Symbol 2: C_HIDEXT, NumAux=2 (exceeds 1 remaining slot).
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x6b, 0x02,
      // Slot 3: Csect aux entry.
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x21, 0x05,
      0x00, 0x00, 0x00, 0x00, 0x00, 0xfb};
  MemoryBufferRef MultiMBR(toStringRef(ArrayRef(MultiSym64)),
                           "xcoff64-multi-oob");
  Expected<std::unique_ptr<Binary>> MultiOrErr = createBinary(MultiMBR);
  EXPECT_THAT_ERROR(
      MultiOrErr.takeError(),
      FailedWithMessage("symbol at index 2 has 2 auxiliary entries, which "
                        "exceeds the remaining symbol table entries (1)"));
}

TEST(XCOFFObjectFileTest, RejectOutOfBoundsAuxEntriesInCreate32) {
  auto MakeSingleSym32 = [](uint8_t NumAux) {
    // 20-byte XCOFF32 header (f_symptr=20, f_nsyms=1) + 18-byte symbol +
    // 4-byte empty string table.
    std::vector<uint8_t> Buf = {
        0x01, 0xdf, 0x00, 0x00, 0x00,   0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x14, 0x00, 0x00, 0x00, 0x01,   0x00, 0x00, 0x00, 0x00, 0x66, 0x6f,
        0x6f, 0x00, 0x00, 0x00, 0x00,   0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x02, NumAux, 0x00, 0x00, 0x00, 0x04};
    return Buf;
  };

  for (uint8_t NumAux : {uint8_t(1), uint8_t(255)}) {
    std::vector<uint8_t> Buf = MakeSingleSym32(NumAux);
    MemoryBufferRef MBR(toStringRef(Buf), "xcoff32-oob");
    Expected<std::unique_ptr<Binary>> BinOrErr = createBinary(MBR);
    EXPECT_THAT_ERROR(
        BinOrErr.takeError(),
        FailedWithMessage(
            ("symbol at index 0 has " + Twine(static_cast<uint32_t>(NumAux)) +
             " auxiliary entries, which exceeds the remaining symbol table "
             "entries (0)")
                .str()));
  }

  // Multi-symbol XCOFF32 table (4 entries) where symbol 2 declares NumAux=2.
  uint8_t MultiSym32[] = {
      0x01, 0xdf, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x14,
      0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00,
      // Symbol 0: C_FILE, NumAux=1.
      0x2e, 0x66, 0x69, 0x6c, 0x65, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0xff, 0xfe, 0x00, 0x03, 0x67, 0x01,
      // Slot 1: File aux entry.
      0x61, 0x2e, 0x63, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      // Symbol 2: C_HIDEXT, NumAux=2 (exceeds 1 remaining slot).
      0x2e, 0x64, 0x61, 0x74, 0x61, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x6b, 0x02,
      // Slot 3: Csect aux entry.
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x21, 0x05,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
  MemoryBufferRef MultiMBR(toStringRef(ArrayRef(MultiSym32)),
                           "xcoff32-multi-oob");
  Expected<std::unique_ptr<Binary>> MultiOrErr = createBinary(MultiMBR);
  EXPECT_THAT_ERROR(
      MultiOrErr.takeError(),
      FailedWithMessage("symbol at index 2 has 2 auxiliary entries, which "
                        "exceeds the remaining symbol table entries (1)"));
}

TEST(XCOFFObjectFileTest, GuardCsectAuxRefAndMoveSymbolNextOnAuxSlot) {
  // Valid-chain XCOFF64 object: 1 section (.text) with 1 relocation targeting
  // symbol table index 1 (an auxiliary slot whose bytes 16..17 mimic C_EXT and
  // NumAux). XCOFFObjectFile::create() accepts the file because symbol 0 has
  // NumAux=1 inside the 2-entry table; getRelocationSymbol() yields slot 1.
  auto TestRelocAuxSlot64 = [](uint8_t AuxByte17) {
    // Offsets: FileHdr64=0..23 (24B), SecHdr64=24..95 (72B), Reloc64=96..109
    // (14B), SymTbl=110..145 (36B, 2 entries), StrTbl=146..149 (4B).
    uint8_t Buf[] = {
        // XCOFFFileHeader64: Magic=0x01f7, NumSec=1, Time=0, SymOff=110 (0x6e),
        // AuxHdr=0, Flags=0, NumSyms=2.
        0x01, 0xf7, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x6e, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02,
        // XCOFFSectionHeader64 (72 bytes): ".text", RelocOff=96 (0x60),
        // NumReloc=1, Flags=STYP_TEXT (0x20).
        0x2e, 0x74, 0x65, 0x78, 0x74, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x60,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x00,
        // XCOFFRelocation64 (14 bytes): VAddr=0, SymbolIndex=1, Info=0, Type=0.
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
        0x00, 0x00,
        // Symbol 0: C_EXT, NumAux=1.
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x01, 0x00, 0x00, 0x02, 0x01,
        // Slot 1 (aux entry): byte 16 = 0x02 (C_EXT), byte 17 = AuxByte17.
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x01, 0x00, 0x00, 0x02, AuxByte17,
        // Empty string table (size 4).
        0x00, 0x00, 0x00, 0x04};
    Expected<std::unique_ptr<Binary>> BinOrErr = createBinary(
        MemoryBufferRef(toStringRef(ArrayRef(Buf)), "xcoff64-reloc-aux"));
    ASSERT_THAT_EXPECTED(BinOrErr, Succeeded());
    const auto &Obj = *cast<XCOFFObjectFile>(BinOrErr->get());

    auto SecIt = Obj.section_begin();
    ASSERT_NE(SecIt, Obj.section_end());
    auto RelIt = SecIt->relocation_begin();
    ASSERT_NE(RelIt, SecIt->relocation_end());
    symbol_iterator SymIt = RelIt->getSymbol();
    ASSERT_NE(SymIt, Obj.symbol_end());

    EXPECT_THAT_ERROR(
        SymIt->getFlags().takeError(),
        FailedWithMessage(("csect symbol \"\" with index 1 has " +
                           Twine(static_cast<uint32_t>(AuxByte17)) +
                           " auxiliary entries, which exceeds the symbol table")
                              .str()));

    ++SymIt;
    EXPECT_EQ(SymIt, Obj.symbol_end());

    // Calling moveSymbolNext at symbol_end() must stay clamped at symbol_end().
    DataRefImpl EndDRI = Obj.symbol_end()->getRawDataRefImpl();
    Obj.moveSymbolNext(EndDRI);
    EXPECT_EQ(EndDRI.p, Obj.symbol_end()->getRawDataRefImpl().p);
  };

  // AUX_CSECT (0xfb == 251) and exact off-by-one (1 + 1 == 2 >= 2).
  TestRelocAuxSlot64(static_cast<uint8_t>(XCOFF::AUX_CSECT));
  TestRelocAuxSlot64(1);

  // Valid-chain XCOFF32 object with relocation targeting auxiliary slot 1
  // whose byte 16 is C_EXT and byte 17 is 1 (exact off-by-one: 1 + 1 >= 2).
  // Offsets: FileHdr32=0..19 (20B), SecHdr32=20..59 (40B), Reloc32=60..69
  // (10B), SymTbl=70..105 (36B, 2 entries), StrTbl=106..109 (4B).
  uint8_t Buf32[] = {
      // XCOFFFileHeader32: Magic=0x01df, NumSec=1, Time=0, SymOff=70 (0x46),
      // NumSyms=2, AuxHdr=0, Flags=0.
      0x01, 0xdf, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46,
      0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00,
      // XCOFFSectionHeader32 (40 bytes): ".text", RelocOff=60 (0x3c),
      // NumReloc=1, Flags=STYP_TEXT (0x20).
      0x2e, 0x74, 0x65, 0x78, 0x74, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x3c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x20,
      // XCOFFRelocation32 (10 bytes): VAddr=0, SymbolIndex=1, Info=0, Type=0.
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
      // Symbol 0: "foo", C_EXT, NumAux=1.
      0x66, 0x6f, 0x6f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x01, 0x00, 0x00, 0x02, 0x01,
      // Slot 1 (aux entry): bytes 0..7 "bar", byte 16 = C_EXT, byte 17 = 1.
      0x62, 0x61, 0x72, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x01, 0x00, 0x00, 0x02, 0x01,
      // Empty string table (size 4) plus trailing padding.
      0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00};
  Expected<std::unique_ptr<Binary>> Bin32OrErr = createBinary(
      MemoryBufferRef(toStringRef(ArrayRef(Buf32)), "xcoff32-reloc-aux"));
  ASSERT_THAT_EXPECTED(Bin32OrErr, Succeeded());
  const auto &Obj32 = *cast<XCOFFObjectFile>(Bin32OrErr->get());

  auto Sec32It = Obj32.section_begin();
  ASSERT_NE(Sec32It, Obj32.section_end());
  auto Rel32It = Sec32It->relocation_begin();
  ASSERT_NE(Rel32It, Sec32It->relocation_end());
  symbol_iterator Sym32It = Rel32It->getSymbol();
  ASSERT_NE(Sym32It, Obj32.symbol_end());

  EXPECT_THAT_ERROR(
      Sym32It->getFlags().takeError(),
      FailedWithMessage("csect symbol \"bar\" with index 1 has 1 auxiliary "
                        "entries, which exceeds the symbol table"));

  ++Sym32It;
  EXPECT_EQ(Sym32It, Obj32.symbol_end());

  // A past-end DataRefImpl inside trailing file bytes must also clamp cleanly
  // without unsigned subtraction underflow in moveSymbolNext().
  DataRefImpl PastEndDRI = Obj32.symbol_end()->getRawDataRefImpl();
  PastEndDRI.p += XCOFF::SymbolTableEntrySize;
  Obj32.moveSymbolNext(PastEndDRI);
  EXPECT_EQ(PastEndDRI.p, Obj32.symbol_end()->getRawDataRefImpl().p);
}

TEST(XCOFFObjectFileTest, AcceptValidAuxEntryBoundaries) {
  // Valid XCOFF64 with zero symbol table entries.
  uint8_t ZeroSyms64[24] = {0x01, 0xf7};
  Expected<std::unique_ptr<Binary>> ZeroOrErr = createBinary(
      MemoryBufferRef(toStringRef(ArrayRef(ZeroSyms64)), "xcoff64-zero"));
  ASSERT_THAT_EXPECTED(ZeroOrErr, Succeeded());
  const auto &ZeroObj = *cast<XCOFFObjectFile>(ZeroOrErr->get());
  EXPECT_EQ(ZeroObj.symbol_begin(), ZeroObj.symbol_end());

  // Valid XCOFF64 exact boundary: 2 entries, symbol 0 with NumAux=1 (0 + 1 < 2)
  // and AUX_CSECT at slot 1.
  uint8_t Exact64[] = {0x01, 0xf7, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                       0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00,
                       0x00, 0x00, 0x00, 0x00, 0x00, 0x02,
                       // Symbol 0: C_EXT, NumAux=1.
                       0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                       0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x01,
                       // Slot 1: AUX_CSECT (0xfb).
                       0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                       0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xfb};
  Expected<std::unique_ptr<Binary>> Exact64OrErr = createBinary(
      MemoryBufferRef(toStringRef(ArrayRef(Exact64)), "xcoff64-exact"));
  ASSERT_THAT_EXPECTED(Exact64OrErr, Succeeded());
  const auto &Exact64Obj = *cast<XCOFFObjectFile>(Exact64OrErr->get());
  unsigned Count64 = 0;
  for (const SymbolRef &Sym : Exact64Obj.symbols()) {
    ASSERT_THAT_EXPECTED(Sym.getFlags(), Succeeded());
    ++Count64;
  }
  EXPECT_EQ(Count64, 1u);

  // Valid XCOFF32 multi-symbol exact boundary: 4 entries (C_FILE + aux,
  // C_HIDEXT + csect aux).
  uint8_t Exact32[] = {
      0x01, 0xdf, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x14,
      0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x2e, 0x66, 0x69, 0x6c,
      0x65, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xfe, 0x00, 0x03,
      0x67, 0x01, 0x61, 0x2e, 0x63, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x2e, 0x64, 0x61, 0x74,
      0x61, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x6b, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x21, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
  Expected<std::unique_ptr<Binary>> Exact32OrErr = createBinary(
      MemoryBufferRef(toStringRef(ArrayRef(Exact32)), "xcoff32-exact"));
  ASSERT_THAT_EXPECTED(Exact32OrErr, Succeeded());
  const auto &Exact32Obj = *cast<XCOFFObjectFile>(Exact32OrErr->get());
  unsigned Count32 = 0;
  for (const SymbolRef &Sym : Exact32Obj.symbols()) {
    ASSERT_THAT_EXPECTED(Sym.getFlags(), Succeeded());
    ++Count32;
  }
  EXPECT_EQ(Count32, 2u);
}
