//===------- AArch64Tests.cpp - Unit tests for the AArch64 backend --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <llvm/BinaryFormat/ELF.h>
#include <llvm/ExecutionEngine/JITLink/aarch64.h>
#include <llvm/Testing/Support/Error.h>

#include "gtest/gtest.h"

using namespace llvm;
using namespace llvm::jitlink;
using namespace llvm::jitlink::aarch64;

TEST(AArch64, EmptyLinkGraph) {
  LinkGraph G("foo", std::make_shared<orc::SymbolStringPool>(),
              Triple("arm64-apple-darwin"), 8, SubtargetFeatures(),
              getEdgeKindName);
  EXPECT_EQ(G.getName(), "foo");
  EXPECT_EQ(G.getTargetTriple().str(), "arm64-apple-darwin");
  EXPECT_EQ(G.getPointerSize(), 8U);
  EXPECT_EQ(G.getEndianness(), llvm::endianness::little);
  EXPECT_TRUE(G.external_symbols().empty());
  EXPECT_TRUE(G.absolute_symbols().empty());
  EXPECT_TRUE(G.defined_symbols().empty());
  EXPECT_TRUE(G.blocks().empty());
}

TEST(AArch64, GOTAndStubs) {
  LinkGraph G("foo", std::make_shared<orc::SymbolStringPool>(),
              Triple("arm64-apple-darwin"), 8, SubtargetFeatures(),
              getEdgeKindName);

  auto &External = G.addExternalSymbol("external", 0, false);

  // First table accesses. We expect the graph to be empty:
  EXPECT_EQ(G.findSectionByName(GOTTableManager::getSectionName()), nullptr);
  EXPECT_EQ(G.findSectionByName(PLTTableManager::getSectionName()), nullptr);

  {
    // Create first GOT and PLT table managers and request a PLT stub. This
    // should force creation of both a PLT stub and GOT entry.
    GOTTableManager GOT(G);
    PLTTableManager PLT(G, GOT);

    PLT.getEntryForTarget(G, External);
  }

  auto *GOTSec = G.findSectionByName(GOTTableManager::getSectionName());
  EXPECT_NE(GOTSec, nullptr);
  if (GOTSec) {
    // Expect one entry in the GOT now.
    EXPECT_EQ(GOTSec->symbols_size(), 1U);
    EXPECT_EQ(GOTSec->blocks_size(), 1U);
  }

  auto *PLTSec = G.findSectionByName(PLTTableManager::getSectionName());
  EXPECT_NE(PLTSec, nullptr);
  if (PLTSec) {
    // Expect one entry in the PLT.
    EXPECT_EQ(PLTSec->symbols_size(), 1U);
    EXPECT_EQ(PLTSec->blocks_size(), 1U);
  }

  {
    // Create second GOT and PLT table managers and request a PLT stub. This
    // should force creation of both a PLT stub and GOT entry.
    GOTTableManager GOT(G);
    PLTTableManager PLT(G, GOT);

    PLT.getEntryForTarget(G, External);
  }

  EXPECT_EQ(G.findSectionByName(GOTTableManager::getSectionName()), GOTSec);
  if (GOTSec) {
    // Expect the same one entry in the GOT.
    EXPECT_EQ(GOTSec->symbols_size(), 1U);
    EXPECT_EQ(GOTSec->blocks_size(), 1U);
  }

  EXPECT_EQ(G.findSectionByName(PLTTableManager::getSectionName()), PLTSec);
  if (PLTSec) {
    // Expect the same one entry in the GOT.
    EXPECT_EQ(PLTSec->symbols_size(), 1U);
    EXPECT_EQ(PLTSec->blocks_size(), 1U);
  }
}

TEST(AArch64, Branch26StubKinds) {
  // Check that PLTTableManager only routes plain Branch26PCRel edges to
  // external targets through stubs, and that the Branch26PCRelToPtrJumpStub
  // and Branch26PCRelDirect variants are left untouched but fixed up the same
  // way as Branch26PCRel.
  LinkGraph G("foo", std::make_shared<orc::SymbolStringPool>(),
              Triple("aarch64-unknown-linux-gnu"), 8, SubtargetFeatures(),
              getEdgeKindName);

  auto &External = G.addExternalSymbol("external", 0, false);

  // Three BL instructions with zero immediates.
  const support::ulittle32_t BL{0x94000000};
  support::ulittle32_t Code[] = {BL, BL, BL};
  auto &Text =
      G.createSection("__text", orc::MemProt::Read | orc::MemProt::Exec);
  auto &B = G.createMutableContentBlock(
      Text, G.allocateContent(ArrayRef<char>((const char *)Code, sizeof(Code))),
      orc::ExecutorAddr(0x10000), 4, 0);
  B.addEdge(Branch26PCRel, 0, External, 0);
  B.addEdge(Branch26PCRelToPtrJumpStub, 4, External, 0);
  B.addEdge(Branch26PCRelDirect, 8, External, 0);

  {
    GOTTableManager GOT(G);
    PLTTableManager PLT(G, GOT);
    visitExistingEdges(G, GOT, PLT);
  }

  // Only the plain Branch26PCRel edge should have been redirected to a stub.
  auto *PLTSec = G.findSectionByName(PLTTableManager::getSectionName());
  ASSERT_NE(PLTSec, nullptr);
  EXPECT_EQ(PLTSec->symbols_size(), 1U);

  for (auto &E : B.edges()) {
    if (E.getKind() == Branch26PCRel)
      EXPECT_NE(&E.getTarget(), &External);
    else
      EXPECT_EQ(&E.getTarget(), &External);
  }

  // Resolve the external and apply fixups for the two new kinds: both should
  // encode a direct branch to the external.
  External.getAddressable().setAddress(orc::ExecutorAddr(0x20000));
  for (auto &E : B.edges()) {
    if (E.getKind() == Branch26PCRel)
      continue;
    EXPECT_THAT_ERROR(applyFixup<llvm::endianness::little>(G, B, E, nullptr),
                      Succeeded());
  }

  auto Content = B.getContent();
  auto ReadInstr = [&](size_t Offset) {
    return ((const support::ulittle32_t *)(Content.data() + Offset))->value();
  };
  // Target - Fixup = 0x10000 - 4, 0x10000 - 8 (in units of 4 bytes).
  EXPECT_EQ(ReadInstr(4), BL.value() | ((0x10000 - 4) >> 2));
  EXPECT_EQ(ReadInstr(8), BL.value() | ((0x10000 - 8) >> 2));
}
