//===-------- X86_64Tests.cpp - Unit tests for the AArch64 backend --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <llvm/BinaryFormat/ELF.h>
#include <llvm/ExecutionEngine/JITLink/x86_64.h>
#include <llvm/Testing/Support/Error.h>

#include "gtest/gtest.h"

using namespace llvm;
using namespace llvm::jitlink;
using namespace llvm::jitlink::x86_64;

TEST(X86_64, EmptyLinkGraph) {
  LinkGraph G("foo", std::make_shared<orc::SymbolStringPool>(),
              Triple("x86_64-apple-darwin"), 8, SubtargetFeatures(),
              getEdgeKindName);
  EXPECT_EQ(G.getName(), "foo");
  EXPECT_EQ(G.getTargetTriple().str(), "x86_64-apple-darwin");
  EXPECT_EQ(G.getPointerSize(), 8U);
  EXPECT_EQ(G.getEndianness(), llvm::endianness::little);
  EXPECT_TRUE(G.external_symbols().empty());
  EXPECT_TRUE(G.absolute_symbols().empty());
  EXPECT_TRUE(G.defined_symbols().empty());
  EXPECT_TRUE(G.blocks().empty());
}

TEST(X86_64, GOTAndStubs) {
  LinkGraph G("foo", std::make_shared<orc::SymbolStringPool>(),
              Triple("x86_64-apple-darwin"), 8, SubtargetFeatures(),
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

TEST(X86_64, BranchPCRel32StubKinds) {
  // Check that PLTTableManager only routes plain BranchPCRel32 edges to
  // external targets through stubs, and that the BranchPCRel32ToPtrJumpStub
  // and BranchPCRel32Direct variants are left untouched but fixed up the same
  // way as BranchPCRel32.
  LinkGraph G("foo", std::make_shared<orc::SymbolStringPool>(),
              Triple("x86_64-unknown-linux-gnu"), 8, SubtargetFeatures(),
              getEdgeKindName);

  auto &External = G.addExternalSymbol("external", 0, false);

  // Three calls with zero displacements.
  const char Code[] = "\xe8\0\0\0\0"
                      "\xe8\0\0\0\0"
                      "\xe8\0\0\0\0";
  auto &Text =
      G.createSection("__text", orc::MemProt::Read | orc::MemProt::Exec);
  auto &B = G.createMutableContentBlock(
      Text, G.allocateContent(ArrayRef<char>(Code, sizeof(Code) - 1)),
      orc::ExecutorAddr(0x10000), 1, 0);
  B.addEdge(BranchPCRel32, 1, External, 0);
  B.addEdge(BranchPCRel32ToPtrJumpStub, 6, External, 0);
  B.addEdge(BranchPCRel32Direct, 11, External, 0);

  {
    GOTTableManager GOT(G);
    PLTTableManager PLT(G, GOT);
    visitExistingEdges(G, GOT, PLT);
  }

  // Only the plain BranchPCRel32 edge should have been redirected to a stub.
  // (PLTTableManager also changes its kind to
  // BranchPCRel32ToPtrJumpStubBypassable.)
  auto *PLTSec = G.findSectionByName(PLTTableManager::getSectionName());
  ASSERT_NE(PLTSec, nullptr);
  EXPECT_EQ(PLTSec->symbols_size(), 1U);

  for (auto &E : B.edges()) {
    if (E.getKind() == BranchPCRel32ToPtrJumpStubBypassable)
      EXPECT_NE(&E.getTarget(), &External);
    else
      EXPECT_EQ(&E.getTarget(), &External);
  }

  // Resolve the external and apply fixups for the two untouched kinds: both
  // should encode a direct call to the external.
  External.getAddressable().setAddress(orc::ExecutorAddr(0x20000));
  for (auto &E : B.edges()) {
    if (E.getKind() == BranchPCRel32ToPtrJumpStubBypassable)
      continue;
    EXPECT_THAT_ERROR(applyFixup(G, B, E, nullptr), Succeeded());
  }

  auto Content = B.getContent();
  auto ReadDisp = [&](size_t Offset) {
    return ((const support::little32_t *)(Content.data() + Offset))->value();
  };
  // Target - (Fixup + 4).
  EXPECT_EQ(ReadDisp(6), 0x20000 - (0x10000 + 6 + 4));
  EXPECT_EQ(ReadDisp(11), 0x20000 - (0x10000 + 11 + 4));
}
