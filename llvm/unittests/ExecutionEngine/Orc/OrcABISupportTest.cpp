//===- OrcABISupportTest.cpp - Unit tests for ORC ABI support -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ExecutionEngine/Orc/OrcABISupport.h"
#include "gtest/gtest.h"

#include <vector>

using namespace llvm;
using namespace llvm::orc;

namespace {

void expectBytes(ArrayRef<uint8_t> Actual, ArrayRef<uint8_t> Expected,
                 size_t Offset) {
  ASSERT_LE(Offset + Expected.size(), Actual.size());
  for (size_t I = 0; I != Expected.size(); ++I)
    EXPECT_EQ(Actual[Offset + I], Expected[I])
        << "unexpected byte at offset " << (Offset + I);
}

TEST(OrcABISupportTest, SystemZResolverUsesRuntimeVectorCheck) {
  std::vector<char> Buf(OrcSystemZ::ResolverCodeSize);
  OrcSystemZ::writeResolverCode(Buf.data(), ExecutorAddr(0x1000),
                                ExecutorAddr(0x1112131415161718ULL),
                                ExecutorAddr(0x0102030405060708ULL));

  ArrayRef<uint8_t> Bytes(reinterpret_cast<const uint8_t *>(Buf.data()),
                          Buf.size());

  const uint8_t FrameAlloc[] = {0xa7, 0xfb, 0xfe, 0xc0};
  const uint8_t StdF0[] = {0x60, 0x00, 0xf1, 0xc0};
  const uint8_t LdF0[] = {0x68, 0x00, 0xf1, 0xc0};
  const uint8_t LmgRestore[] = {0xeb, 0x2f, 0xf1, 0x50, 0x00, 0x04};
  const uint8_t LGHI[] = {0xa7, 0x09, 0x00, 0x02};
  const uint8_t STFLE[] = {0xb2, 0xb0, 0xf1, 0x20};
  const uint8_t TM[] = {0x91, 0x40, 0xf1, 0x30};
  const uint8_t JZ[] = {0xa7, 0x84, 0x00, 0x05};
  const uint8_t VSTM[] = {0xe7, 0x8f, 0xf0, 0xa0, 0x0c, 0x3e};
  const uint8_t VLM[] = {0xe7, 0x8f, 0xf0, 0xa0, 0x0c, 0x36};
  const uint8_t LgrlCtx[] = {0xc4, 0x28, 0x00, 0x00, 0x00, 0x20};
  const uint8_t LgrlFn[] = {0xc4, 0x18, 0x00, 0x00, 0x00, 0x21};

  expectBytes(Bytes, FrameAlloc, 0x06);
  expectBytes(Bytes, StdF0, 0x0a);

  // The resolver must query the executor's facility list, not the host CPU.
  // GR0 must be set to 2 so STFLE stores exactly three doublewords.
  expectBytes(Bytes, LGHI, 0x1a);
  expectBytes(Bytes, STFLE, 0x1e);
  expectBytes(Bytes, TM, 0x22);
  expectBytes(Bytes, JZ, 0x26);
  expectBytes(Bytes, VSTM, 0x2a);
  expectBytes(Bytes, LgrlCtx, 0x38);
  expectBytes(Bytes, LgrlFn, 0x3e);

  expectBytes(Bytes, LGHI, 0x46);
  expectBytes(Bytes, STFLE, 0x4a);
  expectBytes(Bytes, TM, 0x4e);
  expectBytes(Bytes, JZ, 0x52);
  expectBytes(Bytes, VLM, 0x56);
  expectBytes(Bytes, LdF0, 0x5c);
  expectBytes(Bytes, LmgRestore, 0x70);

  // Lctx/Lfn are consumed by big-endian s390x code, so they must be written
  // big-endian even when the JIT host is little-endian.
  const uint8_t Ctx[] = {0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08};
  const uint8_t Fn[] = {0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18};
  expectBytes(Bytes, Ctx, 0x78);
  expectBytes(Bytes, Fn, 0x80);
}

TEST(OrcABISupportTest, SystemZTrampolineWritesBigEndianPointer) {
  constexpr unsigned NumTrampolines = 2;
  const unsigned PtrOffset = NumTrampolines * OrcSystemZ::TrampolineSize;

  std::vector<char> Buf(PtrOffset + sizeof(uint64_t));
  OrcSystemZ::writeTrampolines(Buf.data(), ExecutorAddr(0x2000),
                               ExecutorAddr(0x0102030405060708ULL),
                               NumTrampolines);

  ArrayRef<uint8_t> Bytes(reinterpret_cast<const uint8_t *>(Buf.data()),
                          Buf.size());

  const uint8_t Ptr[] = {0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08};
  const uint8_t Trampoline0[] = {0xc4, 0x18, 0x00, 0x00,
                                 0x00, 0x08, 0x0d, 0x11};
  const uint8_t Trampoline1[] = {0xc4, 0x18, 0x00, 0x00,
                                 0x00, 0x04, 0x0d, 0x11};

  expectBytes(Bytes, Ptr, PtrOffset);
  expectBytes(Bytes, Trampoline0, 0);
  expectBytes(Bytes, Trampoline1, OrcSystemZ::TrampolineSize);
}

} // namespace
