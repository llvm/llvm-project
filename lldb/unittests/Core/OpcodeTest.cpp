//===-- OpcodeTest.cpp ----------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Core/Opcode.h"
#include "lldb/Utility/DataExtractor.h"
#include "gtest/gtest.h"

#include <vector>

using namespace lldb;
using namespace lldb_private;

// The byte order is the one of the target. It must not change the value.
TEST(OpcodeTest, GetOpcodeReturnsTheValue) {
  for (ByteOrder order : {eByteOrderLittle, eByteOrderBig}) {
    Opcode opcode16(uint16_t(0x1234), order);
    EXPECT_EQ(0x1234u, opcode16.GetOpcode16());
    EXPECT_EQ(0x1234u, opcode16.GetOpcode32());
    EXPECT_EQ(0x1234u, opcode16.GetOpcode64());

    Opcode opcode32(uint32_t(0x12345678), order);
    EXPECT_EQ(0x12345678u, opcode32.GetOpcode32());
    EXPECT_EQ(0x12345678u, opcode32.GetOpcode64());

    Opcode opcode64(uint64_t(0x123456789abcdef0), order);
    EXPECT_EQ(0x123456789abcdef0u, opcode64.GetOpcode64());
  }
}

static std::vector<uint8_t> GetBytes(const Opcode &opcode) {
  DataExtractor data;
  opcode.GetData(data);
  return std::vector<uint8_t>(data.GetDataStart(), data.GetDataEnd());
}

TEST(OpcodeTest, GetDataUsesTheTargetByteOrder) {
  Opcode little(uint32_t(0x12345678), eByteOrderLittle);
  EXPECT_EQ((std::vector<uint8_t>{0x78, 0x56, 0x34, 0x12}), GetBytes(little));

  Opcode big(uint32_t(0x12345678), eByteOrderBig);
  EXPECT_EQ((std::vector<uint8_t>{0x12, 0x34, 0x56, 0x78}), GetBytes(big));
}
