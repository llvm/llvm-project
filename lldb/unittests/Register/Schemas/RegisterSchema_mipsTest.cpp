//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/MIPS/ID.h"
#include "lldb/Register/MIPS/Schema.h"
#include "gtest/gtest.h"

using namespace lldb_private;

TEST(RegisterSchemaMIPS, ABIDefaults) {
  auto o32 =
      llvm::cantFail(registers::mips::CreateSchema(registers::mips::ABI::O32));
  auto n64 =
      llvm::cantFail(registers::mips::CreateSchema(registers::mips::ABI::N64));
  ASSERT_NE(o32->Find("arg5"), nullptr);
  EXPECT_EQ(o32->Find("arg5"), o32->Find("r8"));
  EXPECT_EQ(o32->Find("arg5")->byte_size, 4u);
  EXPECT_EQ(o32->Find("arg5")->numbers[lldb::eRegisterKindGeneric],
            LLDB_INVALID_REGNUM);
  EXPECT_EQ(n64->Find("arg5"), nullptr);
  ASSERT_NE(n64->Find("r8"), nullptr);
  EXPECT_EQ(n64->Find("r8")->byte_size, 8u);
  EXPECT_EQ(n64->Find("r8")->numbers[lldb::eRegisterKindGeneric],
            uint32_t{LLDB_REGNUM_GENERIC_ARG5});
  for (const auto &schema : {o32, n64}) {
    ASSERT_NE(schema->Find("sr"), nullptr);
    EXPECT_EQ(schema->Find("sr")->byte_size, 4u);
    ASSERT_NE(schema->Find("pc"), nullptr);
    EXPECT_EQ(schema->FindByNumber(lldb::eRegisterKindGeneric,
                                   LLDB_REGNUM_GENERIC_PC),
              schema->Find("pc"));
    EXPECT_EQ(schema->FindByNumber(lldb::eRegisterKindGeneric,
                                   LLDB_REGNUM_GENERIC_RA),
              schema->Find("r31"));
    for (auto kind : {lldb::eRegisterKindDWARF, lldb::eRegisterKindEHFrame}) {
      EXPECT_EQ(schema->FindByNumber(kind, 64), schema->Find("hi"));
      EXPECT_EQ(schema->FindByNumber(kind, 65), schema->Find("lo"));
      for (auto name : {"sr", "bad", "cause", "pc", "fcsr", "fir", "mcsr",
                        "mir", "config5"}) {
        ASSERT_NE(schema->Find(name), nullptr);
        EXPECT_EQ(schema->Find(name)->numbers[kind], LLDB_INVALID_REGNUM);
      }
    }
  }
}

TEST(RegisterSchemaMIPS, MSAAndFloatingPointShareUnwindNumbers) {
  namespace mips = registers::mips;
  for (auto abi : {mips::ABI::O32, mips::ABI::N64}) {
    auto schema = llvm::cantFail(mips::CreateSchema(abi));
    for (uint32_t i = 0; i < 32; ++i) {
      const auto *fp = schema->Find(RegisterID{mips::id::f0 + i});
      const auto *vec = schema->Find(RegisterID{mips::id::w0 + i});
      ASSERT_NE(fp, nullptr);
      ASSERT_NE(vec, nullptr);
      EXPECT_NE(fp->id, vec->id);
      EXPECT_EQ(fp->name, "f" + std::to_string(i));
      EXPECT_EQ(vec->name, "w" + std::to_string(i));
      EXPECT_EQ(fp->byte_size, abi == mips::ABI::O32 ? 4u : 8u);
      EXPECT_EQ(vec->byte_size, 16u);
      EXPECT_EQ(vec->encoding, lldb::eEncodingVector);
      EXPECT_EQ(fp->invalidate_registers, std::vector<RegisterID>{vec->id});
      EXPECT_EQ(vec->invalidate_registers, std::vector<RegisterID>{fp->id});
      for (auto kind : {lldb::eRegisterKindDWARF, lldb::eRegisterKindEHFrame}) {
        EXPECT_EQ(fp->numbers[kind], 32 + i);
        EXPECT_EQ(vec->numbers[kind], 32 + i);
        EXPECT_EQ(schema->FindByNumber(kind, 32 + i), fp);
      }
    }
  }
}
