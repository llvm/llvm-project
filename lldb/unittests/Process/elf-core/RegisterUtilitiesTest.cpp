//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/Process/elf-core/RegisterUtilities.h"
#include "Plugins/Process/elf-core/ELFCoreRegisterContext.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

using namespace lldb_private;
using namespace llvm;

TEST(RegisterUtilitiesTest, RetainsBorrowedCoreData) {
  RegisterID id{5};
  RegisterBufferID gp{9};
  RegisterDescriptor reg{id, "r", "", 4, lldb::eEncodingUint, lldb::eFormatHex};
  RegisterLayoutBuilder builder(cantFail(RegisterSchema::Create({reg})),
                                lldb::eByteOrderLittle);
  builder.AddBuffer(gp, 4);
  builder.Map(id, gp, 0);
  uint8_t bytes[] = {1, 2, 3, 4};
  lldb_private::DataExtractor data(bytes, 4, lldb::eByteOrderLittle, 8);
  ELFCoreRegisterContext context(cantFail(std::move(builder).Build()),
                                 {{gp, data}});
  bytes[0] = 0;
  RegisterContext &values = context;
  auto value = cantFail(values.ReadRegister(id));
  EXPECT_EQ(value.GetAsUInt32(), 0x04030201u);
  EXPECT_THAT_ERROR(values.WriteRegister(id, value), Failed());
}

TEST(RegisterUtilitiesTest, LinuxStatusExcludesFPValidAndPadding) {
  struct Case {
    Triple::ArchType arch;
    size_t header;
    size_t size;
  };
  const Case cases[] = {
      {Triple::x86, 72, 68},           {Triple::x86_64, 112, 216},
      {Triple::arm, 72, 72},           {Triple::aarch64, 112, 272},
      {Triple::loongarch64, 112, 360}, {Triple::ppc64le, 112, 352},
      {Triple::riscv32, 72, 128},      {Triple::riscv64, 112, 256},
      {Triple::systemz, 112, 216}};
  for (const auto &test : cases) {
    SCOPED_TRACE(Triple::getArchTypeName(test.arch).str());
    std::vector<uint8_t> data(test.header + test.size + 8, 0xcc);
    data[test.header] = 0xa1;
    data[test.header + test.size - 1] = 0xb2;
    const auto read = [&](size_t len) {
      lldb_private::DataExtractor status(data.data(), len,
                                         test.arch == Triple::systemz
                                             ? lldb::eByteOrderBig
                                             : lldb::eByteOrderLittle,
                                         test.header == 72 ? 4 : 8);
      return ExtractLinuxGPR(status, test.header, test.arch);
    };
    auto regs = cantFail(read(data.size()));
    ASSERT_EQ(regs.GetByteSize(), test.size);
    EXPECT_EQ(regs.GetDataStart()[0], 0xa1);
    EXPECT_EQ(regs.GetDataStart()[test.size - 1], 0xb2);
    EXPECT_THAT_EXPECTED(read(test.header - 1), Failed());
    auto truncated = read(test.header + test.size - 1);
    if (test.arch == Triple::riscv32 || test.arch == Triple::riscv64) {
      ASSERT_THAT_EXPECTED(truncated, Succeeded());
      EXPECT_EQ(truncated->GetByteSize(), test.size - 1);
      EXPECT_EQ(truncated->GetDataStart()[0], 0xa1);
    } else {
      EXPECT_THAT_EXPECTED(truncated, Failed());
    }
  }
}

TEST(RegisterUtilitiesTest, OnlyUseCompatibleI386FloatingPointNotes) {
  const Triple arch("i386-unknown-linux");
  uint8_t bytes[] = {1, 2, 3};
  CoreNote notes[3]{};
  const uint32_t types[] = {ELF::NT_FPREGSET, ELF::NT_X86_XSTATE,
                            ELF::NT_PRXFPREG};
  for (size_t i = 0; i < 3; ++i) {
    notes[i].info.n_type = types[i];
    notes[i].data =
        lldb_private::DataExtractor(bytes + i, 1, lldb::eByteOrderLittle, 4);
  }
  auto select = [&](size_t count) {
    return getRegset(ArrayRef(notes).take_front(count), arch, FPR_Desc);
  };
  EXPECT_EQ(select(1).GetByteSize(), 0u);
  EXPECT_EQ(select(2).GetDataStart(), bytes + 1);
  EXPECT_EQ(select(3).GetDataStart(), bytes + 2);
  EXPECT_EQ(
      getRegset(notes, Triple("x86_64-unknown-linux"), FPR_Desc).GetDataStart(),
      bytes);
}
