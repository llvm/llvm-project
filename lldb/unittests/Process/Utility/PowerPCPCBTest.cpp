//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/Process/FreeBSD-Kernel-Core/PowerPCPCB.h"
#include "lldb/Register/PPC32/Schema.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::freebsd_kernel;
using namespace llvm;

TEST(FreeBSDPowerPCPCBTest, Kernel64) {
  for (auto order : {eByteOrderBig, eByteOrderLittle}) {
    auto schema = cantFail(registers::ppc64::CreateSchema(
        {order, registers::ppc64::Numbering::ELF,
         registers::ppc64::VectorState::None,
         registers::ppc64::Presentation::PPC64}));
    auto layout = cantFail(CreatePowerPCPCBLayout(schema, order));
    uint8_t pcb[192] = {}, td[8] = {};
    auto low = order == eByteOrderBig ? 7 : 0;
    td[low] = 77;
    for (unsigned i = 0; i < 24; ++i)
      pcb[8 * i + low] = i + 1;
    auto read = [&](RegisterID id) {
      return cantFail(layout.Read(id, {{PCB, pcb}})).GetAsUInt64();
    };
    EXPECT_EQ(read(registers::ppc64::id::R(12)), 1u);
    EXPECT_EQ(read(registers::ppc64::id::R(31)), 20u);
    EXPECT_EQ(read(registers::ppc64::id::CR), 21u);
    EXPECT_EQ(read(registers::ppc64::id::R(1)), 22u);
    EXPECT_EQ(read(registers::ppc64::id::R(2)), 23u);
    EXPECT_EQ(read(registers::ppc64::id::LR), 24u);
    EXPECT_EQ(read(registers::ppc64::id::PC), 24u);
    EXPECT_EQ(cantFail(layout.Read(registers::ppc64::id::R(13),
                                   {{CurrentThread, td}}))
                  .GetAsUInt64(),
              77u);
    EXPECT_THAT_EXPECTED(layout.Read(registers::ppc64::id::R(13), {{PCB, pcb}}),
                         Failed());
    EXPECT_THAT_EXPECTED(layout.Read(registers::ppc64::id::R(0), {{PCB, pcb}}),
                         Failed());
    EXPECT_THAT_EXPECTED(layout.Read(registers::ppc64::id::PC,
                                     {{PCB, ArrayRef(pcb).drop_back()}}),
                         Failed());
  }
}

TEST(FreeBSDPowerPCPCBTest, Kernel32) {
  auto schema = cantFail(registers::ppc32::CreateSchema(
      registers::ppc32::Registers::GeneralPurpose));
  auto layout = cantFail(CreatePowerPCPCBLayout(schema, eByteOrderBig));
  uint8_t pcb[96] = {};
  for (unsigned i = 0; i < 24; ++i)
    pcb[4 * i + 3] = i + 1;
  auto read = [&](StringRef name) {
    return layout.Read(schema->FindByName(name)->id, {{PCB, pcb}});
  };
  EXPECT_EQ(cantFail(read("r13")).GetAsUInt32(), 2u);
  EXPECT_EQ(cantFail(read("r31")).GetAsUInt32(), 20u);
  EXPECT_EQ(cantFail(read("cr")).GetAsUInt32(), 21u);
  EXPECT_EQ(cantFail(read("sp")).GetAsUInt32(), 22u);
  EXPECT_THAT_EXPECTED(read("r2"), Failed());
  EXPECT_EQ(cantFail(read("lr")).GetAsUInt32(), 24u);
  EXPECT_EQ(cantFail(read("pc")).GetAsUInt32(), 24u);
  EXPECT_EQ(schema->FindByNumber(eRegisterKindDWARF, 65)->name, "lr");
}
