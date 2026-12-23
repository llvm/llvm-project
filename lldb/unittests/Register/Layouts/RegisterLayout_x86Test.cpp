//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/RegisterLayout.h"
#include "lldb/Register/X86/XState.h"
#include "lldb/Register/X86_32/FreeBSD.h"
#include "lldb/Register/X86_32/ID.h"
#include "lldb/Register/X86_32/Linux.h"
#include "lldb/Register/X86_32/NetBSD.h"
#include "lldb/Register/X86_64/FreeBSD.h"
#include "lldb/Register/X86_64/ID.h"
#include "lldb/Register/X86_64/Linux.h"
#include "lldb/Register/X86_64/NetBSD.h"
#include "lldb/Register/X86_64/Schema.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"
#include <array>

using namespace lldb_private;
using namespace llvm;
using FXSAVE = registers::x86::FXSAVE;

TEST(RegisterLayout_x86Test, AliasesAndZeroExtensionAreArchitectureRules) {
  RegisterLayoutBuilder draft_builder(
      llvm::cantFail(
          registers::x86_64::CreateSchema(registers::x86_64::Config{})),
      lldb::eByteOrderLittle);
  draft_builder.AddBuffer(RegisterBufferID{0}, 24);
  auto parent = RegisterLocation::InBuffer(RegisterBufferID{0}, 8, 8);
  draft_builder.AddLocation(RegisterID{registers::x86_64::id::rax}, parent);

  auto format = llvm::cantFail(std::move(draft_builder).Build());
  const auto &description = *format.GetSchema();
  std::array<uint8_t, 16> bytes;
  bytes.fill(0xcc);
  MutableRegisterBuffer buffer{RegisterBufferID{0}, bytes};
  ASSERT_THAT_ERROR(format.Write(description.Find("eax")->id,
                                 RegisterValue(uint32_t(0x12345678)), buffer),
                    Succeeded());
  EXPECT_EQ(bytes[0], 0xcc);
  EXPECT_EQ(bytes[8], 0x78);
  EXPECT_EQ(bytes[9], 0x56);
  EXPECT_EQ(bytes[12], 0);
  EXPECT_EQ(bytes[15], 0);
  ASSERT_THAT_ERROR(format.Write(description.Find("ah")->id,
                                 RegisterValue(uint8_t(0xab)), buffer),
                    Succeeded());
  EXPECT_EQ(bytes[8], 0x78);
  EXPECT_EQ(bytes[9], 0xab);
  EXPECT_EQ(bytes[10], 0x34);
}

TEST(RegisterLayout_x86Test, LinuxWritesAliasesInTheSavedRaxSlot) {
  auto layout = cantFail(registers::x86_64::linux_::CreateLayout());
  // Linux user_regs_struct saves rax between r8 and rcx.
  std::array<uint8_t, 27 * 8> bytes;
  bytes.fill(0xff);
  MutableRegisterBuffer gpr{registers::x86::buffer::GPR, bytes};
  const auto &schema = *layout.GetSchema();
  ASSERT_THAT_ERROR(layout.Write(schema.Find("eax")->id,
                                 RegisterValue(uint32_t(0x12345678)), gpr),
                    Succeeded());
  ASSERT_THAT_ERROR(
      layout.Write(schema.Find("ah")->id, RegisterValue(uint8_t(0xab)), gpr),
      Succeeded());
  EXPECT_EQ(bytes[10 * 8 - 1], 0xff);
  EXPECT_EQ(bytes[10 * 8], 0x78);
  EXPECT_EQ(bytes[11 * 8], 0xff);
  auto rax = cantFail(layout.Read(schema.Find("rax")->id,
                                  {{registers::x86::buffer::GPR, bytes}}));
  EXPECT_EQ(rax.GetAsUInt64(), 0x1234ab78u);
}

TEST(RegisterLayout_x86Test, Compat32LayoutOwnsRegisterNames) {
  auto layout = llvm::cantFail(registers::x86_32::freebsd::CreateLayout(
      {registers::x86::TagWordView::Full, registers::x86::GPRMode::Compat64}));
  EXPECT_EQ(layout.GetBufferSize(registers::x86::buffer::GPR), 176u);
  EXPECT_EQ(layout.GetSchema()->GetRegisters()[registers::x86_32::id::eax].name,
            "eax");
  EXPECT_EQ(
      layout.GetSchema()->GetRegisters()[registers::x86_32::id::eax].byte_size,
      4u);
  EXPECT_EQ(layout.Find(layout.GetSchema()->Find("eax")->id)
                ->GetMappings()[0]
                .byte_offset,
            14 * 8u);
  EXPECT_EQ(layout.GetSchema()->Find("eax")->byte_size, 4u);
}

TEST(RegisterLayout_x86Test, PerOSLayoutsDescribeTheSameHardwareFormats) {
  using Factory = RegisterLayout (*)();
  const struct {
    Factory make;
    bool target64;
    bool segment_bases;
  } cases[] = {
      {[]() {
         return llvm::cantFail(registers::x86_32::freebsd::CreateLayout());
       },
       false, false},
      {[]() {
         return llvm::cantFail(registers::x86_32::linux_::CreateLayout());
       },
       false, false},
      {[]() {
         return llvm::cantFail(registers::x86_32::netbsd::CreateLayout());
       },
       false, false},
      {[]() {
         return llvm::cantFail(registers::x86_32::freebsd::CreateLayout(
             {registers::x86::TagWordView::Full,
              registers::x86::GPRMode::Compat64}));
       },
       false, false},
      {[]() {
         return llvm::cantFail(registers::x86_32::linux_::CreateLayout(
             {registers::x86::TagWordView::Full,
              registers::x86::GPRMode::Compat64}));
       },
       false, false},
      {[]() {
         return llvm::cantFail(registers::x86_32::netbsd::CreateLayout(
             {registers::x86::TagWordView::Full,
              registers::x86::GPRMode::Compat64}));
       },
       false, false},
      {[]() {
         return llvm::cantFail(registers::x86_64::freebsd::CreateLayout());
       },
       true, false},
      {[]() {
         return llvm::cantFail(registers::x86_64::linux_::CreateLayout());
       },
       true, true},
      {[]() {
         return llvm::cantFail(registers::x86_64::netbsd::CreateLayout());
       },
       true, false},
  };

  for (const auto &test : cases) {
    auto layout = test.make();
    const auto &description = *layout.GetSchema();
    auto location = [&](const char *name) {
      const auto *reg = description.Find(name);
      return reg ? layout.Find(reg->id) : nullptr;
    };

    ASSERT_NE(location("fctrl"), nullptr);
    EXPECT_EQ(location("fctrl")->GetMappings().front().byte_offset,
              offsetof(FXSAVE, fctrl));
    ASSERT_NE(location("ftag"), nullptr);
    EXPECT_EQ(location("ftag")->GetConversion(),
              &registers::x86::GetX87TagConversion());
    ASSERT_NE(location("ymm0"), nullptr);
    ASSERT_EQ(location("ymm0")->GetMappings().size(), 2u);
    EXPECT_EQ(location("ymm0")->GetMappings()[0].buffer,
              registers::x86::buffer::FPR);
    EXPECT_EQ(location("ymm0")->GetMappings()[1].buffer,
              registers::x86::buffer::YMMHigh);
    EXPECT_EQ(location("ymm0")->GetMappings()[1].value_offset, 16u);
    EXPECT_EQ(description.Find("xmm15") != nullptr, test.target64);
    EXPECT_EQ(description.Find("fs_base") != nullptr, test.segment_bases);
  }
}

TEST(RegisterLayout_x86Test, LinuxNativePresentationTracksXState) {
  registers::x86_32::linux_::Config config;
  config.native = registers::x86::NativeFeatures{false, false};
  auto base = cantFail(registers::x86_32::linux_::CreateLayout(config));
  auto schema = base.GetSchema();
  ASSERT_EQ(schema->GetGroups().size(), 2u);
  auto *tp = schema->Find("gs_base");
  ASSERT_NE(tp, nullptr);
  EXPECT_EQ(tp->numbers[lldb::eRegisterKindGeneric],
            uint32_t(LLDB_REGNUM_GENERIC_TP));
  EXPECT_EQ(schema->GetUserRegisters().back(), tp->id);
  EXPECT_EQ(base.Find(tp->id), nullptr);
  config.native->avx = true;
  auto avx = cantFail(registers::x86_32::linux_::CreateLayout(config));
  EXPECT_NE(avx.GetSchema()->FindGroup("avx"), nullptr);
  EXPECT_EQ(avx.GetSchema()->FindGroup("mpx"), nullptr);
  EXPECT_EQ(
      avx.GetSchema()->GetUserRegisters()[registers::x86_32::id::k_first_avx],
      tp->id);
  registers::x86_64::linux_::Config wide;
  wide.native = registers::x86::NativeFeatures{true, true};
  auto all = cantFail(registers::x86_64::linux_::CreateLayout(wide));
  EXPECT_NE(all.GetSchema()->FindGroup("mpx"), nullptr);
  EXPECT_EQ(all.GetSchema()->FindGroup("dbr"), nullptr);
  EXPECT_NE(all.GetSchema()->Find("dr0"), nullptr);
}

TEST(RegisterLayout_x86Test, BSDNativeDebugGroupPrecedesAVX) {
  auto check = [](const RegisterLayout &layout) {
    auto schema = layout.GetSchema();
    ASSERT_EQ(schema->GetGroups().size(), 5u);
    EXPECT_EQ(schema->GetGroups()[2].name, "Debug Registers");
    EXPECT_EQ(schema->GetGroups()[3].short_name, "avx");
    auto *dr0 = schema->Find("dr0");
    ASSERT_NE(dr0, nullptr);
    EXPECT_FALSE(llvm::is_contained(schema->GetUserRegisters(), dr0->id));
  };
  registers::x86_32::freebsd::Config config;
  config.presentation = registers::x86::Presentation::Native;
  check(cantFail(registers::x86_32::freebsd::CreateLayout(config)));

  registers::x86_64::netbsd::Config netbsd;
  netbsd.presentation = registers::x86::Presentation::Native;
  check(cantFail(registers::x86_64::netbsd::CreateLayout(netbsd)));
}
