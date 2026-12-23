//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/ARM64/FreeBSD.h"
#include "lldb/Register/ARM64/ID.h"
#include "lldb/Register/ARM64/Linux.h"
#include "lldb/Register/ARM64/Schema.h"
#include "lldb/Register/RegisterLayout.h"
#include "lldb/Register/RegisterTypeFlags.h"
#include "lldb/Utility/ArchSpec.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Casting.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

namespace reg_ids = lldb_private::registers::arm64::id;
using namespace lldb_private;

static void Rebuild(RegisterLayout &info,
                    const registers::arm64::linux_::Config &config) {
  info = llvm::cantFail(
      registers::arm64::linux_::CreateLayout(config, info.GetSchema().get()));
}

TEST(RegisterLayout_arm64Test, RebuildsBothVectorDescriptionsAndLayouts) {
  registers::arm64::linux_::Config config{registers::arm64::eRegsetMaskSSVE |
                                          registers::arm64::eRegsetMaskZA |
                                          registers::arm64::eRegsetMaskZT};
  auto info = llvm::cantFail(registers::arm64::linux_::CreateLayout(config));
  auto previous = info.GetSchema();
  const auto *original_z0 = previous->Find("z0");
  config.sve_vq = 4;
  Rebuild(info, config);
  EXPECT_EQ(original_z0->byte_size, 16u);
  EXPECT_EQ(info.GetSchema()->Find("z0")->id, original_z0->id);
  auto *z0 = info.GetSchema()->Find("z0");
  ASSERT_NE(z0, nullptr);
  EXPECT_EQ(z0->byte_size, 64u);
  EXPECT_EQ(info.Find(z0->id)->GetMappings()[0].byte_size, 64u);
  config.za_vq = 2;
  Rebuild(info, config);
  auto *za = info.GetSchema()->Find("za");
  auto *zt = info.GetSchema()->Find("zt0");
  ASSERT_NE(za, nullptr);
  ASSERT_NE(zt, nullptr);
  EXPECT_EQ(za->byte_size, 1024u);
  EXPECT_EQ(info.Find(zt->id)->GetMappings()[0].buffer,
            registers::arm64::linux_::buffer::ZT);
  EXPECT_EQ(info.Find(zt->id)->GetMappings()[0].byte_offset, 0u);
  EXPECT_FALSE(registers::arm64::Config::VectorSizeIsValid(257));
  EXPECT_EQ(info.GetSchema()->Find("z0")->byte_size, 64u);
  config.sve_vq = 2;
  Rebuild(info, config);
  EXPECT_EQ(info.GetSchema()->Find("za")->byte_size, 1024u);
  EXPECT_EQ(info.GetSchema()->Find("z0")->byte_size, 32u);
}

TEST(RegisterLayout_arm64Test, TypeAttachmentsSurviveReconfiguration) {
  registers::arm64::linux_::Config config{registers::arm64::eRegsetMaskSVE |
                                              registers::arm64::eRegsetMaskMTE,
                                          0, 1ULL << 18, 1ULL << 1};
  auto info = llvm::cantFail(registers::arm64::linux_::CreateLayout(config));
  auto *before = info.GetSchema()
                     ->FindByNumber(lldb::eRegisterKindLLDB, reg_ids::fpu_fpcr)
                     ->type;
  ASSERT_NE(before, nullptr);
  config.sve_vq = 4;
  Rebuild(info, config);
  EXPECT_EQ(info.GetSchema()
                ->FindByNumber(lldb::eRegisterKindLLDB, reg_ids::fpu_fpcr)
                ->type,
            before);
  auto *control = info.GetSchema()->Find("mte_ctrl");
  ASSERT_NE(control, nullptr);
  EXPECT_NE(control->type, nullptr);
}

TEST(RegisterLayout_arm64Test, OSDecodersBuildOwnedTypes) {
  const uint64_t hwcap = (1ULL << 9) | (1ULL << 10) | (1ULL << 32);
  const uint64_t hwcap2 = (1ULL << 18) | (1ULL << 20);
  auto fbsd = registers::arm64::freebsd::DecodeRegisterFeatures(hwcap, hwcap2);
  auto linux_features =
      registers::arm64::linux_::DecodeRegisterFeatures(hwcap, hwcap2);
  EXPECT_EQ(fbsd.fp16, linux_features.fp16);
  EXPECT_TRUE(fbsd.fp16);
  EXPECT_TRUE(fbsd.afp);
  auto model = llvm::cantFail(registers::arm64::freebsd::CreateLayout(
      {ArchSpec("aarch64-unknown-freebsd").GetByteOrder(), hwcap, hwcap2}));
  EXPECT_NE(model.GetSchema()->Find("fpcr")->type, nullptr);
  EXPECT_EQ(model.GetSchema()->Find("mte_ctrl"), nullptr);
  registers::arm64::linux_::Config config{registers::arm64::eRegsetMaskGCS |
                                              registers::arm64::eRegsetMaskMTE,
                                          hwcap, hwcap2, 1ULL << 1};
  auto info = llvm::cantFail(registers::arm64::linux_::CreateLayout(config));
  auto *control = info.GetSchema()->Find("mte_ctrl");
  ASSERT_NE(control, nullptr);
  auto *type = llvm::cast<RegisterTypeFlags>(control->type);
  EXPECT_TRUE(llvm::any_of(type->GetFields(), [](const auto &field) {
    return field.GetName() == "STORE_ONLY";
  }));
  EXPECT_NE(info.GetSchema()->Find("gcs_features_enabled")->type, nullptr);
}

TEST(RegisterLayout_arm64Test, LinuxControlNumberingPreservesPresentation) {
  const uint32_t first = llvm::cantFail(registers::arm64::CreateSchema(
                                            registers::arm64::Config{0}))
                             ->GetRegisters()
                             .size();
  registers::arm64::linux_::Config config{
      registers::arm64::eRegsetMaskTLS | registers::arm64::eRegsetMaskPAuth |
      registers::arm64::eRegsetMaskMTE | registers::arm64::eRegsetMaskGCS};
  auto info = llvm::cantFail(registers::arm64::linux_::CreateLayout(config));
  const auto &description = *info.GetSchema();
  uint32_t number = first;
  for (auto name :
       {"data_mask", "code_mask", "mte_ctrl", "tpidr", "gcs_features_enabled",
        "gcs_features_locked", "gcspr_el0"}) {
    const auto *reg = description.Find(name);
    ASSERT_NE(reg, nullptr);
    EXPECT_EQ(reg->numbers[lldb::eRegisterKindLLDB], number++);
  }
  EXPECT_EQ(description.GetRegisters().size(), number);
}

TEST(RegisterLayout_arm64Test, RejectsInvalidVectorSizes) {
  using namespace registers;
  constexpr auto invalid = arm64::Config::MaxVectorQuadwords + 1;
  EXPECT_THAT_EXPECTED(arm64::CreateSchema({arm64::eRegsetMaskSVE, invalid}),
                       llvm::Failed());
  arm64::linux_::Config config{arm64::eRegsetMaskZA};
  config.za_vq = invalid;
  EXPECT_THAT_EXPECTED(arm64::linux_::CreateLayout(config), llvm::Failed());
}
