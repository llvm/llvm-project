//===- uArchTest.cpp - XeGPU uArch lookup tests ---------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/XeGPU/uArch/uArchCommon.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "gtest/gtest.h"

using namespace mlir::xegpu::uArch;

static constexpr uint32_t packIP(uint32_t major, uint32_t minor,
                                 uint32_t revision = 0) {
  return (major << 22) | (minor << 14) | revision;
}

TEST(XeGPUuArchTest, ChipNames) {
  const llvm::StringMap<llvm::StringRef> expected = {
      {"pvc", "pvc"},         {"PVC", "pvc"},         {"pvc-vg", "pvc-vg"},
      {"pvc_vg", "pvc-vg"},   {"bmg", "bmg"},         {"BMG", "bmg"},
      {"bmg-g21", "bmg-g21"}, {"bmg_g21", "bmg-g21"}, {"bmg-g31", "bmg-g31"},
      {"lnl", "lnl-m"},       {"lnl-m", "lnl-m"},     {"LNL_M", "lnl-m"},
      {"ptl", "ptl"},         {"ptl-h", "ptl-h"},     {"ptl_u", "ptl-u"},
      {"wcl", "wcl"},         {"nvl-s", "nvl-s"},     {"nvl-u", "nvl-u"},
      {"nvl-h", "nvl-u"},     {"nvl-hx", "nvl-s"},    {"nvl_ul", "nvl-s"},
      {"nvl-p", "nvl-p"},     {"cri", "cri"},         {"CRI", "cri"}};
  for (const auto &entry : expected) {
    const uArch *u = getUArch(entry.getKey());
    ASSERT_NE(u, nullptr) << entry.getKey().str();
    EXPECT_EQ(u->getChipName(), entry.getValue()) << entry.getKey().str();
    EXPECT_EQ(getUArch(u->getChipName()), u) << entry.getKey().str();
  }
}

TEST(XeGPUuArchTest, IPVersions) {
  const uArch *g21 = getUArch(0x05004000u);
  ASSERT_NE(g21, nullptr);
  EXPECT_EQ(g21->getChipName(), "bmg-g21");
  const uArch *g31 = getUArch(packIP(20, 2));
  ASSERT_NE(g31, nullptr);
  EXPECT_EQ(g31->getChipName(), "bmg-g31");
  EXPECT_EQ(getUArch(packIP(20, 1, 4)), g21);
  EXPECT_EQ(g21->getChipName(), "bmg-g21");
  EXPECT_EQ(getUArch("bmg-g21"), g21);
  EXPECT_NE(getUArch("bmg"), g21);
  EXPECT_EQ(getUArch(packIP(12, 60, 7))->getChipName(), "pvc");
  EXPECT_EQ(getUArch(packIP(35, 11, 1))->getChipName(), "cri");
}

TEST(XeGPUuArchTest, Unsupported) {
  for (const char *name :
       {"",        "unknown", "nvl",        "xe",        "xe-hpc", "xe-hpc-vg",
        "xe2",     "xe2-lpg", "xe3",        "xe3-lpg",   "xe3p",   "xe3p-xpc",
        "xe-hpg",  "gen12lp", "xe-bmg-g21", "xe_20.1.0", "xe-pvc", "20.1.0",
        "35.10.0", "20.1",    "bmg-g21-a0", "pvc-xt-b1", "tgl",    "dg1",
        "dg2",     "acm-g10", "mtl",        "mtl-h",     "arl-h",  "lnl-a0"})
    EXPECT_EQ(getUArch(name), nullptr) << name;
  for (uint32_t ip : {0u, packIP(12, 0), packIP(12, 70), packIP(20, 99),
                      packIP(30, 99), packIP(35, 99), packIP(99, 0)})
    EXPECT_EQ(getUArch(ip), nullptr) << ip;
}

TEST(XeGPUuArchTest, IntelGPUTargetParserDefCoverage) {
  const llvm::StringMap<bool> xe3pByKind = {
      {"XE_PVC", false},     {"XE_PVC_VG", false}, {"XE_BMG_G21", false},
      {"XE_BMG_G31", false}, {"XE_LNL_M", false},  {"XE_PTL_H", false},
      {"XE_PTL_U", false},   {"XE_WCL", false},    {"XE_NVL_S", false},
      {"XE_NVL_U", false},   {"XE_NVL_P", true},   {"XE_CRI", true},
      {"XE_BMG", false},     {"XE_PTL", false}};
  constexpr auto dpasMx = InstructionKind::SubgroupScaledMatrixMultiplyAcc;
  llvm::StringMap<const uArch *> actualByKind;
  auto checkTarget = [&](llvm::StringRef name, llvm::StringRef kind) {
    name.consume_front("xe-");
    const uArch *actual = getUArch(name);
    actualByKind[kind] = actual;
    auto it = xe3pByKind.find(kind);
    if (it == xe3pByKind.end()) {
      EXPECT_EQ(actual, nullptr) << name.str();
      return;
    }
    ASSERT_NE(actual, nullptr) << name.str();
    EXPECT_EQ(actual->getChipName(), name);
    EXPECT_EQ(actual->isSupportedInstruction(dpasMx), it->second) << name.str();
  };

#define INTEL_GPU(NAME, KIND, MAJOR, MINOR, IGCA_TARGET, IGCA_FEATURE_SETS)    \
  {                                                                            \
    ASSERT_TRUE((MAJOR) < 20 || xe3pByKind.contains(#KIND)) << NAME;           \
    checkTarget(NAME, #KIND);                                                  \
    EXPECT_EQ(getUArch(packIP(MAJOR, MINOR, 3)), actualByKind.lookup(#KIND))   \
        << NAME;                                                               \
  }
#define INTEL_GPU_COMPAT(NAME, KIND, IGCA_TARGET, IGCA_FEATURE_SETS)           \
  checkTarget(NAME, #KIND);
#define INTEL_GPU_ALIAS(NAME, KIND)                                            \
  {                                                                            \
    ASSERT_TRUE(actualByKind.contains(#KIND)) << NAME;                         \
    EXPECT_EQ(getUArch(llvm::StringRef(NAME).drop_front(3)),                   \
              actualByKind.lookup(#KIND))                                      \
        << NAME;                                                               \
  }
#include "llvm/TargetParser/IntelGPUTargetParser.def"
}

TEST(XeGPUuArchTest, Properties) {
  const uArch *bmg = getUArch("bmg");
  const uArch *cri = getUArch("cri");
  ASSERT_NE(bmg, nullptr);
  ASSERT_NE(cri, nullptr);

  for (const uArch *u : {bmg, cri}) {
    EXPECT_EQ(u->getSubgroupSize(), 16);
    EXPECT_EQ(u->getGeneralPackedFormatBitSize(), 32u);
    EXPECT_TRUE(
        u->isSupportedInstruction(InstructionKind::Subgroup2DBlockLoad));
  }
  constexpr auto dpasMx = InstructionKind::SubgroupScaledMatrixMultiplyAcc;
  EXPECT_FALSE(bmg->isSupportedInstruction(dpasMx));
  EXPECT_TRUE(cri->isSupportedInstruction(dpasMx));
  EXPECT_EQ(bmg->getInstruction(dpasMx), nullptr);
  EXPECT_NE(cri->getInstruction(dpasMx), nullptr);

  BlockIOMemoryRestrictions bmgMem = bmg->getBlockIOMemoryRestrictions();
  EXPECT_EQ(bmgMem.baseAddressAlignmentBytes, 64);
  EXPECT_EQ(bmgMem.minBaseWidthBytes, 32);
  EXPECT_EQ(bmgMem.baseWidthAlignmentBytes, 4);
  EXPECT_EQ(bmgMem.minBasePitchBytes, 32);
  EXPECT_EQ(bmgMem.basePitchAlignmentBytes, 16);

  BlockIOMemoryRestrictions criMem = cri->getBlockIOMemoryRestrictions();
  EXPECT_EQ(criMem.baseAddressAlignmentBytes, 4);
  EXPECT_EQ(criMem.minBaseWidthBytes, 4);
  EXPECT_EQ(criMem.baseWidthAlignmentBytes, 4);
  EXPECT_EQ(criMem.minBasePitchBytes, 4);
  EXPECT_EQ(criMem.basePitchAlignmentBytes, 4);
}
