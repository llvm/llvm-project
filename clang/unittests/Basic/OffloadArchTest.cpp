//===- unittests/Basic/OffloadArchTest.cpp - Test OffloadArch -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/Basic/OffloadArch.h"
#include "llvm/TargetParser/Triple.h"
#include "gtest/gtest.h"

using namespace clang;

static OffloadArch parse(llvm::StringRef S) { return StringToOffloadArch(S); }

TEST(OffloadArchTest, TargetArchClassification) {
  OffloadArch NV = parse("sm_120a");
  EXPECT_TRUE(parse("sm_20").isNVPTX());
  EXPECT_TRUE(NV.isNVPTX());
  EXPECT_FALSE(NV.isAMDGPU());

  EXPECT_TRUE(parse("gfx600").isAMDGPU());
  EXPECT_TRUE(parse("gfx1201").isAMDGPU());
  EXPECT_TRUE(parse("gfx12-generic").isAMDGPU());
  EXPECT_FALSE(parse("gfx600").isNVPTX());

  OffloadArch AMDGCNSPIRV = parse("amdgcnspirv");
  EXPECT_FALSE(AMDGCNSPIRV.isAMDGPU());
  EXPECT_TRUE(AMDGCNSPIRV.isAMDGCNSPIRV());

  OffloadArch IntelCPU = parse("graniterapids");
  EXPECT_FALSE(IntelCPU.isAMDGPU());
  EXPECT_FALSE(IntelCPU.isAMDGCNSPIRV());
  EXPECT_TRUE(IntelCPU.isIntel());
  EXPECT_TRUE(IntelCPU.isIntelCPU());
  EXPECT_FALSE(IntelCPU.isIntelGPUPhysicalDevice());

  OffloadArch IntelGPU = parse("xe-bmg-g21");
  EXPECT_TRUE(IntelGPU.isIntel());
  EXPECT_FALSE(IntelGPU.isIntelCPU());
  EXPECT_TRUE(IntelGPU.isIntelGPUPhysicalDevice());
  EXPECT_TRUE(parse("xe-dg2").isIntelGPUPhysicalDevice());

  OffloadArch IGCA = parse("igca_20ca");
  EXPECT_TRUE(IGCA.isIntelGPUVirtualArch());
  EXPECT_FALSE(IGCA.isIntelGPUPhysicalDevice());
  EXPECT_FALSE(IGCA.isIntelCPU());
  EXPECT_TRUE(IGCA.isIntel());
  EXPECT_FALSE(IGCA.isNVPTX());
  EXPECT_FALSE(IGCA.isAMDGPU());
  EXPECT_FALSE(IGCA.isAMDGCNSPIRV());

  OffloadArch Generic = parse("generic");
  EXPECT_FALSE(Generic.isNVPTX());
  EXPECT_FALSE(Generic.isAMDGPU());
  EXPECT_FALSE(Generic.isAMDGCNSPIRV());
  EXPECT_FALSE(Generic.isIntel());
}

TEST(OffloadArchTest, Unknown) {
  EXPECT_TRUE(parse("not-a-real-arch").isUnknown());
  EXPECT_TRUE(parse("").isUnused());
}

// Names must round-trip through parse -> string.
TEST(OffloadArchTest, RoundTrip) {
  for (const char *Name :
       {"sm_52", "sm_90a", "gfx906", "gfx1201", "gfx12-generic", "amdgcnspirv",
        "graniterapids", "xe-bmg-g21", "xe-pvc", "xe-dg2", "igca_10",
        "igca_20c", "igca_20ca", "igca_15r", "igca_15ra", "generic"}) {
    OffloadArch A = parse(Name);
    EXPECT_FALSE(A.isUnknown()) << Name;
    EXPECT_EQ(OffloadArchToString(A), Name);
  }
}

TEST(OffloadArchTest, IntelGPUOtherSpellings) {
  // An alias and a numeric name denote the device and print as its name.
  EXPECT_EQ(parse("xe-arl-u"), parse("xe-mtl-u"));
  EXPECT_EQ(parse("xe_12.60.7"), parse("xe-pvc"));
  EXPECT_EQ(OffloadArchToString(parse("xe-tgllp")), "xe-tgl");
  EXPECT_EQ(OffloadArchToString(parse("xe_20.1.0")), "xe-bmg-g21");

  // An unlisted numeric name and the old bmg_g21 spelling are unknown.
  EXPECT_TRUE(parse("xe_40.11.0").isUnknown());
  EXPECT_TRUE(parse("bmg_g21").isUnknown());
}

TEST(OffloadArchTest, VirtualArch) {
  // The virtual architecture of an Intel GPU is its IGCA target.
  EXPECT_EQ(OffloadArchToVirtualArchString(parse("xe-mtl-u")), "igca_30r");
  EXPECT_EQ(OffloadArchToVirtualArchString(parse("xe-mtl-h")), "igca_30r");
  EXPECT_EQ(OffloadArchToVirtualArchString(parse("xe-pvc")), "igca_20ca");
  EXPECT_EQ(OffloadArchToVirtualArchString(parse("igca_30r")), "igca_30r");
  EXPECT_EQ(OffloadArchToVirtualArchString(parse("sm_70")), "compute_70");
}

TEST(OffloadArchTest, Defaults) {
  EXPECT_EQ(OffloadArchToString(OffloadArch::CudaDefault()), "sm_52");
  EXPECT_EQ(OffloadArchToString(OffloadArch::HIPDefault()), "amdgcnspirv");
}

// Every AMDGPU gfx OffloadArch must round-trip through its subarch and
// back. This guards against adding a GPU to the TargetParser data but
// forgetting to update either getOffloadArchSubArch or the
// getSubArchOffloadArch table (the two are position-sensitive and easy to leave
// out of sync).
TEST(OffloadArchTest, AMDGPUSubArchRoundTrip) {
  for (int I = static_cast<int>(llvm::Triple::FirstAMDGPUSubArch);
       I <= static_cast<int>(llvm::Triple::LastAMDGPUSubArch); ++I) {
    auto SubArch = static_cast<llvm::Triple::SubArchType>(I);

    // Some subarch slots are gaps with no associated GPU; skip them.
    OffloadArch Arch = getSubArchOffloadArch(SubArch);
    if (Arch.isUnknown())
      continue;

    EXPECT_TRUE(Arch.isAMDGPU());
    EXPECT_EQ(getOffloadArchSubArch(Arch), SubArch)
        << "subarch round-trip failed for " << OffloadArchToString(Arch);
  }

  EXPECT_EQ(getOffloadArchSubArch(OffloadArch::getAMDGCNSPIRV()),
            llvm::Triple::NoSubArch);
}

// Test equality and ordering of Intel IGCA targets.
TEST(OffloadArchTest, IntelIGCAComparison) {
  // Listed in ascending order: by numeric IGCA target, then by feature set.
  const char *Ordered[] = {"igca_10", "igca_15r", "igca_20c", "igca_20ca",
                           "igca_35"};
  for (size_t I = 0; I < std::size(Ordered); ++I) {
    OffloadArch A = parse(Ordered[I]);
    ASSERT_TRUE(A.isIntelGPUVirtualArch()) << Ordered[I];
    EXPECT_EQ(A, parse(Ordered[I])) << Ordered[I];
    EXPECT_FALSE(A < A) << Ordered[I];
    if (I + 1 < std::size(Ordered)) {
      OffloadArch Next = parse(Ordered[I + 1]);
      EXPECT_NE(A, Next) << Ordered[I] << " vs " << Ordered[I + 1];
      EXPECT_TRUE(A < Next) << Ordered[I] << " vs " << Ordered[I + 1];
      EXPECT_FALSE(Next < A) << Ordered[I] << " vs " << Ordered[I + 1];
    }
  }

  // An IGCA target is not the same architecture as a device that runs it.
  EXPECT_NE(parse("igca_20ca"), parse("xe-pvc"));
}
