//===-- unittests/RISCVISAInfoTest.cpp ------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/TargetParser/RISCVISAInfo.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

using ::testing::ElementsAre;

using namespace llvm;

bool operator==(const RISCVISAUtils::ExtensionVersion &A,
                const RISCVISAUtils::ExtensionVersion &B) {
  return A.Major == B.Major && A.Minor == B.Minor;
}

TEST(ParseNormalizedArchString, RejectsInvalidChars) {
  for (StringRef Input : {"RV32", "rV64", "rv32i2P0", "rv64i2p0_A2p0",
                          "rv32e2.0", "rva20u64+zbc"}) {
    EXPECT_EQ(
        toString(RISCVISAInfo::parseNormalizedArchString(Input).takeError()),
        "string may only contain [a-z0-9_]");
  }
}

TEST(ParseNormalizedArchString, RejectsInvalidBaseISA) {
  for (StringRef Input : {"rv32", "rv64", "rv32j", "rv65i"}) {
    EXPECT_EQ(
        toString(RISCVISAInfo::parseNormalizedArchString(Input).takeError()),
        "arch string must begin with valid base ISA");
  }
}

TEST(ParseNormalizedArchString, RejectsConflictingBaseISAs) {
  for (StringRef Input : {"rv32i2p0_e2p0", "rv64i2p1_m2p0_e2p0"}) {
    EXPECT_EQ(
        toString(RISCVISAInfo::parseNormalizedArchString(Input).takeError()),
        "conflicting base ISAs 'i' and 'e'");
  }
  for (StringRef Input : {"rv32e2p0_i2p0", "rv64e2p0_m2p0_i2p1"}) {
    EXPECT_EQ(
        toString(RISCVISAInfo::parseNormalizedArchString(Input).takeError()),
        "conflicting base ISAs 'e' and 'i'");
  }
  for (StringRef Input : {"rv32y0p911_i2p1", "rv64y0p911_m2p0_i2p1"}) {
    EXPECT_EQ(
        toString(RISCVISAInfo::parseNormalizedArchString(Input).takeError()),
        "conflicting base ISAs 'y' and 'i'");
  }
  for (StringRef Input : {"rv32y0p911_e2p0", "rv64y0p911_m2p0_e2p0"}) {
    EXPECT_EQ(
        toString(RISCVISAInfo::parseNormalizedArchString(Input).takeError()),
        "conflicting base ISAs 'y' and 'e'");
  }
  for (StringRef Input : {"rv32i2p0_y0p911", "rv32i2p0_m2p0_y1p0"}) {
    EXPECT_EQ(
        toString(RISCVISAInfo::parseNormalizedArchString(Input).takeError()),
        "conflicting base ISAs 'i' and 'y'");
  }
  for (StringRef Input : {"rv32e2p0_y0p911", "rv64e2p0_m2p0_y0p911"}) {
    EXPECT_EQ(
        toString(RISCVISAInfo::parseNormalizedArchString(Input).takeError()),
        "conflicting base ISAs 'e' and 'y'");
  }
}

TEST(ParseNormalizedArchString, RejectsMalformedInputs) {
  for (StringRef Input : {"rv64e2p", "rv32i", "rv64ip1"}) {
    EXPECT_EQ(
        toString(RISCVISAInfo::parseNormalizedArchString(Input).takeError()),
        "extension lacks version in expected format");
  }

  for (StringRef Input : {"rv32im2p0", "rv32i2p0_im2p0"}) {
    EXPECT_EQ(
        toString(RISCVISAInfo::parseNormalizedArchString(Input).takeError()),
        "base ISA 'i' is missing version number");
  }

  for (StringRef Input : {"rv64ea2p0", "rv32i2p0_em2p0"}) {
    EXPECT_EQ(
        toString(RISCVISAInfo::parseNormalizedArchString(Input).takeError()),
        "base ISA 'e' is missing version number");
  }

  for (StringRef Input : {"rv64ya2p0", "rv32i2p0_ym2p0"}) {
    EXPECT_EQ(
        toString(RISCVISAInfo::parseNormalizedArchString(Input).takeError()),
        "base ISA 'y' is missing version number");
  }

  EXPECT_EQ(toString(RISCVISAInfo::parseNormalizedArchString("rv32i2p0_ma2p0")
                         .takeError()),
            "extension 'm' is missing version number");
  EXPECT_EQ(toString(RISCVISAInfo::parseNormalizedArchString("rv64i2p0_fd2p0")
                         .takeError()),
            "extension 'f' is missing version number");

  for (StringRef Input : {"rv64i2p0_", "rv32i2p0__a2p0"}) {
    EXPECT_EQ(
        toString(RISCVISAInfo::parseNormalizedArchString(Input).takeError()),
        "extension name missing after separator '_'");
  }
}

TEST(ParseNormalizedArchString, RejectsOnlyVersion) {
  for (StringRef Input : {"rv64i2p0_1p0", "rv32i2p0_1p0"}) {
    EXPECT_EQ(
        toString(RISCVISAInfo::parseNormalizedArchString(Input).takeError()),
        "missing extension name");
  }
}

TEST(ParseNormalizedArchString, RejectsBadZ) {
  for (StringRef Input : {"rv64i2p0_z1p0", "rv32i2p0_z2a1p0"}) {
    EXPECT_EQ(
        toString(RISCVISAInfo::parseNormalizedArchString(Input).takeError()),
        "'z' must be followed by a letter");
  }
}

TEST(ParseNormalizedArchString, RejectsBadS) {
  for (StringRef Input : {"rv64i2p0_s1p0", "rv32i2p0_s2a1p0"}) {
    EXPECT_EQ(
        toString(RISCVISAInfo::parseNormalizedArchString(Input).takeError()),
        "'s' must be followed by a letter");
  }
}

TEST(ParseNormalizedArchString, RejectsBadX) {
  for (StringRef Input : {"rv64i2p0_x1p0", "rv32i2p0_x2a1p0"}) {
    EXPECT_EQ(
        toString(RISCVISAInfo::parseNormalizedArchString(Input).takeError()),
        "'x' must be followed by a letter");
  }
}

TEST(ParseNormalizedArchString, DuplicateExtension) {
  for (StringRef Input : {"rv64i2p0_a2p0_a1p0"}) {
    EXPECT_EQ(
        toString(RISCVISAInfo::parseNormalizedArchString(Input).takeError()),
        "duplicate extension 'a'");
  }
  EXPECT_EQ(
      toString(RISCVISAInfo::parseNormalizedArchString("rv64y0p911_y0p911")
                   .takeError()),
      "duplicate extension 'y'");
}

TEST(ParseNormalizedArchString, AcceptsValidBaseISAsAndSetsXLen) {
  auto MaybeRV32I = RISCVISAInfo::parseNormalizedArchString("rv32i2p0");
  ASSERT_THAT_EXPECTED(MaybeRV32I, Succeeded());
  RISCVISAInfo &InfoRV32I = **MaybeRV32I;
  EXPECT_EQ(InfoRV32I.getExtensions().size(), 1UL);
  EXPECT_TRUE(InfoRV32I.getExtensions().at("i") ==
              (RISCVISAUtils::ExtensionVersion{2, 0}));
  EXPECT_EQ(InfoRV32I.getXLen(), 32U);

  auto MaybeRV32E = RISCVISAInfo::parseNormalizedArchString("rv32e2p0");
  ASSERT_THAT_EXPECTED(MaybeRV32E, Succeeded());
  RISCVISAInfo &InfoRV32E = **MaybeRV32E;
  EXPECT_EQ(InfoRV32E.getExtensions().size(), 1UL);
  EXPECT_TRUE(InfoRV32E.getExtensions().at("e") ==
              (RISCVISAUtils::ExtensionVersion{2, 0}));
  EXPECT_EQ(InfoRV32E.getXLen(), 32U);

  auto MaybeRV32Y = RISCVISAInfo::parseNormalizedArchString("rv32y0p911");
  ASSERT_THAT_EXPECTED(MaybeRV32Y, Succeeded());
  RISCVISAInfo &InfoRV32Y = **MaybeRV32Y;
  EXPECT_EQ(InfoRV32Y.getExtensions().size(), 2UL);
  EXPECT_TRUE(InfoRV32Y.getExtensions().at("i") ==
              (RISCVISAUtils::ExtensionVersion{2, 1}));
  EXPECT_TRUE(InfoRV32Y.getExtensions().at("y") ==
              (RISCVISAUtils::ExtensionVersion{0, 911}));
  EXPECT_EQ(InfoRV32Y.getXLen(), 32U);
  EXPECT_EQ(InfoRV32Y.toString(), "rv32y0p911");

  auto MaybeRV64I = RISCVISAInfo::parseNormalizedArchString("rv64i2p0");
  ASSERT_THAT_EXPECTED(MaybeRV64I, Succeeded());
  RISCVISAInfo &InfoRV64I = **MaybeRV64I;
  EXPECT_EQ(InfoRV64I.getExtensions().size(), 1UL);
  EXPECT_TRUE(InfoRV64I.getExtensions().at("i") ==
              (RISCVISAUtils::ExtensionVersion{2, 0}));
  EXPECT_EQ(InfoRV64I.getXLen(), 64U);

  auto MaybeRV64E = RISCVISAInfo::parseNormalizedArchString("rv64e2p0");
  ASSERT_THAT_EXPECTED(MaybeRV64E, Succeeded());
  RISCVISAInfo &InfoRV64E = **MaybeRV64E;
  EXPECT_EQ(InfoRV64E.getExtensions().size(), 1UL);
  EXPECT_TRUE(InfoRV64E.getExtensions().at("e") ==
              (RISCVISAUtils::ExtensionVersion{2, 0}));
  EXPECT_EQ(InfoRV64E.getXLen(), 64U);

  auto MaybeRV64Y = RISCVISAInfo::parseNormalizedArchString("rv64y0p911");
  ASSERT_THAT_EXPECTED(MaybeRV64Y, Succeeded());
  RISCVISAInfo &InfoRV64Y = **MaybeRV64Y;
  EXPECT_EQ(InfoRV64Y.getExtensions().size(), 2UL);
  EXPECT_TRUE(InfoRV64Y.getExtensions().at("i") ==
              (RISCVISAUtils::ExtensionVersion{2, 1}));
  EXPECT_TRUE(InfoRV64Y.getExtensions().at("y") ==
              (RISCVISAUtils::ExtensionVersion{0, 911}));
  EXPECT_EQ(InfoRV64Y.getXLen(), 64U);
  EXPECT_EQ(InfoRV64Y.toString(), "rv64y0p911");
}

TEST(ParseNormalizedArchString, AcceptsArbitraryExtensionsAndVersions) {
  auto MaybeISAInfo = RISCVISAInfo::parseNormalizedArchString(
      "rv64i5p1_m3p2_zmadeup11p12_sfoo2p0_xbar3p0");
  ASSERT_THAT_EXPECTED(MaybeISAInfo, Succeeded());
  RISCVISAInfo &Info = **MaybeISAInfo;
  EXPECT_EQ(Info.getExtensions().size(), 5UL);
  EXPECT_TRUE(Info.getExtensions().at("i") ==
              (RISCVISAUtils::ExtensionVersion{5, 1}));
  EXPECT_TRUE(Info.getExtensions().at("m") ==
              (RISCVISAUtils::ExtensionVersion{3, 2}));
  EXPECT_TRUE(Info.getExtensions().at("zmadeup") ==
              (RISCVISAUtils::ExtensionVersion{11, 12}));
  EXPECT_TRUE(Info.getExtensions().at("sfoo") ==
              (RISCVISAUtils::ExtensionVersion{2, 0}));
  EXPECT_TRUE(Info.getExtensions().at("xbar") ==
              (RISCVISAUtils::ExtensionVersion{3, 0}));
}

TEST(ParseNormalizedArchString, UpdatesFLenMinVLenMaxELen) {
  auto MaybeISAInfo = RISCVISAInfo::parseNormalizedArchString(
      "rv64i2p0_d2p0_zvl64b1p0_zve64d1p0");
  ASSERT_THAT_EXPECTED(MaybeISAInfo, Succeeded());
  RISCVISAInfo &Info = **MaybeISAInfo;
  EXPECT_EQ(Info.getXLen(), 64U);
  EXPECT_EQ(Info.getFLen(), 64U);
  EXPECT_EQ(Info.getMinVLen(), 64U);
  EXPECT_EQ(Info.getMaxELen(), 64U);
  EXPECT_EQ(Info.getMaxELenFp(), 64U);
}

TEST(ParseNormalizedArchString, AcceptsUnknownMultiletter) {
  auto MaybeISAInfo = RISCVISAInfo::parseNormalizedArchString(
      "rv64i2p0_f2p0_d2p0_zicsr2p0_wkk1p0");
  ASSERT_THAT_EXPECTED(MaybeISAInfo, Succeeded());
  RISCVISAInfo &Info = **MaybeISAInfo;
  EXPECT_EQ(Info.toString(), "rv64i2p0_f2p0_d2p0_zicsr2p0_wkk1p0");
}

TEST(ParseArchString, RejectsInvalidChars) {
  for (StringRef Input : {"RV32", "rV64", "rv32i2P0", "rv64i2p0_A2p0"}) {
    EXPECT_EQ(toString(RISCVISAInfo::parseArchString(Input, true).takeError()),
              "string may only contain [a-z0-9_]");
  }
}

TEST(ParseArchString, RejectsInvalidBaseISA) {
  for (StringRef Input : {"rv32", "rv64", "rv65i"}) {
    EXPECT_EQ(
        toString(RISCVISAInfo::parseArchString(Input, true).takeError()),
        "string must begin with rv32{i,e,g,y}, rv64{i,e,g,y}, or a supported "
        "profile name");
  }

  for (StringRef Input : {"rv32j", "rv32_i"}) {
    EXPECT_EQ(toString(RISCVISAInfo::parseArchString(Input, true).takeError()),
              "first letter after 'rv32' should be 'e', 'i', 'g' or 'y'");
  }

  EXPECT_EQ(toString(RISCVISAInfo::parseArchString("rv64k", true).takeError()),
            "first letter after 'rv64' should be 'e', 'i', 'g' or 'y'");

  // rv32yi/ye fail because rv32y implicitly enables i, and i/e are not valid
  // extensions to follow it.
  for (StringRef Input : {"rv32yi", "rv64yi"}) {
    EXPECT_EQ(
        toString(RISCVISAInfo::parseArchString(Input, true, false).takeError()),
        "invalid standard user-level extension 'i'");
  }
  // TODO: arch string syntax for RVE+RVY (and y in non-first position) will be
  // included following conclusion of
  // https://lists.riscv.org/g/tech-unprivileged/message/1134
  for (StringRef Input : {"rv32ye", "rv64ye"}) {
    EXPECT_EQ(
        toString(RISCVISAInfo::parseArchString(Input, true, false).takeError()),
        "invalid standard user-level extension 'e'");
  }
  for (StringRef Input : {"rv32y0p911i", "rv64y0p911i"}) {
    EXPECT_EQ(toString(RISCVISAInfo::parseArchString(Input, true).takeError()),
              "invalid standard user-level extension 'i'");
  }
  for (StringRef Input : {"rv32y0p911e", "rv64y0p911e"}) {
    EXPECT_EQ(toString(RISCVISAInfo::parseArchString(Input, true).takeError()),
              "invalid standard user-level extension 'e'");
  }
}

TEST(ParseArchString, RejectsInvalidYPosition) {
  // 'y' is only allowed as a base ISA ('rv32y' or 'rv64y'). Anything else
  // should be rejected as an invalid extension.
  for (StringRef Input :
       {"rv32ey0p911", "rv64ey0p911", "rv32iy0p911", "rv64iy0p911",
        "rv32gy0p911", "rv64gy0p911", "rv32imy0p911", "rv64imy0p911",
        "rv32i2p1_y0p911", "rv32i_m_y0p911", "rv64y0p911_y0p911"}) {
    EXPECT_EQ(toString(RISCVISAInfo::parseArchString(Input, true).takeError()),
              "invalid standard user-level extension 'y'");
  }
  for (StringRef Input : {"rv32ey", "rv64ey", "rv32iy", "rv64iy", "rv32gy",
                          "rv64gy", "rv32imy", "rv64imy", "rv32yy", "rv64yy"}) {
    EXPECT_EQ(
        toString(RISCVISAInfo::parseArchString(Input, true, false).takeError()),
        "invalid standard user-level extension 'y'");
  }
}

TEST(ParseArchString, AcceptsRVYBaseISA) {
  // With version check enabled (default), we must specify the version for
  // experimental extension 'y'.
  auto MaybeRV32Y = RISCVISAInfo::parseArchString("rv32y0p911", true);
  ASSERT_THAT_EXPECTED(MaybeRV32Y, Succeeded());
  RISCVISAInfo &InfoRV32Y = **MaybeRV32Y;
  const auto &ExtsRV32Y = InfoRV32Y.getExtensions();
  EXPECT_EQ(ExtsRV32Y.size(), 2UL); // i, y
  EXPECT_TRUE(ExtsRV32Y.at("i") == (RISCVISAUtils::ExtensionVersion{2, 1}));
  EXPECT_TRUE(ExtsRV32Y.at("y") == (RISCVISAUtils::ExtensionVersion{0, 911}));
  EXPECT_EQ(InfoRV32Y.getXLen(), 32U);
  EXPECT_EQ(InfoRV32Y.toString(), "rv32y0p911");

  // rv32y0p911m should succeed and contain i, m, y0p911, zmmul, with 'i'
  // omitted and 'y' ordered before 'm', round-tripping through both parsers.
  auto MaybeRV32YM = RISCVISAInfo::parseArchString("rv32y0p911m", true);
  ASSERT_THAT_EXPECTED(MaybeRV32YM, Succeeded());
  RISCVISAInfo &InfoRV32YM = **MaybeRV32YM;
  EXPECT_EQ(InfoRV32YM.getExtensions().size(), 4UL); // i, m, y, zmmul
  EXPECT_TRUE(InfoRV32YM.getExtensions().at("i") ==
              (RISCVISAUtils::ExtensionVersion{2, 1}));
  EXPECT_TRUE(InfoRV32YM.getExtensions().at("m") ==
              (RISCVISAUtils::ExtensionVersion{2, 0}));
  EXPECT_TRUE(InfoRV32YM.getExtensions().at("y") ==
              (RISCVISAUtils::ExtensionVersion{0, 911}));
  std::string RV32YMStr = InfoRV32YM.toString();
  EXPECT_EQ(RV32YMStr, "rv32y0p911_m2p0_zmmul1p0");
  auto RoundTripArch = RISCVISAInfo::parseArchString(RV32YMStr, true);
  ASSERT_THAT_EXPECTED(RoundTripArch, Succeeded());
  EXPECT_EQ((*RoundTripArch)->toString(), RV32YMStr);
  auto RoundTripNorm = RISCVISAInfo::parseNormalizedArchString(RV32YMStr);
  ASSERT_THAT_EXPECTED(RoundTripNorm, Succeeded());
  EXPECT_EQ((*RoundTripNorm)->toString(), RV32YMStr);

  // We can also parse it without version if we disable the version check.
  auto MaybeNoVal = RISCVISAInfo::parseArchString("rv32y", true, false);
  ASSERT_THAT_EXPECTED(MaybeNoVal, Succeeded());
  EXPECT_EQ((*MaybeNoVal)->getExtensions().size(), 2UL);

  auto MaybeRV64Y = RISCVISAInfo::parseArchString("rv64y0p911", true);
  ASSERT_THAT_EXPECTED(MaybeRV64Y, Succeeded());
  RISCVISAInfo &InfoRV64Y = **MaybeRV64Y;
  const auto &ExtsRV64Y = InfoRV64Y.getExtensions();
  EXPECT_EQ(ExtsRV64Y.size(), 2UL); // i, y
  EXPECT_TRUE(ExtsRV64Y.at("i") == (RISCVISAUtils::ExtensionVersion{2, 1}));
  EXPECT_TRUE(ExtsRV64Y.at("y") == (RISCVISAUtils::ExtensionVersion{0, 911}));
  EXPECT_EQ(InfoRV64Y.getXLen(), 64U);
  EXPECT_EQ(InfoRV64Y.toString(), "rv64y0p911");
}

TEST(ParseArchString, RejectsUnsupportedBaseISA) {
  for (StringRef Input : {"rv128i", "rv128g"}) {
    EXPECT_EQ(
        toString(RISCVISAInfo::parseArchString(Input, true).takeError()),
        "string must begin with rv32{i,e,g,y}, rv64{i,e,g,y}, or a supported "
        "profile name");
  }
}

TEST(ParseArchString, AcceptsSupportedBaseISAsAndSetsXLenAndFLen) {
  auto MaybeRV32I = RISCVISAInfo::parseArchString("rv32i", true);
  ASSERT_THAT_EXPECTED(MaybeRV32I, Succeeded());
  RISCVISAInfo &InfoRV32I = **MaybeRV32I;
  const auto &ExtsRV32I = InfoRV32I.getExtensions();
  EXPECT_EQ(ExtsRV32I.size(), 1UL);
  EXPECT_TRUE(ExtsRV32I.at("i") == (RISCVISAUtils::ExtensionVersion{2, 1}));
  EXPECT_EQ(InfoRV32I.getXLen(), 32U);
  EXPECT_EQ(InfoRV32I.getFLen(), 0U);
  EXPECT_EQ(InfoRV32I.getMinVLen(), 0U);
  EXPECT_EQ(InfoRV32I.getMaxELen(), 0U);
  EXPECT_EQ(InfoRV32I.getMaxELenFp(), 0U);

  auto MaybeRV32E = RISCVISAInfo::parseArchString("rv32e", true);
  ASSERT_THAT_EXPECTED(MaybeRV32E, Succeeded());
  RISCVISAInfo &InfoRV32E = **MaybeRV32E;
  const auto &ExtsRV32E = InfoRV32E.getExtensions();
  EXPECT_EQ(ExtsRV32E.size(), 1UL);
  EXPECT_TRUE(ExtsRV32E.at("e") == (RISCVISAUtils::ExtensionVersion{2, 0}));
  EXPECT_EQ(InfoRV32E.getXLen(), 32U);
  EXPECT_EQ(InfoRV32E.getFLen(), 0U);
  EXPECT_EQ(InfoRV32E.getMinVLen(), 0U);
  EXPECT_EQ(InfoRV32E.getMaxELen(), 0U);
  EXPECT_EQ(InfoRV32E.getMaxELenFp(), 0U);

  auto MaybeRV32G = RISCVISAInfo::parseArchString("rv32g", true);
  ASSERT_THAT_EXPECTED(MaybeRV32G, Succeeded());
  RISCVISAInfo &InfoRV32G = **MaybeRV32G;
  const auto &ExtsRV32G = InfoRV32G.getExtensions();
  EXPECT_EQ(ExtsRV32G.size(), 10UL);
  EXPECT_TRUE(ExtsRV32G.at("i") == (RISCVISAUtils::ExtensionVersion{2, 1}));
  EXPECT_TRUE(ExtsRV32G.at("m") == (RISCVISAUtils::ExtensionVersion{2, 0}));
  EXPECT_TRUE(ExtsRV32G.at("a") == (RISCVISAUtils::ExtensionVersion{2, 1}));
  EXPECT_TRUE(ExtsRV32G.at("f") == (RISCVISAUtils::ExtensionVersion{2, 2}));
  EXPECT_TRUE(ExtsRV32G.at("d") == (RISCVISAUtils::ExtensionVersion{2, 2}));
  EXPECT_TRUE(ExtsRV32G.at("zicsr") == (RISCVISAUtils::ExtensionVersion{2, 0}));
  EXPECT_TRUE(ExtsRV32G.at("zifencei") ==
              (RISCVISAUtils::ExtensionVersion{2, 0}));
  EXPECT_TRUE(ExtsRV32G.at("zmmul") == (RISCVISAUtils::ExtensionVersion{1, 0}));
  EXPECT_TRUE(ExtsRV32G.at("zaamo") == (RISCVISAUtils::ExtensionVersion{1, 0}));
  EXPECT_TRUE(ExtsRV32G.at("zalrsc") ==
              (RISCVISAUtils::ExtensionVersion{1, 0}));
  EXPECT_EQ(InfoRV32G.getXLen(), 32U);
  EXPECT_EQ(InfoRV32G.getFLen(), 64U);
  EXPECT_EQ(InfoRV32G.getMinVLen(), 0U);
  EXPECT_EQ(InfoRV32G.getMaxELen(), 0U);
  EXPECT_EQ(InfoRV32G.getMaxELenFp(), 0U);

  auto MaybeRV64I = RISCVISAInfo::parseArchString("rv64i", true);
  ASSERT_THAT_EXPECTED(MaybeRV64I, Succeeded());
  RISCVISAInfo &InfoRV64I = **MaybeRV64I;
  const auto &ExtsRV64I = InfoRV64I.getExtensions();
  EXPECT_EQ(ExtsRV64I.size(), 1UL);
  EXPECT_TRUE(ExtsRV64I.at("i") == (RISCVISAUtils::ExtensionVersion{2, 1}));
  EXPECT_EQ(InfoRV64I.getXLen(), 64U);
  EXPECT_EQ(InfoRV64I.getFLen(), 0U);
  EXPECT_EQ(InfoRV64I.getMinVLen(), 0U);
  EXPECT_EQ(InfoRV64I.getMaxELen(), 0U);
  EXPECT_EQ(InfoRV64I.getMaxELenFp(), 0U);

  auto MaybeRV64E = RISCVISAInfo::parseArchString("rv64e", true);
  ASSERT_THAT_EXPECTED(MaybeRV64E, Succeeded());
  RISCVISAInfo &InfoRV64E = **MaybeRV64E;
  const auto &ExtsRV64E = InfoRV64E.getExtensions();
  EXPECT_EQ(ExtsRV64E.size(), 1UL);
  EXPECT_TRUE(ExtsRV64E.at("e") == (RISCVISAUtils::ExtensionVersion{2, 0}));
  EXPECT_EQ(InfoRV64E.getXLen(), 64U);
  EXPECT_EQ(InfoRV64E.getFLen(), 0U);
  EXPECT_EQ(InfoRV64E.getMinVLen(), 0U);
  EXPECT_EQ(InfoRV64E.getMaxELen(), 0U);
  EXPECT_EQ(InfoRV64E.getMaxELenFp(), 0U);

  auto MaybeRV64G = RISCVISAInfo::parseArchString("rv64g", true);
  ASSERT_THAT_EXPECTED(MaybeRV64G, Succeeded());
  RISCVISAInfo &InfoRV64G = **MaybeRV64G;
  const auto &ExtsRV64G = InfoRV64G.getExtensions();
  EXPECT_EQ(ExtsRV64G.size(), 10UL);
  EXPECT_TRUE(ExtsRV64G.at("i") == (RISCVISAUtils::ExtensionVersion{2, 1}));
  EXPECT_TRUE(ExtsRV64G.at("m") == (RISCVISAUtils::ExtensionVersion{2, 0}));
  EXPECT_TRUE(ExtsRV64G.at("a") == (RISCVISAUtils::ExtensionVersion{2, 1}));
  EXPECT_TRUE(ExtsRV64G.at("f") == (RISCVISAUtils::ExtensionVersion{2, 2}));
  EXPECT_TRUE(ExtsRV64G.at("d") == (RISCVISAUtils::ExtensionVersion{2, 2}));
  EXPECT_TRUE(ExtsRV64G.at("zicsr") == (RISCVISAUtils::ExtensionVersion{2, 0}));
  EXPECT_TRUE(ExtsRV64G.at("zifencei") ==
              (RISCVISAUtils::ExtensionVersion{2, 0}));
  EXPECT_TRUE(ExtsRV64G.at("zmmul") == (RISCVISAUtils::ExtensionVersion{1, 0}));
  EXPECT_TRUE(ExtsRV64G.at("zaamo") == (RISCVISAUtils::ExtensionVersion{1, 0}));
  EXPECT_TRUE(ExtsRV64G.at("zalrsc") ==
              (RISCVISAUtils::ExtensionVersion{1, 0}));
  EXPECT_EQ(InfoRV64G.getXLen(), 64U);
  EXPECT_EQ(InfoRV64G.getFLen(), 64U);
  EXPECT_EQ(InfoRV64G.getMinVLen(), 0U);
  EXPECT_EQ(InfoRV64G.getMaxELen(), 0U);
  EXPECT_EQ(InfoRV64G.getMaxELenFp(), 0U);

  auto MaybeRV64GCV = RISCVISAInfo::parseArchString("rv64gcv", true);
  ASSERT_THAT_EXPECTED(MaybeRV64GCV, Succeeded());
  RISCVISAInfo &InfoRV64GCV = **MaybeRV64GCV;
  const auto &ExtsRV64GCV = InfoRV64GCV.getExtensions();
  EXPECT_EQ(ExtsRV64GCV.size(), 22UL);
  EXPECT_TRUE(ExtsRV64GCV.at("i") == (RISCVISAUtils::ExtensionVersion{2, 1}));
  EXPECT_TRUE(ExtsRV64GCV.at("m") == (RISCVISAUtils::ExtensionVersion{2, 0}));
  EXPECT_TRUE(ExtsRV64GCV.at("a") == (RISCVISAUtils::ExtensionVersion{2, 1}));
  EXPECT_TRUE(ExtsRV64GCV.at("f") == (RISCVISAUtils::ExtensionVersion{2, 2}));
  EXPECT_TRUE(ExtsRV64GCV.at("d") == (RISCVISAUtils::ExtensionVersion{2, 2}));
  EXPECT_TRUE(ExtsRV64GCV.at("c") == (RISCVISAUtils::ExtensionVersion{2, 0}));
  EXPECT_TRUE(ExtsRV64GCV.at("zicsr") == (RISCVISAUtils::ExtensionVersion{2, 0}));
  EXPECT_TRUE(ExtsRV64GCV.at("zifencei") ==
              (RISCVISAUtils::ExtensionVersion{2, 0}));
  EXPECT_TRUE(ExtsRV64GCV.at("zmmul") == (RISCVISAUtils::ExtensionVersion{1, 0}));
  EXPECT_TRUE(ExtsRV64GCV.at("zaamo") == (RISCVISAUtils::ExtensionVersion{1, 0}));
  EXPECT_TRUE(ExtsRV64GCV.at("zalrsc") ==
              (RISCVISAUtils::ExtensionVersion{1, 0}));
  EXPECT_TRUE(ExtsRV64GCV.at("zca") == (RISCVISAUtils::ExtensionVersion{1, 0}));
  EXPECT_TRUE(ExtsRV64GCV.at("zcd") == (RISCVISAUtils::ExtensionVersion{1, 0}));
  EXPECT_TRUE(ExtsRV64GCV.at("v") == (RISCVISAUtils::ExtensionVersion{1, 0}));
  EXPECT_TRUE(ExtsRV64GCV.at("zve32x") == (RISCVISAUtils::ExtensionVersion{1, 0}));
  EXPECT_TRUE(ExtsRV64GCV.at("zve32f") == (RISCVISAUtils::ExtensionVersion{1, 0}));
  EXPECT_TRUE(ExtsRV64GCV.at("zve64x") == (RISCVISAUtils::ExtensionVersion{1, 0}));
  EXPECT_TRUE(ExtsRV64GCV.at("zve64f") == (RISCVISAUtils::ExtensionVersion{1, 0}));
  EXPECT_TRUE(ExtsRV64GCV.at("zve64d") == (RISCVISAUtils::ExtensionVersion{1, 0}));
  EXPECT_TRUE(ExtsRV64GCV.at("zvl32b") == (RISCVISAUtils::ExtensionVersion{1, 0}));
  EXPECT_TRUE(ExtsRV64GCV.at("zvl64b") == (RISCVISAUtils::ExtensionVersion{1, 0}));
  EXPECT_TRUE(ExtsRV64GCV.at("zvl128b") == (RISCVISAUtils::ExtensionVersion{1, 0}));
  EXPECT_EQ(InfoRV64GCV.getXLen(), 64U);
  EXPECT_EQ(InfoRV64GCV.getFLen(), 64U);
  EXPECT_EQ(InfoRV64GCV.getMinVLen(), 128U);
  EXPECT_EQ(InfoRV64GCV.getMaxELen(), 64U);
  EXPECT_EQ(InfoRV64GCV.getMaxELenFp(), 64U);
}

TEST(RISCVISAInfoTest, CanonicalExtensionOrderVP) {
  auto MaybeISAInfo = RISCVISAInfo::parseArchString("rv64i_p0p21_v", true);
  ASSERT_THAT_EXPECTED(MaybeISAInfo, Succeeded());

  RISCVISAInfo &Info = **MaybeISAInfo;

  // The canonical string should place 'v' before 'p'
  EXPECT_EQ(
      Info.toString(),
      "rv64i2p1_f2p2_d2p2_v1p0_p0p21_zicsr2p0_zmmul1p0_zba1p0_zbb1p0_zve32f1p0_"
      "zve32x1p0_zve64d1p0_zve64f1p0_zve64x1p0_zvl128b1p0_zvl32b1p0_zvl64b1p0");
}

TEST(ParseArchString, RejectsUnrecognizedExtensionNamesByDefault) {
  EXPECT_EQ(
      toString(
          RISCVISAInfo::parseArchString("rv32i_zmadeup", true).takeError()),
      "unsupported standard user-level extension 'zmadeup'");
  EXPECT_EQ(
      toString(
          RISCVISAInfo::parseArchString("rv64g_smadeup", true).takeError()),
      "unsupported standard supervisor-level extension 'smadeup'");
  EXPECT_EQ(
      toString(
          RISCVISAInfo::parseArchString("rv64g_xmadeup", true).takeError()),
      "unsupported non-standard user-level extension 'xmadeup'");
  EXPECT_EQ(
      toString(
          RISCVISAInfo::parseArchString("rv32i_zmadeup1p0", true).takeError()),
      "unsupported standard user-level extension 'zmadeup'");
  EXPECT_EQ(
      toString(
          RISCVISAInfo::parseArchString("rv64g_smadeup1p0", true).takeError()),
      "unsupported standard supervisor-level extension 'smadeup'");
  EXPECT_EQ(
      toString(
          RISCVISAInfo::parseArchString("rv64g_xmadeup1p0", true).takeError()),
      "unsupported non-standard user-level extension 'xmadeup'");
}

TEST(ParseArchString, AcceptsVersionInLongOrShortForm) {
  for (StringRef Input : {"rv64i2p1"}) {
    auto MaybeISAInfo = RISCVISAInfo::parseArchString(Input, true);
    ASSERT_THAT_EXPECTED(MaybeISAInfo, Succeeded());
    const auto &Exts = (*MaybeISAInfo)->getExtensions();
    EXPECT_TRUE(Exts.at("i") == (RISCVISAUtils::ExtensionVersion{2, 1}));
  }
  for (StringRef Input : {"rv32i_zfinx1", "rv32i_zfinx1p0"}) {
    auto MaybeISAInfo = RISCVISAInfo::parseArchString(Input, true);
    ASSERT_THAT_EXPECTED(MaybeISAInfo, Succeeded());
    const auto &Exts = (*MaybeISAInfo)->getExtensions();
    EXPECT_TRUE(Exts.at("zfinx") == (RISCVISAUtils::ExtensionVersion{1, 0}));
  }
}

TEST(ParseArchString, RejectsUnrecognizedExtensionVersionsByDefault) {
  EXPECT_EQ(
      toString(RISCVISAInfo::parseArchString("rv64i2p", true).takeError()),
      "minor version number missing after 'p' for extension 'i'");
  EXPECT_EQ(
      toString(RISCVISAInfo::parseArchString("rv64i1p0", true).takeError()),
      "unsupported version number 1.0 for extension 'i'");
  EXPECT_EQ(
      toString(RISCVISAInfo::parseArchString("rv64i9p9", true).takeError()),
      "unsupported version number 9.9 for extension 'i'");
  EXPECT_EQ(
      toString(RISCVISAInfo::parseArchString("rv32im0p1", true).takeError()),
      "unsupported version number 0.1 for extension 'm'");
  EXPECT_EQ(toString(RISCVISAInfo::parseArchString("rv32izifencei10p10", true)
                         .takeError()),
            "unsupported version number 10.10 for extension 'zifencei'");
}

TEST(ParseArchString, AcceptsUnderscoreSplittingExtensions) {
  for (StringRef Input : {"rv32imafdczifencei", "rv32i_m_a_f_d_c_zifencei"}) {
    auto MaybeISAInfo = RISCVISAInfo::parseArchString(Input, true);
    ASSERT_THAT_EXPECTED(MaybeISAInfo, Succeeded());
    const auto &Exts = (*MaybeISAInfo)->getExtensions();
    EXPECT_EQ(Exts.size(), 14UL);
    EXPECT_EQ(Exts.count("i"), 1U);
    EXPECT_EQ(Exts.count("m"), 1U);
    EXPECT_EQ(Exts.count("a"), 1U);
    EXPECT_EQ(Exts.count("f"), 1U);
    EXPECT_EQ(Exts.count("d"), 1U);
    EXPECT_EQ(Exts.count("c"), 1U);
    EXPECT_EQ(Exts.count("zicsr"), 1U);
    EXPECT_EQ(Exts.count("zifencei"), 1U);
    EXPECT_EQ(Exts.count("zmmul"), 1U);
    EXPECT_EQ(Exts.count("zaamo"), 1U);
    EXPECT_EQ(Exts.count("zalrsc"), 1U);
    EXPECT_EQ(Exts.count("zca"), 1U);
    EXPECT_EQ(Exts.count("zcf"), 1U);
    EXPECT_EQ(Exts.count("zcd"), 1U);
  }
}

TEST(ParseArchString, AcceptsRelaxSingleLetterExtensions) {
  for (StringRef Input :
       {"rv32imfad", "rv32im_fa_d", "rv32im2p0fad", "rv32i2p1m2p0fad"}) {
    auto MaybeISAInfo = RISCVISAInfo::parseArchString(Input, true);
    ASSERT_THAT_EXPECTED(MaybeISAInfo, Succeeded());
    const auto &Exts = (*MaybeISAInfo)->getExtensions();
    EXPECT_EQ(Exts.size(), 9UL);
    EXPECT_EQ(Exts.count("i"), 1U);
    EXPECT_EQ(Exts.count("m"), 1U);
    EXPECT_EQ(Exts.count("f"), 1U);
    EXPECT_EQ(Exts.count("a"), 1U);
    EXPECT_EQ(Exts.count("d"), 1U);
    EXPECT_EQ(Exts.count("zicsr"), 1U);
    EXPECT_EQ(Exts.count("zmmul"), 1U);
    EXPECT_EQ(Exts.count("zaamo"), 1U);
    EXPECT_EQ(Exts.count("zalrsc"), 1U);
  }
}

TEST(ParseArchString, AcceptsRelaxMixedLetterExtensions) {
  for (StringRef Input :
       {"rv32i_zihintntl_m_a_f_d_svinval", "rv32izihintntl_mafdsvinval",
        "rv32i_zihintntl_mafd_svinval"}) {
    auto MaybeISAInfo = RISCVISAInfo::parseArchString(Input, true);
    ASSERT_THAT_EXPECTED(MaybeISAInfo, Succeeded());
    const auto &Exts = (*MaybeISAInfo)->getExtensions();
    EXPECT_EQ(Exts.size(), 11UL);
    EXPECT_EQ(Exts.count("i"), 1U);
    EXPECT_EQ(Exts.count("m"), 1U);
    EXPECT_EQ(Exts.count("a"), 1U);
    EXPECT_EQ(Exts.count("f"), 1U);
    EXPECT_EQ(Exts.count("d"), 1U);
    EXPECT_EQ(Exts.count("zihintntl"), 1U);
    EXPECT_EQ(Exts.count("svinval"), 1U);
    EXPECT_EQ(Exts.count("zicsr"), 1U);
    EXPECT_EQ(Exts.count("zmmul"), 1U);
    EXPECT_EQ(Exts.count("zaamo"), 1U);
    EXPECT_EQ(Exts.count("zalrsc"), 1U);
  }
}

TEST(ParseArchString, AcceptsAmbiguousFromRelaxExtensions) {
  for (StringRef Input : {"rv32i_zba_m", "rv32izba_m", "rv32izba1p0_m2p0"}) {
    auto MaybeISAInfo = RISCVISAInfo::parseArchString(Input, true);
    ASSERT_THAT_EXPECTED(MaybeISAInfo, Succeeded());
    const auto &Exts = (*MaybeISAInfo)->getExtensions();
    EXPECT_EQ(Exts.size(), 4UL);
    EXPECT_EQ(Exts.count("i"), 1U);
    EXPECT_EQ(Exts.count("zba"), 1U);
    EXPECT_EQ(Exts.count("m"), 1U);
    EXPECT_EQ(Exts.count("zmmul"), 1U);
  }
  for (StringRef Input :
       {"rv32ia_zba_m", "rv32iazba_m", "rv32ia2p1zba1p0_m2p0"}) {
    auto MaybeISAInfo = RISCVISAInfo::parseArchString(Input, true);
    ASSERT_THAT_EXPECTED(MaybeISAInfo, Succeeded());
    const auto &Exts = (*MaybeISAInfo)->getExtensions();
    EXPECT_EQ(Exts.size(), 7UL);
    EXPECT_EQ(Exts.count("i"), 1U);
    EXPECT_EQ(Exts.count("zba"), 1U);
    EXPECT_EQ(Exts.count("m"), 1U);
    EXPECT_EQ(Exts.count("a"), 1U);
    EXPECT_EQ(Exts.count("zmmul"), 1U);
    EXPECT_EQ(Exts.count("zaamo"), 1U);
    EXPECT_EQ(Exts.count("zalrsc"), 1U);
  }
}

TEST(ParseArchString, RejectsRelaxExtensionsNotStartWithEorIorG) {
  EXPECT_EQ(
      toString(RISCVISAInfo::parseArchString("rv32zba_im", true).takeError()),
      "first letter after 'rv32' should be 'e', 'i', 'g' or 'y'");
}

TEST(ParseArchString,
     RejectsMultiLetterExtensionFollowBySingleLetterExtensions) {
  for (StringRef Input : {"rv32izbam", "rv32i_zbam"})
    EXPECT_EQ(toString(RISCVISAInfo::parseArchString(Input, true).takeError()),
              "unsupported standard user-level extension 'zbam'");
  EXPECT_EQ(
      toString(RISCVISAInfo::parseArchString("rv32izbai_m", true).takeError()),
      "unsupported standard user-level extension 'zbai'");
  EXPECT_EQ(
      toString(RISCVISAInfo::parseArchString("rv32izbaim", true).takeError()),
      "unsupported standard user-level extension 'zbaim'");
  EXPECT_EQ(
      toString(
          RISCVISAInfo::parseArchString("rv32i_zba1p0m", true).takeError()),
      "unsupported standard user-level extension 'zba1p0m'");
}

TEST(ParseArchString, RejectsDoubleOrTrailingUnderscore) {
  EXPECT_EQ(
      toString(RISCVISAInfo::parseArchString("rv64i__m", true).takeError()),
      "extension name missing after separator '_'");

  for (StringRef Input :
       {"rv32ezicsr__zifencei", "rv32i_", "rv32izicsr_", "rv64im_"}) {
    EXPECT_EQ(toString(RISCVISAInfo::parseArchString(Input, true).takeError()),
              "extension name missing after separator '_'");
  }
}

TEST(ParseArchString, RejectsDuplicateExtensionNames) {
  // Zicsr/Zifencei are allowed to duplicate with "g".
  ASSERT_THAT_EXPECTED(RISCVISAInfo::parseArchString("rv64g_zicsr", true),
                       Succeeded());
  ASSERT_THAT_EXPECTED(RISCVISAInfo::parseArchString("rv64g_zifencei", true),
                       Succeeded());
  ASSERT_THAT_EXPECTED(
      RISCVISAInfo::parseArchString("rv64g_zicsr_zifencei", true), Succeeded());

  EXPECT_EQ(toString(RISCVISAInfo::parseArchString("rv64ii", true).takeError()),
            "invalid standard user-level extension 'i'");
  EXPECT_EQ(toString(RISCVISAInfo::parseArchString("rv32ee", true).takeError()),
            "invalid standard user-level extension 'e'");
  EXPECT_EQ(
      toString(RISCVISAInfo::parseArchString("rv64imm", true).takeError()),
      "duplicated standard user-level extension 'm'");
  EXPECT_EQ(
      toString(
          RISCVISAInfo::parseArchString("rv32i_zicsr_zicsr", true).takeError()),
      "duplicated standard user-level extension 'zicsr'");
}

TEST(ParseArchString,
     RejectsExperimentalExtensionsIfNotEnableExperimentalExtension) {
  EXPECT_EQ(
      toString(RISCVISAInfo::parseArchString("rv64izilx", false).takeError()),
      "requires '-menable-experimental-extensions' for experimental extension "
      "'zilx'");
}

TEST(ParseArchString,
     AcceptsExperimentalExtensionsIfEnableExperimentalExtension) {
  // Note: If zilx becomes none-experimental, this test will need
  // updating (and unfortunately, it will still pass). The failure of
  // RejectsExperimentalExtensionsIfNotEnableExperimentalExtension will
  // hopefully serve as a reminder to update.
  auto MaybeISAInfo = RISCVISAInfo::parseArchString("rv64izilx", true, false);
  ASSERT_THAT_EXPECTED(MaybeISAInfo, Succeeded());
  const auto &Exts = (*MaybeISAInfo)->getExtensions();
  EXPECT_EQ(Exts.size(), 2UL);
  EXPECT_EQ(Exts.count("zilx"), 1U);
  auto MaybeISAInfo2 = RISCVISAInfo::parseArchString("rv64izilx0p1", true);
  ASSERT_THAT_EXPECTED(MaybeISAInfo2, Succeeded());
  const auto &Exts2 = (*MaybeISAInfo2)->getExtensions();
  EXPECT_EQ(Exts2.size(), 2UL);
  EXPECT_EQ(Exts2.count("zilx"), 1U);
}

TEST(ParseArchString,
     RequiresExplicitVersionNumberForExperimentalExtensionByDefault) {
  EXPECT_EQ(
      toString(RISCVISAInfo::parseArchString("rv64izilx", true).takeError()),
      "experimental extension requires explicit version number `zilx`");
}

TEST(ParseArchString,
     AcceptsUnrecognizedVersionIfNotExperimentalExtensionVersionCheck) {
  auto MaybeISAInfo =
      RISCVISAInfo::parseArchString("rv64izilx9p9", true, false);
  ASSERT_THAT_EXPECTED(MaybeISAInfo, Succeeded());
  const auto &Exts = (*MaybeISAInfo)->getExtensions();
  EXPECT_EQ(Exts.size(), 2UL);
  EXPECT_TRUE(Exts.at("zilx") == (RISCVISAUtils::ExtensionVersion{9, 9}));
}

TEST(ParseArchString, RejectsUnrecognizedVersionForExperimentalExtension) {
  EXPECT_EQ(
      toString(RISCVISAInfo::parseArchString("rv64izilx9p9", true).takeError()),
      "unsupported version number 9.9 for experimental extension 'zilx' "
      "(this compiler supports 0.1)");
  EXPECT_EQ(
      toString(RISCVISAInfo::parseArchString("rv64y0p97", true).takeError()),
      "unsupported version number 0.97 for experimental extension 'y' "
      "(this compiler supports 0.911)");
}

TEST(ParseArchString, RejectsExtensionVersionForG) {
  for (StringRef Input : {"rv32g1c", "rv64g2p0"}) {
    EXPECT_EQ(toString(RISCVISAInfo::parseArchString(Input, true).takeError()),
              "version not supported for 'g'");
  }
}

TEST(ParseArchString, AddsImpliedExtensions) {
  // Does not attempt to exhaustively test all implications.
  auto MaybeRV64ID = RISCVISAInfo::parseArchString("rv64id", true);
  ASSERT_THAT_EXPECTED(MaybeRV64ID, Succeeded());
  const auto &ExtsRV64ID = (*MaybeRV64ID)->getExtensions();
  EXPECT_EQ(ExtsRV64ID.size(), 4UL);
  EXPECT_EQ(ExtsRV64ID.count("i"), 1U);
  EXPECT_EQ(ExtsRV64ID.count("f"), 1U);
  EXPECT_EQ(ExtsRV64ID.count("d"), 1U);
  EXPECT_EQ(ExtsRV64ID.count("zicsr"), 1U);

  auto MaybeRV32IZKN = RISCVISAInfo::parseArchString("rv64izkn", true);
  ASSERT_THAT_EXPECTED(MaybeRV32IZKN, Succeeded());
  const auto &ExtsRV32IZKN = (*MaybeRV32IZKN)->getExtensions();
  EXPECT_EQ(ExtsRV32IZKN.size(), 8UL);
  EXPECT_EQ(ExtsRV32IZKN.count("i"), 1U);
  EXPECT_EQ(ExtsRV32IZKN.count("zbkb"), 1U);
  EXPECT_EQ(ExtsRV32IZKN.count("zbkc"), 1U);
  EXPECT_EQ(ExtsRV32IZKN.count("zbkx"), 1U);
  EXPECT_EQ(ExtsRV32IZKN.count("zkne"), 1U);
  EXPECT_EQ(ExtsRV32IZKN.count("zknd"), 1U);
  EXPECT_EQ(ExtsRV32IZKN.count("zknh"), 1U);
  EXPECT_EQ(ExtsRV32IZKN.count("zkn"), 1U);
}

TEST(ParseArchString, RejectsConflictingExtensions) {
  for (StringRef Input : {"rv32ifzfinx", "rv64gzdinx"}) {
    EXPECT_EQ(toString(RISCVISAInfo::parseArchString(Input, true).takeError()),
              "'f' and 'zfinx' extensions are incompatible");
  }

  for (StringRef Input : {
           "rv32idc_zcmp1p0",
           "rv64idc_zcmp1p0",
           "rv32id_zcd1p0_zcmp1p0",
           "rv64id_zcd1p0_zcmp1p0",
       }) {
    EXPECT_EQ(toString(RISCVISAInfo::parseArchString(Input, true).takeError()),
              "'zcmp' and 'zcd' extensions are incompatible");
  }

  for (StringRef Input : {
           "rv32idc_zcmt1p0",
           "rv64idc_zcmt1p0",
           "rv32id_zcd1p0_zcmt1p0",
           "rv64id_zcd1p0_zcmt1p0",
       }) {
    EXPECT_EQ(toString(RISCVISAInfo::parseArchString(Input, true).takeError()),
              "'zcmt' and 'zcd' extensions are incompatible");
  }

  for (StringRef Input : {"rv32id_xwchc"}) {
    EXPECT_EQ(toString(RISCVISAInfo::parseArchString(Input, true).takeError()),
              "'d' and 'xwchc' extensions are incompatible");
  }

  for (StringRef Input : {"rv32i_zcb_xwchc"}) {
    EXPECT_EQ(toString(RISCVISAInfo::parseArchString(Input, true).takeError()),
              "'xwchc' and 'zcb' extensions are incompatible");
  }

  for (StringRef Input : {"rv32i_zcf_zclsd"}) {
    EXPECT_EQ(toString(RISCVISAInfo::parseArchString(Input, true).takeError()),
              "'zclsd' and 'zcf' extensions are incompatible");
  }

  // In these ISA strings, the non-rv32 extension should be last, after an
  // underscore.
  for (StringRef Input : {
           "rv64if_zcf",    "rv64i_zclsd",    "rv64i_zilsd",   "rv64i_xwchc",
           "rv64i_xqcia",   "rv64i_xqciac",   "rv64i_xqcibi",  "rv64i_xqcibm",
           "rv64i_xqcicli", "rv64i_xqcicm",   "rv64i_xqcics",  "rv64i_xqcicsr",
           "rv64i_xqciint", "rv64i_xqciio",   "rv64i_xqcilb",  "rv64i_xqcili",
           "rv64i_xqcilia", "rv64i_xqcilo",   "rv64i_xqcilsm", "rv64i_xqcisim",
           "rv64i_xqcisls", "rv64i_xqcisync", "rv64i_xqci",
       }) {

    auto [_, ConflictingExt] = Input.rsplit('_');
    std::string Error =
        toString(RISCVISAInfo::parseArchString(Input, true).takeError());

    EXPECT_THAT(Error, ::testing::EndsWith("' is only supported for 'rv32'"));
    EXPECT_THAT(Error, ::testing::HasSubstr(ConflictingExt));
  }
  EXPECT_EQ(
      toString(
          RISCVISAInfo::parseArchString("rv32i_zcy0p911", true).takeError()),
      "'zcy' requires 'y' extension to also be specified");
  EXPECT_EQ(toString(RISCVISAInfo::parseArchString(
                         "rv64i_zyhybrid0p911_zcy0p911", true)
                         .takeError()),
            "'zcy' requires 'y' extension to also be specified");
  EXPECT_EQ(
      toString(RISCVISAInfo::parseArchString("rv32y0p911_zcf_zcy0p911", true)
                   .takeError()),
      "'zcf' and 'zcy' extensions are incompatible");
  EXPECT_EQ(
      toString(RISCVISAInfo::parseArchString("rv32y0p911_zclsd_zcy0p911", true)
                   .takeError()),
      "'zclsd' and 'zcy' extensions are incompatible");
  EXPECT_EQ(
      toString(RISCVISAInfo::parseArchString("rv64y0p911_zcd_zcy0p911", true)
                   .takeError()),
      "'zcd' and 'zcy' extensions are incompatible");
  EXPECT_EQ(
      toString(RISCVISAInfo::parseArchString("rv64y0p911_zcy0p911_zcmp", true)
                   .takeError()),
      "'zcmp' and 'zcy' extensions are incompatible");
  EXPECT_EQ(
      toString(RISCVISAInfo::parseArchString("rv64y0p911_zcy0p911_zcmt", true)
                   .takeError()),
      "'zcmt' and 'zcy' extensions are incompatible");
  EXPECT_EQ(
      toString(RISCVISAInfo::parseArchString("rv64y0p911_zcy0p911_xqccmp", true)
                   .takeError()),
      "'xqccmp' and 'zcy' extensions are incompatible");
  // On RV64Y, Zce implies Zcy instead of Zcmp/Zcmt, so explicitly requesting
  // Zcmt alongside Zce conflicts with Zcy. This behaves the same as enabling
  // Zcd and Zce on RVI (conflict via Zcmt).
  EXPECT_EQ(toString(RISCVISAInfo::parseArchString("rv64y0p911_zce_zcmt", true)
                         .takeError()),
            "'zcmt' and 'zcy' extensions are incompatible");
  EXPECT_EQ(
      toString(
          RISCVISAInfo::parseArchString("rv64i_zcd_zce", true).takeError()),
      "'zcmt' and 'zcd' extensions are incompatible");

  // In these ISA strings, the non-zcd extension should be last, after an
  // underscore.
  for (StringRef Input : {
           "rv32idc_xqciac",
           "rv32i_zcd_xqciac",
           "rv32idc_xqcicm",
           "rv32i_zcd_xqcicm",
           "rv32idc_xqccmp",
           "rv32i_zcd_xqccmp",
           "rv32idc_xqci",
           "rv32i_zcd_xqci",
       }) {

    auto [_, ConflictingExt] = Input.rsplit('_');
    std::string Error =
        toString(RISCVISAInfo::parseArchString(Input, true).takeError());

    EXPECT_THAT(Error,
                ::testing::EndsWith(" and 'zcd' extensions are incompatible"));
    EXPECT_THAT(Error, ::testing::HasSubstr(ConflictingExt));
  }

  for (StringRef Input : {"rv32idc_xqccmi0p2", "rv32i_zcd_xqccmi0p2"}) {
    EXPECT_EQ(toString(RISCVISAInfo::parseArchString(Input, true).takeError()),
              "'xqccmi' and 'zcd' extensions are incompatible");
  }

  for (StringRef Input : {"rv32i_zcmp_xqccmp0p3", "rv64i_zcmp_xqccmp0p3"}) {
    EXPECT_EQ(toString(RISCVISAInfo::parseArchString(Input, true).takeError()),
              "'zcmp' and 'xqccmp' extensions are incompatible");
  }

  for (StringRef Input : {"rv32i_zcmt_xqccmt0p1", "rv64i_zcmt_xqccmt0p1"}) {
    EXPECT_EQ(toString(RISCVISAInfo::parseArchString(Input, true).takeError()),
              "'zcmt' and 'xqccmt' extensions are incompatible");
  }
}

TEST(ParseArchString, MissingDepency) {
  for (StringRef Input : {"rv32i_zvl32b", "rv64i_zvl128b"}) {
    EXPECT_EQ(toString(RISCVISAInfo::parseArchString(Input, true).takeError()),
              "'zvl*b' requires 'v' or 'zve*' extension to also be specified");
  }

  // These all have an implication relationship, thus should pass
  for (StringRef Input : {
           "rv32i_zvbb",
           "rv32i_zvbc32e0p7",
           "rv32i_zvbc",
           "rv32i_zvkb",
           "rv32i_zvkg",
           "rv32i_zvkgs0p7",
           "rv32i_zvkned",
           "rv32i_zvknha",
           "rv32i_zvksed",
           "rv32i_zvksh",
           "rv32i_zvknhb",
       }) {
    EXPECT_EQ(toString(RISCVISAInfo::parseArchString(Input, true).takeError()),
              "");
  }

  EXPECT_EQ(toString(RISCVISAInfo::parseArchString("rv64i_xsfvfbfexp16e", true)
                         .takeError()),
            "'xsfvfbfexp16e' requires 'zvfbfmin' or 'zvfbfa' extension to also "
            "be specified");
}

TEST(ParseArchString, RejectsUnrecognizedProfileNames) {
  for (StringRef Input : {"rvi23u99", "rvz23u64", "rva99u32"}) {
    EXPECT_EQ(
        toString(RISCVISAInfo::parseArchString(Input, true).takeError()),
        "string must begin with rv32{i,e,g,y}, rv64{i,e,g,y}, or a supported "
        "profile name");
  }
}

TEST(ParseArchString, RejectsProfilesWithUnseparatedExtraExtensions) {
  for (StringRef Input : {"rvi20u32m", "rvi20u64c"}) {
    EXPECT_EQ(toString(RISCVISAInfo::parseArchString(Input, true).takeError()),
              "additional extensions must be after separator '_'");
  }
}

TEST(ParseArchString, AcceptsBareProfileNames) {
  auto MaybeRVA20U64 = RISCVISAInfo::parseArchString("rva20u64", true);
  ASSERT_THAT_EXPECTED(MaybeRVA20U64, Succeeded());
  const auto &Exts = (*MaybeRVA20U64)->getExtensions();
  EXPECT_EQ(Exts.size(), 18UL);
  EXPECT_EQ(Exts.count("i"), 1U);
  EXPECT_EQ(Exts.count("m"), 1U);
  EXPECT_EQ(Exts.count("f"), 1U);
  EXPECT_EQ(Exts.count("a"), 1U);
  EXPECT_EQ(Exts.count("d"), 1U);
  EXPECT_EQ(Exts.count("c"), 1U);
  EXPECT_EQ(Exts.count("za128rs"), 1U);
  EXPECT_EQ(Exts.count("zicntr"), 1U);
  EXPECT_EQ(Exts.count("ziccif"), 1U);
  EXPECT_EQ(Exts.count("zicsr"), 1U);
  EXPECT_EQ(Exts.count("ziccrse"), 1U);
  EXPECT_EQ(Exts.count("ziccamoa"), 1U);
  EXPECT_EQ(Exts.count("zicclsm"), 1U);
  EXPECT_EQ(Exts.count("zmmul"), 1U);
  EXPECT_EQ(Exts.count("zaamo"), 1U);
  EXPECT_EQ(Exts.count("zalrsc"), 1U);
  EXPECT_EQ(Exts.count("zca"), 1U);
  EXPECT_EQ(Exts.count("zcd"), 1U);

  auto MaybeRVA23U64 = RISCVISAInfo::parseArchString("rva23u64", true);
  ASSERT_THAT_EXPECTED(MaybeRVA23U64, Succeeded());
  EXPECT_GT((*MaybeRVA23U64)->getExtensions().size(), 13UL);
}

TEST(ParseArchSTring, AcceptsProfileNamesWithSeparatedAdditionalExtensions) {
  auto MaybeRVI20U64 = RISCVISAInfo::parseArchString("rvi20u64_m_zba", true);
  ASSERT_THAT_EXPECTED(MaybeRVI20U64, Succeeded());
  const auto &Exts = (*MaybeRVI20U64)->getExtensions();
  EXPECT_EQ(Exts.size(), 4UL);
  EXPECT_EQ(Exts.count("i"), 1U);
  EXPECT_EQ(Exts.count("m"), 1U);
  EXPECT_EQ(Exts.count("zba"), 1U);
  EXPECT_EQ(Exts.count("zmmul"), 1U);
}

TEST(ParseArchString,
     RejectsProfilesWithAdditionalExtensionsGivenAlreadyInProfile) {
  // This test was added to document the current behaviour. Discussion isn't
  // believed to have taken place about if this is desirable or not.
  EXPECT_EQ(
      toString(
          RISCVISAInfo::parseArchString("rva20u64_zicntr", true).takeError()),
      "duplicated standard user-level extension 'zicntr'");
}

TEST(ParseArchString,
     RejectsExperimentalProfilesIfEnableExperimentalExtensionsNotSet) {
  EXPECT_EQ(
      toString(RISCVISAInfo::parseArchString("rvm23u32", false).takeError()),
      "requires '-menable-experimental-extensions' for profile 'rvm23u32'");
}

TEST(ToFeatures, IIsDroppedAndExperimentalExtensionsArePrefixed) {
  auto MaybeISAInfo1 =
      RISCVISAInfo::parseArchString("rv64im_zalasr", true, false);
  ASSERT_THAT_EXPECTED(MaybeISAInfo1, Succeeded());
  EXPECT_THAT((*MaybeISAInfo1)->toFeatures(),
              ElementsAre("+i", "+m", "+zmmul", "+zalasr"));

  auto MaybeISAInfo2 =
      RISCVISAInfo::parseArchString("rv32e_zalasr", true, false);
  ASSERT_THAT_EXPECTED(MaybeISAInfo2, Succeeded());
  EXPECT_THAT((*MaybeISAInfo2)->toFeatures(), ElementsAre("+e", "+zalasr"));
}

TEST(ToFeatures, UnsupportedExtensionsAreDropped) {
  auto MaybeISAInfo =
      RISCVISAInfo::parseNormalizedArchString("rv64i2p0_m2p0_xmadeup1p0");
  ASSERT_THAT_EXPECTED(MaybeISAInfo, Succeeded());
  EXPECT_THAT((*MaybeISAInfo)->toFeatures(), ElementsAre("+i", "+m"));
}

TEST(ToFeatures, UnsupportedExtensionsAreKeptIfIgnoreUnknownIsFalse) {
  auto MaybeISAInfo =
      RISCVISAInfo::parseNormalizedArchString("rv64i2p0_m2p0_xmadeup1p0");
  ASSERT_THAT_EXPECTED(MaybeISAInfo, Succeeded());
  EXPECT_THAT((*MaybeISAInfo)->toFeatures(false, false),
              ElementsAre("+i", "+m", "+xmadeup"));
}

TEST(ToFeatures, AddAllExtensionsAddsNegativeExtensions) {
  auto MaybeISAInfo = RISCVISAInfo::parseNormalizedArchString("rv64i2p0_m2p0");
  ASSERT_THAT_EXPECTED(MaybeISAInfo, Succeeded());

  auto Features = (*MaybeISAInfo)->toFeatures(true);
  EXPECT_GT(Features.size(), 2UL);
  EXPECT_EQ(Features[0], "+i");
  EXPECT_EQ(Features[1], "+m");
  // Every feature after should be a negative feature
  for (auto &NegativeExt : llvm::drop_begin(Features, 2))
    EXPECT_TRUE(NegativeExt.substr(0, 1) == "-");
}

TEST(OrderedExtensionMap, ExtensionsAreCorrectlyOrdered) {
  RISCVISAUtils::OrderedExtensionMap Exts;
  for (auto ExtName : {"y", "l", "m", "c", "i", "xfoo", "xbar", "sfoo", "sbar",
                       "zmfoo", "zzfoo", "zfinx", "zicsr"})
    Exts[ExtName] = {1, 0};

  std::vector<std::string> ExtNames;
  for (const auto &Ext : Exts)
    ExtNames.push_back(Ext.first);

  // FIXME: 'l' should be ordered after 'i', 'm', 'c'.
  EXPECT_THAT(ExtNames,
              ElementsAre("i", "y", "m", "l", "c", "zicsr", "zmfoo", "zfinx",
                          "zzfoo", "sbar", "sfoo", "xbar", "xfoo"));
  EXPECT_NE(Exts.find(StringRef("zicsr")), Exts.end());
}

TEST(ParseArchString, ZceImplication) {
  // RV32 Zce without F/D: Zca implies C
  auto MaybeRV32IZce = RISCVISAInfo::parseArchString("rv32izce", true);
  ASSERT_THAT_EXPECTED(MaybeRV32IZce, Succeeded());
  const auto &ExtsRV32IZce = (*MaybeRV32IZce)->getExtensions();
  EXPECT_EQ(ExtsRV32IZce.size(), 8UL);
  EXPECT_EQ(ExtsRV32IZce.count("i"), 1U);
  EXPECT_EQ(ExtsRV32IZce.count("c"), 1U);
  EXPECT_EQ(ExtsRV32IZce.count("zicsr"), 1U);
  EXPECT_EQ(ExtsRV32IZce.count("zca"), 1U);
  EXPECT_EQ(ExtsRV32IZce.count("zcb"), 1U);
  EXPECT_EQ(ExtsRV32IZce.count("zce"), 1U);
  EXPECT_EQ(ExtsRV32IZce.count("zcmp"), 1U);
  EXPECT_EQ(ExtsRV32IZce.count("zcmt"), 1U);

  // RV32 Zce with F (no D): Zca + Zcf implies C
  auto MaybeRV32IFZce = RISCVISAInfo::parseArchString("rv32ifzce", true);
  ASSERT_THAT_EXPECTED(MaybeRV32IFZce, Succeeded());
  const auto &ExtsRV32IFZce = (*MaybeRV32IFZce)->getExtensions();
  EXPECT_EQ(ExtsRV32IFZce.size(), 10UL);
  EXPECT_EQ(ExtsRV32IFZce.count("i"), 1U);
  EXPECT_EQ(ExtsRV32IFZce.count("c"), 1U);
  EXPECT_EQ(ExtsRV32IFZce.count("zicsr"), 1U);
  EXPECT_EQ(ExtsRV32IFZce.count("f"), 1U);
  EXPECT_EQ(ExtsRV32IFZce.count("zca"), 1U);
  EXPECT_EQ(ExtsRV32IFZce.count("zcb"), 1U);
  EXPECT_EQ(ExtsRV32IFZce.count("zce"), 1U);
  EXPECT_EQ(ExtsRV32IFZce.count("zcf"), 1U);
  EXPECT_EQ(ExtsRV32IFZce.count("zcmp"), 1U);
  EXPECT_EQ(ExtsRV32IFZce.count("zcmt"), 1U);

  // RV32 Zce with D: has Zcf but not Zcd, so no C
  auto MaybeRV32IDZce = RISCVISAInfo::parseArchString("rv32idzce", true);
  ASSERT_THAT_EXPECTED(MaybeRV32IDZce, Succeeded());
  const auto &ExtsRV32IDZce = (*MaybeRV32IDZce)->getExtensions();
  EXPECT_EQ(ExtsRV32IDZce.size(), 10UL);
  EXPECT_EQ(ExtsRV32IDZce.count("i"), 1U);
  EXPECT_EQ(ExtsRV32IDZce.count("c"), 0U);
  EXPECT_EQ(ExtsRV32IDZce.count("zicsr"), 1U);
  EXPECT_EQ(ExtsRV32IDZce.count("f"), 1U);
  EXPECT_EQ(ExtsRV32IDZce.count("d"), 1U);
  EXPECT_EQ(ExtsRV32IDZce.count("zca"), 1U);
  EXPECT_EQ(ExtsRV32IDZce.count("zcb"), 1U);
  EXPECT_EQ(ExtsRV32IDZce.count("zce"), 1U);
  EXPECT_EQ(ExtsRV32IDZce.count("zcf"), 1U);
  EXPECT_EQ(ExtsRV32IDZce.count("zcmp"), 1U);
  EXPECT_EQ(ExtsRV32IDZce.count("zcmt"), 1U);

  // RV64 Zce without F/D: Zca implies C
  auto MaybeRV64IZce = RISCVISAInfo::parseArchString("rv64izce", true);
  ASSERT_THAT_EXPECTED(MaybeRV64IZce, Succeeded());
  const auto &ExtsRV64IZce = (*MaybeRV64IZce)->getExtensions();
  EXPECT_EQ(ExtsRV64IZce.size(), 8UL);
  EXPECT_EQ(ExtsRV64IZce.count("i"), 1U);
  EXPECT_EQ(ExtsRV64IZce.count("c"), 1U);
  EXPECT_EQ(ExtsRV64IZce.count("zicsr"), 1U);
  EXPECT_EQ(ExtsRV64IZce.count("zca"), 1U);
  EXPECT_EQ(ExtsRV64IZce.count("zcb"), 1U);
  EXPECT_EQ(ExtsRV64IZce.count("zce"), 1U);
  EXPECT_EQ(ExtsRV64IZce.count("zcmp"), 1U);
  EXPECT_EQ(ExtsRV64IZce.count("zcmt"), 1U);

  // RV64 Zce with F (no D): Zca implies C (Zcf not relevant on RV64)
  auto MaybeRV64IFZce = RISCVISAInfo::parseArchString("rv64ifzce", true);
  ASSERT_THAT_EXPECTED(MaybeRV64IFZce, Succeeded());
  const auto &ExtsRV64IFZce = (*MaybeRV64IFZce)->getExtensions();
  EXPECT_EQ(ExtsRV64IFZce.size(), 9UL);
  EXPECT_EQ(ExtsRV64IFZce.count("i"), 1U);
  EXPECT_EQ(ExtsRV64IFZce.count("c"), 1U);
  EXPECT_EQ(ExtsRV64IFZce.count("zicsr"), 1U);
  EXPECT_EQ(ExtsRV64IFZce.count("f"), 1U);
  EXPECT_EQ(ExtsRV64IFZce.count("zca"), 1U);
  EXPECT_EQ(ExtsRV64IFZce.count("zcb"), 1U);
  EXPECT_EQ(ExtsRV64IFZce.count("zce"), 1U);
  EXPECT_EQ(ExtsRV64IFZce.count("zcmp"), 1U);
  EXPECT_EQ(ExtsRV64IFZce.count("zcmt"), 1U);

  // RV64 Zce with D: has no Zcd, so no C
  auto MaybeRV64IDZce = RISCVISAInfo::parseArchString("rv64idzce", true);
  ASSERT_THAT_EXPECTED(MaybeRV64IDZce, Succeeded());
  const auto &ExtsRV64IDZce = (*MaybeRV64IDZce)->getExtensions();
  EXPECT_EQ(ExtsRV64IDZce.size(), 9UL);
  EXPECT_EQ(ExtsRV64IDZce.count("i"), 1U);
  EXPECT_EQ(ExtsRV64IDZce.count("c"), 0U);
  EXPECT_EQ(ExtsRV64IDZce.count("zicsr"), 1U);
  EXPECT_EQ(ExtsRV64IDZce.count("f"), 1U);
  EXPECT_EQ(ExtsRV64IDZce.count("d"), 1U);
  EXPECT_EQ(ExtsRV64IDZce.count("zca"), 1U);
  EXPECT_EQ(ExtsRV64IDZce.count("zcb"), 1U);
  EXPECT_EQ(ExtsRV64IDZce.count("zce"), 1U);
  EXPECT_EQ(ExtsRV64IDZce.count("zcmp"), 1U);
  EXPECT_EQ(ExtsRV64IDZce.count("zcmt"), 1U);

  // RV32Y Zce: implies zcy (and c via zca + zcy), zcmp/zcmt compatible.
  auto MaybeRV32YZce = RISCVISAInfo::parseArchString("rv32y0p911_zce", true);
  ASSERT_THAT_EXPECTED(MaybeRV32YZce, Succeeded());
  const auto &ExtsRV32YZce = (*MaybeRV32YZce)->getExtensions();
  EXPECT_EQ(ExtsRV32YZce.size(), 10UL);
  EXPECT_EQ(ExtsRV32YZce.count("i"), 1U);
  EXPECT_EQ(ExtsRV32YZce.count("y"), 1U);
  EXPECT_EQ(ExtsRV32YZce.count("c"), 1U);
  EXPECT_EQ(ExtsRV32YZce.count("zicsr"), 1U);
  EXPECT_EQ(ExtsRV32YZce.count("zca"), 1U);
  EXPECT_EQ(ExtsRV32YZce.count("zcb"), 1U);
  EXPECT_EQ(ExtsRV32YZce.count("zce"), 1U);
  EXPECT_EQ(ExtsRV32YZce.count("zcmp"), 1U);
  EXPECT_EQ(ExtsRV32YZce.count("zcmt"), 1U);
  EXPECT_EQ(ExtsRV32YZce.count("zcy"), 1U);

  // RV32Y Zce with F: implies zcy rather than zcf.
  auto MaybeRV32YFZce = RISCVISAInfo::parseArchString("rv32y0p911_f_zce", true);
  ASSERT_THAT_EXPECTED(MaybeRV32YFZce, Succeeded());
  const auto &ExtsRV32YFZce = (*MaybeRV32YFZce)->getExtensions();
  EXPECT_EQ(ExtsRV32YFZce.size(), 11UL);
  EXPECT_EQ(ExtsRV32YFZce.count("i"), 1U);
  EXPECT_EQ(ExtsRV32YFZce.count("y"), 1U);
  EXPECT_EQ(ExtsRV32YFZce.count("c"), 1U);
  EXPECT_EQ(ExtsRV32YFZce.count("zicsr"), 1U);
  EXPECT_EQ(ExtsRV32YFZce.count("f"), 1U);
  EXPECT_EQ(ExtsRV32YFZce.count("zca"), 1U);
  EXPECT_EQ(ExtsRV32YFZce.count("zcb"), 1U);
  EXPECT_EQ(ExtsRV32YFZce.count("zce"), 1U);
  EXPECT_EQ(ExtsRV32YFZce.count("zcf"), 0U);
  EXPECT_EQ(ExtsRV32YFZce.count("zcmp"), 1U);
  EXPECT_EQ(ExtsRV32YFZce.count("zcmt"), 1U);
  EXPECT_EQ(ExtsRV32YFZce.count("zcy"), 1U);

  // RV64Y Zce: implies zca, zcb, and zcy (and c via zca + zcy), but not
  // zcmp/zcmt since they conflict with zcy (and zcd is not implied by D).
  for (StringRef Input :
       {"rv64y0p911_zce", "rv64y0p911_f_zce", "rv64y0p911_f_d_zce"}) {
    auto ISAInfo = RISCVISAInfo::parseArchString(Input, true);
    ASSERT_THAT_EXPECTED(ISAInfo, Succeeded()) << Input;
    const auto &Exts = (*ISAInfo)->getExtensions();
    EXPECT_EQ(Exts.count("c"), 1U) << Input;
    EXPECT_EQ(Exts.count("zca"), 1U) << Input;
    EXPECT_EQ(Exts.count("zcb"), 1U) << Input;
    EXPECT_EQ(Exts.count("zce"), 1U) << Input;
    EXPECT_EQ(Exts.count("zcy"), 1U) << Input;
    EXPECT_EQ(Exts.count("zcmp"), 0U) << Input;
    EXPECT_EQ(Exts.count("zcmt"), 0U) << Input;
    EXPECT_EQ(Exts.count("zcd"), 0U) << Input;
  }

  // The same applies when enabling Zce via target features.
  auto MaybeRV64YZceFeatures =
      RISCVISAInfo::parseFeatures(64, {"+experimental-y", "+zce"});
  ASSERT_THAT_EXPECTED(MaybeRV64YZceFeatures, Succeeded());
  EXPECT_TRUE((*MaybeRV64YZceFeatures)->hasExtension("c"));
  EXPECT_TRUE((*MaybeRV64YZceFeatures)->hasExtension("zcy"));
  EXPECT_FALSE((*MaybeRV64YZceFeatures)->hasExtension("zcmp"));
  EXPECT_FALSE((*MaybeRV64YZceFeatures)->hasExtension("zcmt"));

  // Explicitly requesting Zcmp or Zcmt alongside RV64Y + Zce is an error.
  for (StringRef Input : {"rv64y0p911_zce_zcmp", "rv64y0p911_zce_zcmt"})
    EXPECT_THAT_EXPECTED(RISCVISAInfo::parseArchString(Input, true), Failed())
        << Input;
}

TEST(ParseArchString, ZcaImpliesC) {
  // Test Zca implies C behavior matching GCC PR119122

  // RV32 Zca alone implies C
  auto MaybeRV32IZca = RISCVISAInfo::parseArchString("rv32i_zca", true);
  ASSERT_THAT_EXPECTED(MaybeRV32IZca, Succeeded());
  const auto &ExtsRV32IZca = (*MaybeRV32IZca)->getExtensions();
  EXPECT_EQ(ExtsRV32IZca.count("c"), 1U);
  EXPECT_EQ(ExtsRV32IZca.count("zca"), 1U);

  // RV32 with F: Zca + Zcf implies C
  auto MaybeRV32IFZcaZcf =
      RISCVISAInfo::parseArchString("rv32if_zca_zcf", true);
  ASSERT_THAT_EXPECTED(MaybeRV32IFZcaZcf, Succeeded());
  const auto &ExtsRV32IFZcaZcf = (*MaybeRV32IFZcaZcf)->getExtensions();
  EXPECT_EQ(ExtsRV32IFZcaZcf.count("c"), 1U);
  EXPECT_EQ(ExtsRV32IFZcaZcf.count("zca"), 1U);
  EXPECT_EQ(ExtsRV32IFZcaZcf.count("zcf"), 1U);

  // RV32 with F but no Zcf: no C
  auto MaybeRV32IFZca = RISCVISAInfo::parseArchString("rv32if_zca", true);
  ASSERT_THAT_EXPECTED(MaybeRV32IFZca, Succeeded());
  const auto &ExtsRV32IFZca = (*MaybeRV32IFZca)->getExtensions();
  EXPECT_EQ(ExtsRV32IFZca.count("c"), 0U);
  EXPECT_EQ(ExtsRV32IFZca.count("zca"), 1U);

  // RV32 with D: Zca + Zcf + Zcd implies C
  auto MaybeRV32IDZcaZcfZcd =
      RISCVISAInfo::parseArchString("rv32ifd_zca_zcf_zcd", true);
  ASSERT_THAT_EXPECTED(MaybeRV32IDZcaZcfZcd, Succeeded());
  const auto &ExtsRV32IDZcaZcfZcd = (*MaybeRV32IDZcaZcfZcd)->getExtensions();
  EXPECT_EQ(ExtsRV32IDZcaZcfZcd.count("c"), 1U);
  EXPECT_EQ(ExtsRV32IDZcaZcfZcd.count("zca"), 1U);
  EXPECT_EQ(ExtsRV32IDZcaZcfZcd.count("zcf"), 1U);
  EXPECT_EQ(ExtsRV32IDZcaZcfZcd.count("zcd"), 1U);

  // RV32 with D but no Zcd: no C
  auto MaybeRV32IDZcaZcf =
      RISCVISAInfo::parseArchString("rv32ifd_zca_zcf", true);
  ASSERT_THAT_EXPECTED(MaybeRV32IDZcaZcf, Succeeded());
  const auto &ExtsRV32IDZcaZcf = (*MaybeRV32IDZcaZcf)->getExtensions();
  EXPECT_EQ(ExtsRV32IDZcaZcf.count("c"), 0U);

  // RV64 Zca alone implies C
  auto MaybeRV64IZca = RISCVISAInfo::parseArchString("rv64i_zca", true);
  ASSERT_THAT_EXPECTED(MaybeRV64IZca, Succeeded());
  const auto &ExtsRV64IZca = (*MaybeRV64IZca)->getExtensions();
  EXPECT_EQ(ExtsRV64IZca.count("c"), 1U);
  EXPECT_EQ(ExtsRV64IZca.count("zca"), 1U);

  // RV64 with D: Zca + Zcd implies C
  auto MaybeRV64IDZcaZcd =
      RISCVISAInfo::parseArchString("rv64ifd_zca_zcd", true);
  ASSERT_THAT_EXPECTED(MaybeRV64IDZcaZcd, Succeeded());
  const auto &ExtsRV64IDZcaZcd = (*MaybeRV64IDZcaZcd)->getExtensions();
  EXPECT_EQ(ExtsRV64IDZcaZcd.count("c"), 1U);
  EXPECT_EQ(ExtsRV64IDZcaZcd.count("zca"), 1U);
  EXPECT_EQ(ExtsRV64IDZcaZcd.count("zcd"), 1U);

  // RV64 with D but no Zcd: no C
  auto MaybeRV64IDZca = RISCVISAInfo::parseArchString("rv64ifd_zca", true);
  ASSERT_THAT_EXPECTED(MaybeRV64IDZca, Succeeded());
  const auto &ExtsRV64IDZca = (*MaybeRV64IDZca)->getExtensions();
  EXPECT_EQ(ExtsRV64IDZca.count("c"), 0U);
}

TEST(ParseArchString, RVYZcaZcyImpliesC) {
  // Without Zcy, Zca (and Zcf/Zclsd/Zcd/Zcmp/Zcmt) on RV32Y/RV64Y are valid
  // but do not imply C.
  for (StringRef Input :
       {"rv32y_zca", "rv32yf_zca", "rv32yf_zca_zcf", "rv32y_zclsd",
        "rv32yfd_zca_zcd", "rv64y_zca", "rv64yf_zca", "rv64yfd_zca",
        "rv64yfd_zca_zcd", "rv64y_zca_zcmp", "rv64y_zca_zcmt"}) {
    auto ISAInfo = RISCVISAInfo::parseArchString(Input, true, false);
    ASSERT_THAT_EXPECTED(ISAInfo, Succeeded());
    const auto &Exts = (*ISAInfo)->getExtensions();
    EXPECT_EQ(Exts.count("c"), 0U) << Input;
    EXPECT_EQ(Exts.count("zca"), 1U) << Input;
    EXPECT_EQ(Exts.count("zcy"), 0U) << Input;
  }

  // RV32Y without D (maybe with F): Zca + Zcy implies C (Zcy implies Zca).
  for (StringRef Input :
       {"rv32y_zca_zcy", "rv32y_zcy", "rv32yf_zca_zcy", "rv32yf_zcy"}) {
    auto ISAInfo = RISCVISAInfo::parseArchString(Input, true, false);
    ASSERT_THAT_EXPECTED(ISAInfo, Succeeded());
    const auto &Exts = (*ISAInfo)->getExtensions();
    EXPECT_EQ(Exts.count("c"), 1U);
    EXPECT_EQ(Exts.count("zca"), 1U);
    EXPECT_EQ(Exts.count("zcy"), 1U);
    EXPECT_EQ(Exts.count("zcf"), 0U);
    EXPECT_EQ(Exts.count("zcd"), 0U);
  }
  // RV32Y with D: Zca + Zcy + Zcd implies C.
  for (StringRef Input : {"rv32yfd_zca_zcd_zcy", "rv32yfd_zcd_zcy"}) {
    auto MaybeRV32YDZcaZcd = RISCVISAInfo::parseArchString(Input, true, false);
    ASSERT_THAT_EXPECTED(MaybeRV32YDZcaZcd, Succeeded());
    const auto &ExtsRV32YDZcaZcd = (*MaybeRV32YDZcaZcd)->getExtensions();
    EXPECT_EQ(ExtsRV32YDZcaZcd.count("c"), 1U);
    EXPECT_EQ(ExtsRV32YDZcaZcd.count("zca"), 1U);
    EXPECT_EQ(ExtsRV32YDZcaZcd.count("zcy"), 1U);
    EXPECT_EQ(ExtsRV32YDZcaZcd.count("zcf"), 0U);
    EXPECT_EQ(ExtsRV32YDZcaZcd.count("zcd"), 1U);
  }
  // RV32Y with D + Zcy but no Zcd: no C.
  for (StringRef Input : {"rv32yfd_zca_zcy", "rv32yfd_zcy"}) {
    auto MaybeRV32YDZca = RISCVISAInfo::parseArchString(Input, true, false);
    ASSERT_THAT_EXPECTED(MaybeRV32YDZca, Succeeded());
    const auto &ExtsRV32YDZca = (*MaybeRV32YDZca)->getExtensions();
    EXPECT_EQ(ExtsRV32YDZca.count("c"), 0U);
    EXPECT_EQ(ExtsRV32YDZca.count("zca"), 1U);
    EXPECT_EQ(ExtsRV32YDZca.count("zcy"), 1U);
    EXPECT_EQ(ExtsRV32YDZca.count("zcf"), 0U);
    EXPECT_EQ(ExtsRV32YDZca.count("zcd"), 0U);
  }

  // RV64Y: Zca + Zcy always implies C (regardless of F/D).
  for (StringRef Input :
       {"rv64y_zca_zcy", "rv64y_zcy", "rv64yf_zca_zcy", "rv64yfd_zca_zcy"}) {
    auto ISAInfo = RISCVISAInfo::parseArchString(Input, true, false);
    ASSERT_THAT_EXPECTED(ISAInfo, Succeeded());
    const auto &Exts = (*ISAInfo)->getExtensions();
    EXPECT_EQ(Exts.count("c"), 1U);
    EXPECT_EQ(Exts.count("zca"), 1U);
    EXPECT_EQ(Exts.count("zcy"), 1U);
    EXPECT_EQ(Exts.count("zcf"), 0U);
    EXPECT_EQ(Exts.count("zcd"), 0U);
  }
}

TEST(ParseArchString, RVYFeatureImplicationC) {
  // rv32y + c + f should imply zcy, and not zcf
  auto MaybeISAInfo =
      RISCVISAInfo::parseFeatures(32, {"+experimental-y", "+c", "+f"});
  ASSERT_THAT_EXPECTED(MaybeISAInfo, Succeeded());
  EXPECT_TRUE((*MaybeISAInfo)->hasExtension("zca"));
  EXPECT_TRUE((*MaybeISAInfo)->hasExtension("zcy"));
  EXPECT_FALSE((*MaybeISAInfo)->hasExtension("zcf"));
  // rv32y + c + f + d should imply zcy and zcd, but not zcf
  MaybeISAInfo =
      RISCVISAInfo::parseFeatures(32, {"+experimental-y", "+c", "+f", "+d"});
  ASSERT_THAT_EXPECTED(MaybeISAInfo, Succeeded());
  EXPECT_TRUE((*MaybeISAInfo)->hasExtension("zca"));
  EXPECT_TRUE((*MaybeISAInfo)->hasExtension("zcy"));
  EXPECT_FALSE((*MaybeISAInfo)->hasExtension("zcf"));
  EXPECT_TRUE((*MaybeISAInfo)->hasExtension("zcd"));
  // rv64y + c + d should imply zcy, and not zcd
  MaybeISAInfo =
      RISCVISAInfo::parseFeatures(64, {"+experimental-y", "+c", "+d"});
  ASSERT_THAT_EXPECTED(MaybeISAInfo, Succeeded());
  EXPECT_TRUE((*MaybeISAInfo)->hasExtension("zca"));
  EXPECT_TRUE((*MaybeISAInfo)->hasExtension("zcy"));
  EXPECT_FALSE((*MaybeISAInfo)->hasExtension("zcd"));
}

static StringRef GetABIFromFeatures(unsigned XLen,
                                    std::vector<std::string> Features) {
  auto ISAInfo = RISCVISAInfo::parseFeatures(XLen, Features);
  EXPECT_THAT_EXPECTED(ISAInfo, Succeeded());
  return (*ISAInfo)->computeDefaultABI();
}

TEST(ComputeDefaultABI, SelectsExpectedABI) {
  EXPECT_EQ(GetABIFromFeatures(32, {}), "ilp32");
  EXPECT_EQ(GetABIFromFeatures(32, {"+f"}), "ilp32f");
  EXPECT_EQ(GetABIFromFeatures(32, {"+f", "+d"}), "ilp32d");
  EXPECT_EQ(GetABIFromFeatures(32, {"+e"}), "ilp32e");
  EXPECT_EQ(GetABIFromFeatures(64, {}), "lp64");
  EXPECT_EQ(GetABIFromFeatures(64, {"+f"}), "lp64f");
  EXPECT_EQ(GetABIFromFeatures(64, {"+f", "+d"}), "lp64d");
  EXPECT_EQ(GetABIFromFeatures(64, {"+e"}), "lp64e");

  // RVY targets default to the capability ABI.
  EXPECT_EQ(GetABIFromFeatures(32, {"+experimental-y"}), "il32pc64");
  EXPECT_EQ(GetABIFromFeatures(32, {"+experimental-y", "+f"}), "il32pc64f");
  EXPECT_EQ(GetABIFromFeatures(32, {"+experimental-y", "+f", "+d"}),
            "il32pc64d");
  EXPECT_EQ(GetABIFromFeatures(32, {"+experimental-y", "+e"}), "il32pc64e");
  EXPECT_EQ(GetABIFromFeatures(64, {"+experimental-y"}), "l64pc128");
  EXPECT_EQ(GetABIFromFeatures(64, {"+experimental-y", "+f"}), "l64pc128f");
  EXPECT_EQ(GetABIFromFeatures(64, {"+experimental-y", "+f", "+d"}),
            "l64pc128d");
  // RV64E has no capability ABI (yet).
  EXPECT_EQ(GetABIFromFeatures(64, {"+experimental-y", "+e"}), "lp64e");

  // CHERIoT always selects the cheriot ABI by default.
  EXPECT_EQ(GetABIFromFeatures(32, {"+xcheriot"}), "cheriot");
}

TEST(ParseArchString, ZcaZcbZcmpZcmtImpliesZce) {
  // Test Zca+Zcb+Zcmp+Zcmt implies Zce behavior.

  // RV32 Zca+Zcb+Zcmp+Zcmt without F implies Zce
  auto MaybeRV32IZcaZcbZcmpZcmt =
      RISCVISAInfo::parseArchString("rv32i_zca_zcb_zcmp_zcmt", true);
  ASSERT_THAT_EXPECTED(MaybeRV32IZcaZcbZcmpZcmt, Succeeded());
  const auto &ExtsRV32IZcaZcbZcmpZcmt =
      (*MaybeRV32IZcaZcbZcmpZcmt)->getExtensions();
  EXPECT_EQ(ExtsRV32IZcaZcbZcmpZcmt.size(), 8UL);
  EXPECT_EQ(ExtsRV32IZcaZcbZcmpZcmt.count("i"), 1U);
  EXPECT_EQ(ExtsRV32IZcaZcbZcmpZcmt.count("c"), 1U);
  EXPECT_EQ(ExtsRV32IZcaZcbZcmpZcmt.count("zicsr"), 1U);
  EXPECT_EQ(ExtsRV32IZcaZcbZcmpZcmt.count("zca"), 1U);
  EXPECT_EQ(ExtsRV32IZcaZcbZcmpZcmt.count("zcb"), 1U);
  EXPECT_EQ(ExtsRV32IZcaZcbZcmpZcmt.count("zce"), 1U);
  EXPECT_EQ(ExtsRV32IZcaZcbZcmpZcmt.count("zcmp"), 1U);
  EXPECT_EQ(ExtsRV32IZcaZcbZcmpZcmt.count("zcmt"), 1U);

  // RV32 Zca+Zcb+Zcmp+Zcmt with Zcf implies Zce
  auto MaybeRV32IZcaZcbZcfZcmpZcmt =
      RISCVISAInfo::parseArchString("rv32i_zca_zcb_zcf_zcmp_zcmt", true);
  ASSERT_THAT_EXPECTED(MaybeRV32IZcaZcbZcfZcmpZcmt, Succeeded());
  const auto &ExtsRV32IZcaZcbZcfZcmpZcmt =
      (*MaybeRV32IZcaZcbZcfZcmpZcmt)->getExtensions();
  EXPECT_EQ(ExtsRV32IZcaZcbZcfZcmpZcmt.size(), 10UL);
  EXPECT_EQ(ExtsRV32IZcaZcbZcfZcmpZcmt.count("i"), 1U);
  EXPECT_EQ(ExtsRV32IZcaZcbZcfZcmpZcmt.count("f"), 1U);
  EXPECT_EQ(ExtsRV32IZcaZcbZcfZcmpZcmt.count("c"), 1U);
  EXPECT_EQ(ExtsRV32IZcaZcbZcfZcmpZcmt.count("zicsr"), 1U);
  EXPECT_EQ(ExtsRV32IZcaZcbZcfZcmpZcmt.count("zca"), 1U);
  EXPECT_EQ(ExtsRV32IZcaZcbZcfZcmpZcmt.count("zcb"), 1U);
  EXPECT_EQ(ExtsRV32IZcaZcbZcfZcmpZcmt.count("zcf"), 1U);
  EXPECT_EQ(ExtsRV32IZcaZcbZcfZcmpZcmt.count("zce"), 1U);
  EXPECT_EQ(ExtsRV32IZcaZcbZcfZcmpZcmt.count("zcmp"), 1U);
  EXPECT_EQ(ExtsRV32IZcaZcbZcfZcmpZcmt.count("zcmt"), 1U);

  // RV32 with F but not Zcf, does not imply Zce
  auto MaybeRV32IFZcaZcbZcmpZcmt =
      RISCVISAInfo::parseArchString("rv32if_zca_zcb_zcmp_zcmt", true);
  ASSERT_THAT_EXPECTED(MaybeRV32IFZcaZcbZcmpZcmt, Succeeded());
  const auto &ExtsRV32IFZcaZcbZcfZcmpZcmt =
      (*MaybeRV32IFZcaZcbZcmpZcmt)->getExtensions();
  EXPECT_EQ(ExtsRV32IFZcaZcbZcfZcmpZcmt.size(), 7UL);
  EXPECT_EQ(ExtsRV32IFZcaZcbZcfZcmpZcmt.count("i"), 1U);
  EXPECT_EQ(ExtsRV32IFZcaZcbZcfZcmpZcmt.count("f"), 1U);
  EXPECT_EQ(ExtsRV32IFZcaZcbZcfZcmpZcmt.count("zicsr"), 1U);
  EXPECT_EQ(ExtsRV32IFZcaZcbZcfZcmpZcmt.count("zca"), 1U);
  EXPECT_EQ(ExtsRV32IFZcaZcbZcfZcmpZcmt.count("zcb"), 1U);
  EXPECT_EQ(ExtsRV32IFZcaZcbZcfZcmpZcmt.count("zcmp"), 1U);
  EXPECT_EQ(ExtsRV32IFZcaZcbZcfZcmpZcmt.count("zcmt"), 1U);

  // RV64 Zca+Zcb+Zcmp+Zcmt without F implies Zce
  auto MaybeRV64IZcaZcbZcmpZcmt =
      RISCVISAInfo::parseArchString("rv64i_zca_zcb_zcmp_zcmt", true);
  ASSERT_THAT_EXPECTED(MaybeRV64IZcaZcbZcmpZcmt, Succeeded());
  const auto &ExtsRV64IZcaZcbZcmpZcmt =
      (*MaybeRV64IZcaZcbZcmpZcmt)->getExtensions();
  EXPECT_EQ(ExtsRV64IZcaZcbZcmpZcmt.size(), 8UL);
  EXPECT_EQ(ExtsRV64IZcaZcbZcmpZcmt.count("i"), 1U);
  EXPECT_EQ(ExtsRV64IZcaZcbZcmpZcmt.count("c"), 1U);
  EXPECT_EQ(ExtsRV64IZcaZcbZcmpZcmt.count("zicsr"), 1U);
  EXPECT_EQ(ExtsRV64IZcaZcbZcmpZcmt.count("zca"), 1U);
  EXPECT_EQ(ExtsRV64IZcaZcbZcmpZcmt.count("zcb"), 1U);
  EXPECT_EQ(ExtsRV64IZcaZcbZcmpZcmt.count("zce"), 1U);
  EXPECT_EQ(ExtsRV64IZcaZcbZcmpZcmt.count("zcmp"), 1U);
  EXPECT_EQ(ExtsRV64IZcaZcbZcmpZcmt.count("zcmt"), 1U);

  // RV64 Zca+Zcb+Zcmp+Zcmt with F implies Zce
  auto MaybeRV64IFZcaZcbZcmpZcmt =
      RISCVISAInfo::parseArchString("rv64if_zca_zcb_zcmp_zcmt", true);
  ASSERT_THAT_EXPECTED(MaybeRV64IFZcaZcbZcmpZcmt, Succeeded());
  const auto &ExtsRV64IFZcaZcbZcmpZcmt =
      (*MaybeRV64IFZcaZcbZcmpZcmt)->getExtensions();
  EXPECT_EQ(ExtsRV64IFZcaZcbZcmpZcmt.size(), 9UL);
  EXPECT_EQ(ExtsRV64IFZcaZcbZcmpZcmt.count("i"), 1U);
  EXPECT_EQ(ExtsRV64IFZcaZcbZcmpZcmt.count("f"), 1U);
  EXPECT_EQ(ExtsRV64IFZcaZcbZcmpZcmt.count("c"), 1U);
  EXPECT_EQ(ExtsRV64IFZcaZcbZcmpZcmt.count("zicsr"), 1U);
  EXPECT_EQ(ExtsRV64IFZcaZcbZcmpZcmt.count("zca"), 1U);
  EXPECT_EQ(ExtsRV64IFZcaZcbZcmpZcmt.count("zcb"), 1U);
  EXPECT_EQ(ExtsRV64IFZcaZcbZcmpZcmt.count("zce"), 1U);
  EXPECT_EQ(ExtsRV64IFZcaZcbZcmpZcmt.count("zcmp"), 1U);
  EXPECT_EQ(ExtsRV64IFZcaZcbZcmpZcmt.count("zcmt"), 1U);

  // Without Zcy, Zca+Zcb+Zcmp+Zcmt on RV32Y/RV64Y does not imply Zce or C.
  for (StringRef Input :
       {"rv32y_zca_zcb_zcmp_zcmt", "rv32yf_zca_zcb_zcmp_zcmt",
        "rv32yfd_zca_zcb_zcmp_zcmt", "rv64y_zca_zcb_zcmp_zcmt"}) {
    auto ISAInfo = RISCVISAInfo::parseArchString(Input, true, false);
    ASSERT_THAT_EXPECTED(ISAInfo, Succeeded());
    const auto &Exts = (*ISAInfo)->getExtensions();
    EXPECT_EQ(Exts.count("zce"), 0U) << Input;
    EXPECT_EQ(Exts.count("c"), 0U) << Input;
    EXPECT_EQ(Exts.count("zcy"), 0U) << Input;
  }

  // RV32Y Zca+Zcy+Zcb+Zcmp+Zcmt implies Zce regardless of F.
  for (StringRef Input : {"rv32y_zcy_zcb_zcmp_zcmt", "rv32yf_zcy_zcb_zcmp_zcmt",
                          "rv32yfd_zcy_zcb_zcmp_zcmt"}) {
    auto ISAInfo = RISCVISAInfo::parseArchString(Input, true, false);
    ASSERT_THAT_EXPECTED(ISAInfo, Succeeded());
    const auto &Exts = (*ISAInfo)->getExtensions();
    EXPECT_EQ(Exts.count("i"), 1U);
    EXPECT_EQ(Exts.count("y"), 1U);
    EXPECT_EQ(Exts.count("c"), !Exts.count("d")); // Zcd missing
    EXPECT_EQ(Exts.count("zicsr"), 1U);
    EXPECT_EQ(Exts.count("zca"), 1U);
    EXPECT_EQ(Exts.count("zcb"), 1U);
    EXPECT_EQ(Exts.count("zce"), 1U);
    EXPECT_EQ(Exts.count("zcmp"), 1U);
    EXPECT_EQ(Exts.count("zcmt"), 1U);
    EXPECT_EQ(Exts.count("zcy"), 1U);
    EXPECT_EQ(Exts.size(), 10UL + Exts.count("f"));
  }

  // RV64Y Zca+Zcb+Zcy implies Zce (Zcmp/Zcmt are not part of Zce on RV64Y).
  for (StringRef Input :
       {"rv64y_zca_zcb_zcy", "rv64y_zcb_zcy", "rv64yfd_zcb_zcy"}) {
    auto ISAInfo = RISCVISAInfo::parseArchString(Input, true, false);
    ASSERT_THAT_EXPECTED(ISAInfo, Succeeded());
    const auto &Exts = (*ISAInfo)->getExtensions();
    EXPECT_EQ(Exts.count("c"), 1U) << Input;
    EXPECT_EQ(Exts.count("zce"), 1U) << Input;
    EXPECT_EQ(Exts.count("zcmp"), 0U) << Input;
    EXPECT_EQ(Exts.count("zcmt"), 0U) << Input;
  }
}

TEST(isSupportedExtensionWithVersion, AcceptsSingleExtensionWithVersion) {
  EXPECT_TRUE(RISCVISAInfo::isSupportedExtensionWithVersion("zbb1p0"));
  EXPECT_FALSE(RISCVISAInfo::isSupportedExtensionWithVersion("zbb"));
  EXPECT_FALSE(RISCVISAInfo::isSupportedExtensionWithVersion("zfoo1p0"));
  EXPECT_FALSE(RISCVISAInfo::isSupportedExtensionWithVersion("zfoo"));
  EXPECT_FALSE(RISCVISAInfo::isSupportedExtensionWithVersion(""));
  EXPECT_FALSE(RISCVISAInfo::isSupportedExtensionWithVersion("c2p0zbb1p0"));
}

TEST(getTargetFeatureForExtension, RetrieveTargetFeatureFromOneExt) {
  EXPECT_EQ(RISCVISAInfo::getTargetFeatureForExtension("zbb"), "zbb");
  EXPECT_EQ(RISCVISAInfo::getTargetFeatureForExtension("ztso1p0"), "ztso");
  EXPECT_EQ(RISCVISAInfo::getTargetFeatureForExtension("ztso"), "ztso");
  EXPECT_EQ(RISCVISAInfo::getTargetFeatureForExtension("zihintntl1234p4321"),
            "");
  EXPECT_EQ(RISCVISAInfo::getTargetFeatureForExtension("zfoo"), "");
  EXPECT_EQ(RISCVISAInfo::getTargetFeatureForExtension(""), "");
  EXPECT_EQ(RISCVISAInfo::getTargetFeatureForExtension("zbbzihintntl"), "");
}

TEST(RiscvExtensionsHelp, CheckExtensions) {
  // clang-format off
  std::string ExpectedOutput =
R"(All available -march extensions for RISC-V

    Name                 Version   Description
    i                    2.1       This is a long dummy description
    e                    2.0
    m                    2.0
    a                    2.1
    f                    2.2
    d                    2.2
    q                    2.2
    c                    2.0
    b                    1.0
    v                    1.0
    h                    1.0
    zibi                 1.0
    zic64b               1.0
    zicbom               1.0
    zicbop               1.0
    zicboz               1.0
    ziccamoa             1.0
    ziccamoc             1.0
    ziccid               1.0
    ziccif               1.0
    zicclsm              1.0
    ziccrse              1.0
    zicfiss              1.0
    zicntr               2.0
    zicond               1.0
    zicsr                2.0
    zifencei             2.0
    zihintntl            1.0
    zihintpause          2.0
    zihpm                2.0
    zilsd                1.0
    zimop                1.0
    zmmul                1.0
    za128rs              1.0
    za64rs               1.0
    zaamo                1.0
    zabha                1.0
    zacas                1.0
    zalasr               1.0
    zalrsc               1.0
    zama16b              1.0
    zawrs                1.0
    zfa                  1.0
    zfbfmin              1.0
    zfh                  1.0
    zfhmin               1.0
    zfinx                1.0
    zdinx                1.0
    zca                  1.0
    zcb                  1.0
    zcd                  1.0
    zce                  1.0
    zcf                  1.0
    zclsd                1.0
    zcmop                1.0
    zcmp                 1.0
    zcmt                 1.0
    zba                  1.0
    zbb                  1.0
    zbc                  1.0
    zbkb                 1.0
    zbkc                 1.0
    zbkx                 1.0
    zbs                  1.0
    zk                   1.0
    zkn                  1.0
    zknd                 1.0
    zkne                 1.0
    zknh                 1.0
    zkr                  1.0
    zks                  1.0
    zksed                1.0
    zksh                 1.0
    zkt                  1.0
    ztso                 1.0
    zvbb                 1.0
    zvbc                 1.0
    zve32f               1.0
    zve32x               1.0
    zve64d               1.0
    zve64f               1.0
    zve64x               1.0
    zvfbfmin             1.0
    zvfbfwma             1.0
    zvfh                 1.0
    zvfhmin              1.0
    zvkb                 1.0
    zvkg                 1.0
    zvkn                 1.0
    zvknc                1.0
    zvkned               1.0
    zvkng                1.0
    zvknha               1.0
    zvknhb               1.0
    zvks                 1.0
    zvksc                1.0
    zvksed               1.0
    zvksg                1.0
    zvksh                1.0
    zvkt                 1.0
    zvl1024b             1.0
    zvl128b              1.0
    zvl16384b            1.0
    zvl2048b             1.0
    zvl256b              1.0
    zvl32768b            1.0
    zvl32b               1.0
    zvl4096b             1.0
    zvl512b              1.0
    zvl64b               1.0
    zvl65536b            1.0
    zvl8192b             1.0
    zhinx                1.0
    zhinxmin             1.0
    sdext                1.0
    sdtrig               1.0
    sha                  1.0
    shcounterenw         1.0
    shgatpa              1.0
    shlcofideleg         1.0
    shtvala              1.0
    shvsatpa             1.0
    shvstvala            1.0
    shvstvecd            1.0
    smaia                1.0
    smcdeleg             1.0
    smcntrpmf            1.0
    smcsrind             1.0
    smctr                1.0
    smdbltrp             1.0
    smepmp               1.0
    smmpm                1.0
    smnpm                1.0
    smpmpdeleg           1.0
    smrnmi               1.0
    smstateen            1.0
    ssaia                1.0
    ssccfg               1.0
    ssccptr              1.0
    sscofpmf             1.0
    sscounterenw         1.0
    sscsrind             1.0
    ssctr                1.0
    ssdbltrp             1.0
    ssnpm                1.0
    sspm                 1.0
    sspmp                1.0
    sspmpen              1.0
    ssqosid              1.0
    ssstateen            1.0
    ssstrict             1.0
    sstc                 1.0
    sstvala              1.0
    sstvecd              1.0
    ssu64xl              1.0
    supm                 1.0
    svade                1.0
    svadu                1.0
    svbare               1.0
    svinval              1.0
    svnapot              1.0
    svpbmt               1.0
    svrsw60t59b          1.0
    svvptc               1.0
    xaifet               1.0
    xandesbfhcvt         5.0
    xandesperf           5.0
    xandesvbfhcvt        5.0
    xandesvdot           5.0
    xandesvpackfph       5.0
    xandesvsinth         5.0
    xandesvsintload      5.0
    xcheriot             1.0
    xcvalu               1.0
    xcvbi                1.0
    xcvbitmanip          1.0
    xcvelw               1.0
    xcvmac               1.0
    xcvmem               1.0
    xcvsimd              1.0
    xmipscbop            1.0
    xmipscmov            1.0
    xmipsexectl          1.0
    xmipslsp             1.0
    xqccmp               0.3
    xqci                 0.13
    xqcia                0.7
    xqciac               0.3
    xqcibi               0.2
    xqcibm               0.8
    xqcicli              0.3
    xqcicm               0.2
    xqcics               0.2
    xqcicsr              0.4
    xqciint              0.10
    xqciio               0.1
    xqcilb               0.2
    xqcili               0.2
    xqcilia              0.2
    xqcilo               0.3
    xqcilsm              0.6
    xqcisim              0.2
    xqcisls              0.2
    xqcisync             0.3
    xsfcease             1.0
    xsfmm128t            0.6
    xsfmm16t             0.6
    xsfmm32a             0.6
    xsfmm32a16f          0.6
    xsfmm32a32f          0.6
    xsfmm32a8f           0.6
    xsfmm32a8i           0.6
    xsfmm32t             0.6
    xsfmm64a64f          0.6
    xsfmm64t             0.6
    xsfmmbase            0.6
    xsfvcp               1.0
    xsfvfbfexp16e        0.5
    xsfvfexp16e          0.5
    xsfvfexp32e          0.5
    xsfvfexpa            0.2
    xsfvfexpa64e         0.2
    xsfvfnrclipxfqf      1.0
    xsfvfofp4min         0.1
    xsfvfwmaccqqq        1.0
    xsfvqmaccdod         1.0
    xsfvqmaccqoq         1.0
    xsifivecdiscarddlone 1.0
    xsifivecflushdlone   1.0
    xsmtvdot             1.0
    xsmtvdotii           1.0
    xtheadba             1.0
    xtheadbb             1.0
    xtheadbs             1.0
    xtheadcmo            1.0
    xtheadcondmov        1.0
    xtheadfmemidx        1.0
    xtheadmac            1.0
    xtheadmemidx         1.0
    xtheadmempair        1.0
    xtheadsync           1.0
    xtheadvdot           1.0
    xwchc                2.2

Experimental extensions
    y                    0.911
    p                    0.21
    zicfilp              1.0       This is a long dummy description
    zilx                 0.1
    zyhybrid             0.911
    zcy                  0.911
    zvabd                0.9
    zvbc32e              0.7
    zvbec                0.1
    zvdot4a8i            0.1
    zvfbdota32f          0.2
    zvfbfa               0.1
    zvfofp8min           0.9
    zvfqwbdota8f         0.2
    zvfqwdota8f          0.2
    zvfwbdota16bf        0.2
    zvfwdota16bf         0.2
    zvkgs                0.7
    zvqwbdota16i         0.2
    zvqwbdota8i          0.2
    zvqwdota16i          0.2
    zvqwdota8i           0.2
    zvvfmm               0.1
    zvvmm                0.1
    zvvmtls              0.1
    zvvmttls             0.1
    zvzip                0.3
    smcsps               0.21
    smehv                0.21
    smidctrl             0.21
    smijt                0.21
    smip                 0.21
    smlwid               0.9
    smlwidlist           0.9
    smnip                0.21
    smpmpmt              0.6
    smwid                0.9
    smwiddeleg           0.9
    sscsps               0.21
    ssehv                0.21
    ssidctrl             0.21
    ssijt                0.21
    ssip                 0.21
    ssnip                0.21
    sswid                0.9
    svukte               1.0
    xqccmi               0.2
    xqccmt               0.1
    xsfmclic             0.1
    xsfsclic             0.1

Supported Profiles
    rva20s64
    rva20u64
    rva22s64
    rva22u64
    rva23p1s64
    rva23s64
    rva23u64
    rvb23p1s64
    rvb23s64
    rvb23u64
    rvi20u32
    rvi20u64

Experimental Profiles
    rvm23u32

Use -march to specify the target's extension.
For example, clang -march=rv32i_v1p0)";
  // clang-format on

  StringMap<StringRef> DummyMap;
  DummyMap["i"] = "This is a long dummy description";
  DummyMap["experimental-zicfilp"] = "This is a long dummy description";

  outs().flush();
  testing::internal::CaptureStdout();
  RISCVISAInfo::printSupportedExtensions(DummyMap);
  outs().flush();

  std::string CapturedOutput = testing::internal::GetCapturedStdout();
  EXPECT_TRUE([](std::string &Captured, std::string &Expected) {
                return Captured.find(Expected) != std::string::npos;
              }(CapturedOutput, ExpectedOutput));
}

TEST(TargetParserTest, RISCVPrintEnabledExtensions) {
  // clang-format off
  std::string ExpectedOutput =
R"(Extensions enabled for the given RISC-V target

    Name                 Version   Description
    i                    2.1       'I' (Base Integer Instruction Set)

Experimental extensions
    zicfilp              1.0       'Zicfilp' (Landing pad)

ISA String: rv64i2p1_zicfilp1p0_zicsr2p0
)";
  // clang-format on

  StringMap<StringRef> DescMap;
  DescMap["i"] = "'I' (Base Integer Instruction Set)";
  DescMap["experimental-zicfilp"] = "'Zicfilp' (Landing pad)";
  std::set<StringRef> EnabledExtensions = {"i", "experimental-zicfilp"};

  outs().flush();
  testing::internal::CaptureStdout();
  RISCVISAInfo::printEnabledExtensions(/*IsRV64=*/true, EnabledExtensions,
                                       DescMap);
  outs().flush();
  std::string CapturedOutput = testing::internal::GetCapturedStdout();

  EXPECT_EQ(CapturedOutput, ExpectedOutput);
}
