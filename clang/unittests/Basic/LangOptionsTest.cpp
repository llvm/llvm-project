//===- unittests/Basic/LangOptionsTest.cpp --------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/Basic/LangOptions.h"
#include "gtest/gtest.h"
#include <cmath>
#include <limits>

using namespace llvm;
using namespace clang;

namespace {
TEST(LangOptsTest, CStdLang) {
  LangOptions opts;
  EXPECT_FALSE(opts.getCLangStd());
  opts.GNUMode = 0;
  opts.Digraphs = 1;
  EXPECT_EQ(opts.getCLangStd(), 199409);
  opts.C99 = 1;
  EXPECT_EQ(opts.getCLangStd(), 199901);
  opts.C11 = 1;
  EXPECT_EQ(opts.getCLangStd(), 201112);
  opts.C17 = 1;
  EXPECT_EQ(opts.getCLangStd(), 201710);
  opts.C23 = 1;
  EXPECT_EQ(opts.getCLangStd(), 202311);
  opts.C2y = 1;
  EXPECT_EQ(opts.getCLangStd(), 202400);

  EXPECT_FALSE(opts.getCPlusPlusLangStd());
}

TEST(LangOptsTest, CppStdLang) {
  LangOptions opts;
  EXPECT_FALSE(opts.getCPlusPlusLangStd());
  opts.CPlusPlus = 1;
  EXPECT_EQ(opts.getCPlusPlusLangStd(), 199711);
  opts.CPlusPlus11 = 1;
  EXPECT_EQ(opts.getCPlusPlusLangStd(), 201103);
  opts.CPlusPlus14 = 1;
  EXPECT_EQ(opts.getCPlusPlusLangStd(), 201402);
  opts.CPlusPlus17 = 1;
  EXPECT_EQ(opts.getCPlusPlusLangStd(), 201703);
  opts.CPlusPlus20 = 1;
  EXPECT_EQ(opts.getCPlusPlusLangStd(), 202002);
  opts.CPlusPlus23 = 1;
  EXPECT_EQ(opts.getCPlusPlusLangStd(), 202302);
  opts.CPlusPlus26 = 1;
  EXPECT_EQ(opts.getCPlusPlusLangStd(), 202400);
  opts.CPlusPlus29 = 1;
  EXPECT_EQ(opts.getCPlusPlusLangStd(), 202700);

  EXPECT_FALSE(opts.getCLangStd());
}

TEST(FPOptionsTest, FPAccuracyEncoding) {
  EXPECT_EQ(FPOptions::decodeFPAccuracy(FPOptions::FPAccuracyUnspecified),
            std::nullopt);
  EXPECT_EQ(FPOptions::decodeFPAccuracy(FPOptions::FPAccuracyZeroULP), 0.0f);

  // Common accuracy requirements are exactly representable.
  for (float ULPs : {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 4.0f, 16.0f,
                     4096.0f, 8192.0f, 20480.0f}) {
    EXPECT_EQ(FPOptions::decodeFPAccuracy(FPOptions::encodeFPAccuracy(ULPs)),
              ULPs);
  }

  // Other values round down.
  EXPECT_EQ(FPOptions::decodeFPAccuracy(FPOptions::encodeFPAccuracy(0.49f)),
            0.0f);
  EXPECT_EQ(FPOptions::decodeFPAccuracy(FPOptions::encodeFPAccuracy(2.99f)),
            2.5f);
  EXPECT_EQ(FPOptions::decodeFPAccuracy(FPOptions::encodeFPAccuracy(9.5f)),
            8.0f);
  EXPECT_EQ(FPOptions::decodeFPAccuracy(FPOptions::encodeFPAccuracy(1.0e30f)),
            20480.0f);
  EXPECT_EQ(FPOptions::encodeFPAccuracy(std::numeric_limits<float>::max()),
            FPOptions::FPAccuracyMaxCode);
  EXPECT_EQ(
      FPOptions::encodeFPAccuracy(std::numeric_limits<float>::denorm_min()),
      FPOptions::FPAccuracyZeroULP);

  // Decoding is monotonic, every value round trips, and anything just below a
  // value encodes to the previous code.
  float Prev = -1.0f;
  for (unsigned Code = FPOptions::FPAccuracyZeroULP;
       Code <= FPOptions::FPAccuracyMaxCode; ++Code) {
    float ULPs = *FPOptions::decodeFPAccuracy(Code);
    EXPECT_GT(ULPs, Prev);
    EXPECT_EQ(FPOptions::encodeFPAccuracy(ULPs), Code);
    if (Code > FPOptions::FPAccuracyZeroULP) {
      EXPECT_EQ(FPOptions::encodeFPAccuracy(std::nextafter(ULPs, 0.0f)),
                Code - 1);
    }

    Prev = ULPs;
  }

  FPOptions FPO;
  EXPECT_EQ(FPO.getFPAccuracyULPs(), std::nullopt);
  FPO.setFPAccuracy(FPOptions::encodeFPAccuracy(2.5f));
  EXPECT_EQ(FPO.getFPAccuracyULPs(), 2.5f);
}
} // namespace
