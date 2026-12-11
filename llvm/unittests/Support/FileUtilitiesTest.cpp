//===- llvm/unittest/Support/FileUtilitiesTest.cpp - unit tests -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Support/FileUtilities.h"
#include "llvm/Testing/Support/SupportHelpers.h"
#include "gtest/gtest.h"

using namespace llvm;
using llvm::unittest::TempFile;

namespace {

int diffWithTolerance(StringRef A, StringRef B, double AbsTol, double RelTol,
                      std::string *Error = nullptr) {
  TempFile FileA("diff-tolerance-a", "txt", A, /*Unique=*/true);
  TempFile FileB("diff-tolerance-b", "txt", B, /*Unique=*/true);
  return DiffFilesWithTolerance(FileA.path(), FileB.path(), AbsTol, RelTol,
                                Error);
}

TEST(DiffFilesWithToleranceTest, IdenticalFiles) {
  EXPECT_EQ(0, diffWithTolerance("1.5 abc\n", "1.5 abc\n", 0, 0));
}

TEST(DiffFilesWithToleranceTest, NoToleranceAllowed) {
  std::string Error;
  EXPECT_EQ(1, diffWithTolerance("1.5\n", "1.50\n", 0, 0, &Error));
  EXPECT_EQ("Files differ without tolerance allowance", Error);
}

TEST(DiffFilesWithToleranceTest, WithinTolerance) {
  EXPECT_EQ(0, diffWithTolerance("1.5\n", "1.6\n", 0.2, 0));
  EXPECT_EQ(0, diffWithTolerance("100\n", "101\n", 0, 0.02));
  EXPECT_EQ(0, diffWithTolerance("1.234D45\n", "1.234e45\n", 0, 1e-9));
}

TEST(DiffFilesWithToleranceTest, OutOfTolerance) {
  std::string Error;
  EXPECT_EQ(1, diffWithTolerance("0.25\n", "0.26\n", 0, 1e-3, &Error));
  EXPECT_NE(std::string::npos, Error.find("Out of tolerance")) << Error;

  // Numbers with a different number of digits must still be compared with
  // each other, not with whatever follows the shorter one.
  Error.clear();
  EXPECT_EQ(1, diffWithTolerance("0.25\n1\n", "0.2600\n1\n", 0, 1e-3, &Error));
  EXPECT_NE(std::string::npos, Error.find("Out of tolerance")) << Error;
}

// https://github.com/llvm/llvm-project/issues/242733
TEST(DiffFilesWithToleranceTest, DifferentNumberOfDigits) {
  EXPECT_EQ(0, diffWithTolerance("0.25\n", "0.2500\n", 0, 1));
  EXPECT_EQ(0, diffWithTolerance("0.2500\n", "0.25\n", 0, 1));
  EXPECT_EQ(0, diffWithTolerance("0.25\n", "0.25000000000001\n", 0, 1e-6));
  EXPECT_EQ(0, diffWithTolerance("3.\n", "3\n", 0, 1));
  EXPECT_EQ(0, diffWithTolerance("x 1.5 y\n", "x 1.50 y\n", 0, 1e-9));
  EXPECT_EQ(0, diffWithTolerance("1.5\n2.5\n", "1.50\n2.500\n", 0, 1e-9));
  // At the end of the file this already worked.
  EXPECT_EQ(0, diffWithTolerance("0.25", "0.2500", 0, 1));
}

TEST(DiffFilesWithToleranceTest, NonNumericDifference) {
  std::string Error;
  EXPECT_EQ(1, diffWithTolerance("a\n", "b\n", 0, 1, &Error));
  EXPECT_NE(std::string::npos, Error.find("not a numeric difference")) << Error;
  EXPECT_EQ(1, diffWithTolerance("0.25 a\n", "0.2500 b\n", 0, 1));
  EXPECT_EQ(1, diffWithTolerance("12x\n", "12y\n", 0, 1));
}

// Inputs where an equal-comparing number does not extend past the point of
// difference must not make the comparison loop forever.
TEST(DiffFilesWithToleranceTest, Terminates) {
  std::string Error;
  EXPECT_EQ(1, diffWithTolerance("1e+\n", "1e-\n", 0, 1, &Error));
  EXPECT_NE(std::string::npos, Error.find("not a numeric difference")) << Error;
  EXPECT_EQ(1, diffWithTolerance("0.25 \n", "0.25e \n", 0, 1));
}

} // anonymous namespace
