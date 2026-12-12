//=== - unittest/Support/OptimizedStructLayoutTest.cpp - Layout tests -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Support/OptimizedStructLayout.h"
#include "gtest/gtest.h"

using namespace llvm;

namespace {

class LayoutTest {
  struct Field {
    uint64_t Size;
    Align Alignment;
    uint64_t ForcedOffset;
    uint64_t ExpectedOffset;
    // A bitmask. If it overlaps, two fields are live simultaneously.
    // 0 means disabled.
    uint64_t Lifetime;
  };

  SmallVector<Field, 16> Fields;
  bool HasLifetimes = false;
  bool Verified = false;

public:
  LayoutTest() = default;
  LayoutTest(const LayoutTest &) = delete;
  LayoutTest &operator=(const LayoutTest &) = delete;
  ~LayoutTest() { assert(Verified); }

  LayoutTest &flexible(uint64_t Size, uint64_t Alignment,
                       uint64_t ExpectedOffset, uint64_t Lifetime = 0) {
    assert((Fields.empty() || HasLifetimes == (Lifetime != 0)) &&
           "Lifetimes specified inconsistently on fields");
    HasLifetimes = Lifetime != 0;
    Fields.push_back({Size, Align(Alignment),
                      OptimizedStructLayoutField::FlexibleOffset,
                      ExpectedOffset, Lifetime});
    return *this;
  }

  LayoutTest &fixed(uint64_t Size, uint64_t Alignment, uint64_t Offset,
                    uint64_t Lifetime = 0) {
    assert((Fields.empty() || HasLifetimes == (Lifetime != 0)) &&
           "Lifetimes specified inconsistently on fields");
    HasLifetimes = Lifetime != 0;
    Fields.push_back({Size, Align(Alignment), Offset, Offset, Lifetime});
    return *this;
  }

  void verify(uint64_t ExpectedSize, uint64_t ExpectedAlignment) {
    SmallVector<OptimizedStructLayoutField, 8> LayoutFields;
    LayoutFields.reserve(Fields.size());
    for (auto &F : Fields)
      LayoutFields.emplace_back(&F, F.Size, F.Alignment, F.ForcedOffset);
    // Copy so LayoutFields can be used again later
    SmallVector<OptimizedStructLayoutField, 8> LayoutFieldsForLifetimes =
        LayoutFields;

    auto lifetimeOverlaps = [&](const OptimizedStructLayoutField *A,
                                const OptimizedStructLayoutField *B) {
      if (!HasLifetimes)
        return true;
      auto *AF = static_cast<const Field *>(A->Id);
      auto *BF = static_cast<const Field *>(B->Id);
      return (AF->Lifetime & BF->Lifetime) != 0;
    };
    auto SizeAndAlignWithLifetimes = performOptimizedStructLayout(
        LayoutFieldsForLifetimes, lifetimeOverlaps);

    EXPECT_EQ(SizeAndAlignWithLifetimes.first, ExpectedSize);
    EXPECT_EQ(SizeAndAlignWithLifetimes.second, Align(ExpectedAlignment));

    for (auto &LF : LayoutFieldsForLifetimes) {
      auto &F = *static_cast<const Field *>(LF.Id);
      EXPECT_EQ(LF.Offset, F.ExpectedOffset);
    }

    if (!HasLifetimes) {
      auto SizeAndAlign = performOptimizedStructLayout(LayoutFields);

      EXPECT_EQ(SizeAndAlign.first, ExpectedSize);
      EXPECT_EQ(SizeAndAlign.second, Align(ExpectedAlignment));

      for (auto &LF : LayoutFields) {
        auto &F = *static_cast<const Field *>(LF.Id);
        EXPECT_EQ(LF.Offset, F.ExpectedOffset);
      }
    }

    Verified = true;
  }
};

}

TEST(OptimizedStructLayoutTest, Empty) { LayoutTest().verify(0, 1); }

TEST(OptimizedStructLayoutTest, One) {
  LayoutTest().flexible(12, 4, 0).verify(12, 4);
}

TEST(OptimizedStructLayoutTest, Basic) {
  LayoutTest()
    .flexible(12, 4, 8)
    .flexible(8,  8, 0)
    .flexible(4,  4, 20)
    .verify(24, 8);
}

TEST(OptimizedStructLayoutTest, OddSize) {
  LayoutTest()
    .flexible(8,  8, 16)
    .flexible(4,  4, 12)
    .flexible(1,  1, 10)
    .flexible(10, 8, 0)
    .verify(24, 8);
}

TEST(OptimizedStructLayoutTest, Gaps) {
  LayoutTest()
    .fixed(4, 4, 8)
    .fixed(4, 4, 16)
    .flexible(4, 4, 0)
    .flexible(4, 4, 4)
    .flexible(4, 4, 12)
    .flexible(4, 4, 20)
    .verify(24, 4);
}

TEST(OptimizedStructLayoutTest, Greed) {
  // The greedy algorithm doesn't find the optimal layout here, which
  // would be to put the 5-byte field at the end.
  LayoutTest()
    .fixed(4, 4, 8)
    .flexible(5, 4, 0)
    .flexible(4, 4, 12)
    .flexible(4, 4, 16)
    .flexible(4, 4, 20)
    .verify(24, 4);
}

TEST(OptimizedStructLayoutTest, Jagged) {
  LayoutTest()
    .flexible(1, 2, 18)
    .flexible(13, 8, 0)
    .flexible(3, 2, 14)
    .verify(19, 8);
}

TEST(OptimizedStructLayoutTest, GardenPath) {
  // The 4-byte-aligned field is our highest priority, but the less-aligned
  // fields keep leaving the end offset mis-aligned.
  LayoutTest()
    .fixed(7, 4, 0)
    .flexible(4, 4, 44)
    .flexible(6, 1, 7)
    .flexible(5, 1, 13)
    .flexible(7, 2, 18)
    .flexible(4, 1, 25)
    .flexible(4, 1, 29)
    .flexible(1, 1, 33)
    .flexible(4, 2, 34)
    .flexible(4, 2, 38)
    .flexible(2, 2, 42)
    .flexible(2, 2, 48)
    .verify(50, 4);
}

// PR 51131
TEST(OptimizedStructLayoutTest, HighAlignment) {
  // Handle the case where a flexible field has such a high alignment
  // requirement that aligning LastEnd to it gives an offset past the
  // end of the gap before the next fixed-alignment field.
  LayoutTest()
    .fixed(8, 8, 0)
    .fixed(8, 8, 8)
    .fixed(64, 64, 64)
    .flexible(1, 1, 16)
    .flexible(1, 1, 17)
    .flexible(4, 128, 128)
    .flexible(1, 1, 18)
    .flexible(1, 1, 19)
    .verify(132, 128);
}

// Tests with lifetimes

TEST(OptimizedStructLayoutTest, BasicLifetime) {
  LayoutTest()
      .fixed(8, 8, 0, 0b01)
      .fixed(8, 8, 8, 0b10)
      .fixed(64, 64, 64, 0b11)
      .flexible(1, 1, 8, 0b01)
      .flexible(1, 1, 4, 0b10)
      .flexible(4, 64, 0, 0b10)
      .flexible(4, 64, 128, 0b10)
      .flexible(1, 1, 9, 0b01)
      .flexible(1, 1, 5, 0b10)
      .verify(132, 64);
}

TEST(OptimizedStructLayoutTest, FlexibleOverlap) {
  LayoutTest()
      .flexible(1, 1, 3, 0b001)
      .flexible(2, 2, 4, 0b110)
      .flexible(3, 4, 0, 0b001)
      .flexible(2, 2, 6, 0b101)
      .flexible(4, 4, 0, 0b010)
      .verify(8, 4);
}

TEST(OptimizedStructLayoutTest, FlexibleOverlapDifferentAlignment) {
  LayoutTest()
      .flexible(2, 2, 0, 0b001)
      .flexible(3, 4, 0, 0b010)
      .flexible(4, 8, 0, 0b100)
      .verify(4, 8);
}

TEST(OptimizedStructLayoutTest, FixedAtEnd) {
  LayoutTest()
      .fixed(4, 1, 8, 0b001)
      .flexible(2, 2, 0, 0b010)
      .flexible(3, 4, 0, 0b100)
      .verify(12, 4);
}

TEST(OptimizedStructLayoutTest, LifetimeWorse) {
  // One case where we do not find the optimal layout with lifetime information.
  LayoutTest()
      .fixed(1, 8, 8, 0b100)
      .flexible(1, 2, 0, 0b010)
      .flexible(4, 1, 0, 0b101)
      .flexible(5, 1, 9, 0b111)
      .verify(14, 8);

  // Without lifetimes, the last field gets inserted first.
  LayoutTest()
      .fixed(1, 8, 8)
      .flexible(1, 2, 0)
      .flexible(4, 1, 9)
      .flexible(5, 1, 1)
      .verify(13, 8);
}
