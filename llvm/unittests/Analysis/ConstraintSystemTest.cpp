//===--- ConstraintSystemTests.cpp ----------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Analysis/ConstraintSystem.h"
#include "llvm/ADT/STLExtras.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

using namespace llvm;
using testing::ElementsAre;

namespace {

using RowTy = ConstraintSystem::RowTy;

/// Convert the dense coefficient vector \p R, indexed by variable with the
/// constant part at index 0, to a row.
static RowTy toRow(ArrayRef<int64_t> R) {
  RowTy Row;
  Row.emplace_back(R[0], 0);
  for (auto [Idx, C] : enumerate(R.drop_front()))
    if (C != 0)
      Row.emplace_back(C, Idx + 1);
  return Row;
}

/// Add the dense coefficient vector \p R to \p CS.
static void addVariableRow(ConstraintSystem &CS, ArrayRef<int64_t> R) {
  CS.addRow(toRow(R), R.size() - 1);
}

/// Returns true if the condition described by the dense coefficient vector \p R
/// is implied by \p CS.
static bool isConditionImplied(const ConstraintSystem &CS,
                               ArrayRef<int64_t> R) {
  return CS.isConditionImplied(toRow(R));
}

TEST(ConstraintSolverTest, TestSolutionChecks) {
  {
    ConstraintSystem CS;
    // x + y <= 10, x >= 5, y >= 6, x <= 10, y <= 10
    addVariableRow(CS, {10, 1, 1});
    addVariableRow(CS, {-5, -1, 0});
    addVariableRow(CS, {-6, 0, -1});
    addVariableRow(CS, {10, 1, 0});
    addVariableRow(CS, {10, 0, 1});

    EXPECT_FALSE(CS.mayHaveSolution());
  }

  {
    ConstraintSystem CS;
    // x + y <= 10, x >= 2, y >= 3, x <= 10, y <= 10
    addVariableRow(CS, {10, 1, 1});
    addVariableRow(CS, {-2, -1, 0});
    addVariableRow(CS, {-3, 0, -1});
    addVariableRow(CS, {10, 1, 0});
    addVariableRow(CS, {10, 0, 1});

    EXPECT_TRUE(CS.mayHaveSolution());
  }

  {
    ConstraintSystem CS;
    // x + y <= 10, x >= 10, y >= 10; does not have a solution.
    addVariableRow(CS, {10, 1, 1});
    addVariableRow(CS, {-10, -1, 0});
    addVariableRow(CS, {-10, 0, -1});

    EXPECT_FALSE(CS.mayHaveSolution());
  }

  {
    ConstraintSystem CS;
    // x + y >= 20, 10 >= x, 10 >= y; does HAVE a solution.
    addVariableRow(CS, {-20, -1, -1});
    addVariableRow(CS, {-10, -1, 0});
    addVariableRow(CS, {-10, 0, -1});

    EXPECT_TRUE(CS.mayHaveSolution());
  }

  {
    ConstraintSystem CS;

    // 2x + y + 3z <= 10,  2x + y >= 10, y >= 1
    addVariableRow(CS, {10, 2, 1, 3});
    addVariableRow(CS, {-10, -2, -1, 0});
    addVariableRow(CS, {-1, 0, 0, -1});

    EXPECT_FALSE(CS.mayHaveSolution());
  }

  {
    ConstraintSystem CS;

    // 2x + y + 3z <= 10,  2x + y >= 10
    addVariableRow(CS, {10, 2, 1, 3});
    addVariableRow(CS, {-10, -2, -1, 0});

    EXPECT_TRUE(CS.mayHaveSolution());
  }
}

TEST(ConstraintSolverTest, IsConditionImplied) {
  {
    // For the test below, we assume we know
    // x <= 5 && y <= 3
    ConstraintSystem CS;
    addVariableRow(CS, {5, 1, 0});
    addVariableRow(CS, {3, 0, 1});

    // x + y <= 6 does not hold.
    EXPECT_FALSE(isConditionImplied(CS, {6, 1, 1}));
    // x + y <= 7 does not hold.
    EXPECT_FALSE(isConditionImplied(CS, {7, 1, 1}));
    // x + y <= 8 does hold.
    EXPECT_TRUE(isConditionImplied(CS, {8, 1, 1}));

    // 2 * x + y <= 12 does hold.
    EXPECT_FALSE(isConditionImplied(CS, {12, 2, 1}));
    // 2 * x + y <= 13 does hold.
    EXPECT_TRUE(isConditionImplied(CS, {13, 2, 1}));

    //  x + y <= 12 does hold.
    EXPECT_FALSE(isConditionImplied(CS, {12, 2, 1}));
    // 2 * x + y <= 13 does hold.
    EXPECT_TRUE(isConditionImplied(CS, {13, 2, 1}));

    // x <= y == x - y <= 0 does not hold.
    EXPECT_FALSE(isConditionImplied(CS, {0, 1, -1}));
    // y <= x == -x + y <= 0 does not hold.
    EXPECT_FALSE(isConditionImplied(CS, {0, -1, 1}));
  }

  {
    // For the test below, we assume we know
    // x + 1 <= y + 1 == x - y <= 0
    ConstraintSystem CS;
    addVariableRow(CS, {0, 1, -1});

    // x <= y == x - y <= 0 does hold.
    EXPECT_TRUE(isConditionImplied(CS, {0, 1, -1}));
    // y <= x == -x + y <= 0 does not hold.
    EXPECT_FALSE(isConditionImplied(CS, {0, -1, 1}));

    // x <= y + 10 == x - y <= 10 does hold.
    EXPECT_TRUE(isConditionImplied(CS, {10, 1, -1}));
    // x + 10 <= y == x - y <= -10 does NOT hold.
    EXPECT_FALSE(isConditionImplied(CS, {-10, 1, -1}));
  }

  {
    // For the test below, we assume we know
    // x <= y == x - y <= 0
    // y <= z == y - x <= 0
    ConstraintSystem CS;
    addVariableRow(CS, {0, 1, -1, 0});
    addVariableRow(CS, {0, 0, 1, -1});

    // z <= y == -y + z <= 0 does not hold.
    EXPECT_FALSE(isConditionImplied(CS, {0, 0, -1, 1}));
    // x <= z == x - z <= 0 does hold.
    EXPECT_TRUE(isConditionImplied(CS, {0, 1, 0, -1}));
  }
}

TEST(ConstraintSolverTest, IsImpliedBySingleRow) {
  ConstraintSystem CS;
  // x - y <= 0, y <= 5
  addVariableRow(CS, {0, 1, -1});
  addVariableRow(CS, {5, 0, 1});

  // The same row, or one with a larger constant.
  EXPECT_TRUE(CS.isImpliedBySingleRow(toRow({0, 1, -1})));
  EXPECT_TRUE(CS.isImpliedBySingleRow(toRow({1, 1, -1})));
  EXPECT_TRUE(CS.isImpliedBySingleRow(toRow({5, 0, 1})));
  EXPECT_TRUE(CS.isImpliedBySingleRow(toRow({7, 0, 1})));
  // A smaller constant.
  EXPECT_FALSE(CS.isImpliedBySingleRow(toRow({-1, 1, -1})));
  EXPECT_FALSE(CS.isImpliedBySingleRow(toRow({4, 0, 1})));
  // Different coefficients.
  EXPECT_FALSE(CS.isImpliedBySingleRow(toRow({0, 2, -2})));
  EXPECT_FALSE(CS.isImpliedBySingleRow(toRow({0, -1, 1})));
  EXPECT_FALSE(CS.isImpliedBySingleRow(toRow({5, 1, 1})));
  // x <= 5 is implied by both rows together, but not by a single one.
  EXPECT_TRUE(isConditionImplied(CS, {5, 1, 0}));
  EXPECT_FALSE(CS.isImpliedBySingleRow(toRow({5, 1, 0})));
}

TEST(ConstraintSolverTest, IsConditionImpliedOverflow) {
  ConstraintSystem CS;
  // Make sure isConditionImplied returns false when there is an overflow.
  int64_t Limit = std::numeric_limits<int64_t>::max();
  addVariableRow(CS, {Limit - 1, Limit - 2, Limit - 3});
  EXPECT_FALSE(isConditionImplied(CS, {Limit - 1, Limit - 2, Limit - 4}));
  // The same row is implied by the single row of the system, without
  // Fourier-Motzkin elimination.
  EXPECT_TRUE(isConditionImplied(CS, {Limit - 1, Limit - 2, Limit - 3}));
}

TEST(ConstraintSolverTest, EliminateUsingFMSkipsInt64MinPair) {
  int64_t Min = std::numeric_limits<int64_t>::min();
  ConstraintSystem CS;
  // 0 >= x + INT64_MIN * y
  CS.addRow(toRow({0, 1, Min}), 2);
  // 0 >= x + y
  CS.addRow(toRow({0, 1, 1}), 2);
  EXPECT_TRUE(CS.mayHaveSolution());
}

TEST(ConstraintSolverTest, SkippableRows) {
  ConstraintSystem CS;
  // x - y <= 0 (skippable), y <= 5.
  CS.addRow(toRow({0, 1, -1}), 2, /*Skippable=*/true);
  CS.addRow(toRow({5, 0, 1}), 2);
  EXPECT_TRUE(CS.isRowSkipped(true, 0));
  EXPECT_FALSE(CS.isRowSkipped(false, 0));
  EXPECT_FALSE(CS.isRowSkipped(true, 1));
  CS.addRow(toRow({3, 1, 0}), 2, /*Skippable=*/true);
  CS.popLastConstraint();
  CS.addRow(toRow({3, 1, 0}), 2);
  EXPECT_FALSE(CS.isRowSkipped(true, 2));

  EXPECT_TRUE(CS.isImpliedBySingleRow(toRow({0, 1, -1})));
  EXPECT_FALSE(
      CS.isImpliedBySingleRow(toRow({0, 1, -1}), /*SkipSkippableRows=*/true));
  EXPECT_TRUE(
      CS.isImpliedBySingleRow(toRow({5, 0, 1}), /*SkipSkippableRows=*/true));

  // x <= 5 needs both the skippable row and y <= 5.
  CS.popLastConstraint();
  EXPECT_TRUE(CS.isConditionImpliedInSubSystem(toRow({5, 1, 0})));
  EXPECT_FALSE(CS.isConditionImpliedInSubSystem(toRow({5, 1, 0}),
                                                /*SkipSkippableRows=*/true));
  EXPECT_EQ(CS.getSubSystem(toRow({5, 1, 0}), /*SkipSkippableRows=*/true)
                .first.size(),
            0u);
}

TEST(ConstraintSolverTest, NormalizeByGCD) {
  // Normalize the row for dense coefficient vector R and convert it back.
  auto Normalize = [](ArrayRef<int64_t> R) {
    RowTy Row = toRow(R);
    ConstraintSystem::normalizeByGCD(Row);
    SmallVector<int64_t> Dense(R.size(), 0);
    for (const ConstraintSystem::Entry &E : Row)
      Dense[E.Id] = E.Coefficient;
    return Dense;
  };
  // Coefficients are divided by their GCD, the constant is rounded down.
  EXPECT_THAT(Normalize({7, 2, 4}), ElementsAre(3, 1, 2));
  EXPECT_THAT(Normalize({-7, 2, 4}), ElementsAre(-4, 1, 2));
  EXPECT_THAT(Normalize({6, -3, 9}), ElementsAre(2, -1, 3));
  // Unchanged if the GCD is 1 or there are no variable terms.
  EXPECT_THAT(Normalize({7, 2, 3}), ElementsAre(7, 2, 3));
  EXPECT_THAT(Normalize({7, 0, 0}), ElementsAre(7, 0, 0));
  // Unchanged if a coefficient is INT64_MIN.
  int64_t Min = std::numeric_limits<int64_t>::min();
  EXPECT_THAT(Normalize({7, Min, 2}), ElementsAre(7, Min, 2));
}
} // namespace
