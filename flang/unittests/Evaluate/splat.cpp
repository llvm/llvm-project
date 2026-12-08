//===-- unittests/Evaluate/splat.cpp --------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A splat constant must behave like the same array stored element by element.

#include "flang/Evaluate/constant.h"
#include "flang/Testing/testing.h"
#include <string>
#include <vector>

using namespace Fortran::evaluate;
using Integer = Type<TypeCategory::Integer>;
using Character = Type<TypeCategory::Character>;

int main() {
  const Constant<Integer> seven{4, Scalar<Integer>{4, 7}};
  Constant<Integer> splat{seven.Reshape({3})};
  const Constant<Integer> full{4,
      std::vector<Scalar<Integer>>(3, Scalar<Integer>{4, 7}),
      ConstantSubscripts{3}};
  TEST(splat.IsSplat());
  TEST(splat == full);
  MATCH(full.AsFortran(), splat.AsFortran());
  TEST(splat.Reshape({1}).At({1}).ToInt64() == 7);

  ConstantSubscripts at{splat.lbounds()};
  TEST(splat.CopyFrom(seven, 3, at, nullptr) == 3);
  TEST(splat.IsSplat());
  at = {2};
  TEST(splat.CopyFrom(
           Constant<Integer>{4, Scalar<Integer>{4, 8}}, 1, at, nullptr) == 1);
  TEST(!splat.IsSplat());
  TEST(splat.At({1}).ToInt64() == 7 && splat.At({2}).ToInt64() == 8);

  const Scalar<Character> ab{4, std::u32string{U"ab"}};
  Constant<Character> chars{Constant<Character>{4, ab}.Reshape({3})};
  const Constant<Character> fullChars{
      4, 2, std::vector<Scalar<Character>>(3, ab), ConstantSubscripts{3}};
  TEST(chars.IsSplat());
  TEST(chars == fullChars);
  MATCH(fullChars.AsFortran(), chars.AsFortran());

  return testing::Complete();
}
