//===-- GNUstepFormattersTest.cpp -----------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/Language/ObjC/GNUstepFormatters.h"
#include "gtest/gtest.h"

using namespace lldb_private::formatters;

// The small-object payloads below come from libobjc2's tag layout (three low
// bits) and gnustep-base's encodings; the constants are what the compiler and
// runtime actually produce, checked against a live process.

TEST(GNUstepFormattersTest, TinyStringDecodesClangEmittedLiteral) {
  // clang emits @"Hello" for the gnustep-2.x ABI as this constant
  // (CGObjCGNU.cpp: 7-bit characters from the top, 5-bit length, tag 4).
  EXPECT_EQ(GNUstepDecodeTinyString(0x919766cde000002cULL, /*pointer_size=*/8),
            "Hello");
  EXPECT_EQ(GNUstepDecodeTinyString(0x91a4000000000014ULL, /*pointer_size=*/8),
            "Hi");
  EXPECT_EQ(GNUstepDecodeTinyString(0xc3c386cca000002cULL, /*pointer_size=*/8),
            "apple");
  EXPECT_EQ(GNUstepDecodeTinyString(0xc587761dd8400034ULL, /*pointer_size=*/8),
            "banana");
}

TEST(GNUstepFormattersTest, TinyStringEmptyAndLimits) {
  // Zero characters: just the tag.
  EXPECT_EQ(GNUstepDecodeTinyString(0x4, /*pointer_size=*/8), "");
  // Eight characters fill every slot; nine means eight plus a terminator.
  uint64_t eight = 4 | (8ULL << 3);
  for (int i = 0; i < 8; ++i)
    eight |= static_cast<uint64_t>('a' + i) << (57 - 7 * i);
  EXPECT_EQ(GNUstepDecodeTinyString(eight, /*pointer_size=*/8), "abcdefgh");
  uint64_t nine = (eight & ~(0x1fULL << 3)) | (9ULL << 3);
  EXPECT_EQ(GNUstepDecodeTinyString(nine, /*pointer_size=*/8), "abcdefgh");
  // Not a tiny string: wrong tag, or an impossible length.
  EXPECT_FALSE(
      GNUstepDecodeTinyString(0x919766cde000002dULL, /*pointer_size=*/8)
          .has_value());
  EXPECT_FALSE(GNUstepDecodeTinyString(4 | (10ULL << 3), /*pointer_size=*/8)
                   .has_value());
}

TEST(GNUstepFormattersTest, SmallObjectLayoutFollowsThePointerSize) {
  // libobjc2 gives a 32-bit target a single tag bit, so NSSmallInt is the only
  // small class it can express (class.h; GNUstepTaggedPointerVendor derives
  // the same widths from the process and the two must agree).
  EXPECT_EQ(GNUstepSmallObjectMask(8), 7u);
  EXPECT_EQ(GNUstepSmallObjectMask(4), 1u);

  // The wider layouts need more bits than a 32-bit pointer has, so a tiny
  // string cannot be encoded there at all.
  EXPECT_FALSE(
      GNUstepDecodeTinyString(0x91a4000000000014ULL, /*pointer_size=*/4)
          .has_value());
}
