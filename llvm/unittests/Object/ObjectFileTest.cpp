//===- ObjectFileTest.cpp - Tests for ObjectFile.cpp ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Object/ObjectFile.h"
#include "llvm/BinaryFormat/MachO.h"
#include "llvm/Object/Binary.h"
#include "llvm/Object/MachOUniversal.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/MemoryBufferRef.h"
#include "llvm/Support/ScopedPrinter.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"
#include <cstdint>
#include <limits>
#include <string>

using namespace llvm;
using namespace llvm::object;

TEST(SectionedAddress, StreamingOperator) {
  EXPECT_EQ("SectionedAddress{0x00000047}", to_string(SectionedAddress{0x47}));
  EXPECT_EQ("SectionedAddress{0x00000047, 42}",
            to_string(SectionedAddress{0x47, 42}));
}

namespace {

void appendBE32(std::string &Out, uint32_t V) {
  char Buf[4];
  support::endian::write32be(Buf, V);
  Out.append(Buf, sizeof(Buf));
}

void appendBE64(std::string &Out, uint64_t V) {
  char Buf[8];
  support::endian::write64be(Buf, V);
  Out.append(Buf, sizeof(Buf));
}

std::string makeFatHeader(uint32_t Magic, uint32_t NFatArch,
                          size_t ExtraZeroBytes = 0) {
  std::string Buf;
  appendBE32(Buf, Magic);
  appendBE32(Buf, NFatArch);
  Buf.append(ExtraZeroBytes, '\0');
  return Buf;
}

void appendFatArch32(std::string &Out, uint32_t CPUType, uint32_t CPUSubType,
                     uint32_t Offset, uint32_t Size, uint32_t Align) {
  appendBE32(Out, CPUType);
  appendBE32(Out, CPUSubType);
  appendBE32(Out, Offset);
  appendBE32(Out, Size);
  appendBE32(Out, Align);
}

void appendFatArch64(std::string &Out, uint32_t CPUType, uint32_t CPUSubType,
                     uint64_t Offset, uint64_t Size, uint32_t Align,
                     uint32_t Reserved = 0) {
  appendBE32(Out, CPUType);
  appendBE32(Out, CPUSubType);
  appendBE64(Out, Offset);
  appendBE64(Out, Size);
  appendBE32(Out, Align);
  appendBE32(Out, Reserved);
}

TEST(MachOUniversalTest, RejectHeaderSizeOverflow32) {
  struct Case {
    uint32_t NFatArch;
    size_t ExtraBytes;
  };
  const Case Cases[] = {
      {0x0ccccccdu, 4},  // 8 + 20 * 0x0ccccccd wraps uint32_t to 12.
      {0x40000000u, 0},  // 8 + 20 * 0x40000000 wraps uint32_t to 8.
      {0xffffffffu, 0},  // Maximum uint32_t nfat_arch.
      {0xffffffffu, 32}, // Larger buffer still far below 8 + 20 * UINT32_MAX.
      {0x0cccccccu, 0},  // Largest non-wrapping uint32_t value (0xfffffff8).
  };

  for (const Case &C : Cases) {
    SCOPED_TRACE(C.NFatArch);
    std::string Buf = makeFatHeader(MachO::FAT_MAGIC, C.NFatArch, C.ExtraBytes);
    MemoryBufferRef MB(Buf, "fat32-overflow");
    EXPECT_THAT_EXPECTED(
        MachOUniversalBinary::create(MB),
        FailedWithMessage("truncated or malformed fat file "
                          "(fat_arch structs would extend past the end of the "
                          "file)"));
  }

  // Verify the generic createBinary() entry point used by LLVM binary tools.
  std::string ToolBuf = makeFatHeader(MachO::FAT_MAGIC, 0x40000000u);
  EXPECT_THAT_EXPECTED(
      createBinary(MemoryBufferRef(ToolBuf, "fat32-tool")),
      FailedWithMessage("truncated or malformed fat file "
                        "(fat_arch structs would extend past the end of the "
                        "file)"));
}

TEST(MachOUniversalTest, RejectHeaderSizeOverflow64) {
  struct Case {
    uint32_t NFatArch;
    size_t ExtraBytes;
  };
  const Case Cases[] = {
      {0x08000000u, 0},  // 8 + 32 * 0x08000000 wraps uint32_t to 8.
      {0x20000000u, 0},  // 8 + 32 * 0x20000000 wraps uint32_t to 8.
      {0xffffffffu, 0},  // Maximum uint32_t nfat_arch.
      {0xffffffffu, 32}, // Larger buffer still far below 8 + 32 * UINT32_MAX.
      {0x07ffffffu, 0},  // Largest non-wrapping uint32_t value (0xffffffe8).
  };

  for (const Case &C : Cases) {
    SCOPED_TRACE(C.NFatArch);
    std::string Buf =
        makeFatHeader(MachO::FAT_MAGIC_64, C.NFatArch, C.ExtraBytes);
    MemoryBufferRef MB(Buf, "fat64-overflow");
    EXPECT_THAT_EXPECTED(
        MachOUniversalBinary::create(MB),
        FailedWithMessage("truncated or malformed fat file "
                          "(fat_arch_64 structs would extend past the end of "
                          "the file)"));
  }

  // Verify the generic createBinary() entry point used by LLVM binary tools.
  for (uint32_t NFatArch : {0x08000000u, 0x20000000u}) {
    SCOPED_TRACE(NFatArch);
    std::string ToolBuf = makeFatHeader(MachO::FAT_MAGIC_64, NFatArch);
    EXPECT_THAT_EXPECTED(
        createBinary(MemoryBufferRef(ToolBuf, "fat64-tool")),
        FailedWithMessage("truncated or malformed fat file "
                          "(fat_arch_64 structs would extend past the end of "
                          "the file)"));
  }
}

TEST(MachOUniversalTest, RejectSliceOffsetAndSizeOverflow64) {
  constexpr uint64_t U64Max = std::numeric_limits<uint64_t>::max();
  struct Case {
    uint64_t Offset;
    uint64_t Size;
    uint32_t Align;
  };
  const Case Cases[] = {
      {40, U64Max - 39, 3}, // offset <= Buf.size(), offset + size == 0.
      {40, U64Max, 3},      // offset <= Buf.size(), offset + size == 39.
      {0xffffffffffff8000ULL, 0x8000ULL,
       15},       // offset > Buf.size(), wraps to 0.
      {48, 0, 3}, // offset > Buf.size(), zero size.
      {40, 1, 3}, // offset <= Buf.size(), size past EOF.
  };

  for (const Case &C : Cases) {
    SCOPED_TRACE(C.Offset);
    std::string Buf = makeFatHeader(MachO::FAT_MAGIC_64, 1);
    appendFatArch64(Buf, MachO::CPU_TYPE_X86_64, MachO::CPU_SUBTYPE_X86_64_ALL,
                    C.Offset, C.Size, C.Align);
    ASSERT_EQ(Buf.size(), 40u);
    MemoryBufferRef MB(Buf, "fat64-slice-oob");
    EXPECT_THAT_EXPECTED(
        MachOUniversalBinary::create(MB),
        FailedWithMessage("truncated or malformed fat file (offset plus size "
                          "of cputype (16777223) cpusubtype (3) extends past "
                          "the end of the file)"));
    EXPECT_THAT_EXPECTED(
        createBinary(MB),
        FailedWithMessage("truncated or malformed fat file (offset plus size "
                          "of cputype (16777223) cpusubtype (3) extends past "
                          "the end of the file)"));
  }

  // Two slices where the first wraps offset + size before the overlap check.
  std::string TwoSlices = makeFatHeader(MachO::FAT_MAGIC_64, 2);
  appendFatArch64(TwoSlices, MachO::CPU_TYPE_X86_64,
                  MachO::CPU_SUBTYPE_X86_64_ALL, 72, U64Max - 71, 3);
  appendFatArch64(TwoSlices, MachO::CPU_TYPE_ARM64,
                  MachO::CPU_SUBTYPE_ARM64_ALL, 72, 0, 3);
  EXPECT_THAT_EXPECTED(
      MachOUniversalBinary::create(MemoryBufferRef(TwoSlices, "fat64-2slices")),
      FailedWithMessage("truncated or malformed fat file (offset plus size "
                        "of cputype (16777223) cpusubtype (3) extends past "
                        "the end of the file)"));
}

TEST(MachOUniversalTest, AcceptValidUniversalBinaries) {
  // Valid 32-bit universal binary with two slices ending at exact EOF.
  {
    std::string Buf = makeFatHeader(MachO::FAT_MAGIC, 2);
    appendFatArch32(Buf, MachO::CPU_TYPE_X86_64, MachO::CPU_SUBTYPE_X86_64_ALL,
                    48, 8, 3);
    appendFatArch32(Buf, MachO::CPU_TYPE_ARM64, MachO::CPU_SUBTYPE_ARM64_ALL,
                    56, 16, 3);
    Buf.append(24, '\0');
    ASSERT_EQ(Buf.size(), 72u);

    Expected<std::unique_ptr<MachOUniversalBinary>> UBOrErr =
        MachOUniversalBinary::create(MemoryBufferRef(Buf, "valid-fat32"));
    ASSERT_THAT_EXPECTED(UBOrErr, Succeeded());
    EXPECT_EQ((*UBOrErr)->getMagic(), MachO::FAT_MAGIC);
    EXPECT_EQ((*UBOrErr)->getNumberOfObjects(), 2u);
    auto It = (*UBOrErr)->begin_objects();
    EXPECT_EQ(It->getCPUType(), static_cast<uint32_t>(MachO::CPU_TYPE_X86_64));
    EXPECT_EQ(It->getOffset(), 48u);
    EXPECT_EQ(It->getSize(), 8u);
    ++It;
    EXPECT_EQ(It->getCPUType(), static_cast<uint32_t>(MachO::CPU_TYPE_ARM64));
    EXPECT_EQ(It->getOffset(), 56u);
    EXPECT_EQ(It->getSize(), 16u);

    Expected<std::unique_ptr<Binary>> BinOrErr =
        createBinary(MemoryBufferRef(Buf, "valid-fat32-bin"));
    ASSERT_THAT_EXPECTED(BinOrErr, Succeeded());
    EXPECT_TRUE(isa<MachOUniversalBinary>(BinOrErr->get()));
  }

  // Valid 64-bit universal binary with legal zero-size slice at exact EOF.
  {
    std::string Buf = makeFatHeader(MachO::FAT_MAGIC_64, 1);
    appendFatArch64(Buf, MachO::CPU_TYPE_X86_64, MachO::CPU_SUBTYPE_X86_64_ALL,
                    40, 0, 3);
    ASSERT_EQ(Buf.size(), 40u);

    Expected<std::unique_ptr<MachOUniversalBinary>> UBOrErr =
        MachOUniversalBinary::create(MemoryBufferRef(Buf, "valid-fat64-zero"));
    ASSERT_THAT_EXPECTED(UBOrErr, Succeeded());
    EXPECT_EQ((*UBOrErr)->getMagic(), MachO::FAT_MAGIC_64);
    EXPECT_EQ((*UBOrErr)->getNumberOfObjects(), 1u);
    auto It = (*UBOrErr)->begin_objects();
    EXPECT_EQ(It->getOffset(), 40u);
    EXPECT_EQ(It->getSize(), 0u);
  }

  // Valid 64-bit universal binary with two slices ending at exact EOF.
  {
    std::string Buf = makeFatHeader(MachO::FAT_MAGIC_64, 2);
    appendFatArch64(Buf, MachO::CPU_TYPE_X86_64, MachO::CPU_SUBTYPE_X86_64_ALL,
                    72, 8, 3);
    appendFatArch64(Buf, MachO::CPU_TYPE_ARM64, MachO::CPU_SUBTYPE_ARM64_ALL,
                    80, 16, 3);
    Buf.append(24, '\0');
    ASSERT_EQ(Buf.size(), 96u);

    Expected<std::unique_ptr<MachOUniversalBinary>> UBOrErr =
        MachOUniversalBinary::create(MemoryBufferRef(Buf, "valid-fat64"));
    ASSERT_THAT_EXPECTED(UBOrErr, Succeeded());
    EXPECT_EQ((*UBOrErr)->getMagic(), MachO::FAT_MAGIC_64);
    EXPECT_EQ((*UBOrErr)->getNumberOfObjects(), 2u);
    auto It = (*UBOrErr)->begin_objects();
    EXPECT_EQ(It->getOffset(), 72u);
    EXPECT_EQ(It->getSize(), 8u);
    ++It;
    EXPECT_EQ(It->getOffset(), 80u);
    EXPECT_EQ(It->getSize(), 16u);
  }
}

} // namespace
