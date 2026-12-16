//===-- AppleObjCClassDescriptorV2Test.cpp --------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/LanguageRuntime/ObjC/AppleObjCRuntime/AppleObjCClassDescriptorV2.h"
#include "lldb/Utility/DataExtractor.h"
#include "lldb/lldb-defines.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Endian.h"
#include "gtest/gtest.h"

#include <array>

using namespace lldb_private;

namespace {
// Encode the three fields of a small (relative) method list entry.
std::array<uint8_t, 12> EncodeSmallMethod(int32_t name, int32_t types,
                                          int32_t imp) {
  std::array<uint8_t, 12> bytes;
  llvm::support::endian::write32le(bytes.data(), name);
  llvm::support::endian::write32le(bytes.data() + 4, types);
  llvm::support::endian::write32le(bytes.data() + 8, imp);
  return bytes;
}

ClassDescriptorV2::method_t ReadSmallMethod(llvm::ArrayRef<uint8_t> bytes,
                                            lldb::addr_t addr,
                                            lldb::addr_t base) {
  DataExtractor extractor(bytes.data(), bytes.size(), lldb::eByteOrderLittle,
                          /*addr_size=*/8);
  ClassDescriptorV2::method_t method;
  // With direct selectors, reading a method does not touch process memory.
  EXPECT_TRUE(method.Read(extractor, /*process=*/nullptr, addr, base,
                          /*is_small=*/true, /*has_direct_sel=*/true,
                          /*has_relative_types=*/false));
  return method;
}
} // namespace

// Each field of a small method is a signed offset from the field itself. The
// functions, and with some linkers the type strings, come before the method
// list, so negative offsets must not be zero-extended.
TEST(AppleObjCClassDescriptorV2Test, SmallMethodNegativeOffsets) {
  const lldb::addr_t addr = 0x100004000;
  ClassDescriptorV2::method_t method = ReadSmallMethod(
      EncodeSmallMethod(-0x100, -0x200, -0x300), addr, LLDB_INVALID_ADDRESS);
  EXPECT_EQ(method.m_name_ptr, addr - 0x100);
  EXPECT_EQ(method.m_types_ptr, addr + 4 - 0x200);
  EXPECT_EQ(method.m_imp_ptr, addr + 8 - 0x300);
}

TEST(AppleObjCClassDescriptorV2Test, SmallMethodPositiveOffsets) {
  const lldb::addr_t addr = 0x100004000;
  ClassDescriptorV2::method_t method = ReadSmallMethod(
      EncodeSmallMethod(0x100, 0x200, 0x300), addr, LLDB_INVALID_ADDRESS);
  EXPECT_EQ(method.m_name_ptr, addr + 0x100);
  EXPECT_EQ(method.m_types_ptr, addr + 4 + 0x200);
  EXPECT_EQ(method.m_imp_ptr, addr + 8 + 0x300);
}

// In the shared cache, a direct selector's offset is relative to a base
// address instead of the field. That offset is signed too.
TEST(AppleObjCClassDescriptorV2Test, SmallMethodNegativeSelectorBaseOffset) {
  const lldb::addr_t addr = 0x180004000;
  const lldb::addr_t base = 0x180008000;
  ClassDescriptorV2::method_t method =
      ReadSmallMethod(EncodeSmallMethod(-0x10, -0x20, -0x30), addr, base);
  EXPECT_EQ(method.m_name_ptr, base - 0x10);
  EXPECT_EQ(method.m_types_ptr, addr + 4 - 0x20);
  EXPECT_EQ(method.m_imp_ptr, addr + 8 - 0x30);
}
