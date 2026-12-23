//===-- RegisterTypeBuilderClangTest.cpp ----------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/RegisterTypeBuilder/RegisterTypeBuilderClang.h"
#include "Plugins/Platform/Linux/PlatformLinux.h"
#include "Plugins/TypeSystem/Clang/TypeSystemClang.h"
#include "TestingSupport/SubsystemRAII.h"
#include "TestingSupport/TestUtilities.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Register/RegisterSchema.h"
#include "lldb/Register/RegisterType.h"
#include "lldb/Register/RegisterTypeFlags.h"
#include "lldb/Target/Target.h"
#include "lldb/Utility/ArchSpec.h"
#include "gtest/gtest.h"

#include <mutex>
#include <optional>

using namespace lldb;
using namespace lldb_private;

namespace {

class RegisterTypeBuilderClangTest : public testing::Test {
public:
  SubsystemRAII<FileSystem, HostInfo, TypeSystemClang,
                platform_linux::PlatformLinux>
      subsystems;

protected:
  void SetUp() override {
    std::call_once(TestUtilities::g_debugger_initialize_flag,
                   []() { Debugger::Initialize(nullptr); });
    ArchSpec host_arch("x86_64-pc-linux");
    m_default_arch = Target::GetDefaultArchitecture();
    Target::SetDefaultArchitecture(host_arch);
    Platform::SetHostPlatform(
        platform_linux::PlatformLinux::CreateInstance(true, &host_arch));
    m_debugger_sp = Debugger::CreateInstance();
  }

  void TearDown() override { Target::SetDefaultArchitecture(m_default_arch); }

  static RegisterDescriptor MakeRegisterInfo(const RegisterType &type,
                                             uint32_t byte_size) {
    RegisterDescriptor info{};
    info.name = "test";
    info.byte_size = byte_size;
    info.type = &type;
    return info;
  }

  DebuggerSP m_debugger_sp;
  ArchSpec m_default_arch;
};

TEST_F(RegisterTypeBuilderClangTest, ReusesCachedType) {
  Target &target = m_debugger_sp->GetDummyTarget();
  RegisterTypeFlags flags("flags", 4,
                          {RegisterTypeFlags::Field("field", 0, 31)});
  RegisterDescriptor info = MakeRegisterInfo(flags, 4);
  RegisterTypeBuilderClang builder(target);

  CompilerType first = builder.GetRegisterType(info);
  CompilerType second = builder.GetRegisterType(info);

  ASSERT_TRUE(first);
  ASSERT_TRUE(second);
  EXPECT_EQ(first, second);
}

// XML type IDs are scoped to a feature, so separate features may define
// different types using the same ID.
TEST_F(RegisterTypeBuilderClangTest, DistinguishesTypesWithTheSameID) {
  Target &target = m_debugger_sp->GetDummyTarget();
  RegisterTypeFlags first_flags("flags", 4,
                                {RegisterTypeFlags::Field("first", 0, 31)});
  RegisterTypeFlags second_flags("flags", 4,
                                 {RegisterTypeFlags::Field("second", 0, 31)});
  RegisterTypeBuilderClang builder(target);

  CompilerType first =
      builder.GetRegisterType(MakeRegisterInfo(first_flags, 4));
  CompilerType second =
      builder.GetRegisterType(MakeRegisterInfo(second_flags, 4));

  ASSERT_TRUE(first);
  ASSERT_TRUE(second);
  EXPECT_NE(first, second);

  std::string first_field_name;
  std::string second_field_name;
  ASSERT_TRUE(
      first.GetFieldAtIndex(0, first_field_name, nullptr, nullptr, nullptr));
  ASSERT_TRUE(
      second.GetFieldAtIndex(0, second_field_name, nullptr, nullptr, nullptr));
  EXPECT_EQ(first_field_name, "first");
  EXPECT_EQ(second_field_name, "second");
}

TEST_F(RegisterTypeBuilderClangTest, RegisterSizeIsPartOfCacheKey) {
  Target &target = m_debugger_sp->GetDummyTarget();
  RegisterTypeEnum type("enum", {{0, "zero"}, {1, "one"}});
  RegisterTypeBuilderClang builder(target);

  CompilerType four_byte = builder.GetRegisterType(MakeRegisterInfo(type, 4));
  CompilerType eight_byte = builder.GetRegisterType(MakeRegisterInfo(type, 8));

  ASSERT_TRUE(four_byte);
  ASSERT_TRUE(eight_byte);
  EXPECT_NE(four_byte, eight_byte);
  EXPECT_EQ(llvm::expectedToOptional(four_byte.GetByteSize(nullptr)), 4u);
  EXPECT_EQ(llvm::expectedToOptional(eight_byte.GetByteSize(nullptr)), 8u);
  EXPECT_EQ(four_byte, builder.GetRegisterType(MakeRegisterInfo(type, 4)));
  EXPECT_EQ(eight_byte, builder.GetRegisterType(MakeRegisterInfo(type, 8)));
}

TEST_F(RegisterTypeBuilderClangTest, DistinguishesReusedObjectAddresses) {
  Target &target = m_debugger_sp->GetDummyTarget();
  RegisterTypeBuilderClang builder(target);
  std::optional<RegisterTypeEnum> type;

  type.emplace("enum", RegisterTypeEnum::Enumerators{{0, "first"}});
  const RegisterTypeEnum *first_address = &*type;
  uint64_t first_uid = type->GetUID();
  CompilerType first = builder.GetRegisterType(MakeRegisterInfo(*type, 4));
  ASSERT_TRUE(first);

  type.reset();
  type.emplace("enum", RegisterTypeEnum::Enumerators{{0, "second"}});
  ASSERT_EQ(first_address, &*type);
  ASSERT_NE(first_uid, type->GetUID());
  CompilerType second = builder.GetRegisterType(MakeRegisterInfo(*type, 4));

  ASSERT_TRUE(second);
  EXPECT_NE(first, second);
}

TEST_F(RegisterTypeBuilderClangTest, CacheFollowsScratchTypeSystem) {
  Target &target = m_debugger_sp->GetDummyTarget();
  RegisterTypeEnum type("enum", {{0, "zero"}, {1, "one"}});
  RegisterDescriptor info = MakeRegisterInfo(type, 4);
  RegisterTypeBuilderClang builder(target);

  CompilerType first = builder.GetRegisterType(info);
  ASSERT_TRUE(first);
  std::shared_ptr<TypeSystemClang> first_type_system =
      first.GetTypeSystem<TypeSystemClang>();
  ASSERT_TRUE(first_type_system);

  target.ClearModules(/*delete_locations=*/false);

  CompilerType second = builder.GetRegisterType(info);
  ASSERT_TRUE(second);
  std::shared_ptr<TypeSystemClang> second_type_system =
      second.GetTypeSystem<TypeSystemClang>();
  ASSERT_TRUE(second_type_system);
  EXPECT_NE(first_type_system, second_type_system);
  EXPECT_NE(first, second);
}

TEST_F(RegisterTypeBuilderClangTest, BuildsFixedSizeBuiltin) {
  Target &target = m_debugger_sp->GetDummyTarget();
  RegisterTypeBuiltin builtin("uint32", eEncodingUint, eFormatHex, 4);
  RegisterTypeBuilderClang builder(target);

  CompilerType type = builder.GetRegisterType(MakeRegisterInfo(builtin, 4));
  lldb::TypeSystemClangSP type_system =
      ScratchTypeSystemClang::GetForTarget(target);

  ASSERT_TRUE(type);
  ASSERT_TRUE(type_system);
  EXPECT_EQ(type,
            type_system->GetType(type_system->getASTContext().UnsignedIntTy));
}

TEST_F(RegisterTypeBuilderClangTest, BuildsNamedBuiltins) {
  Target &target = m_debugger_sp->GetDummyTarget();
  RegisterTypeBuiltin boolean("bool", eEncodingUint, eFormatBoolean, 1);
  RegisterTypeBuiltin ieee_half("ieee_half", eEncodingIEEE754, eFormatFloat, 2);
  RegisterTypeBuiltin bfloat16("bfloat16", eEncodingIEEE754, eFormatFloat, 2);
  RegisterTypeBuilderClang builder(target);

  CompilerType bool_type =
      builder.GetRegisterType(MakeRegisterInfo(boolean, 1));
  CompilerType half_type =
      builder.GetRegisterType(MakeRegisterInfo(ieee_half, 2));
  CompilerType bfloat_type =
      builder.GetRegisterType(MakeRegisterInfo(bfloat16, 2));
  lldb::TypeSystemClangSP type_system =
      ScratchTypeSystemClang::GetForTarget(target);

  ASSERT_TRUE(type_system);
  clang::ASTContext &ast = type_system->getASTContext();
  EXPECT_EQ(bool_type, type_system->GetType(ast.BoolTy));
  EXPECT_EQ(half_type, type_system->GetType(ast.HalfTy));
  EXPECT_EQ(bfloat_type, type_system->GetType(ast.BFloat16Ty));
}

TEST_F(RegisterTypeBuilderClangTest, BuildsTargetSizedPointer) {
  Target &target = m_debugger_sp->GetDummyTarget();
  RegisterTypeBuiltin builtin("data_ptr", eEncodingUint, eFormatAddressInfo,
                              std::nullopt);
  RegisterTypeBuilderClang builder(target);

  CompilerType type = builder.GetRegisterType(MakeRegisterInfo(builtin, 8));
  lldb::TypeSystemClangSP type_system =
      ScratchTypeSystemClang::GetForTarget(target);

  ASSERT_TRUE(type);
  ASSERT_TRUE(type_system);
  EXPECT_EQ(type, type_system->GetType(type_system->getASTContext().VoidPtrTy));
}

TEST_F(RegisterTypeBuilderClangTest, RejectsSizeMismatch) {
  Target &target = m_debugger_sp->GetDummyTarget();
  RegisterTypeBuiltin uint32("uint32", eEncodingUint, eFormatHex, 4);
  RegisterTypeBuiltin pointer("data_ptr", eEncodingUint, eFormatAddressInfo,
                              std::nullopt);
  RegisterTypeBuilderClang builder(target);

  EXPECT_FALSE(builder.GetRegisterType(MakeRegisterInfo(uint32, 8)));
  EXPECT_FALSE(builder.GetRegisterType(MakeRegisterInfo(pointer, 4)));
}

TEST_F(RegisterTypeBuilderClangTest, BuildsPowerOfTwoVector) {
  Target &target = m_debugger_sp->GetDummyTarget();
  RegisterTypeBuiltin element_type("ieee_single", eEncodingIEEE754,
                                   eFormatFloat, 4);
  RegisterTypeVector vector_type("v4f", &element_type, 4);
  RegisterTypeBuilderClang builder(target);

  CompilerType type =
      builder.GetRegisterType(MakeRegisterInfo(vector_type, 16));

  ASSERT_TRUE(type);
  EXPECT_EQ(llvm::expectedToOptional(type.GetByteSize(nullptr)), 16u);
  EXPECT_TRUE(type.IsVectorType());
  EXPECT_EQ(llvm::expectedToOptional(type.GetNumChildren(true, nullptr)), 4u);
}

TEST_F(RegisterTypeBuilderClangTest, PreservesThreeLaneVectorLayout) {
  Target &target = m_debugger_sp->GetDummyTarget();
  RegisterTypeBuiltin element_type("ieee_single", eEncodingIEEE754,
                                   eFormatFloat, 4);
  RegisterTypeVector vector_type("v3f", &element_type, 3);
  RegisterTypeBuilderClang builder(target);

  CompilerType type =
      builder.GetRegisterType(MakeRegisterInfo(vector_type, 12));

  ASSERT_TRUE(type);
  EXPECT_EQ(llvm::expectedToOptional(type.GetByteSize(nullptr)), 12u);
  EXPECT_TRUE(type.IsArrayType());
  EXPECT_FALSE(type.IsVectorType());
  EXPECT_EQ(llvm::expectedToOptional(type.GetNumChildren(true, nullptr)), 3u);
}

TEST_F(RegisterTypeBuilderClangTest, BuildsNestedVectors) {
  Target &target = m_debugger_sp->GetDummyTarget();
  RegisterTypeBuiltin element_type("ieee_single", eEncodingIEEE754,
                                   eFormatFloat, 4);
  RegisterTypeVector inner_type("v2f", &element_type, 2);
  RegisterTypeVector outer_type("v2v2f", &inner_type, 2);
  RegisterTypeBuilderClang builder(target);

  CompilerType type = builder.GetRegisterType(MakeRegisterInfo(outer_type, 16));

  ASSERT_TRUE(type);
  EXPECT_EQ(llvm::expectedToOptional(type.GetByteSize(nullptr)), 16u);
  EXPECT_TRUE(type.IsArrayType());
  EXPECT_EQ(llvm::expectedToOptional(type.GetNumChildren(true, nullptr)), 2u);

  CompilerType inner = type.GetArrayElementType(nullptr);
  ASSERT_TRUE(inner);
  EXPECT_TRUE(inner.IsVectorType());
  EXPECT_EQ(llvm::expectedToOptional(inner.GetNumChildren(true, nullptr)), 2u);
}

TEST_F(RegisterTypeBuilderClangTest, BuildsTargetSizedPointerVector) {
  Target &target = m_debugger_sp->GetDummyTarget();
  RegisterTypeBuiltin pointer_type("data_ptr", eEncodingUint,
                                   eFormatAddressInfo, std::nullopt);
  RegisterTypeVector vector_type("v2p", &pointer_type, 2);
  RegisterTypeBuilderClang builder(target);

  CompilerType type =
      builder.GetRegisterType(MakeRegisterInfo(vector_type, 16));

  ASSERT_TRUE(type);
  EXPECT_EQ(llvm::expectedToOptional(type.GetByteSize(nullptr)), 16u);
  EXPECT_TRUE(type.IsArrayType());
  EXPECT_EQ(llvm::expectedToOptional(type.GetNumChildren(true, nullptr)), 2u);
}

TEST_F(RegisterTypeBuilderClangTest, BuildsBoolVectorAsArray) {
  Target &target = m_debugger_sp->GetDummyTarget();
  RegisterTypeBuiltin element_type("bool", eEncodingUint, eFormatBoolean, 1);
  RegisterTypeVector vector_type("v4b", &element_type, 4);
  RegisterTypeBuilderClang builder(target);

  CompilerType type = builder.GetRegisterType(MakeRegisterInfo(vector_type, 4));

  ASSERT_TRUE(type);
  EXPECT_EQ(llvm::expectedToOptional(type.GetByteSize(nullptr)), 4u);
  EXPECT_TRUE(type.IsArrayType());
  EXPECT_FALSE(type.IsVectorType());
  EXPECT_EQ(llvm::expectedToOptional(type.GetNumChildren(true, nullptr)), 4u);
}

TEST_F(RegisterTypeBuilderClangTest, BuildsSingleUint128Vector) {
  Target &target = m_debugger_sp->GetDummyTarget();
  RegisterTypeBuiltin element_type("uint128", eEncodingUint, eFormatHex, 16);
  RegisterTypeVector vector_type("v1u128", &element_type, 1);
  RegisterTypeBuilderClang builder(target);

  CompilerType type =
      builder.GetRegisterType(MakeRegisterInfo(vector_type, 16));

  ASSERT_TRUE(type);
  EXPECT_EQ(llvm::expectedToOptional(type.GetByteSize(nullptr)), 16u);
  EXPECT_TRUE(type.IsVectorType());
  EXPECT_EQ(llvm::expectedToOptional(type.GetNumChildren(true, nullptr)), 1u);
}

TEST_F(RegisterTypeBuilderClangTest, RejectsVectorSizeMismatch) {
  Target &target = m_debugger_sp->GetDummyTarget();
  RegisterTypeBuiltin float_type("ieee_single", eEncodingIEEE754, eFormatFloat,
                                 4);
  RegisterTypeVector float_vector("v4f", &float_type, 4);
  RegisterTypeBuiltin pointer_type("data_ptr", eEncodingUint,
                                   eFormatAddressInfo, std::nullopt);
  RegisterTypeVector pointer_vector("v2p", &pointer_type, 2);
  RegisterTypeBuilderClang builder(target);

  EXPECT_FALSE(builder.GetRegisterType(MakeRegisterInfo(float_vector, 12)));
  EXPECT_FALSE(builder.GetRegisterType(MakeRegisterInfo(float_vector, 20)));
  EXPECT_FALSE(builder.GetRegisterType(MakeRegisterInfo(pointer_vector, 0)));
  EXPECT_FALSE(builder.GetRegisterType(MakeRegisterInfo(pointer_vector, 15)));
}

TEST_F(RegisterTypeBuilderClangTest, BuildsPackedUnion) {
  Target &target = m_debugger_sp->GetDummyTarget();
  RegisterTypeBuiltin float_type("ieee_single", eEncodingIEEE754, eFormatFloat,
                                 4);
  RegisterTypeBuiltin double_type("ieee_double", eEncodingIEEE754, eFormatFloat,
                                  8);
  RegisterTypeUnion union_type("views",
                               {RegisterTypeUnion::Field("f32", &float_type),
                                RegisterTypeUnion::Field("f64", &double_type)});
  RegisterTypeBuilderClang builder(target);

  CompilerType type = builder.GetRegisterType(MakeRegisterInfo(union_type, 8));

  ASSERT_TRUE(type);
  EXPECT_EQ(type.GetTypeClass(), eTypeClassUnion);
  EXPECT_EQ(llvm::expectedToOptional(type.GetByteSize(nullptr)), 8u);
  EXPECT_EQ(type.GetNumFields(), 2u);
  EXPECT_EQ(type, builder.GetRegisterType(MakeRegisterInfo(union_type, 8)));
  for (size_t index = 0; index < 2; ++index) {
    std::string name;
    uint64_t bit_offset = UINT64_MAX;
    ASSERT_TRUE(
        type.GetFieldAtIndex(index, name, &bit_offset, nullptr, nullptr));
    EXPECT_EQ(bit_offset, 0u);
  }
}

TEST_F(RegisterTypeBuilderClangTest, AllowsUnionSmallerThanRegister) {
  Target &target = m_debugger_sp->GetDummyTarget();
  RegisterTypeBuiltin uint32_type("uint32", eEncodingUint, eFormatHex, 4);
  RegisterTypeUnion union_type(
      "small", {RegisterTypeUnion::Field("value", &uint32_type)});
  RegisterTypeBuilderClang builder(target);

  CompilerType type = builder.GetRegisterType(MakeRegisterInfo(union_type, 16));

  ASSERT_TRUE(type);
  EXPECT_EQ(llvm::expectedToOptional(type.GetByteSize(nullptr)), 4u);
}

TEST_F(RegisterTypeBuilderClangTest, BuildsOddSizedUnion) {
  Target &target = m_debugger_sp->GetDummyTarget();
  RegisterTypeBuiltin byte_type("uint8", eEncodingUint, eFormatHex, 1);
  RegisterTypeVector bytes_type("v3u8", &byte_type, 3);
  RegisterTypeBuiltin uint16_type("uint16", eEncodingUint, eFormatHex, 2);
  RegisterTypeUnion union_type(
      "odd", {RegisterTypeUnion::Field("bytes", &bytes_type),
              RegisterTypeUnion::Field("word", &uint16_type)});
  RegisterTypeBuilderClang builder(target);

  CompilerType type = builder.GetRegisterType(MakeRegisterInfo(union_type, 3));

  ASSERT_TRUE(type);
  EXPECT_EQ(llvm::expectedToOptional(type.GetByteSize(nullptr)), 3u);
  EXPECT_EQ(type.GetNumFields(), 2u);
}

TEST_F(RegisterTypeBuilderClangTest, BuildsNestedUnionAndVectorMembers) {
  Target &target = m_debugger_sp->GetDummyTarget();
  RegisterTypeBuiltin float_type("ieee_single", eEncodingIEEE754, eFormatFloat,
                                 4);
  RegisterTypeVector vector_type("v4f", &float_type, 4);
  RegisterTypeUnion inner_type(
      "inner", {RegisterTypeUnion::Field("scalar", &float_type),
                RegisterTypeUnion::Field("lanes", &vector_type)});
  RegisterTypeUnion outer_type("outer",
                               {RegisterTypeUnion::Field("view", &inner_type),
                                RegisterTypeUnion::Field("raw", &vector_type)});
  RegisterTypeBuilderClang builder(target);

  CompilerType type = builder.GetRegisterType(MakeRegisterInfo(outer_type, 16));

  ASSERT_TRUE(type);
  EXPECT_EQ(llvm::expectedToOptional(type.GetByteSize(nullptr)), 16u);
  EXPECT_EQ(type.GetNumFields(), 2u);
  std::string name;
  CompilerType inner = type.GetFieldAtIndex(0, name, nullptr, nullptr, nullptr);
  ASSERT_TRUE(inner);
  EXPECT_EQ(name, "view");
  EXPECT_EQ(inner.GetNumFields(), 2u);
}

TEST_F(RegisterTypeBuilderClangTest, BuildsVectorOfUnions) {
  Target &target = m_debugger_sp->GetDummyTarget();
  RegisterTypeBuiltin float_type("ieee_single", eEncodingIEEE754, eFormatFloat,
                                 4);
  RegisterTypeBuiltin uint32_type("uint32", eEncodingUint, eFormatHex, 4);
  RegisterTypeUnion element_type(
      "views", {RegisterTypeUnion::Field("f32", &float_type),
                RegisterTypeUnion::Field("u32", &uint32_type)});
  RegisterTypeVector vector_type("v4views", &element_type, 4);
  RegisterTypeBuilderClang builder(target);

  CompilerType type =
      builder.GetRegisterType(MakeRegisterInfo(vector_type, 16));

  ASSERT_TRUE(type);
  EXPECT_EQ(llvm::expectedToOptional(type.GetByteSize(nullptr)), 16u);
  EXPECT_TRUE(type.IsArrayType());
  EXPECT_EQ(llvm::expectedToOptional(type.GetNumChildren(true, nullptr)), 4u);
}

TEST_F(RegisterTypeBuilderClangTest, BuildsVectorOfTargetSizedUnions) {
  Target &target = m_debugger_sp->GetDummyTarget();
  lldb::TypeSystemClangSP type_system =
      ScratchTypeSystemClang::GetForTarget(target);
  ASSERT_TRUE(type_system);
  std::optional<uint64_t> pointer_size = llvm::expectedToOptional(
      type_system->GetType(type_system->getASTContext().VoidPtrTy)
          .GetByteSize(nullptr));
  ASSERT_TRUE(pointer_size);

  RegisterTypeBuiltin pointer_type("data_ptr", eEncodingUint,
                                   eFormatAddressInfo, std::nullopt);
  RegisterTypeUnion element_type(
      "pointer_view", {RegisterTypeUnion::Field("pointer", &pointer_type)});
  RegisterTypeVector vector_type("pointer_views", &element_type, 2);
  RegisterTypeBuilderClang builder(target);

  CompilerType type = builder.GetRegisterType(
      MakeRegisterInfo(vector_type, static_cast<uint32_t>(*pointer_size * 2)));

  ASSERT_TRUE(type);
  EXPECT_EQ(llvm::expectedToOptional(type.GetByteSize(nullptr)),
            *pointer_size * 2);
  EXPECT_EQ(llvm::expectedToOptional(type.GetNumChildren(true, nullptr)), 2u);
}

TEST_F(RegisterTypeBuilderClangTest, BuildsTargetSizedUnionMember) {
  Target &target = m_debugger_sp->GetDummyTarget();
  lldb::TypeSystemClangSP type_system =
      ScratchTypeSystemClang::GetForTarget(target);
  ASSERT_TRUE(type_system);
  std::optional<uint64_t> pointer_size = llvm::expectedToOptional(
      type_system->GetType(type_system->getASTContext().VoidPtrTy)
          .GetByteSize(nullptr));
  ASSERT_TRUE(pointer_size);

  RegisterTypeBuiltin pointer_type("data_ptr", eEncodingUint,
                                   eFormatAddressInfo, std::nullopt);
  RegisterTypeUnion union_type(
      "pointer_view", {RegisterTypeUnion::Field("pointer", &pointer_type)});
  RegisterTypeBuilderClang builder(target);

  CompilerType type = builder.GetRegisterType(
      MakeRegisterInfo(union_type, static_cast<uint32_t>(*pointer_size)));

  ASSERT_TRUE(type);
  EXPECT_EQ(llvm::expectedToOptional(type.GetByteSize(nullptr)), pointer_size);
}

TEST_F(RegisterTypeBuilderClangTest, RejectsOversizedUnion) {
  Target &target = m_debugger_sp->GetDummyTarget();
  RegisterTypeBuiltin uint64_type("uint64", eEncodingUint, eFormatHex, 8);
  RegisterTypeUnion union_type(
      "wide", {RegisterTypeUnion::Field("value", &uint64_type)});
  RegisterTypeBuilderClang builder(target);

  EXPECT_FALSE(builder.GetRegisterType(MakeRegisterInfo(union_type, 4)));
}

} // namespace
