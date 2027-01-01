//===- DebugTypeODRUniquingTest.cpp - Debug type ODR uniquing tests -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/BinaryFormat/Dwarf.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/LLVMContext.h"
#include "gtest/gtest.h"
using namespace llvm;

namespace {

TEST(DebugTypeODRUniquingTest, enableDebugTypeODRUniquing) {
  LLVMContext Context;
  EXPECT_FALSE(Context.isODRUniquingDebugTypes());
  Context.enableDebugTypeODRUniquing();
  EXPECT_TRUE(Context.isODRUniquingDebugTypes());
  Context.disableDebugTypeODRUniquing();
  EXPECT_FALSE(Context.isODRUniquingDebugTypes());
}

TEST(DebugTypeODRUniquingTest, getODRType) {
  LLVMContext Context;
  MDString &UUID = *MDString::get(Context, "string");

  // Without a type map, this should return null.
  EXPECT_FALSE(DICompositeType::getODRType(
      Context, UUID, dwarf::DW_TAG_class_type, nullptr, nullptr, 0, nullptr,
      nullptr, 0, 0, 0, nullptr, 0, DINode::FlagZero, nullptr, 0, std::nullopt,
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
      nullptr));

  // Enable the mapping.  There still shouldn't be a type.
  Context.enableDebugTypeODRUniquing();
  EXPECT_FALSE(DICompositeType::getODRTypeIfExists(Context, UUID));

  // Create some ODR-uniqued type.
  auto &CT = *DICompositeType::getODRType(
      Context, UUID, dwarf::DW_TAG_class_type, nullptr, nullptr, 0, nullptr,
      nullptr, 0, 0, 0, nullptr, 0, DINode::FlagZero, nullptr, 0, std::nullopt,
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
      nullptr);
  EXPECT_EQ(UUID.getString(), CT.getIdentifier());

  // Check that we get it back, even if we change a field.
  EXPECT_EQ(&CT, DICompositeType::getODRTypeIfExists(Context, UUID));
  EXPECT_EQ(&CT, DICompositeType::getODRType(
                     Context, UUID, dwarf::DW_TAG_class_type, nullptr, nullptr,
                     0, nullptr, nullptr, 0, 0, 0, nullptr, 0, DINode::FlagZero,
                     nullptr, 0, std::nullopt, nullptr, nullptr, nullptr,
                     nullptr, nullptr, nullptr, nullptr, nullptr, nullptr));
  EXPECT_EQ(&CT, DICompositeType::getODRType(
                     Context, UUID, dwarf::DW_TAG_class_type,
                     MDString::get(Context, "name"), nullptr, 0, nullptr,
                     nullptr, 0, 0, 0, nullptr, 0, DINode::FlagZero, nullptr, 0,
                     std::nullopt, nullptr, nullptr, nullptr, nullptr, nullptr,
                     nullptr, nullptr, nullptr, nullptr));

  // Check that it's discarded with the type map.
  Context.disableDebugTypeODRUniquing();
  EXPECT_FALSE(DICompositeType::getODRTypeIfExists(Context, UUID));

  // And it shouldn't magically reappear...
  Context.enableDebugTypeODRUniquing();
  EXPECT_FALSE(DICompositeType::getODRTypeIfExists(Context, UUID));
}

TEST(DebugTypeODRUniquingTest, buildODRType) {
  LLVMContext Context;
  Context.enableDebugTypeODRUniquing();

  // Build an ODR type that's a forward decl.
  MDString &UUID = *MDString::get(Context, "Type");
  auto &CT = *DICompositeType::buildODRType(
      Context, UUID, dwarf::DW_TAG_class_type, nullptr, nullptr, 0, nullptr,
      nullptr, 0, 0, 0, nullptr, 0, DINode::FlagFwdDecl, nullptr, 0,
      std::nullopt, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr);
  EXPECT_EQ(&CT, DICompositeType::getODRTypeIfExists(Context, UUID));
  EXPECT_EQ(dwarf::DW_TAG_class_type, CT.getTag());

  // Update with another forward decl.  This should be a no-op.
  EXPECT_EQ(&CT,
            DICompositeType::buildODRType(
                Context, UUID, dwarf::DW_TAG_class_type, nullptr, nullptr, 0,
                nullptr, nullptr, 0, 0, 0, nullptr, 0, DINode::FlagFwdDecl,
                nullptr, 0, std::nullopt, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr));

  EXPECT_FALSE(DICompositeType::buildODRType(
      Context, UUID, dwarf::DW_TAG_structure_type, nullptr, nullptr, 0, nullptr,
      nullptr, 0, 0, 0, nullptr, 0, DINode::FlagFwdDecl, nullptr, 0,
      std::nullopt, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr));

  // Update with a definition.  This time we should see a change.
  EXPECT_EQ(&CT, DICompositeType::buildODRType(
                     Context, UUID, dwarf::DW_TAG_class_type, nullptr, nullptr,
                     0, nullptr, nullptr, 0, 0, 0, nullptr, 0, DINode::FlagZero,
                     nullptr, 0, std::nullopt, nullptr, nullptr, nullptr,
                     nullptr, nullptr, nullptr, nullptr, nullptr, nullptr));
  EXPECT_FALSE(CT.isForwardDecl());

  // Further updates should be ignored.
  EXPECT_EQ(&CT,
            DICompositeType::buildODRType(
                Context, UUID, dwarf::DW_TAG_class_type, nullptr, nullptr, 0,
                nullptr, nullptr, 0, 0, 0, nullptr, 0, DINode::FlagFwdDecl,
                nullptr, 0, std::nullopt, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr));
  EXPECT_FALSE(CT.isForwardDecl());
  EXPECT_EQ(&CT,
            DICompositeType::buildODRType(
                Context, UUID, dwarf::DW_TAG_class_type, nullptr, nullptr, 111u,
                nullptr, nullptr, 0, 0, 0, nullptr, 0, DINode::FlagZero,
                nullptr, 0, std::nullopt, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr));
  EXPECT_NE(111u, CT.getLine());
}

TEST(DebugTypeODRUniquingTest, buildODRTypeFields) {
  LLVMContext Context;
  Context.enableDebugTypeODRUniquing();

  // Build an ODR type that's a forward decl with no other fields set.
  MDString &UUID = *MDString::get(Context, "UUID");
  auto &CT = *DICompositeType::buildODRType(
      Context, UUID, 0, nullptr, nullptr, 0, nullptr, nullptr, 0, 0, 0, nullptr,
      0, DINode::FlagFwdDecl, nullptr, 0, std::nullopt, nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);

// Create macros for running through all the fields except Identifier and Flags.
#define FOR_EACH_MDFIELD()                                                     \
  DO_FOR_FIELD(Name)                                                           \
  DO_FOR_FIELD(File)                                                           \
  DO_FOR_FIELD(Scope)                                                          \
  DO_FOR_FIELD(BaseType)                                                       \
  DO_FOR_FIELD(Elements)                                                       \
  DO_FOR_FIELD(VTableHolder)                                                   \
  DO_FOR_FIELD(TemplateParams)                                                 \
  DO_FOR_FIELD(SizeInBits)                                                     \
  DO_FOR_FIELD(OffsetInBits)
#define FOR_EACH_INLINEFIELD()                                                 \
  DO_FOR_FIELD(Line)                                                           \
  DO_FOR_FIELD(AlignInBits)                                                    \
  DO_FOR_FIELD(NumExtraInhabitants)                                            \
  DO_FOR_FIELD(RuntimeLang)                                                    \
  DO_FOR_FIELD(EnumKind)

// Create all the fields.
#define DO_FOR_FIELD(X) auto *X = MDString::get(Context, #X);
  FOR_EACH_MDFIELD();
#undef DO_FOR_FIELD
  unsigned NonZeroInit = 0;
#define DO_FOR_FIELD(X) auto X = ++NonZeroInit;
  FOR_EACH_INLINEFIELD();
#undef DO_FOR_FIELD

  // Replace all the fields with new values that are distinct from each other.
  EXPECT_EQ(&CT,
            DICompositeType::buildODRType(
                Context, UUID, 0, Name, File, Line, Scope, BaseType, SizeInBits,
                AlignInBits, OffsetInBits, nullptr, NumExtraInhabitants,
                DINode::FlagArtificial, Elements, RuntimeLang, EnumKind,
                VTableHolder, TemplateParams, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr));

  // Confirm that all the right fields got updated.
#define DO_FOR_FIELD(X) EXPECT_EQ(X, CT.getRaw##X());
  FOR_EACH_MDFIELD();
#undef DO_FOR_FIELD
#undef FOR_EACH_MDFIELD
#define DO_FOR_FIELD(X) EXPECT_EQ(X, CT.get##X());
  FOR_EACH_INLINEFIELD();
#undef DO_FOR_FIELD
#undef FOR_EACH_INLINEFIELD
  EXPECT_EQ(DINode::FlagArtificial, CT.getFlags());
  EXPECT_EQ(&UUID, CT.getRawIdentifier());
}

TEST(DebugTypeODRUniquingTest, buildODRTypeLocalScope) {
  LLVMContext Context;
  Context.enableDebugTypeODRUniquing();

  auto makeSP = [&] {
    return DISubprogram::getDistinct(
        Context, nullptr, "", "", nullptr, 0, nullptr, 0, nullptr, 0, 0,
        DINode::FlagZero, DISubprogram::SPFlagZero, nullptr);
  };
  auto build = [&](MDString &UUID, Metadata *Scope, DINode::DIFlags Flags) {
    return DICompositeType::buildODRType(
        Context, UUID, dwarf::DW_TAG_class_type, nullptr, nullptr, 0, Scope,
        nullptr, nullptr, 0, nullptr, nullptr, 0, Flags, nullptr, 0,
        std::nullopt, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr);
  };
  DISubprogram *SP1 = makeSP();
  DISubprogram *SP2 = makeSP();

  // Completing a function-local forward decl doesn't move it to another scope.
  for (Metadata *NewScope :
       {static_cast<Metadata *>(SP2), static_cast<Metadata *>(nullptr)}) {
    MDString &UUID = *MDString::get(Context, NewScope ? "Local" : "NoScope");
    DICompositeType *CT = build(UUID, SP1, DINode::FlagFwdDecl);
    EXPECT_EQ(CT, build(UUID, NewScope, DINode::FlagZero));
    EXPECT_FALSE(CT->isForwardDecl());
    EXPECT_EQ(SP1, CT->getRawScope());
  }

  // A forward decl which isn't local takes the scope of the definition.
  MDString &UUID = *MDString::get(Context, "Global");
  DICompositeType *CT = build(UUID, nullptr, DINode::FlagFwdDecl);
  EXPECT_EQ(CT, build(UUID, SP2, DINode::FlagZero));
  EXPECT_FALSE(CT->isForwardDecl());
  EXPECT_EQ(SP2, CT->getRawScope());
}

TEST(DebugTypeODRUniquingTest, sizeConflict) {
  LLVMContext Context;
  Context.enableDebugTypeODRUniquing();

  auto makeSize = [&](uint64_t Bits) -> Metadata * {
    return ConstantAsMetadata::get(
        ConstantInt::get(Type::getInt64Ty(Context), Bits));
  };
  Metadata *Size0 = makeSize(0);
  Metadata *Size192 = makeSize(192);
  Metadata *Size320 = makeSize(320);

  // Forward decl with ConstantInt(0) size should mutate into a sized
  // definition (as produced by DIBuilder::createForwardDecl).
  MDString &FwdUUID = *MDString::get(Context, "FwdZeroSize");
  auto &FwdCT = *DICompositeType::buildODRType(
      Context, FwdUUID, dwarf::DW_TAG_structure_type, nullptr, nullptr, 0,
      nullptr, nullptr, Size0, 0, nullptr, nullptr, 0, DINode::FlagFwdDecl,
      nullptr, 0, std::nullopt, nullptr, nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr);
  EXPECT_TRUE(FwdCT.isForwardDecl());
  EXPECT_EQ(0u, FwdCT.getSizeInBits());
  EXPECT_EQ(&FwdCT,
            DICompositeType::buildODRType(
                Context, FwdUUID, dwarf::DW_TAG_structure_type, nullptr,
                nullptr, 0, nullptr, nullptr, Size320, 0, nullptr, nullptr, 0,
                DINode::FlagZero, nullptr, 0, std::nullopt, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr));
  EXPECT_FALSE(FwdCT.isForwardDecl());
  EXPECT_EQ(320u, FwdCT.getSizeInBits());

  // A subsequent forward decl with null or zero size still uniques to FwdCT.
  EXPECT_EQ(&FwdCT,
            DICompositeType::buildODRType(
                Context, FwdUUID, dwarf::DW_TAG_structure_type, nullptr,
                nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0,
                DINode::FlagFwdDecl, nullptr, 0, std::nullopt, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr));
  EXPECT_EQ(&FwdCT,
            DICompositeType::buildODRType(
                Context, FwdUUID, dwarf::DW_TAG_structure_type, nullptr,
                nullptr, 0, nullptr, nullptr, Size0, 0, nullptr, nullptr, 0,
                DINode::FlagFwdDecl, nullptr, 0, std::nullopt, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr));

  // A conflicting non-zero size rejects ODR uniquing (returns nullptr) for both
  // definitions and forward declarations, leaving the existing node unchanged.
  EXPECT_FALSE(DICompositeType::buildODRType(
      Context, FwdUUID, dwarf::DW_TAG_structure_type, nullptr, nullptr, 0,
      nullptr, nullptr, Size192, 0, nullptr, nullptr, 0, DINode::FlagZero,
      nullptr, 0, std::nullopt, nullptr, nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr));
  EXPECT_FALSE(DICompositeType::buildODRType(
      Context, FwdUUID, dwarf::DW_TAG_structure_type, nullptr, nullptr, 0,
      nullptr, nullptr, Size192, 0, nullptr, nullptr, 0, DINode::FlagFwdDecl,
      nullptr, 0, std::nullopt, nullptr, nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr));
  EXPECT_FALSE(DICompositeType::getODRType(
      Context, FwdUUID, dwarf::DW_TAG_structure_type, nullptr, nullptr, 0,
      nullptr, nullptr, Size192, 0, nullptr, nullptr, 0, DINode::FlagZero,
      nullptr, 0, std::nullopt, nullptr, nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr));
  EXPECT_EQ(320u, FwdCT.getSizeInBits());

  // Same non-zero size still uniques for both buildODRType and getODRType.
  EXPECT_EQ(&FwdCT,
            DICompositeType::buildODRType(
                Context, FwdUUID, dwarf::DW_TAG_structure_type, nullptr,
                nullptr, 0, nullptr, nullptr, Size320, 0, nullptr, nullptr, 0,
                DINode::FlagFwdDecl, nullptr, 0, std::nullopt, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr));
  EXPECT_EQ(&FwdCT,
            DICompositeType::getODRType(
                Context, FwdUUID, dwarf::DW_TAG_structure_type, nullptr,
                nullptr, 0, nullptr, nullptr, Size320, 0, nullptr, nullptr, 0,
                DINode::FlagZero, nullptr, 0, std::nullopt, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr));

  // A sized forward declaration (e.g. ThinLTO-imported) rejects conflicting
  // sizes but mutates in place on a matching-size definition.
  MDString &SizedFwdUUID = *MDString::get(Context, "SizedFwd");
  auto &SizedFwdCT = *DICompositeType::buildODRType(
      Context, SizedFwdUUID, dwarf::DW_TAG_structure_type, nullptr, nullptr, 0,
      nullptr, nullptr, Size192, 0, nullptr, nullptr, 0, DINode::FlagFwdDecl,
      nullptr, 0, std::nullopt, nullptr, nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr);
  EXPECT_FALSE(DICompositeType::buildODRType(
      Context, SizedFwdUUID, dwarf::DW_TAG_structure_type, nullptr, nullptr, 0,
      nullptr, nullptr, Size320, 0, nullptr, nullptr, 0, DINode::FlagFwdDecl,
      nullptr, 0, std::nullopt, nullptr, nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr));
  EXPECT_FALSE(DICompositeType::buildODRType(
      Context, SizedFwdUUID, dwarf::DW_TAG_structure_type, nullptr, nullptr, 0,
      nullptr, nullptr, Size320, 0, nullptr, nullptr, 0, DINode::FlagZero,
      nullptr, 0, std::nullopt, nullptr, nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr));
  EXPECT_TRUE(SizedFwdCT.isForwardDecl());
  EXPECT_EQ(192u, SizedFwdCT.getSizeInBits());
  EXPECT_EQ(&SizedFwdCT,
            DICompositeType::buildODRType(
                Context, SizedFwdUUID, dwarf::DW_TAG_structure_type, nullptr,
                nullptr, 0, nullptr, nullptr, Size192, 0, nullptr, nullptr, 0,
                DINode::FlagZero, nullptr, 0, std::nullopt, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr));
  EXPECT_FALSE(SizedFwdCT.isForwardDecl());
  EXPECT_EQ(192u, SizedFwdCT.getSizeInBits());

  // Unresolved placeholders and temporary forward-reference nodes
  // conservatively reject ODR uniquing against a sized type so mismatched
  // sizes cannot be silently collapsed.
  DistinctMDOperandPlaceholder Placeholder(0);
  EXPECT_FALSE(DICompositeType::buildODRType(
      Context, FwdUUID, dwarf::DW_TAG_structure_type, nullptr, nullptr, 0,
      nullptr, nullptr, &Placeholder, 0, nullptr, nullptr, 0,
      DINode::FlagFwdDecl, nullptr, 0, std::nullopt, nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr));
  TempMDTuple TempSize = MDNode::getTemporary(Context, {});
  EXPECT_FALSE(DICompositeType::buildODRType(
      Context, FwdUUID, dwarf::DW_TAG_structure_type, nullptr, nullptr, 0,
      nullptr, nullptr, TempSize.get(), 0, nullptr, nullptr, 0,
      DINode::FlagFwdDecl, nullptr, 0, std::nullopt, nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr));
}

} // end namespace
