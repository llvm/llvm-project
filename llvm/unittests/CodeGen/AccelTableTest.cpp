//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/AccelTable.h"
#include "TestAsmPrinter.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/CodeGen/AsmPrinter.h"
#include "llvm/CodeGen/DIE.h"
#include "llvm/CodeGen/DwarfStringPoolEntry.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCObjectFileInfo.h"
#include "llvm/MC/MCStreamer.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Testing/Support/Error.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include <random>

using namespace llvm;

namespace {

class AccelTableTest : public testing::Test {
protected:
  /// Builds a table holding \p Names and returns each bucket's contents in the
  /// order they would be emitted in.
  std::vector<std::vector<StringRef>>
  bucketOrder(ArrayRef<const DwarfStringPoolEntryWithExtString *> Names) {
    DWARF5AccelTable Table;
    for (const DwarfStringPoolEntryWithExtString *Name : Names)
      Table.addName(DwarfStringPoolEntryRef(*Name), /*DieOffset=*/0x11,
                    /*DefiningParentOffset=*/std::nullopt,
                    /*DieTag=*/dwarf::DW_TAG_variable, /*UnitID=*/0,
                    /*IsTU=*/false);
    Table.finalize();

    std::vector<std::vector<StringRef>> Order;
    for (const AccelTableBase::HashList &Bucket : Table.getBuckets()) {
      Order.emplace_back();
      for (const AccelTableBase::HashData *Hash : Bucket)
        Order.back().push_back(Hash->Name.getString());
    }
    return Order;
  }
};

TEST_F(AccelTableTest, CollidingNamesOrderedIndependentlyOfInsertion) {
  // The DWARF v5 hash folds case, so these three names always collide.
  DwarfStringPoolEntryWithExtString Lower = {{}, "fixups"};
  DwarfStringPoolEntryWithExtString Mixed = {{}, "Fixups"};
  DwarfStringPoolEntryWithExtString Upper = {{}, "FIXUPS"};
  DwarfStringPoolEntryWithExtString Other = {{}, "gamma"};

  const uint32_t Hash = DWARF5AccelTableData::hash(Lower.String);
  ASSERT_EQ(Hash, DWARF5AccelTableData::hash(Mixed.String));
  ASSERT_EQ(Hash, DWARF5AccelTableData::hash(Upper.String));
  ASSERT_LT(DWARF5AccelTableData::hash(Other.String), Hash);

  const std::vector<std::vector<StringRef>> Order =
      bucketOrder({&Lower, &Mixed, &Upper, &Other});
  EXPECT_EQ(bucketOrder({&Other, &Upper, &Mixed, &Lower}), Order);
  EXPECT_EQ(bucketOrder({&Mixed, &Other, &Lower, &Upper}), Order);

  // The hash value orders before the name, so "gamma" comes first even though
  // it sorts after the names it shares a bucket with.
  EXPECT_THAT(Order, testing::Contains(testing::ElementsAre(
                         "gamma", "FIXUPS", "Fixups", "fixups")));
}

/// Emits each table through an AsmPrinter, into an object file, and into a
/// buffer, without the MC layer, and checks that both give the same bytes.
class AccelTableEmitTest : public testing::TestWithParam<const char *> {
protected:
  static void SetUpTestSuite() {
    InitializeAllTargetInfos();
    InitializeAllTargetMCs();
    InitializeAllTargets();
    InitializeAllAsmPrinters();
  }

  void SetUp() override {
    // Skip the targets which are not built.
    auto ExpectedTestPrinter =
        TestAsmPrinter::create(GetParam(), /*DwarfVersion=*/5, dwarf::DWARF32);
    ASSERT_THAT_EXPECTED(ExpectedTestPrinter, Succeeded());
    if (!*ExpectedTestPrinter)
      GTEST_SKIP();
    Unit.setDebugSectionOffset(0x100);
  }

  /// A name of an Apple table and its value. The types without a DIE use all
  /// the fields, the others use a DIE with the offset and tag.
  struct AppleRecord {
    std::string Name;
    uint32_t Offset;
    dwarf::Tag Tag = dwarf::DW_TAG_structure_type;
    bool ObjCClassIsImplementation = false;
    uint32_t QualifiedNameHash = 0;
  };

  /// The units and names of a .debug_names table, as the DWARF linker emits
  /// it: 32-bit DWARF, and type units listed as compile units.
  struct NamesInput {
    struct Record {
      std::string Name;
      uint64_t DieOffset;
      std::optional<uint64_t> ParentOffset;
      unsigned Tag;
      unsigned UnitID;
      bool IsTU;
    };

    /// Adds a unit, which is indexed in the order units are added.
    void addUnit(unsigned UnitID) {
      CUidToIdx[UnitID] = CompUnits.size();
      CompUnits.push_back(0x1000 * CompUnits.size());
    }

    void addName(StringRef Name, uint64_t DieOffset,
                 std::optional<uint64_t> ParentOffset, unsigned Tag,
                 unsigned UnitID, bool IsTU = false) {
      Records.push_back(
          {Name.str(), DieOffset, ParentOffset, Tag, UnitID, IsTU});
    }

    std::vector<Record> Records;
    SmallVector<uint64_t> CompUnits;
    DenseMap<unsigned, unsigned> CUidToIdx;
  };

  /// Returns the string pool entry of \p Name. Strings are laid out in the
  /// order they are first used.
  DwarfStringPoolEntryRef getString(StringRef Name) {
    auto [It, Inserted] = Strings.try_emplace(Name);
    if (Inserted) {
      It->second.Offset = StringOffset;
      It->second.String = It->first();
      StringOffset += Name.size() + 1;
    }
    return DwarfStringPoolEntryRef(It->second);
  }

  /// Returns the DIE at section offset \p Offset, which has \p Tag if it is
  /// new.
  const DIE &getDIE(uint32_t Offset, dwarf::Tag Tag) {
    DIE *&Die = DIEs[Offset];
    if (!Die) {
      Die = DIE::get(Alloc, Tag);
      Die->setOffset(Offset - Unit.getDebugSectionOffset());
      Unit.getUnitDie().addChild(Die);
    }
    return *Die;
  }

  void addName(AccelTable<AppleAccelTableOffsetData> &Table,
               const AppleRecord &R) {
    Table.addName(getString(R.Name), getDIE(R.Offset, R.Tag));
  }
  void addName(AccelTable<AppleAccelTableTypeData> &Table,
               const AppleRecord &R) {
    Table.addName(getString(R.Name), getDIE(R.Offset, R.Tag));
  }
  void addName(AccelTable<AppleAccelTableStaticOffsetData> &Table,
               const AppleRecord &R) {
    Table.addName(getString(R.Name), R.Offset);
  }
  void addName(AccelTable<AppleAccelTableStaticTypeData> &Table,
               const AppleRecord &R) {
    Table.addName(getString(R.Name), R.Offset, R.Tag,
                  R.ObjCClassIsImplementation, R.QualifiedNameHash);
  }

  endianness getEndianness() const {
    return Triple(GetParam()).isLittleEndian() ? endianness::little
                                               : endianness::big;
  }

  /// Emits a table through an AsmPrinter at the start of the section returned
  /// by \p GetSection of an object file, and returns the section contents in
  /// \p Result.
  void emitWithAsmPrinter(MCSection *(MCObjectFileInfo::*GetSection)() const,
                          function_ref<void(AsmPrinter *)> Emit,
                          std::string &Result) {
    SmallString<0> ObjFile;
    raw_svector_ostream OS(ObjFile);
    auto ExpectedTestPrinter = TestAsmPrinter::create(
        GetParam(), /*DwarfVersion=*/5, dwarf::DWARF32, &OS);
    ASSERT_THAT_EXPECTED(ExpectedTestPrinter, Succeeded());
    std::unique_ptr<TestAsmPrinter> TestPrinter =
        std::move(*ExpectedTestPrinter);
    // Emit the string offsets as values, as the DWARF linker does.
    TestPrinter->setDwarfUsesRelocationsAcrossSections(false);
    AsmPrinter *Asm = TestPrinter->getAP();
    MCSection *Section =
        (TestPrinter->getCtx().getObjectFileInfo()->*GetSection)();
    Asm->OutStreamer->switchSection(Section);
    Emit(Asm);
    Asm->OutStreamer->finish();

    Expected<std::unique_ptr<object::ObjectFile>> Obj =
        object::ObjectFile::createObjectFile(MemoryBufferRef(ObjFile, "obj"));
    ASSERT_THAT_EXPECTED(Obj, Succeeded());
    std::optional<object::SectionRef> Table;
    size_t NumRelocations = 0;
    for (const object::SectionRef &S : (*Obj)->sections()) {
      Expected<StringRef> Name = S.getName();
      ASSERT_THAT_EXPECTED(Name, Succeeded());
      if (*Name == Section->getName())
        Table = S;
    }
    ASSERT_TRUE(Table) << "no " << Section->getName().str() << " section";
    // The table must not need relocations: they are in the section itself in
    // Mach-O, and in a relocation section in ELF.
    for (const object::SectionRef &S : (*Obj)->sections()) {
      Expected<object::section_iterator> Target = S.getRelocatedSection();
      ASSERT_THAT_EXPECTED(Target, Succeeded());
      if (S == *Table ||
          (*Target != (*Obj)->section_end() && **Target == *Table))
        NumRelocations += range_size(S.relocations());
    }
    EXPECT_EQ(NumRelocations, 0u);
    Expected<StringRef> Contents = Table->getContents();
    ASSERT_THAT_EXPECTED(Contents, Succeeded());
    Result = Contents->str();
  }

  /// Emits a table into a buffer which already holds some bytes, as the table
  /// is appended to it, and returns the table in \p Result.
  void emitWithBuffer(function_ref<void(SmallVectorImpl<char> &)> Emit,
                      std::string &Result) {
    SmallVector<char, 0> Buffer = {'x', 'y', 'z'};
    Emit(Buffer);
    Result = std::string(Buffer.begin() + 3, Buffer.end());
  }

  void expectSameBytes(StringRef AsmPrinterBytes, StringRef BufferBytes) {
    if (AsmPrinterBytes == BufferBytes)
      return;
    size_t Offset =
        std::mismatch(AsmPrinterBytes.begin(), AsmPrinterBytes.end(),
                      BufferBytes.begin(), BufferBytes.end())
            .first -
        AsmPrinterBytes.begin();
    ADD_FAILURE() << "the tables differ from offset 0x" << utohexstr(Offset)
                  << " (sizes 0x" << utohexstr(AsmPrinterBytes.size())
                  << " and 0x" << utohexstr(BufferBytes.size())
                  << ")\n  AsmPrinter: "
                  << toHex(AsmPrinterBytes.substr(Offset, 16))
                  << "\n  buffer:     "
                  << toHex(BufferBytes.substr(Offset, 16));
  }

  template <typename DataT> void checkApple(ArrayRef<AppleRecord> Records) {
    AccelTable<DataT> AsmPrinterTable, BufferTable;
    for (const AppleRecord &R : Records) {
      addName(AsmPrinterTable, R);
      addName(BufferTable, R);
    }
    std::string AsmPrinterBytes, BufferBytes;
    ASSERT_NO_FATAL_FAILURE(emitWithAsmPrinter(
        &MCObjectFileInfo::getDwarfAccelNamesSection,
        [&](AsmPrinter *Asm) { emitAppleAccelTable(Asm, AsmPrinterTable); },
        AsmPrinterBytes));
    emitWithBuffer(
        [&](SmallVectorImpl<char> &Buffer) {
          emitAppleAccelTable(Buffer, getEndianness(), BufferTable);
        },
        BufferBytes);
    expectSameBytes(AsmPrinterBytes, BufferBytes);
  }

  /// Checks the table of \p Records with each type of Apple table data.
  void checkApple(ArrayRef<AppleRecord> Records) {
    {
      SCOPED_TRACE("AppleAccelTableOffsetData");
      checkApple<AppleAccelTableOffsetData>(Records);
    }
    {
      SCOPED_TRACE("AppleAccelTableTypeData");
      checkApple<AppleAccelTableTypeData>(Records);
    }
    {
      SCOPED_TRACE("AppleAccelTableStaticOffsetData");
      checkApple<AppleAccelTableStaticOffsetData>(Records);
    }
    {
      SCOPED_TRACE("AppleAccelTableStaticTypeData");
      checkApple<AppleAccelTableStaticTypeData>(Records);
    }
  }

  void checkDebugNames(const NamesInput &In) {
    DWARF5AccelTable AsmPrinterTable, BufferTable;
    for (const NamesInput::Record &R : In.Records)
      for (DWARF5AccelTable *Table : {&AsmPrinterTable, &BufferTable})
        Table->addName(getString(R.Name), R.DieOffset, R.ParentOffset, R.Tag,
                       R.UnitID, R.IsTU);
    dwarf::Form Form =
        DIEInteger::BestForm(/*IsSigned=*/false, In.CUidToIdx.size() - 1);
    auto GetIndexForEntry = [&](const DWARF5AccelTableData &Entry)
        -> std::optional<DWARF5AccelTable::UnitIndexAndEncoding> {
      if (In.CUidToIdx.size() > 1)
        return {{In.CUidToIdx.lookup(Entry.getUnitID()),
                 {dwarf::DW_IDX_compile_unit, Form}}};
      return std::nullopt;
    };

    std::string AsmPrinterBytes, BufferBytes;
    std::vector<std::variant<MCSymbol *, uint64_t>> CUs(In.CompUnits.begin(),
                                                        In.CompUnits.end());
    ASSERT_NO_FATAL_FAILURE(emitWithAsmPrinter(
        &MCObjectFileInfo::getDwarfDebugNamesSection,
        [&](AsmPrinter *Asm) {
          emitDWARF5AccelTable(Asm, AsmPrinterTable, CUs, GetIndexForEntry);
        },
        AsmPrinterBytes));
    emitWithBuffer(
        [&](SmallVectorImpl<char> &Buffer) {
          emitDWARF5AccelTable(Buffer, getEndianness(), BufferTable,
                               In.CompUnits, GetIndexForEntry);
        },
        BufferBytes);
    expectSameBytes(AsmPrinterBytes, BufferBytes);
  }

  StringMap<DwarfStringPoolEntryWithExtString> Strings;
  uint64_t StringOffset = 1;
  BumpPtrAllocator Alloc;
  BasicDIEUnit Unit{dwarf::DW_TAG_compile_unit};
  DenseMap<uint32_t, DIE *> DIEs;
};

TEST_P(AccelTableEmitTest, Empty) {
  checkApple({});
  NamesInput In;
  In.addUnit(0);
  checkDebugNames(In);
}

TEST_P(AccelTableEmitTest, BucketCounts) {
  for (unsigned NumNames : {1, 2, 3, 16, 17, 1024, 1025, 3000}) {
    SCOPED_TRACE(NumNames);
    std::vector<AppleRecord> Records;
    NamesInput In;
    In.addUnit(0);
    for (unsigned I = 0; I < NumNames; ++I) {
      dwarf::Tag Tag =
          I % 2 ? dwarf::DW_TAG_variable : dwarf::DW_TAG_subprogram;
      Records.push_back({"name" + utostr(I), 0x110 + 8 * I, Tag});
      In.addName("name" + utostr(I), 0x10 + 8 * I, std::nullopt, Tag, 0);
    }
    checkApple(Records);
    checkDebugNames(In);
  }
}

TEST_P(AccelTableEmitTest, AppleCollisions) {
  // These names have the same djbHash; they are added out of order.
  for (StringRef Name : {"bAab", "abbA", "abab"})
    ASSERT_EQ(djbHash(Name), djbHash("bAbA"));
  checkApple({{"abab", 0x140},
              {"bAbA", 0x120, dwarf::DW_TAG_class_type, true, 7},
              {"other", 0x110},
              {"bAab", 0x130, dwarf::DW_TAG_typedef, false, 1},
              {"abbA", 0x150},
              // Several values for one name, added out of order, one of
              // them twice.
              {"g", 0x180, dwarf::DW_TAG_structure_type, true, 2},
              {"g", 0x160, dwarf::DW_TAG_structure_type, false, 3},
              {"g", 0x170},
              {"g", 0x160, dwarf::DW_TAG_structure_type, false, 3}});
}

TEST_P(AccelTableEmitTest, DebugNamesCollisions) {
  NamesInput In;
  In.addUnit(0);
  In.addUnit(1);
  // The hash folds case, so these names collide; they are added out of order.
  In.addName("fixups", 0x10, std::nullopt, dwarf::DW_TAG_variable, 0);
  In.addName("FIXUPS", 0x20, std::nullopt, dwarf::DW_TAG_variable, 0);
  In.addName("Fixups", 0x30, std::nullopt, dwarf::DW_TAG_subprogram, 0);
  // Several entries for one name, added out of order, with equal offsets in
  // different units.
  In.addName("g", 0x60, std::nullopt, dwarf::DW_TAG_subprogram, 0);
  In.addName("g", 0x40, std::nullopt, dwarf::DW_TAG_subprogram, 1);
  In.addName("g", 0x40, std::nullopt, dwarf::DW_TAG_subprogram, 0);
  In.addName("g", 0x50, 0x40, dwarf::DW_TAG_subprogram, 0);
  checkDebugNames(In);
}

TEST_P(AccelTableEmitTest, DebugNamesUnits) {
  // No DW_IDX_compile_unit for one unit, then DW_FORM_data1, data2 and data4.
  // Unit IDs differ from the unit indexes.
  for (unsigned NumUnits : {1, 2, 256, 257, 65536, 65537}) {
    SCOPED_TRACE(NumUnits);
    NamesInput In;
    for (unsigned I = 0; I < NumUnits; ++I)
      In.addUnit(3 * I + 1);
    for (unsigned I : {0u, NumUnits / 2, NumUnits - 1}) {
      In.addName("f", 0x20, std::nullopt, dwarf::DW_TAG_subprogram, 3 * I + 1);
      In.addName("u" + utostr(I), 0x30, std::nullopt, dwarf::DW_TAG_variable,
                 3 * I + 1);
    }
    checkDebugNames(In);
  }
}

TEST_P(AccelTableEmitTest, DebugNamesParents) {
  NamesInput In;
  In.addUnit(0);
  In.addUnit(1);
  In.addName("N", 0x10, std::nullopt, dwarf::DW_TAG_namespace, 0);
  // Indexed parents: DW_IDX_parent is a DW_FORM_ref4 to the parent's entry.
  In.addName("S", 0x20, 0x10, dwarf::DW_TAG_structure_type, 0);
  In.addName("m", 0x30, 0x20, dwarf::DW_TAG_member, 0);
  // A parent with two names: the reference is to its first entry.
  In.addName("_ZN1N1fEv", 0x40, 0x10, dwarf::DW_TAG_subprogram, 0);
  In.addName("f", 0x40, 0x10, dwarf::DW_TAG_subprogram, 0);
  In.addName("v", 0x50, 0x40, dwarf::DW_TAG_variable, 0);
  // A parent which is not indexed: DW_IDX_parent is a DW_FORM_flag_present.
  In.addName("w", 0x60, 0x58, dwarf::DW_TAG_variable, 0);
  In.addName("T", 0x70, 0x58, dwarf::DW_TAG_structure_type, 0);
  // Parents are looked up in the unit of the entry: 0x10 is not indexed in
  // unit 1, 0x20 is.
  In.addName("S", 0x20, 0x10, dwarf::DW_TAG_structure_type, 1);
  In.addName("x", 0x10, 0x20, dwarf::DW_TAG_variable, 1);
  // Entries of a type unit are flagged, and their parents are looked up in
  // the type unit.
  In.addUnit(2);
  In.addName("S", 0x20, std::nullopt, dwarf::DW_TAG_structure_type, 2,
             /*IsTU=*/true);
  In.addName("m", 0x30, 0x20, dwarf::DW_TAG_member, 2, /*IsTU=*/true);
  checkDebugNames(In);
}

TEST_P(AccelTableEmitTest, Random) {
  const dwarf::Tag Tags[] = {dwarf::DW_TAG_namespace, dwarf::DW_TAG_subprogram,
                             dwarf::DW_TAG_structure_type,
                             dwarf::DW_TAG_typedef, dwarf::DW_TAG_variable};
  for (unsigned Seed : {1, 2, 3, 4, 5}) {
    SCOPED_TRACE(Seed);
    // std::mt19937 is fully specified, so the tables are the same everywhere.
    std::mt19937 Rand(Seed);

    // Each name has the same djbHash as the one with the other suffix.
    std::vector<AppleRecord> Records;
    unsigned NumNames = 100 + Rand() % 200;
    for (unsigned I = 0, E = 2 * NumNames; I < E; ++I)
      Records.push_back(
          {"name" + utostr(Rand() % NumNames) + (Rand() % 2 ? "ab" : "bA"),
           static_cast<uint32_t>(0x104 + 4 * (Rand() % (4 * NumNames))),
           Tags[Rand() % std::size(Tags)], Rand() % 2 == 0,
           static_cast<uint32_t>(Rand())});
    checkApple(Records);

    NamesInput In;
    unsigned NumUnits = 1 + Rand() % 4;
    for (unsigned I = 0; I < NumUnits; ++I)
      In.addUnit(I);
    // The last unit is a type unit for odd seeds.
    unsigned TypeUnit = Seed % 2 ? NumUnits - 1 : NumUnits;
    // DIEs are 4-byte aligned in each unit, so offsets 4 * N + 2 are not
    // indexed. Names repeat and change case at random, so that some are the
    // same and some only have the same hash. Some DIEs have two names.
    unsigned NumDIEs = 200 + Rand() % 200;
    std::vector<std::vector<uint64_t>> DIEOffsets(NumUnits);
    for (unsigned I = 0; I < NumDIEs; ++I) {
      unsigned UnitID = Rand() % NumUnits;
      std::vector<uint64_t> &UnitDIEs = DIEOffsets[UnitID];
      uint64_t Offset =
          (UnitDIEs.empty() ? 0x10 : UnitDIEs.back()) + 4 * (1 + Rand() % 4);
      std::optional<uint64_t> Parent;
      switch (Rand() % 3) {
      case 0:
        break;
      case 1:
        Parent = UnitDIEs.empty() ? 0x0c : UnitDIEs[Rand() % UnitDIEs.size()];
        break;
      case 2:
        Parent = Offset - 2;
        break;
      }
      UnitDIEs.push_back(Offset);
      unsigned Tag = Tags[Rand() % std::size(Tags)];
      for (unsigned N = Rand() % 3 ? 1 : 2; N; --N) {
        std::string Name = "name" + utostr(Rand() % (NumDIEs / 2));
        for (char &C : Name)
          if (Rand() % 8 == 0)
            C = toUpper(C);
        In.addName(Name, Offset, Parent, Tag, UnitID, UnitID == TypeUnit);
      }
    }
    // Add the names in a random order.
    for (size_t I = In.Records.size(); I > 1; --I)
      std::swap(In.Records[I - 1], In.Records[Rand() % I]);
    checkDebugNames(In);
  }
}

INSTANTIATE_TEST_SUITE_P(Targets, AccelTableEmitTest,
                         testing::Values("x86_64-pc-linux",
                                         "x86_64-apple-darwin",
                                         "aarch64_be-unknown-linux-gnu"));

} // end namespace
