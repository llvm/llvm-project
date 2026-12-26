//===-- SymbolFileDWARFTests.cpp ------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "gtest/gtest.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/DebugInfo/DWARF/DWARFDebugArangeSet.h"
#include "llvm/DebugInfo/PDB/PDBSymbolData.h"
#include "llvm/DebugInfo/PDB/PDBSymbolExe.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"

#include "Plugins/ObjectFile/PECOFF/ObjectFilePECOFF.h"
#include "Plugins/Platform/MacOSX/PlatformRemoteMacOSX.h"
#include "Plugins/SymbolFile/DWARF/DWARFDataExtractor.h"
#include "Plugins/SymbolFile/DWARF/DWARFDebugAranges.h"
#include "Plugins/SymbolFile/DWARF/SymbolFileDWARF.h"
#include "Plugins/TypeSystem/Clang/TypeSystemClang.h"
#include "TestingSupport/SubsystemRAII.h"
#include "TestingSupport/Symbol/YAMLModuleTester.h"
#include "TestingSupport/TestUtilities.h"
#include "lldb/Core/Address.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/ModuleSpec.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Symbol/Block.h"
#include "lldb/Symbol/CompileUnit.h"
#include "lldb/Symbol/Function.h"
#include "lldb/Symbol/LineTable.h"
#include "lldb/Symbol/Variable.h"
#include "lldb/Symbol/VariableList.h"
#include "lldb/Target/Platform.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/Target.h"
#include "lldb/Utility/ArchSpec.h"
#include "lldb/Utility/DataEncoder.h"
#include "lldb/Utility/FileSpec.h"
#include "lldb/Utility/Listener.h"
#include "lldb/Utility/ProcessAddress.h"
#include "lldb/Utility/StreamString.h"
#include "lldb/ValueObject/ValueObjectVariable.h"

#include <cstring>
#include <mutex>

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::plugin::dwarf;
using namespace llvm::dwarf;
using llvm::DWARFDebugArangeSet;

class SymbolFileDWARFTests : public testing::Test {
  SubsystemRAII<FileSystem, HostInfo, ObjectFilePECOFF, SymbolFileDWARF,
                TypeSystemClang>
      subsystems;

public:
  void SetUp() override {
    m_dwarf_test_exe = GetInputFilePath("test-dwarf.exe");
  }

protected:
  std::string m_dwarf_test_exe;
};

TEST_F(SymbolFileDWARFTests, TestAbilitiesForDWARF) {
  // Test that when we have Dwarf debug info, SymbolFileDWARF is used.
  FileSpec fspec(m_dwarf_test_exe);
  ArchSpec aspec("i686-pc-windows");
  lldb::ModuleSP module = std::make_shared<Module>(fspec, aspec);

  SymbolFile *symfile = module->GetSymbolFile();
  ASSERT_NE(nullptr, symfile);
  EXPECT_EQ(symfile->GetPluginName(), SymbolFileDWARF::GetPluginNameStatic());

  uint32_t expected_abilities = SymbolFile::kAllAbilities;
  EXPECT_EQ(expected_abilities, symfile->CalculateAbilities());
}

TEST_F(SymbolFileDWARFTests, ParseArangesNonzeroSegmentSize) {
  // This `.debug_aranges` table header is a valid 32bit big-endian section
  // according to the DWARFv5 spec:6.2.1, but contains segment selectors which
  // are not supported by lldb, and should be gracefully rejected
  const unsigned char binary_data[] = {
      0, 0, 0, 41, // unit_length (length field not including this field itself)
      0, 2,        // DWARF version number (half)
      0, 0, 0, 0, // offset into the .debug_info_table (ignored for the purposes
                  // of this test
      4,          // address size
      1,          // segment size
      // alignment for the first tuple which "begins at an offset that is a
      // multiple of the size of a single tuple". Tuples are nine bytes in this
      // example.
      0, 0, 0, 0, 0, 0,
      // BEGIN TUPLES
      1, 0, 0, 0, 4, 0, 0, 0,
      1, // a 1byte object starting at address 4 in segment 1
      0, 0, 0, 0, 4, 0, 0, 0,
      1, // a 1byte object starting at address 4 in segment 0
      // END TUPLES
      0, 0, 0, 0, 0, 0, 0, 0, 0 // terminator
  };
  llvm::DWARFDataExtractor data(llvm::ArrayRef<unsigned char>(binary_data),
                                /*isLittleEndian=*/false, /*AddrSize=*/4);

  DWARFDebugArangeSet debug_aranges;
  offset_t off = 0;
  llvm::Error error = debug_aranges.extract(data, &off);
  EXPECT_TRUE(bool(error));
  EXPECT_EQ("non-zero segment selector size in address range table at offset "
            "0x0 is not supported",
            llvm::toString(std::move(error)));
  EXPECT_EQ(off, 12U); // Parser should read no further than the segment size
}

TEST_F(SymbolFileDWARFTests, ParseArangesWithMultipleTerminators) {
  // This .debug_aranges set has multiple terminator entries which appear in
  // binaries produced by popular linux compilers and linker combinations. We
  // must be able to parse all the way through the data for each
  // DWARFDebugArangeSet. Previously the DWARFDebugArangeSet::extract()
  // function would stop parsing as soon as we ran into a terminator even
  // though the length field stated that there was more data that follows. This
  // would cause the next DWARFDebugArangeSet to be parsed immediately
  // following the first terminator and it would attempt to decode the
  // DWARFDebugArangeSet header using the remaining segment + address pairs
  // from the remaining bytes.
  unsigned char binary_data[] = {
      0, 0, 0, 0,   // unit_length that will be set correctly after this
      0, 2,         // DWARF version number (uint16_t)
      0, 0, 0, 255, // CU offset
      4,            // address size
      0,            // segment size
      0, 0, 0, 0,   // alignment for the first tuple
      // BEGIN TUPLES
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // premature terminator
      0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x01, 0x00, // [0x1000-0x1100)
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // premature terminator
      0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0x10, // [0x2000-0x2010)
      // END TUPLES
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // terminator
  };
  // Set the big endian length correctly.
  const offset_t binary_data_size = sizeof(binary_data);
  binary_data[3] = (uint8_t)binary_data_size - 4;
  DWARFDataExtractor data;
  data.SetData(static_cast<const void *>(binary_data), sizeof binary_data,
               lldb::ByteOrder::eByteOrderBig);
  DWARFDebugAranges debug_aranges;
  debug_aranges.extract(data);
  // Parser should read all terminators to the end of the length specified.
  ASSERT_EQ(debug_aranges.GetNumRanges(), 2U);
  EXPECT_EQ(debug_aranges.FindAddress(0x0fff), DW_INVALID_OFFSET);
  EXPECT_EQ(debug_aranges.FindAddress(0x1000), 255u);
  EXPECT_EQ(debug_aranges.FindAddress(0x1100 - 1), 255u);
  EXPECT_EQ(debug_aranges.FindAddress(0x1100), DW_INVALID_OFFSET);
  EXPECT_EQ(debug_aranges.FindAddress(0x1fff), DW_INVALID_OFFSET);
  EXPECT_EQ(debug_aranges.FindAddress(0x2000), 255u);
  EXPECT_EQ(debug_aranges.FindAddress(0x2010 - 1), 255u);
  EXPECT_EQ(debug_aranges.FindAddress(0x2010), DW_INVALID_OFFSET);
}

TEST_F(SymbolFileDWARFTests, ParseArangesIgnoreEmpty) {
  // This .debug_aranges set has some address ranges which have zero length
  // and we ensure that these are ignored by our DWARFDebugArangeSet parser
  // and not included in the descriptors that are returned.
  unsigned char binary_data[] = {
      0, 0, 0, 0,   // unit_length that will be set correctly after this
      0, 2,         // DWARF version number (uint16_t)
      0, 0, 0, 255, // CU offset
      4,            // address size
      0,            // segment size
      0, 0, 0, 0,   // alignment for the first tuple
      // BEGIN TUPLES
      0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x01, 0x00, // [0x1000-0x1100)
      0x00, 0x00, 0x11, 0x00, 0x00, 0x00, 0x00, 0x00, // [0x1100-0x1100)
      0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0x10, // [0x2000-0x2010)
      0x00, 0x00, 0x20, 0x10, 0x00, 0x00, 0x00, 0x00, // [0x2010-0x2010)
      // END TUPLES
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // terminator
  };
  // Set the big endian length correctly.
  const offset_t binary_data_size = sizeof(binary_data);
  binary_data[3] = (uint8_t)binary_data_size - 4;
  DWARFDataExtractor data;
  data.SetData(static_cast<const void *>(binary_data), sizeof binary_data,
               lldb::ByteOrder::eByteOrderBig);
  DWARFDebugAranges debug_aranges;
  debug_aranges.extract(data);
  // Parser should read all terminators to the end of the length specified.
  // Previously the DWARFDebugArangeSet would stop at the first terminator
  // entry and leave the offset in the middle of the current
  // DWARFDebugArangeSet data, and that would cause the next extracted
  // DWARFDebugArangeSet to fail.
  ASSERT_EQ(debug_aranges.GetNumRanges(), 2U);
  EXPECT_EQ(debug_aranges.FindAddress(0x0fff), DW_INVALID_OFFSET);
  EXPECT_EQ(debug_aranges.FindAddress(0x1000), 255u);
  EXPECT_EQ(debug_aranges.FindAddress(0x1100 - 1), 255u);
  EXPECT_EQ(debug_aranges.FindAddress(0x1100), DW_INVALID_OFFSET);
  EXPECT_EQ(debug_aranges.FindAddress(0x1fff), DW_INVALID_OFFSET);
  EXPECT_EQ(debug_aranges.FindAddress(0x2000), 255u);
  EXPECT_EQ(debug_aranges.FindAddress(0x2010 - 1), 255u);
  EXPECT_EQ(debug_aranges.FindAddress(0x2010), DW_INVALID_OFFSET);
}

TEST_F(SymbolFileDWARFTests, ParseAranges) {
  // Test we can successfully parse a DWARFDebugAranges. The initial error
  // checking code had a bug where it would always return an empty address
  // ranges for everything in .debug_aranges and no error.
  unsigned char binary_data[] = {
      0, 0, 0, 0,   // unit_length that will be set correctly after this
      2, 0,         // DWARF version number
      255, 0, 0, 0, // offset into the .debug_info_table
      8,            // address size
      0,            // segment size
      0, 0, 0, 0,   // pad bytes
      // BEGIN TUPLES
      // First tuple: [0x1000-0x1100)
      0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // Address 0x1000
      0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // Size    0x0100
      // Second tuple: [0x2000-0x2100)
      0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // Address 0x2000
      0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // Size    0x0100
      // Terminating tuple
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // Terminator
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // Terminator
  };
  // Set the little endian length correctly.
  binary_data[0] = sizeof(binary_data) - 4;
  DWARFDataExtractor data;
  data.SetData(static_cast<const void *>(binary_data), sizeof binary_data,
               lldb::ByteOrder::eByteOrderLittle);
  DWARFDebugAranges debug_aranges;
  debug_aranges.extract(data);
  EXPECT_EQ(debug_aranges.GetNumRanges(), 2u);
  EXPECT_EQ(debug_aranges.FindAddress(0x0fff), DW_INVALID_OFFSET);
  EXPECT_EQ(debug_aranges.FindAddress(0x1000), 255u);
  EXPECT_EQ(debug_aranges.FindAddress(0x1100 - 1), 255u);
  EXPECT_EQ(debug_aranges.FindAddress(0x1100), DW_INVALID_OFFSET);
  EXPECT_EQ(debug_aranges.FindAddress(0x1fff), DW_INVALID_OFFSET);
  EXPECT_EQ(debug_aranges.FindAddress(0x2000), 255u);
  EXPECT_EQ(debug_aranges.FindAddress(0x2100 - 1), 255u);
  EXPECT_EQ(debug_aranges.FindAddress(0x2100), DW_INVALID_OFFSET);
}

TEST_F(SymbolFileDWARFTests, ParseArangesSkipErrors) {
  // Test we can successfully parse a DWARFDebugAranges that contains some
  // valid DWARFDebugArangeSet objects and some with errors as long as their
  // length is set correctly. This helps LLDB ensure that it can parse newer
  // .debug_aranges version that LLDB currently doesn't support, or ignore
  // errors in individual DWARFDebugArangeSet objects as long as the length
  // is set correctly.
  const unsigned char binary_data[] = {
      // This DWARFDebugArangeSet is well formed and has a single address range
      // for [0x1000-0x1100) with a CU offset of 0x00000000.
      0, 0, 0, 28, // unit_length that will be set correctly after this
      0, 2,        // DWARF version number (uint16_t)
      0, 0, 0, 0,  // CU offset = 0x00000000
      4,           // address size
      0,           // segment size
      0, 0, 0, 0,  // alignment for the first tuple
      0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x01, 0x00, // [0x1000-0x1100)
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // terminator
      // This DWARFDebugArangeSet has the correct length, but an invalid
      // version. We need to be able to skip this correctly and ignore it.
      0, 0, 0, 20, // unit_length that will be set correctly after this
      0, 44,       // invalid DWARF version number (uint16_t)
      0, 0, 1, 0,  // CU offset = 0x00000100
      4,           // address size
      0,           // segment size
      0, 0, 0, 0,  // alignment for the first tuple
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // terminator
      // This DWARFDebugArangeSet is well formed and has a single address range
      // for [0x2000-0x2100) with a CU offset of 0x00000000.
      0, 0, 0, 28, // unit_length that will be set correctly after this
      0, 2,        // DWARF version number (uint16_t)
      0, 0, 2, 0,  // CU offset = 0x00000200
      4,           // address size
      0,           // segment size
      0, 0, 0, 0,  // alignment for the first tuple
      0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x01, 0x00, // [0x2000-0x2100)
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // terminator
  };

  DWARFDataExtractor data;
  data.SetData(static_cast<const void *>(binary_data), sizeof binary_data,
               lldb::ByteOrder::eByteOrderBig);
  DWARFDebugAranges debug_aranges;
  debug_aranges.extract(data);
  EXPECT_EQ(debug_aranges.GetNumRanges(), 2u);
  EXPECT_EQ(debug_aranges.FindAddress(0x0fff), DW_INVALID_OFFSET);
  EXPECT_EQ(debug_aranges.FindAddress(0x1000), 0u);
  EXPECT_EQ(debug_aranges.FindAddress(0x1100 - 1), 0u);
  EXPECT_EQ(debug_aranges.FindAddress(0x1100), DW_INVALID_OFFSET);
  EXPECT_EQ(debug_aranges.FindAddress(0x1fff), DW_INVALID_OFFSET);
  EXPECT_EQ(debug_aranges.FindAddress(0x2000), 0x200u);
  EXPECT_EQ(debug_aranges.FindAddress(0x2100 - 1), 0x200u);
  EXPECT_EQ(debug_aranges.FindAddress(0x2100), DW_INVALID_OFFSET);
}

TEST(SymbolFileDWARFVariableTests, ParseVariableAddressClass) {
  std::call_once(TestUtilities::g_debugger_initialize_flag,
                 []() { Debugger::Initialize(nullptr); });
  const char *yamldata = R"(
--- !ELF
FileHeader:
  Class:   ELFCLASS64
  Data:    ELFDATA2LSB
  Type:    ET_EXEC
  Machine: EM_AARCH64
Sections:
  - Name:         .text
    Type:         SHT_PROGBITS
    Flags:        [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:      0x1000
    AddressAlign: 0x4
    Size:         0x100
ProgramHeaders:
  - Type:         PT_LOAD
    Flags:        [ PF_R, PF_X ]
    FirstSec:     .text
    LastSec:      .text
    VAddr:        0x1000
DWARF:
  debug_abbrev:
    - ID:              0
      Table:
        - Code:            0x1
          Tag:             DW_TAG_compile_unit
          Children:        DW_CHILDREN_yes
          Attributes:
            - Attribute:       DW_AT_language
              Form:            DW_FORM_data2
        - Code:            0x2
          Tag:             DW_TAG_base_type
          Children:        DW_CHILDREN_no
          Attributes:
            - Attribute:       DW_AT_name
              Form:            DW_FORM_string
            - Attribute:       DW_AT_encoding
              Form:            DW_FORM_data1
            - Attribute:       DW_AT_byte_size
              Form:            DW_FORM_data1
        - Code:            0x3
          Tag:             DW_TAG_variable
          Children:        DW_CHILDREN_no
          Attributes:
            - Attribute:       DW_AT_name
              Form:            DW_FORM_string
            - Attribute:       DW_AT_type
              Form:            DW_FORM_ref4
            - Attribute:       DW_AT_address_class
              Form:            DW_FORM_data4
            - Attribute:       DW_AT_location
              Form:            DW_FORM_exprloc
        - Code:            0x4
          Tag:             DW_TAG_variable
          Children:        DW_CHILDREN_no
          Attributes:
            - Attribute:       DW_AT_name
              Form:            DW_FORM_string
            - Attribute:       DW_AT_type
              Form:            DW_FORM_ref4
            - Attribute:       DW_AT_location
              Form:            DW_FORM_exprloc
        - Code:            0x5
          Tag:             DW_TAG_subprogram
          Children:        DW_CHILDREN_yes
          Attributes:
            - Attribute:       DW_AT_name
              Form:            DW_FORM_string
            - Attribute:       DW_AT_low_pc
              Form:            DW_FORM_addr
            - Attribute:       DW_AT_high_pc
              Form:            DW_FORM_data4
        - Code:            0x6
          Tag:             DW_TAG_formal_parameter
          Children:        DW_CHILDREN_no
          Attributes:
            - Attribute:       DW_AT_name
              Form:            DW_FORM_string
            - Attribute:       DW_AT_type
              Form:            DW_FORM_ref4
            - Attribute:       DW_AT_address_class
              Form:            DW_FORM_data4
            - Attribute:       DW_AT_location
              Form:            DW_FORM_exprloc
        - Code:            0x7
          Tag:             DW_TAG_variable
          Children:        DW_CHILDREN_no
          Attributes:
            - Attribute:       DW_AT_name
              Form:            DW_FORM_string
            - Attribute:       DW_AT_type
              Form:            DW_FORM_ref4
            - Attribute:       DW_AT_address_class
              Form:            DW_FORM_data8
            - Attribute:       DW_AT_location
              Form:            DW_FORM_exprloc
  debug_info:
    - Version:  5
      UnitType: DW_UT_compile
      AddrSize: 8
      Entries:
        # 0x0c: DW_TAG_compile_unit (DW_LANG_C_plus_plus = 0x0004)
        - AbbrCode: 0x1
          Values:
            - Value: 0x04
        # 0x0f: DW_TAG_base_type ('int')
        - AbbrCode: 0x2
          Values:
            - CStr:  int
            - Value: 0x05
            - Value: 0x04
        - AbbrCode: 0x3
          Values:
            - CStr:  g_as3
            - Value: 0x0f
            - Value: 0x03
            - BlockData: [ 0x34 ]
        - AbbrCode: 0x3
          Values:
            - CStr:  g_as3_second
            - Value: 0x0f
            - Value: 0x03
            - BlockData: [ 0x34 ]
        - AbbrCode: 0x3
          Values:
            - CStr:  g_as0
            - Value: 0x0f
            - Value: 0x00
            - BlockData: [ 0x34 ]
        - AbbrCode: 0x4
          Values:
            - CStr:  g_default
            - Value: 0x0f
            - BlockData: [ 0x34 ]
        - AbbrCode: 0x3
          Values:
            - CStr:  g_invalid
            - Value: 0x0f
            - Value: 0xffffffff
            - BlockData: [ 0x34 ]
        - AbbrCode: 0x7
          Values:
            - CStr:  g_overflow
            - Value: 0x0f
            - Value: 0x100000003
            - BlockData: [ 0x34 ]
        - AbbrCode: 0x5
          Values:
            - CStr:  foo
            - Value: 0x1000
            - Value: 0x10
        - AbbrCode: 0x6
          Values:
            - CStr:  p_as5
            - Value: 0x0f
            - Value: 0x05
            - BlockData: [ 0x34 ]
        - AbbrCode: 0x0
        - AbbrCode: 0x0
)";
  YAMLModuleTester tester(yamldata);
  ModuleSP module_sp = tester.GetModule();
  ASSERT_NE(module_sp, nullptr);
  CompUnitSP cu_sp = module_sp->GetCompileUnitAtIndex(0);
  ASSERT_NE(cu_sp, nullptr);

  VariableListSP globals = cu_sp->GetVariableList(/*can_create=*/true);
  ASSERT_NE(globals, nullptr);

  auto check_var = [](VariableList &vars, const char *name,
                      std::optional<lldb::addr_space_t> expected_type_as) {
    VariableSP var_sp = vars.FindVariable(ConstString(name));
    ASSERT_NE(var_sp, nullptr) << "missing variable " << name;
    Type *var_type = var_sp->GetType();
    ASSERT_NE(var_type, nullptr) << name;
    EXPECT_EQ(var_type->GetForwardCompilerType().GetTargetAddressSpace(),
              expected_type_as)
        << name;
    EXPECT_EQ(var_type->GetFullCompilerType().GetTargetAddressSpace(),
              expected_type_as)
        << name;
    EXPECT_EQ(llvm::expectedToOptional(var_type->GetByteSize(nullptr)),
              std::optional<uint64_t>(4U))
        << name;
    ValueObjectSP valobj_sp = ValueObjectVariable::Create(nullptr, var_sp);
    ASSERT_NE(valobj_sp, nullptr) << name;
    EXPECT_EQ(valobj_sp->GetCompilerType().GetTargetAddressSpace(),
              expected_type_as)
        << name;
  };

  check_var(*globals, "g_as3", 3U);
  check_var(*globals, "g_as3_second", 3U);
  check_var(*globals, "g_as0", std::nullopt);
  check_var(*globals, "g_default", std::nullopt);
  check_var(*globals, "g_invalid", std::nullopt);
  check_var(*globals, "g_overflow", std::nullopt);
  EXPECT_EQ(globals->FindVariable(ConstString("g_as3"))->GetType(),
            globals->FindVariable(ConstString("g_as3_second"))->GetType());
  EXPECT_NE(globals->FindVariable(ConstString("g_as3"))->GetType(),
            globals->FindVariable(ConstString("g_default"))->GetType());
  EXPECT_EQ(globals->FindVariable(ConstString("g_as0"))->GetType(),
            globals->FindVariable(ConstString("g_default"))->GetType());

  ASSERT_EQ(module_sp->GetSymbolFile()->ParseFunctions(*cu_sp), 1u);
  FunctionSP func_sp =
      cu_sp->FindFunction([](const FunctionSP &f) { return f != nullptr; });
  ASSERT_NE(func_sp, nullptr);
  VariableListSP locals = func_sp->GetBlock(/*can_create=*/true)
                              .GetBlockVariableList(/*can_create=*/true);
  ASSERT_NE(locals, nullptr);
  check_var(*locals, "p_as5", 5U);

  // Verify ValueObjectVariable translates locations through FlatAperture and
  // rejects non-default spaces that lack an aperture.
  class ApertureProcess : public Process {
  public:
    ApertureProcess(TargetSP target_sp, ListenerSP listener_sp)
        : Process(target_sp, listener_sp) {
      SetPublicState(eStateStopped, /*restarted=*/false);
      m_current_private_state_thread_sp->SetPrivateState(eStateStopped);
    }
    void SetAddressSpaces(std::vector<AddressSpaceInfo> spaces) {
      m_address_spaces = std::move(spaces);
    }
    size_t DoReadMemory(const ProcessAddress &process_addr, void *buf,
                        size_t size, Status &error) override {
      if (process_addr.IsInDefaultAddressSpace() &&
          process_addr.GetValue() == 0x100010ULL && size == 4) {
        const uint8_t bytes[4] = {0x44, 0x33, 0x22, 0x11};
        std::memcpy(buf, bytes, 4);
        return 4;
      }
      error = Status::FromErrorString("unmapped address");
      return 0;
    }
    bool ShouldUseMemoryCache(const ProcessAddress &) override { return false; }
    bool CanDebug(TargetSP, bool) override { return true; }
    Status DoDestroy() override { return Status(); }
    llvm::StringRef GetPluginName() override { return "aperture-test"; }
    void RefreshStateAfterStop() override {}
    bool DoUpdateThreadList(ThreadList &, ThreadList &) override {
      return false;
    }
  };

  ArchSpec arch("x86_64-apple-macosx-");
  PlatformSP prev_platform_sp = Platform::GetHostPlatform();
  PlatformSP platform_sp = PlatformRemoteMacOSX::CreateInstance(true, &arch);
  Platform::SetHostPlatform(platform_sp);
  llvm::scope_exit restore_platform(
      [&] { Platform::SetHostPlatform(prev_platform_sp); });
  DebuggerSP debugger_sp = Debugger::CreateInstance();
  ASSERT_NE(debugger_sp, nullptr);
  TargetSP target_sp;
  ASSERT_TRUE(debugger_sp->GetTargetList()
                  .CreateTarget(*debugger_sp, "", arch, eLoadDependentsNo,
                                platform_sp, target_sp)
                  .Success());
  auto process_sp = std::make_shared<ApertureProcess>(
      target_sp, Listener::MakeListener("aperture-test"));
  process_sp->SetAddressSpaces({
      {"aperture", 3, /*is_thread_specific=*/false,
       FlatAperture{/*base=*/0x100000ULL, /*size=*/0x1000ULL,
                    /*pointer_unit=*/4ULL}},
      {"direct", 5, /*is_thread_specific=*/false, std::nullopt},
  });

  // g_as3 has DW_OP_lit4 (pointer 4) in space 3 -> 0x100000 + 4 * 4 = 0x100010.
  ValueObjectSP g_as3_vo = ValueObjectVariable::Create(
      process_sp.get(), globals->FindVariable(ConstString("g_as3")));
  ASSERT_NE(g_as3_vo, nullptr);
  ASSERT_TRUE(g_as3_vo->UpdateValueIfNeeded(/*update_format=*/false))
      << g_as3_vo->GetError().AsCString();
  bool success = false;
  EXPECT_EQ(g_as3_vo->GetValueAsUnsigned(0, &success), 0x11223344ULL);
  EXPECT_TRUE(success);
  EXPECT_EQ(g_as3_vo->GetAddressOf().address, 0x100010ULL);

  Status addr_of_err;
  ValueObjectSP addr_of_sp = g_as3_vo->AddressOf(addr_of_err);
  ASSERT_NE(addr_of_sp, nullptr) << addr_of_err.AsCString();
  EXPECT_EQ(addr_of_sp->GetValueAsUnsigned(0, &success), 4ULL);
  EXPECT_TRUE(success);

  // p_as5 sits in space 5 with no flat aperture and must report an error.
  ValueObjectSP p_as5_vo = ValueObjectVariable::Create(
      process_sp.get(), locals->FindVariable(ConstString("p_as5")));
  ASSERT_NE(p_as5_vo, nullptr);
  EXPECT_FALSE(p_as5_vo->UpdateValueIfNeeded(/*update_format=*/false));
  EXPECT_TRUE(
      llvm::StringRef(p_as5_vo->GetError().AsCString()).contains("aperture"));
}
