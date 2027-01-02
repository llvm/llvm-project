//===-- TestObjectFileELF.cpp ---------------------------------------------===//
//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/ObjectFile/ELF/ObjectFileELF.h"
#include "Plugins/SymbolFile/Symtab/SymbolFileSymtab.h"
#include "TestingSupport/SubsystemRAII.h"
#include "TestingSupport/TestUtilities.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/ModuleSpec.h"
#include "lldb/Core/Section.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Symbol/Symtab.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Support/Compression.h"
#include "llvm/Support/FileUtilities.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/AMDGPUTargetParser.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"
#include <chrono>
#include <future>
#include <mutex>
#include <thread>
#include <vector>

using namespace lldb_private;
using namespace lldb;

class ObjectFileELFTest : public testing::Test {
  SubsystemRAII<FileSystem, HostInfo, ObjectFileELF, SymbolFileSymtab>
      subsystems;
};

TEST_F(ObjectFileELFTest, SectionsResolveConsistently) {
  auto ExpectedFile = TestFile::fromYaml(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  Type:            ET_EXEC
  Machine:         EM_X86_64
  Entry:           0x0000000000400180
Sections:
  - Name:            .note.gnu.build-id
    Type:            SHT_NOTE
    Flags:           [ SHF_ALLOC ]
    Address:         0x0000000000400158
    AddressAlign:    0x0000000000000004
    Content:         040000001400000003000000474E55003F3EC29E3FD83E49D18C4D49CD8A730CC13117B6
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x0000000000400180
    AddressAlign:    0x0000000000000010
    Content:         554889E58B042500106000890425041060005DC3
  - Name:            .data
    Type:            SHT_PROGBITS
    Flags:           [ SHF_WRITE, SHF_ALLOC ]
    Address:         0x0000000000601000
    AddressAlign:    0x0000000000000004
    Content:         2F000000
  - Name:            .bss
    Type:            SHT_NOBITS
    Flags:           [ SHF_WRITE, SHF_ALLOC ]
    Address:         0x0000000000601004
    AddressAlign:    0x0000000000000004
    Size:            0x0000000000000004
Symbols:
  - Name:            Y
    Type:            STT_OBJECT
    Section:         .data
    Value:           0x0000000000601000
    Size:            0x0000000000000004
    Binding:         STB_GLOBAL
  - Name:            _start
    Type:            STT_FUNC
    Section:         .text
    Value:           0x0000000000400180
    Size:            0x0000000000000014
    Binding:         STB_GLOBAL
  - Name:            X
    Type:            STT_OBJECT
    Section:         .bss
    Value:           0x0000000000601004
    Size:            0x0000000000000004
    Binding:         STB_GLOBAL
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());

  auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());
  SectionList *list = module_sp->GetSectionList();
  ASSERT_NE(nullptr, list);

  auto bss_sp = list->FindSectionByName(".bss");
  ASSERT_NE(nullptr, bss_sp);
  auto data_sp = list->FindSectionByName(".data");
  ASSERT_NE(nullptr, data_sp);
  auto text_sp = list->FindSectionByName(".text");
  ASSERT_NE(nullptr, text_sp);

  const Symbol *X =
      module_sp->FindFirstSymbolWithNameAndType("X", eSymbolTypeAny);
  ASSERT_NE(nullptr, X);
  EXPECT_EQ(bss_sp, X->GetAddress().GetSection());

  const Symbol *Y =
      module_sp->FindFirstSymbolWithNameAndType("Y", eSymbolTypeAny);
  ASSERT_NE(nullptr, Y);
  EXPECT_EQ(data_sp, Y->GetAddress().GetSection());

  const Symbol *start =
      module_sp->FindFirstSymbolWithNameAndType("_start", eSymbolTypeAny);
  ASSERT_NE(nullptr, start);
  EXPECT_EQ(text_sp, start->GetAddress().GetSection());
}

// Test that GetModuleSpecifications works on an "atypical" object file which
// has section headers right after the ELF header (instead of the more common
// layout where the section headers are at the very end of the object file).
//
// Test file generated with yaml2obj (@svn rev 324254) from the following input:
/*
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  Type:            ET_EXEC
  Machine:         EM_X86_64
  Entry:           0x00000000004003D0
Sections:
  - Name:            .note.gnu.build-id
    Type:            SHT_NOTE
    Flags:           [ SHF_ALLOC ]
    Address:         0x0000000000400274
    AddressAlign:    0x0000000000000004
    Content:         040000001400000003000000474E55001B8A73AC238390E32A7FF4AC8EBE4D6A41ECF5C9
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x00000000004003D0
    AddressAlign:    0x0000000000000010
    Content:         DEADBEEFBAADF00D
...
*/
TEST_F(ObjectFileELFTest, GetModuleSpecifications_EarlySectionHeaders) {
  std::string SO = GetInputFilePath("early-section-headers.so");
  ModuleSpecList Specs =
      ObjectFile::GetModuleSpecifications(FileSpec(SO), 0, 0);
  ASSERT_EQ(Specs.GetSize(), 1u);
  ModuleSpec Spec;
  ASSERT_TRUE(Specs.GetModuleSpecAtIndex(0, Spec)) ;
  UUID Uuid;
  Uuid.SetFromStringRef("1b8a73ac238390e32a7ff4ac8ebe4d6a41ecf5c9");
  EXPECT_EQ(Spec.GetUUID(), Uuid);
}

TEST_F(ObjectFileELFTest, GetModuleSpecifications_OffsetSizeWithNormalFile) {
  std::string SO = GetInputFilePath("liboffset-test.so");
  ModuleSpecList Specs =
      ObjectFile::GetModuleSpecifications(FileSpec(SO), 0, 0);
  ASSERT_EQ(Specs.GetSize(), 1u);
  ModuleSpec Spec;
  ASSERT_TRUE(Specs.GetModuleSpecAtIndex(0, Spec)) ;
  UUID Uuid;
  Uuid.SetFromStringRef("7D6E4738");
  EXPECT_EQ(Spec.GetUUID(), Uuid);
  EXPECT_EQ(Spec.GetObjectOffset(), 0UL);
  EXPECT_EQ(Spec.GetObjectSize(), 3600UL);
  EXPECT_EQ(FileSystem::Instance().GetByteSize(FileSpec(SO)), 3600UL);
}

TEST_F(ObjectFileELFTest, GetModuleSpecifications_OffsetSizeWithOffsetFile) {
  // The contents of offset-test.bin are
  // -    0-1023: \0
  // - 1024-4623: liboffset-test.so (offset: 1024, size: 3600, CRC32: 7D6E4738)
  // - 4624-4639: \0
  std::string SO = GetInputFilePath("offset-test.bin");
  ModuleSpecList Specs =
      ObjectFile::GetModuleSpecifications(FileSpec(SO), 1024, 3600);
  ASSERT_EQ(Specs.GetSize(), 1u);
  ModuleSpec Spec;
  ASSERT_TRUE(Specs.GetModuleSpecAtIndex(0, Spec)) ;
  UUID Uuid;
  Uuid.SetFromStringRef("7D6E4738");
  EXPECT_EQ(Spec.GetUUID(), Uuid);
  EXPECT_EQ(Spec.GetObjectOffset(), 1024UL);
  EXPECT_EQ(Spec.GetObjectSize(), 3600UL);
  EXPECT_EQ(FileSystem::Instance().GetByteSize(FileSpec(SO)), 4640UL);
}

// Verify that an AMDGPU ELF header without a decodable model still resolves to
// the generic AMDGPU architecture.
TEST_F(ObjectFileELFTest, GPUArchitectureUnknownAMDGPUModel) {
  // No model byte is parsed unless the OS ABI is AMDGPU HSA.
  {
    auto ExpectedFile = TestFile::fromYaml(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  OSABI:           ELFOSABI_NONE
  Type:            ET_DYN
  Machine:         EM_AMDGPU
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x0000000000000020
    Size:            0x0000000000000040
...
)");
    ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());
    auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());
    const ArchSpec &arch = module_sp->GetArchitecture();
    ASSERT_TRUE(arch.IsValid());
    EXPECT_EQ(ArchSpec::eCore_amd_gpu, arch.GetCore());
    EXPECT_EQ(llvm::Triple::NoSubArch, arch.GetTriple().getSubArch());
    EXPECT_TRUE(arch.GetClangTargetCPU().empty());
  }

  // HSA code-object v2 (ABIVersion 0) carries no model byte, so even a
  // populated mach flag is ignored.
  {
    auto ExpectedFile = TestFile::fromYaml(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  OSABI:           ELFOSABI_AMDGPU_HSA
  ABIVersion:      0x0
  Type:            ET_DYN
  Machine:         EM_AMDGPU
  Flags:           [ EF_AMDGPU_MACH_AMDGCN_GFX942 ]
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x0000000000000020
    Size:            0x0000000000000040
...
)");
    ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());
    auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());
    const ArchSpec &arch = module_sp->GetArchitecture();
    ASSERT_TRUE(arch.IsValid());
    EXPECT_EQ(ArchSpec::eCore_amd_gpu, arch.GetCore());
    EXPECT_EQ(llvm::Triple::NoSubArch, arch.GetTriple().getSubArch());
    EXPECT_TRUE(arch.GetClangTargetCPU().empty());
  }
}

namespace {
struct AMDGPUModel {
  uint32_t mach;    // EF_AMDGPU_MACH value.
  const char *flag; // ELF flag name used in the YAML "Flags" field.
  const char *name; // Canonical model name, e.g. "gfx942".
};

static std::vector<AMDGPUModel> GetAMDGPUModels() {
  static constexpr AMDGPUModel all_models[] = {
#define AMDGPU_MODEL(NUM, ENUM, NAME) {NUM, #ENUM, NAME},
      AMDGPU_MACH_LIST(AMDGPU_MODEL)
#undef AMDGPU_MODEL
  };

  std::vector<AMDGPUModel> models;
  for (const AMDGPUModel &model : all_models)
    if (llvm::AMDGPU::parseArchAMDGCN(model.name) != llvm::AMDGPU::GK_NONE)
      models.push_back(model);
  return models;
}

const std::vector<AMDGPUModel> kAMDGPUModels = GetAMDGPUModels();

std::string AMDGPUModelName(const testing::TestParamInfo<AMDGPUModel> &info) {
  // Test names allow only [A-Za-z0-9_]; the generic models contain dashes.
  std::string name = info.param.name;
  for (char &c : name)
    if (c == '-')
      c = '_';
  return name;
}
} // namespace

class ObjectFileELFAMDGPUTest
    : public ObjectFileELFTest,
      public ::testing::WithParamInterface<AMDGPUModel> {};

// Every AMDGPU model must decode from an ELF header (built from YAML) to the
// right target-parser subarchitecture. The model is the EF_AMDGPU_MACH value
// in e_flags.
TEST_P(ObjectFileELFAMDGPUTest, DecodesAMDGPUModel) {
  const AMDGPUModel &model = GetParam();
  llvm::AMDGPU::GPUKind kind = llvm::AMDGPU::parseArchAMDGCN(model.name);
  ASSERT_NE(llvm::AMDGPU::GK_NONE, kind);
  const char *yaml_template = R"(--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  OSABI:           ELFOSABI_AMDGPU_HSA
  ABIVersion:      0x1
  Type:            ET_DYN
  Machine:         EM_AMDGPU
  Flags:           [ {0} ]
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x0000000000000020
    Size:            0x0000000000000040
...
)";
  std::string yaml = llvm::formatv(yaml_template, model.flag).str();
  auto ExpectedFile = TestFile::fromYaml(yaml);
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());
  auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());
  const ArchSpec &arch = module_sp->GetArchitecture();
  ASSERT_TRUE(arch.IsValid());
  EXPECT_EQ(ArchSpec::eCore_amd_gpu, arch.GetCore());
  EXPECT_EQ(llvm::AMDGPU::getArchNameAMDGCN(kind), arch.GetClangTargetCPU());
  EXPECT_EQ(llvm::Triple::amdgpu, arch.GetTriple().getArch());
  EXPECT_EQ(llvm::AMDGPU::getSubArch(kind), arch.GetTriple().getSubArch());
  EXPECT_EQ(llvm::Triple::AMD, arch.GetTriple().getVendor());
  EXPECT_EQ(llvm::Triple::AMDHSA, arch.GetTriple().getOS());
}

INSTANTIATE_TEST_SUITE_P(AMDGPUModels, ObjectFileELFAMDGPUTest,
                         ::testing::ValuesIn(kAMDGPUModels), AMDGPUModelName);

TEST_F(ObjectFileELFTest, GetSymtab_SynthesizedEntryPointSymbol) {
  auto ExpectedFile = TestFile::fromYaml(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS32
  Data:            ELFDATA2LSB
  Type:            ET_EXEC
  Machine:         EM_SPARC
  Entry:           0x0000000000000042
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x0000000000000020
    Size:            0x0000000000000040
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());

  auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());

  Symtab *symtab = module_sp->GetSymtab();
  ASSERT_NE(symtab, nullptr);

  // Check that the entry point symbol was synthesized.
  Symbol *entry_sym = symtab->FindSymbolAtFileAddress(0x42);
  ASSERT_TRUE(entry_sym);
  EXPECT_TRUE(entry_sym->IsSyntheticWithAutoGeneratedName());

  // Check that the symbol has the correct section+offset address.
  ASSERT_TRUE(entry_sym->ValueIsAddress());
  Address entry_sym_addr = entry_sym->GetAddress();
  ASSERT_TRUE(entry_sym_addr.IsSectionOffset());
  EXPECT_EQ(entry_sym_addr.GetSection()->GetName(), ".text");
  EXPECT_EQ(entry_sym_addr.GetOffset(), 0x42U - 0x20U);
}

TEST_F(ObjectFileELFTest, GetSymtab_NoSymEntryPointArmThumbAddressClass) {
  /*
  // nosym-entrypoint-arm-thumb.s
  .thumb_func
  _start:
      mov r0, #42
      mov r7, #1
      svc #0
  // arm-linux-androideabi-as nosym-entrypoint-arm-thumb.s
  //   -o nosym-entrypoint-arm-thumb.o
  // arm-linux-androideabi-ld nosym-entrypoint-arm-thumb.o
  //   -o nosym-entrypoint-arm-thumb -e 0x8075 -s
  */
  auto ExpectedFile = TestFile::fromYaml(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS32
  Data:            ELFDATA2LSB
  Type:            ET_EXEC
  Machine:         EM_ARM
  Flags:           [ EF_ARM_SOFT_FLOAT, EF_ARM_EABI_VER5 ]
  Entry:           0x0000000000008075
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x0000000000008074
    AddressAlign:    0x0000000000000002
    Content:         2A20012700DF
  - Name:            .data
    Type:            SHT_PROGBITS
    Flags:           [ SHF_WRITE, SHF_ALLOC ]
    Address:         0x0000000000009000
    AddressAlign:    0x0000000000000001
    Content:         ''
  - Name:            .bss
    Type:            SHT_NOBITS
    Flags:           [ SHF_WRITE, SHF_ALLOC ]
    Address:         0x0000000000009000
    AddressAlign:    0x0000000000000001
  - Name:            .note.gnu.gold-version
    Type:            SHT_NOTE
    AddressAlign:    0x0000000000000004
    Content:         040000000900000004000000474E5500676F6C6420312E3131000000
  - Name:            .ARM.attributes
    Type:            SHT_ARM_ATTRIBUTES
    AddressAlign:    0x0000000000000001
    Content:         '4113000000616561626900010900000006020901'
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());

  auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());

  auto entry_point_addr = module_sp->GetObjectFile()->GetEntryPointAddress();
  ASSERT_TRUE(entry_point_addr.GetOffset() & 1);
  // Decrease the offsite by 1 to make it into a breakable address since this
  // is Thumb.
  entry_point_addr.Slide(-1);
  ASSERT_EQ(entry_point_addr.GetAddressClass(),
            AddressClass::eCodeAlternateISA);
}

TEST_F(ObjectFileELFTest, GetSymtab_NoSymEntryPointArmAddressClass) {
  /*
  // nosym-entrypoint-arm.s
  _start:
      movs r0, #42
      movs r7, #1
      svc #0
  // arm-linux-androideabi-as nosym-entrypoint-arm.s
  //   -o nosym-entrypoint-arm.o
  // arm-linux-androideabi-ld nosym-entrypoint-arm.o
  //   -o nosym-entrypoint-arm -e 0x8074 -s
  */
  auto ExpectedFile = TestFile::fromYaml(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS32
  Data:            ELFDATA2LSB
  Type:            ET_EXEC
  Machine:         EM_ARM
  Flags:           [ EF_ARM_SOFT_FLOAT, EF_ARM_EABI_VER5 ]
  Entry:           0x0000000000008074
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x0000000000008074
    AddressAlign:    0x0000000000000004
    Content:         2A00A0E30170A0E3000000EF
  - Name:            .data
    Type:            SHT_PROGBITS
    Flags:           [ SHF_WRITE, SHF_ALLOC ]
    Address:         0x0000000000009000
    AddressAlign:    0x0000000000000001
    Content:         ''
  - Name:            .bss
    Type:            SHT_NOBITS
    Flags:           [ SHF_WRITE, SHF_ALLOC ]
    Address:         0x0000000000009000
    AddressAlign:    0x0000000000000001
  - Name:            .note.gnu.gold-version
    Type:            SHT_NOTE
    AddressAlign:    0x0000000000000004
    Content:         040000000900000004000000474E5500676F6C6420312E3131000000
  - Name:            .ARM.attributes
    Type:            SHT_ARM_ATTRIBUTES
    AddressAlign:    0x0000000000000001
    Content:         '4113000000616561626900010900000006010801'
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());

  auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());

  auto entry_point_addr = module_sp->GetObjectFile()->GetEntryPointAddress();
  ASSERT_EQ(entry_point_addr.GetAddressClass(), AddressClass::eCode);
}

// Test that GetAddressClass() doesn't wait for the module's mutex, which
// another thread may hold for a long time, on an architecture that gets no
// address classes from its symbols, see ObjectFileELF::GetAddressClassMap().
TEST_F(ObjectFileELFTest, GetAddressClassDoesntWaitForTheModuleMutexOnX86) {
  auto ExpectedFile = TestFile::fromYaml(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  Type:            ET_EXEC
  Machine:         EM_X86_64
  Entry:           0x1000
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x1000
    AddressAlign:    0x10
    Size:            0x20
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());
  auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());
  ObjectFile *objfile = module_sp->GetObjectFile();
  ASSERT_NE(objfile, nullptr);
  // Create the symbol table and the UUID, which need the module's mutex.
  ASSERT_NE(module_sp->GetSymtab(), nullptr);
  module_sp->GetUUID();

  std::promise<void> locked;
  std::promise<void> release;
  std::shared_future<void> release_future = release.get_future().share();
  std::thread holder([&] {
    std::lock_guard<std::recursive_mutex> guard(module_sp->GetMutex());
    locked.set_value();
    release_future.wait();
  });
  locked.get_future().wait();
  std::future<AddressClass> address_class = std::async(
      std::launch::async, [&] { return objfile->GetAddressClass(0x1000); });
  // GetAddressClass() returns right away unless it waits for the module's
  // mutex, which the holder keeps until after this.  The wait only bounds that
  // deadlock, so make it long enough that a slow, loaded machine can't fail.
  const bool finished = address_class.wait_for(std::chrono::minutes(5)) ==
                        std::future_status::ready;
  release.set_value();
  holder.join();
  ASSERT_TRUE(finished) << "GetAddressClass() waited for the module's mutex";
  EXPECT_EQ(address_class.get(), AddressClass::eCode);
}

// Test that an entry point inside a symbol gets the symbol's address class,
// here microMIPS, even without the low bit that marks microMIPS code.  Only an
// entry point that no symbol from the object file contains gets a class of its
// own, see GetSymtab_NoSymEntryPointArmAddressClass.  Without the low bit, the
// entry point's own class would be eCode, so the test fails if that one is
// used.  The "0x0" case relies on a function without a size extending to the
// end of its section.
TEST_F(ObjectFileELFTest, EntryPointInASymbolHasTheSymbolsAddressClassMIPS) {
  for (const char *size : {"0x20", "0x0"}) {
    SCOPED_TRACE(size);
    auto ExpectedFile = TestFile::fromYaml(llvm::formatv(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS32
  Data:            ELFDATA2LSB
  Type:            ET_EXEC
  Machine:         EM_MIPS
  Entry:           0x1008
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x1000
    AddressAlign:    0x4
    Size:            0x20
Symbols:
  - Name:            micromips_function
    Type:            STT_FUNC
    Section:         .text
    Binding:         STB_GLOBAL
    Value:           0x1000
    Size:            {0}
    Other:           [ STO_MIPS_MICROMIPS ]
...
)",
                                                         size)
                                               .str());
    ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());
    auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());
    for (addr_t file_addr : {0x1008, 0x1010}) {
      Address addr;
      ASSERT_TRUE(module_sp->ResolveFileAddress(file_addr, addr)) << file_addr;
      EXPECT_EQ(addr.GetAddressClass(), AddressClass::eCodeAlternateISA)
          << file_addr;
    }
  }
}

// Test the same on Arm, with an entry point inside a Thumb function but without
// the low bit, so that its own class would be Arm.  A Thumb entry point, with
// the low bit, would get the Thumb class either way.
TEST_F(ObjectFileELFTest, EntryPointInASymbolHasTheSymbolsAddressClassArm) {
  for (const char *size : {"0x20", "0x0"}) {
    SCOPED_TRACE(size);
    auto ExpectedFile = TestFile::fromYaml(llvm::formatv(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS32
  Data:            ELFDATA2LSB
  Type:            ET_EXEC
  Machine:         EM_ARM
  Flags:           [ EF_ARM_EABI_VER5 ]
  Entry:           0x1008
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x1000
    AddressAlign:    0x4
    Size:            0x20
Symbols:
  - Name:            thumb_function
    Type:            STT_FUNC
    Section:         .text
    Binding:         STB_GLOBAL
    Value:           0x1001
    Size:            {0}
...
)",
                                                         size)
                                               .str());
    ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());
    auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());
    for (addr_t file_addr : {0x1008, 0x1010}) {
      Address addr;
      ASSERT_TRUE(module_sp->ResolveFileAddress(file_addr, addr)) << file_addr;
      EXPECT_EQ(addr.GetAddressClass(), AddressClass::eCodeAlternateISA)
          << file_addr;
    }
  }
}

TEST_F(ObjectFileELFTest, SkipsLocalMappingAndDotLSymbols) {
  auto ExpectedFile = TestFile::fromYaml(R"(
--- !ELF
  FileHeader:
    Class:           ELFCLASS64
    Data:            ELFDATA2LSB
    Type:            ET_EXEC
    Machine:         EM_RISCV
    Flags:           [ EF_RISCV_RVC, EF_RISCV_FLOAT_ABI_SINGLE ]
    Entry:           0xC0A1B010
  Sections:
    - Name:            .text
      Type:            SHT_PROGBITS
      Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
      Address:         0x0000000000400180
      AddressAlign:    0x0000000000000010
      Content:         554889E5
    - Name:            .data
      Type:            SHT_PROGBITS
      Flags:           [ SHF_WRITE, SHF_ALLOC ]
      Address:         0x0000000000601000
      AddressAlign:    0x0000000000000004
      Content:         2F000000
    - Name:            .riscv.attributes
      Type:            SHT_PROGBITS
      Flags:           [ SHF_ALLOC ]
      Address:         0x0000000000610000
      AddressAlign:    0x0000000000000004
      Content:         "00"
  Symbols:
    - Name:            $d
      Type:            STT_NOTYPE
      Section:         .riscv.attributes
      Value:           0x0000000000400180
      Size:            0x10
      Binding:         STB_LOCAL
    - Name:            $x
      Type:            STT_NOTYPE
      Section:         .text
      Value:           0xC0A1B010
      Size:            0x10
      Binding:         STB_LOCAL
    - Name:            .Lfoo
      Type:            STT_OBJECT
      Section:         .data
      Value:           0x0000000000601000
      Size:            0x4
      Binding:         STB_LOCAL
    - Name:            global_func
      Type:            STT_FUNC
      Section:         .text
      Value:           0x00000000004001A0
      Size:            0x10
      Binding:         STB_GLOBAL
    - Name:            global_obj
      Type:            STT_OBJECT
      Section:         .data
      Value:           0x0000000000601004
      Size:            0x4
      Binding:         STB_GLOBAL
...
  )");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());
  auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());
  auto *symtab = module_sp->GetSymtab();
  ASSERT_NE(nullptr, symtab);
  EXPECT_EQ(nullptr,
            module_sp->FindFirstSymbolWithNameAndType("$d", eSymbolTypeAny));
  EXPECT_EQ(nullptr,
            module_sp->FindFirstSymbolWithNameAndType("$x", eSymbolTypeAny));
  EXPECT_EQ(nullptr,
            module_sp->FindFirstSymbolWithNameAndType(".Lfoo", eSymbolTypeAny));
  // assert that other symbols are present
  const Symbol *global_func =
      module_sp->FindFirstSymbolWithNameAndType("global_func", eSymbolTypeAny);
  ASSERT_NE(nullptr, global_func);
  const Symbol *global_obj =
      module_sp->FindFirstSymbolWithNameAndType("global_obj", eSymbolTypeAny);
  ASSERT_NE(nullptr, global_obj);
}

// An ELF filter library (DT_FILTER / DT_AUXILIARY) delegates symbol
// resolution to its filtees.  Its zero-sized exported function definitions
// are placeholders whose addresses are meaningless (e.g. FreeBSD >= 15's
// libc.so.7 exports a zero-sized "mmap" whose address points into an
// unrelated function; the real definition lives in the libsys.so.7 filtee).
// Check that the filtees are reported in dynamic-section order and that the
// symbol table itself is left untouched: marking a symbol as re-exported
// reuses its address range as string-pointer storage (see
// Symbol::SetReExportedSymbolName), which would corrupt the file-address
// indexes for symbols that have a section.  Filtee shadowing happens at
// resolution time instead (see ReExportedSymbolTest.cpp).
TEST_F(ObjectFileELFTest, FilterLibraryPlaceholderSymbols) {
  auto ExpectedFile = TestFile::fromYaml(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  Type:            ET_DYN
  Machine:         EM_X86_64
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x1000
    AddressAlign:    0x10
    Content:         C3C3C3C3
# .dynstr content: "\0libaux1.so\0libaux2.so\0"
#   offset 0x1: "libaux1.so"
#   offset 0xC: "libaux2.so"
  - Name:            .dynstr
    Type:            SHT_STRTAB
    Flags:           [ SHF_ALLOC ]
    Address:         0x2000
    AddressAlign:    0x1
    Content:         "006C6962617578312E736F006C6962617578322E736F00"
  - Name:            .dynamic
    Type:            SHT_DYNAMIC
    Flags:           [ SHF_ALLOC ]
    Address:         0x3000
    AddressAlign:    0x8
    Link:            .dynstr
    Entries:
      - Tag:             DT_AUXILIARY
        Value:           0x1
      - Tag:             DT_AUXILIARY
        Value:           0xC
      - Tag:             DT_NULL
        Value:           0x0
Symbols:
  - Name:            local_helper
    Type:            STT_FUNC
    Section:         .text
    Value:           0x1002
    Binding:         STB_LOCAL
  - Name:            mmap
    Type:            STT_FUNC
    Section:         .text
    Value:           0x1000
    Binding:         STB_GLOBAL
  - Name:            "open@@FBSD_1.0"
    Type:            STT_FUNC
    Section:         .text
    Value:           0x1001
    Binding:         STB_WEAK
  - Name:            printf
    Type:            STT_FUNC
    Section:         .text
    Value:           0x1000
    Size:            0x4
    Binding:         STB_GLOBAL
...
  )");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());
  auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());
  ObjectFile *object_file = module_sp->GetObjectFile();
  ASSERT_NE(nullptr, object_file);

  // The filtees must come back in dynamic-section order.
  FileSpecList filtees = object_file->GetReExportedLibraries();
  ASSERT_EQ(2u, filtees.GetSize());
  EXPECT_EQ(ConstString("libaux1.so"),
            filtees.GetFileSpecAtIndex(0).GetFilename());
  EXPECT_EQ(ConstString("libaux2.so"),
            filtees.GetFileSpecAtIndex(1).GetFilename());

  // Filtee shadowing is a resolution-time concern: no symbol may be marked
  // eSymbolTypeReExported, which would clobber its address range.
  Symtab *symtab = module_sp->GetSymtab();
  ASSERT_NE(nullptr, symtab);
  for (size_t i = 0, e = symtab->GetNumSymbols(); i != e; ++i) {
    const Symbol *symbol = symtab->SymbolAtIndex(i);
    EXPECT_NE(eSymbolTypeReExported, symbol->GetType())
        << "symbol: " << symbol->GetName().GetStringRef().str();
  }

  // The zero-sized placeholder stays a plain code symbol whose address (and
  // thus the file-address indexes built from it) is intact.
  const Symbol *placeholder =
      module_sp->FindFirstSymbolWithNameAndType("mmap", eSymbolTypeCode);
  ASSERT_NE(nullptr, placeholder);
  EXPECT_TRUE(placeholder->ValueIsAddress());
  EXPECT_EQ(0x1000U, placeholder->GetAddress().GetFileAddress());
  EXPECT_TRUE(placeholder->GetReExportedSymbolName().IsEmpty());

  // A function the filter genuinely defines (nonzero size) keeps its
  // definition, matching the dynamic linker's DT_AUXILIARY fallback.
  const Symbol *real =
      module_sp->FindFirstSymbolWithNameAndType("printf", eSymbolTypeCode);
  ASSERT_NE(nullptr, real);
}

// Test that the cache key of a symbol table parsed from the .symtab inside
// .gnu_debugdata ends with a hash of the decompressed file, and that a file
// whose symbols are all its own has no such hash.  Only an lldb with xz
// support decompresses .gnu_debugdata; without it, all we can check is that
// the hash is 0.
TEST_F(ObjectFileELFTest, SymtabSourcesHash) {
  // The input of minidebuginfo-find-symbols.yaml.
  auto mini_debug_info = TestFile::fromYaml(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  Type:            ET_EXEC
  Machine:         EM_X86_64
  Entry:           0x00000000004004C0
Sections:
  - Name:            .gnu_debugdata
    Type:            SHT_PROGBITS
    AddressAlign:    0x0000000000000001
    Content:         FD377A585A000004E6D6B4460200210116000000742FE5A3E0180F05BA5D003F914584683D89A6DA8ACC93E24ED90802EC1FE2A7102958F4A42B6A7134F23922F6F35F529E133A8B5588025CFAC876C68510A157DBBCF8CA75E9854DED10FDD5CE0CDC136F6459B13B9847AEF79E9B1C7CD70EF4F3AF709F5DA0C1F40780154D72120A6A62A3F1A216E20DC597CE55BB23B48785957321A15FEE48808C1428B925DBC8022541CC594BD0AF2B51C6BE2854C81611017704DF6E509D21013B80BEC27D8919ACD3157E89353A08F4C86781ED708E89AB322D010F0F1605DAD9B9CE2B13C387769C83F5F85C647FD9C551E0E9C7D4A5CBE297970E486CB94AC283F98A7C6412A57F9C37952327549EEC4634D2CFA55B0F99923A14992D4293E0D87CEEF7FB6160C45928DE25074EEBF5329B5579AF01DB23DF22CBD48C8037B68FFFBE5CEA6CD26A936DD07D9B2E6006B7C6E5CC751072185EFE995D3F3C8DACF9039D4BEFB1F376B491568F6F00DB50FF477F36B90413E4FA30AE7C561A1249FD45FDFF884F70247FC21E57195A764151D8E341267E724D856C512BD243CDB33AB313758443877B2CB58F7F8F0461DE9766647F333A3531BDC4A26E9537EB314708D31212FCF4C21E9CB139F4DBFD21BB16A126C35E2BB3F7E30BF5A54961CECD4DD4D91A3757356F618754B21533C34F2BD97D70A02B1F338588BDBA9CDF5FC9FBE973E550194F07EC7A1E8E3C005FD60F8853223427628987E82E701CA7E2FDFA1B0ED564C37D115A72C3EC01E29C85C3630D8A385C4AE12F4F75F9F0BC12F2698345DD62A1F546A5953AF5CF3C0F22C7DA510F6739EB8CDB0E8A5A3BC13CFC31C1875C313908EFF23678869B76A6E1C10FE699E43BFFDE8F0752ED994A4A84BC0AD9D7381131D457C4917C4F6656F5C95D3221A79166C802D5F5A7C68554E54C42CA535465D224C7B641CF3417C3EAFD03CE5709BEA33DC7C9155CAC9D3C8033AF7CDA622020606A7C139D77FF85BC19323BF956C9C4662F60079BC7FE5F67B46211716A1A6CE4AB8AAB307D6444310CBC101071703EECC0B4622D91D705F5DA2932DA8BCEDA8E1CB0CDB20AAD652B8F86A521D3421287F1C175AE3BE6458AE6F8F3FB6FB7ED97B616B580D791E5FE0B74973F8604F419039B5B9D9A14397EE509F2B33AE404FF96DD0551472C5302E67910F0794B15CFE837351C6AF89B2FE88488B557BE8ACFFA331FB7AD553D35CAEB7D8BCEFB6CFF4A58E91355FE931408CF4CAFA9B97518B9E5C02078F64CE81279801B090348213DCAA7D12DC098BFF58C5A3202EFC38F64AD894379747B54AB5A9843F82E5FF1F394C8B783C3A8F1655DDEF8D5FE09EBB3E703853ABD716743507000696FB6B35216B088E499F53880375521442ED45DCDD1B31AAEBDAD3C7DA958593425206C4B2A0BC6CADE3B0B1598499E08016E84F33E3EB9D7B03B9C9DFA91B8CE5C74DEF2BC97FEE9982B0AEC16C75EEB7AE9A858A9C37F6C12B040C68A49111DCF0F3A4780F3879E93D904676BE908FDC66373D34AA715A39EFBC2795C6C8F058CA24392FB2591AD06ACD6AED8746F926886180C2B007ED58C9884A8BEF6CCA1F549F5C4FB411A3FF78770D1147363AC80B98B5A8FDB3DEC4E61709F66A622BDA835B1FD67B7C7CB166ABB163FB7C5204AE200C71C6A18B532C407647323B8F2FAC7ECB68C250877FC8DD5FE05B2B39E66F687EBB6EEFB7D5209E22F451B76F57D90BB6641DFFDE1A1821C4D783E4756F3CEE7F63B9BA284F8E114B0D9A086D83233BED4A8F5B60933DC16AF4DDE19C9FC59BCC1646343ECE7007B1C4DC65C4A939CDD47F6ED8855913183149BECE66D8FE7793AE607EB8E28513749B9548252764110D3B58D1D8B348DB18F7F24F8CA0C7D9CB515D90F7F1848FF58472B2EF52EBAB123AFC7F87890CE9FC55B31160014294A9B7F81638A27335E29E15A10B1068D5E049B1C239814DBBCC1BB30E11EEBAD5ACF8FB1B986C4F48D73FEA6129D9708A0B5AC435402BEC8C79C71DB94394811B9A604141A125A4669F9A139A0264E93E822117BE8E0D93A1487C51214E9FBF5763A3FBE9DA700B9C9B435472AF9F0B4446B000000003239307DD8B645100001D60B90300000CA1EC9E9B1C467FB020000000004595A
...
)");
  ASSERT_THAT_EXPECTED(mini_debug_info, llvm::Succeeded());
  auto module_sp = std::make_shared<Module>(mini_debug_info->moduleSpec());
  ObjectFile *objfile = module_sp->GetObjectFile();
  ASSERT_NE(objfile, nullptr);
  Symtab *symtab = objfile->GetSymtab();
  ASSERT_NE(symtab, nullptr);
  const uint32_t hash = objfile->GetSymtabSourcesHash();
  if (llvm::compression::xz::isAvailable()) {
    EXPECT_NE(symtab->FindFirstSymbolWithNameAndType(
                  ConstString("multiplyByFour"), eSymbolTypeAny,
                  Symtab::eDebugAny, Symtab::eVisibilityAny),
              nullptr);
    ASSERT_NE(hash, 0u);
    std::string suffix;
    llvm::raw_string_ostream(suffix) << "-" << llvm::format_hex(hash, 10);
    EXPECT_TRUE(llvm::StringRef(symtab->GetCacheKey()).ends_with(suffix));
    EXPECT_TRUE(
        llvm::StringRef(symtab->GetBloomFilterCacheKey()).ends_with(suffix));
  } else {
    EXPECT_EQ(hash, 0u);
  }

  // A file whose symbols are all its own.
  auto plain = TestFile::fromYaml(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  Type:            ET_EXEC
  Machine:         EM_X86_64
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x1000
    AddressAlign:    0x10
    Size:            0x10
Symbols:
  - Name:            plain_function
    Type:            STT_FUNC
    Section:         .text
    Binding:         STB_GLOBAL
    Value:           0x1000
    Size:            0x10
...
)");
  ASSERT_THAT_EXPECTED(plain, llvm::Succeeded());
  auto plain_module_sp = std::make_shared<Module>(plain->moduleSpec());
  ObjectFile *plain_objfile = plain_module_sp->GetObjectFile();
  ASSERT_NE(plain_objfile, nullptr);
  ASSERT_NE(plain_objfile->GetSymtab(), nullptr);
  EXPECT_EQ(plain_objfile->GetSymtabSourcesHash(), 0u);
}
