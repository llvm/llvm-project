//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "DWARFASTParserClike.h"

#include "DWARFASTParser.h"
#include "DWARFDIE.h"
#include "DWARFDefines.h"
#include "DWARFUnit.h"
#include "SymbolFileDWARF.h"

#include "Plugins/TypeSystem/Clike/TypeSystemClike.h"

#include "lldb/Core/Module.h"
#include "lldb/Symbol/CompilerDeclContext.h"
#include "lldb/Symbol/CompilerType.h"
#include "lldb/Symbol/Function.h"
#include "lldb/Symbol/ObjectFile.h"
#include "lldb/Symbol/Type.h"

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::plugin::dwarf;
using namespace llvm::dwarf;

char DWARFASTParserClike::ID;

DWARFASTParserClike::DWARFASTParserClike(TypeSystemClike &) {}

DWARFASTParserClike::~DWARFASTParserClike() = default;

std::unique_ptr<DWARFASTParser>
DWARFASTParserClike::CreateInstance(TypeSystem &type_system) {
  if (auto *ts = llvm::dyn_cast<TypeSystemClike>(&type_system))
    return std::make_unique<DWARFASTParserClike>(*ts);
  return nullptr;
}

Function *DWARFASTParserClike::ParseFunctionFromDWARF(
    CompileUnit &comp_unit, const DWARFDIE &die, AddressRanges func_ranges) {
  // Functions aren't parsed yet.
  return nullptr;
}

std::string DWARFASTParserClike::GetDIEClassTemplateParams(DWARFDIE die) {
  // Class templates aren't modeled yet.
  return {};
}

ConstString
DWARFASTParserClike::ConstructDemangledNameFromDWARF(const DWARFDIE &die) {
  // Functions aren't parsed yet.
  return ConstString();
}

CompilerDeclContext
DWARFASTParserClike::GetDeclContextForUIDFromDWARF(const DWARFDIE &die) {
  return CompilerDeclContext();
}

CompilerDeclContext
DWARFASTParserClike::GetDeclContextContainingUIDFromDWARF(const DWARFDIE &die) {
  return CompilerDeclContext();
}

/// The oldest DWARF version TypeSystemClike supports. DWARF <4 encodes a few
/// language features such a bitfields in a way that would make a DWARF 4/5
/// parser produce wrong output, so reject them.
static constexpr uint16_t kOldestSupportedDWARFVersion = 4;

bool DWARFASTParserClike::IsSupportedDWARFVersion(const DWARFDIE &die) {
  DWARFUnit *unit = die.GetCU();
  if (!unit)
    return false;
  const uint16_t version = unit->GetVersion();
  if (version >= kOldestSupportedDWARFVersion)
    return true;

  SymbolFileDWARF *dwarf = die.GetDWARF();
  ObjectFile *obj_file = dwarf ? dwarf->GetObjectFile() : nullptr;
  if (Module *module = obj_file ? obj_file->GetModule().get() : nullptr) {
    std::call_once(m_unsupported_version_warning, [&] {
      module->ReportWarning(
          "DWARF version {0} is not supported; types from this module will be "
          "missing. Recompile with -gdwarf-{1} or later.",
          version, kOldestSupportedDWARFVersion);
    });
  }
  return false;
}

TypeSP DWARFASTParserClike::ParseTypeFromDWARF(const SymbolContext &sc,
                                               const DWARFDIE &die,
                                               bool *type_is_new_ptr) {
  if (type_is_new_ptr)
    *type_is_new_ptr = false;

  if (!die)
    return nullptr;

  if (!IsSupportedDWARFVersion(die))
    return nullptr;

  // No types are parsed yet.
  return nullptr;
}

bool DWARFASTParserClike::CompleteTypeFromDWARF(
    const DWARFDIE &die, Type *type, const CompilerType &compiler_type) {
  return false;
}
