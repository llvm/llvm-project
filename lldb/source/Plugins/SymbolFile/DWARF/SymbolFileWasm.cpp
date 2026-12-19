//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "SymbolFileWasm.h"
#include "Plugins/SymbolFile/DWARF/DWARFDebugInfo.h"
#include "Plugins/SymbolFile/DWARF/DWARFUnit.h"
#include "Plugins/SymbolFile/DWARF/LogChannelDWARF.h"
#include "Utility/WasmVirtualRegisters.h"
#include "lldb/Core/Address.h"
#include "lldb/Core/AddressRange.h"
#include "lldb/Core/Mangled.h"
#include "lldb/Core/Module.h"
#include "lldb/Expression/DWARFExpression.h"
#include "lldb/Symbol/Symbol.h"
#include "lldb/Symbol/Symtab.h"
#include "lldb/Utility/ConstString.h"
#include "lldb/Utility/LLDBLog.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include <optional>
#include <utility>
#include <vector>

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::plugin::dwarf;
using namespace llvm::dwarf;

SymbolFileWasm::SymbolFileWasm(ObjectFileSP objfile_sp,
                               SectionList *dwo_section_list)
    : SymbolFileDWARF(objfile_sp, dwo_section_list) {}

SymbolFileWasm::~SymbolFileWasm() = default;

/// Index the code symbols that carry no mangled name by their demangled name.
/// The value is a symbol table index rather than a Symbol pointer because
/// pointers do not survive symbols being appended to the table.
static llvm::DenseMap<ConstString, uint32_t>
BuildDemangledCodeSymbolIndex(Symtab &symtab) {
  llvm::DenseMap<ConstString, uint32_t> index;
  for (size_t i = 0, n = symtab.GetNumSymbols(); i < n; ++i) {
    Symbol *symbol = symtab.SymbolAtIndex(i);
    if (!symbol || symbol->GetType() != eSymbolTypeCode)
      continue;
    Mangled &mangled = symbol->GetMangled();
    if (mangled.GetMangledName())
      continue;
    if (ConstString demangled = mangled.GetDemangledName())
      index.try_emplace(demangled, static_cast<uint32_t>(i));
  }
  return index;
}

bool SymbolFileWasm::AddOrModifySymbols(Symtab &symtab) {
  bool changed = SymbolFileDWARF::AddOrModifySymbols(symtab);

  // The Wasm "name" section names functions but not data, so data symbols are
  // absent from the symbol table. Recover them from the DWARF. A subprogram's
  // mangled name goes onto its existing code symbol. A global variable at a
  // static DW_OP_addr gets a synthesized data symbol so that its address
  // resolves back to the variable's name. This is how the Itanium C++ runtime
  // recovers a dynamic type from a vtable ("vtable for X"), and it also lets a
  // plain C global resolve back to its name.
  ModuleSP module_sp = GetObjectFile()->GetModule();
  ObjectFile *module_objfile = module_sp ? module_sp->GetObjectFile() : nullptr;

  // Built on demand to recover a mangled name from a declaration-only DIE.
  std::optional<llvm::DenseMap<ConstString, uint32_t>> demangled_index;

  // The object file already has data symbols for exported variables. A
  // variable that DWARF describes too must not get a second symbol.
  llvm::DenseSet<std::pair<ConstString, addr_t>> existing_data_symbols;
  for (size_t i = 0, n = symtab.GetNumSymbols(); i < n; ++i) {
    Symbol *symbol = symtab.SymbolAtIndex(i);
    if (!symbol || symbol->GetType() != eSymbolTypeData ||
        !symbol->ValueIsAddress())
      continue;
    existing_data_symbols.insert(
        {symbol->GetMangled().GetName(Mangled::ePreferMangled),
         symbol->GetAddressRef().GetFileAddress()});
  }

  std::vector<Symbol> data_symbols;
  bool updated_symbols = false;
  DWARFDebugInfo &debug_info = DebugInfo();
  const size_t num_units = debug_info.GetNumUnits();
  for (size_t i = 0; i < num_units; ++i) {
    DWARFUnit *unit = debug_info.GetUnitAtIndex(i);
    if (!unit)
      continue;

    for (const DWARFDebugInfoEntry &entry : unit->dies()) {
      const dw_tag_t tag = entry.Tag();
      if (tag != DW_TAG_subprogram && tag != DW_TAG_variable)
        continue;

      DWARFDIE die(unit, &entry);

      if (tag == DW_TAG_subprogram) {
        // Only a mangled (linkage) name is worth putting onto a code symbol.
        // The source name is already carried by the Wasm name section.
        const char *mangled =
            die.GetMangledName(/*substitute_name_allowed=*/false);
        if (!mangled)
          continue;

        // A defining DIE names its symbol by address. A function defined in a
        // translation unit compiled without debug info has only a declaration
        // DIE with no address, so match its symbol by the demangled name that
        // the Wasm name section carries.
        const addr_t file_addr =
            die.GetAttributeValueAsAddress(DW_AT_low_pc, LLDB_INVALID_ADDRESS);
        Symbol *symbol = nullptr;
        if (file_addr != LLDB_INVALID_ADDRESS) {
          symbol = symtab.FindSymbolAtFileAddress(file_addr);
        } else if (ConstString demangled =
                       Mangled(ConstString(mangled)).GetDemangledName()) {
          if (!demangled_index)
            demangled_index = BuildDemangledCodeSymbolIndex(symtab);
          auto it = demangled_index->find(demangled);
          if (it != demangled_index->end())
            symbol = symtab.SymbolAtIndex(it->second);
        }
        if (symbol && !symbol->GetMangled().GetMangledName()) {
          symbol->GetMangled().SetMangledName(ConstString(mangled));
          updated_symbols = true;
        }
        continue;
      }

      // A global variable has no symbol at all. Use its linkage name, or the
      // source name when there is none (plain C globals have only a
      // DW_AT_name).
      const char *name = die.GetMangledName(/*substitute_name_allowed=*/true);
      if (!name)
        continue;

      // A global's location is a plain DW_OP_addr.
      if (!module_objfile)
        continue;
      DWARFAttributes attributes = die.GetAttributes();
      DWARFFormValue location;
      bool has_location = false;
      for (size_t attr_idx = 0; attr_idx < attributes.Size(); ++attr_idx) {
        if (attributes.AttributeAtIndex(attr_idx) == DW_AT_location) {
          has_location = attributes.ExtractFormValueAtIndex(attr_idx, location);
          break;
        }
      }
      if (!has_location || !DWARFFormValue::IsBlockForm(location.Form()))
        continue;

      const DWARFDataExtractor &data = die.GetData();
      DWARFExpression expr(
          DataExtractor(data, location.BlockData() - data.GetDataStart(),
                        location.Unsigned()));
      llvm::Expected<addr_t> file_addr = expr.GetLocation_DW_OP_addr(unit);
      if (!file_addr) {
        llvm::consumeError(file_addr.takeError());
        continue;
      }

      // The operand is a data address. Resolve it through the object file,
      // because the code section's file address range can overlap data.
      // Skip the variable if no data section contains the address.
      Address addr;
      if (!module_objfile->ResolveDataFileAddress(*file_addr, addr))
        continue;
      if (existing_data_symbols.contains({ConstString(name), *file_addr}))
        continue;

      // Leave the size unset for Symtab to compute from the gap to the next
      // symbol.
      data_symbols.push_back(Symbol(
          /*symID=*/0, Mangled(ConstString(name)), eSymbolTypeData,
          /*external=*/true, /*is_debug=*/false, /*is_trampoline=*/false,
          /*is_artificial=*/false, AddressRange(addr, 0),
          /*size_is_valid=*/false, /*contains_linker_annotations=*/false,
          /*flags=*/0));
    }
  }

  // Added after the loop: FindSymbolAtFileAddress above sizes the symbols
  // without a size from the gap to the next symbol, and Symtab keeps those
  // sizes.
  for (const Symbol &symbol : data_symbols)
    symtab.AddSymbol(symbol);

  return changed || updated_symbols || !data_symbols.empty();
}

lldb::offset_t
SymbolFileWasm::GetVendorDWARFOpcodeSize(const DataExtractor &data,
                                         const lldb::offset_t data_offset,
                                         const uint8_t op) const {
  if (op != llvm::dwarf::DW_OP_WASM_location)
    return LLDB_INVALID_OFFSET;

  lldb::offset_t offset = data_offset;
  const uint8_t wasm_op = data.GetU8(&offset);
  switch (wasm_op) {
  case 0: // LOCAL
  case 1: // GLOBAL_FIXED
  case 2: // OPERAND_STACK
    data.GetULEB128(&offset);
    break;
  case 3: // GLOBAL_RELOC
    data.GetU32(&offset);
    break;
  default:
    return LLDB_INVALID_OFFSET;
  }

  return offset - data_offset;
}

bool SymbolFileWasm::ParseVendorDWARFOpcode(uint8_t op,
                                            const llvm::DataExtractor &opcodes,
                                            lldb::offset_t &offset,
                                            RegisterContext *reg_ctx,
                                            lldb::RegisterKind reg_kind,
                                            std::vector<Value> &stack) const {
  if (op != llvm::dwarf::DW_OP_WASM_location)
    return false;

  uint32_t index = 0;
  uint8_t tag = eWasmTagNotAWasmLocation;

  /// |DWARF Location Index | WebAssembly Construct |
  /// |---------------------|-----------------------|
  /// |0                    | Local                 |
  /// |1 or 3               | Global                |
  /// |2                    | Operand Stack         |
  const uint8_t wasm_op = opcodes.getU8(&offset);
  switch (wasm_op) {
  case 0: // LOCAL
    index = opcodes.getULEB128(&offset);
    tag = eWasmTagLocal;
    break;
  case 1: // GLOBAL_FIXED
    index = opcodes.getULEB128(&offset);
    tag = eWasmTagGlobal;
    break;
  case 2: // OPERAND_STACK
    index = opcodes.getULEB128(&offset);
    tag = eWasmTagOperandStack;
    break;
  case 3: // GLOBAL_RELOC
    index = opcodes.getU32(&offset);
    tag = eWasmTagGlobal;
    break;
  default:
    return false;
  }

  const uint32_t reg_num = GetWasmRegister(tag, index);

  Value tmp;
  llvm::Error error = DWARFExpression::ReadRegisterValueAsScalar(
      reg_ctx, reg_kind, reg_num, tmp);
  if (error) {
    LLDB_LOG_ERROR(GetLog(DWARFLog::DebugInfo), std::move(error), "{0}");
    return false;
  }

  stack.push_back(tmp);
  return true;
}
