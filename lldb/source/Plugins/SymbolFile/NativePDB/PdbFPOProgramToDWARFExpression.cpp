//===-- PdbFPOProgramToDWARFExpression.cpp --------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "PdbFPOProgramToDWARFExpression.h"
#include "CodeViewRegisterMapping.h"

#include "lldb/Symbol/PostfixExpression.h"
#include "lldb/Utility/Stream.h"
#include "llvm/ADT/DenseMap.h"

#include "llvm/ADT/Enum.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/DebugInfo/CodeView/CodeView.h"
#include "llvm/DebugInfo/CodeView/EnumTables.h"

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::postfix;

// Resolves a register name from a frame-data (FPO) program to its raw
// number under register_kind, via CodeViewRegisterMapping.h's
// GetRegisterNumber() (see its doc comment for why DWARF-kind numbers are
// preferred, and why this never falls back register-by-register: like a
// composite DWARFLocationExpression, a whole frame-data program's embedded
// numbers have to share one RegisterKind at evaluation time, so
// TranslateFPOProgramToDWARFExpression() below decides the kind for the
// whole program, not this function).
static uint32_t ResolveRegisterNum(llvm::StringRef reg_name,
                                   llvm::Triple::ArchType arch_type,
                                   RegisterKind register_kind) {
  // lookup register name to get its codeview register id
  llvm::codeview::CPUType cpu_type;
  switch (arch_type) {
    case llvm::Triple::ArchType::aarch64:
      cpu_type = llvm::codeview::CPUType::ARM64;
      break;

    default:
      cpu_type = llvm::codeview::CPUType::X64;
      break;
  }

  llvm::EnumStrings<uint16_t> register_names =
      llvm::codeview::getRegisterNames(cpu_type);
  auto it =
      llvm::find_if(register_names, [&reg_name](const auto &register_entry) {
        return reg_name.compare_insensitive(register_entry.name()) == 0;
      });

  if (it == register_names.end())
    return LLDB_INVALID_REGNUM;

  auto reg_id = static_cast<llvm::codeview::RegisterId>(it->value());
  return npdb::GetRegisterNumber(arch_type, reg_id, register_kind);
}

static Node *ResolveFPOProgram(llvm::StringRef program,
                               llvm::StringRef register_name,
                               llvm::Triple::ArchType arch_type,
                               RegisterKind register_kind,
                               llvm::BumpPtrAllocator &alloc) {
  std::vector<std::pair<llvm::StringRef, Node *>> parsed =
      postfix::ParseFPOProgram(program, alloc);

  for (auto it = parsed.begin(), end = parsed.end(); it != end; ++it) {
    // Emplace valid dependent subtrees to make target assignment independent
    // from predecessors. Resolve all other SymbolNodes as registers.
    bool success =
        ResolveSymbols(it->second, [&](SymbolNode &symbol) -> Node * {
          for (const auto &pair : llvm::make_range(parsed.begin(), it)) {
            if (pair.first == symbol.GetName())
              return pair.second;
          }

          uint32_t reg_num = ResolveRegisterNum(symbol.GetName().drop_front(1),
                                                arch_type, register_kind);

          if (reg_num == LLDB_INVALID_REGNUM)
            return nullptr;

          return MakeNode<RegisterNode>(alloc, reg_num);
        });
    if (!success)
      return nullptr;

    if (it->first == register_name) {
      // found target assignment program - no need to parse further
      return it->second;
    }
  }

  return nullptr;
}

bool lldb_private::npdb::TranslateFPOProgramToDWARFExpression(
    llvm::StringRef program, llvm::StringRef register_name,
    llvm::Triple::ArchType arch_type, Stream &stream,
    RegisterKind &register_kind) {
  llvm::BumpPtrAllocator node_alloc;

  // Prefer DWARF-kind register numbers; fall back to LLDB-kind ones for the
  // whole program if DWARF resolution fails for even one register it uses
  // (e.g. GetDWARFRegisterNumber() has no table at all for this
  // architecture, such as aarch64 today). The two are never mixed within
  // one program. This also catches programs invalid for an unrelated
  // reason (bad syntax, an unresolvable register name): the retry fails the
  // same way, at the same cost as parsing such a program once already did.
  register_kind = eRegisterKindDWARF;
  Node *target_program = ResolveFPOProgram(program, register_name, arch_type,
                                           register_kind, node_alloc);
  if (target_program == nullptr) {
    // Discard the first attempt's nodes before reusing the allocator: they
    // were in the DWARF-kind tree, nothing references them any more, and a
    // long program would otherwise hold both attempts' nodes live at once.
    node_alloc.Reset();
    register_kind = eRegisterKindLLDB;
    target_program = ResolveFPOProgram(program, register_name, arch_type,
                                       register_kind, node_alloc);
  }
  if (target_program == nullptr) {
    return false;
  }

  ToDWARF(*target_program, stream);
  return true;
}
