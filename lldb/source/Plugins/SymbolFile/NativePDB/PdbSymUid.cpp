//===-- PdbSymUid.cpp -----------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "PdbSymUid.h"
#include "llvm/Support/NativeFormatting.h"

using namespace lldb_private;
using namespace lldb_private::npdb;
using namespace llvm::codeview;

// The low 4 bits hold the kind, the rest depends on the kind.
static uint64_t MakeRepr(PdbSymUidKind kind, uint64_t data) {
  return static_cast<uint64_t>(kind) | data << 4;
}

PdbSymUid::PdbSymUid(const PdbCompilandId &cid)
    : m_repr(MakeRepr(PdbSymUidKind::Compiland, cid.modi)) {}

PdbSymUid::PdbSymUid(const PdbCompilandSymId &csid)
    : m_repr(MakeRepr(PdbSymUidKind::CompilandSym,
                      csid.modi | uint64_t(csid.offset) << 16)) {}

PdbSymUid::PdbSymUid(const PdbGlobalSymId &gsid)
    : m_repr(MakeRepr(PdbSymUidKind::GlobalSym,
                      gsid.offset | uint64_t(gsid.is_public) << 32)) {}

PdbSymUid::PdbSymUid(const PdbTypeSymId &tsid)
    : m_repr(MakeRepr(PdbSymUidKind::Type,
                      tsid.index.getIndex() | uint64_t(tsid.is_ipi) << 32)) {}

PdbSymUid::PdbSymUid(const PdbFieldListMemberId &flmid)
    : m_repr(MakeRepr(PdbSymUidKind::FieldListMember,
                      flmid.index.getIndex() | uint64_t(flmid.offset) << 32)) {}

PdbSymUidKind PdbSymUid::kind() const {
  return static_cast<PdbSymUidKind>(m_repr & 0xf);
}

PdbCompilandId PdbSymUid::asCompiland() const {
  assert(kind() == PdbSymUidKind::Compiland);
  PdbCompilandId result;
  result.modi = static_cast<uint16_t>(m_repr >> 4);
  return result;
}

PdbCompilandSymId PdbSymUid::asCompilandSym() const {
  assert(kind() == PdbSymUidKind::CompilandSym);
  PdbCompilandSymId result;
  result.modi = static_cast<uint16_t>(m_repr >> 4);
  result.offset = static_cast<uint32_t>(m_repr >> 20);
  return result;
}

PdbGlobalSymId PdbSymUid::asGlobalSym() const {
  assert(kind() == PdbSymUidKind::GlobalSym ||
         kind() == PdbSymUidKind::PublicSym);
  PdbGlobalSymId result;
  result.offset = static_cast<uint32_t>(m_repr >> 4);
  result.is_public = (m_repr >> 36) & 1;
  return result;
}

PdbTypeSymId PdbSymUid::asTypeSym() const {
  assert(kind() == PdbSymUidKind::Type);
  PdbTypeSymId result;
  result.index.setIndex(static_cast<uint32_t>(m_repr >> 4));
  result.is_ipi = (m_repr >> 36) & 1;
  return result;
}

PdbFieldListMemberId PdbSymUid::asFieldListMember() const {
  assert(kind() == PdbSymUidKind::FieldListMember);
  PdbFieldListMemberId result;
  result.index.setIndex(static_cast<uint32_t>(m_repr >> 4));
  result.offset = static_cast<uint16_t>(m_repr >> 36);
  return result;
}

void llvm::format_provider<lldb_private::npdb::PdbCompilandSymId>::format(
    const lldb_private::npdb::PdbCompilandSymId &V, raw_ostream &Stream,
    StringRef Style) {
  Stream << "Sym(modi=" << V.modi << ", offset=" << V.offset << ')';
}

void llvm::format_provider<lldb_private::npdb::PdbGlobalSymId>::format(
    const lldb_private::npdb::PdbGlobalSymId &V, raw_ostream &Stream,
    StringRef Style) {
  Stream << "GlobalSym(";
  if (V.is_public)
    Stream << "public, ";
  Stream << V.offset << ')';
}

void llvm::format_provider<lldb_private::npdb::PdbTypeSymId>::format(
    const lldb_private::npdb::PdbTypeSymId &V, raw_ostream &Stream,
    StringRef Style) {
  Stream << "TypeSym(";
  if (V.is_ipi)
    Stream << "IPI, ";
  else
    Stream << "TPI, ";

  write_hex(Stream, V.index.getIndex(), HexPrintStyle::PrefixLower);
  Stream << ')';
}
