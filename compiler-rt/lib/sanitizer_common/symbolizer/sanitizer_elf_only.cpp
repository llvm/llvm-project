//===-- sanitizer_elf_only.cpp ----------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The internal symbolizer needs only ELF and DWARF, and does not dump or verify
// them. These functions override the ones from LLVM libraries, so unused code
// is not linked.
//
//===----------------------------------------------------------------------===//

#include "llvm/BinaryFormat/Magic.h"
#include "llvm/DebugInfo/DWARF/DWARFContext.h"
#include "llvm/DebugInfo/GSYM/GsymReader.h"
#include "llvm/DebugInfo/PDB/IPDBSession.h"
#include "llvm/DebugInfo/PDB/PDB.h"
#include "llvm/Demangle/Demangle.h"
#include "llvm/Object/Binary.h"
#include "llvm/Object/Error.h"
#include "llvm/Object/MachOUniversal.h"
#include "llvm/Object/ObjectFile.h"

using namespace llvm;
using namespace llvm::object;

static Error UnsupportedFormat() {
  return errorCodeToError(object_error::invalid_file_type);
}

Expected<std::unique_ptr<ObjectFile>> ObjectFile::createObjectFile(
    MemoryBufferRef Object, file_magic Type, bool InitContent) {
  if (Type == file_magic::unknown)
    Type = identify_magic(Object.getBuffer());

  switch (Type) {
    case file_magic::elf:
    case file_magic::elf_relocatable:
    case file_magic::elf_executable:
    case file_magic::elf_shared_object:
    case file_magic::elf_core:
      return createELFObjectFile(Object, InitContent);
    default:
      return UnsupportedFormat();
  }
}

Expected<std::unique_ptr<Binary>> object::createBinary(MemoryBufferRef Buffer,
                                                       LLVMContext* Context,
                                                       bool InitContent) {
  return ObjectFile::createObjectFile(Buffer, file_magic::unknown, InitContent);
}

template <typename T, typename CreateFn>
static Expected<OwningBinary<T>> CreateFromFile(StringRef Path,
                                                CreateFn Create) {
  ErrorOr<std::unique_ptr<MemoryBuffer>> Buffer = MemoryBuffer::getFile(
      Path, /*IsText=*/false, /*RequiresNullTerminator=*/false);
  if (std::error_code EC = Buffer.getError())
    return errorCodeToError(EC);

  Expected<std::unique_ptr<T>> Bin = Create((*Buffer)->getMemBufferRef());
  if (!Bin)
    return Bin.takeError();

  return OwningBinary<T>(std::move(*Bin), std::move(*Buffer));
}

// Without these two the linker takes ObjectFactory.cpp with all formats.
Expected<OwningBinary<ObjectFile>> ObjectFile::createObjectFile(
    StringRef ObjectPath) {
  return CreateFromFile<ObjectFile>(ObjectPath, [](MemoryBufferRef Buffer) {
    return createObjectFile(Buffer);
  });
}

Expected<OwningBinary<Binary>> object::createBinary(StringRef Path,
                                                    LLVMContext* Context,
                                                    bool InitContent) {
  return CreateFromFile<Binary>(Path, [&](MemoryBufferRef Buffer) {
    return createBinary(Buffer, Context, InitContent);
  });
}

Expected<std::unique_ptr<MachOObjectFile>>
MachOUniversalBinary::getMachOObjectForArch(StringRef ArchName) const {
  return UnsupportedFormat();
}

Expected<std::unique_ptr<gsym::GsymReader>> gsym::GsymReader::openFile(
    StringRef Path) {
  return UnsupportedFormat();
}

Error pdb::loadDataForPDB(PDB_ReaderType Type, StringRef Path,
                          std::unique_ptr<IPDBSession>& Session) {
  return UnsupportedFormat();
}

Error pdb::loadDataForEXE(PDB_ReaderType Type, StringRef Path,
                          std::unique_ptr<IPDBSession>& Session) {
  return UnsupportedFormat();
}

void DWARFContext::dump(
    raw_ostream& OS, DIDumpOptions DumpOpts,
    std::array<std::optional<uint64_t>, DIDT_ID_Count> DumpOffsets) {}

bool DWARFContext::verify(raw_ostream& OS, DIDumpOptions DumpOpts) {
  return true;
}

char* llvm::microsoftDemangle(std::string_view mangled_name, size_t* n_read,
                              int* status, MSDemangleFlags Flags) {
  if (status)
    *status = demangle_invalid_mangled_name;
  return nullptr;
}
