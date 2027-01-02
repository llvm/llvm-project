//===- Archive.cpp --------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Archive.h"
#include "llvm/ObjCopy/CommonConfig.h"
#include "llvm/ObjCopy/MultiFormatConfig.h"
#include "llvm/ObjCopy/ObjCopy.h"
#include "llvm/Object/Error.h"
#include "llvm/Support/FileOutputBuffer.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/SmallVectorMemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;
using namespace llvm::objcopy;
using namespace llvm::object;

Expected<std::vector<NewArchiveMember>>
objcopy::createNewArchiveMembers(const MultiFormatConfig &Config,
                                 const Archive &Ar) {
  std::vector<NewArchiveMember> NewArchiveMembers;
  Error Err = Error::success();
  for (const Archive::Child &Child : Ar.children(Err)) {
    Expected<StringRef> ChildNameOrErr = Child.getName();
    if (!ChildNameOrErr)
      return createFileError(Ar.getFileName(), ChildNameOrErr.takeError());

    auto MemberName = [&](StringRef Prefix) {
      return (Twine(Prefix) + "(" + *ChildNameOrErr + ")").str();
    };

    Expected<std::unique_ptr<Binary>> ChildOrErr = Child.getAsBinary();
    if (!ChildOrErr)
      return createFileError(MemberName(Ar.getFileName()),
                             ChildOrErr.takeError());

    const CommonConfig &CC = Config.getCommonConfig();
    if (CC.Verbose) {
      StringRef FormatName = getObjectFormatName(*ChildOrErr->get());
      printCopyMessage(MemberName(Ar.getFileName()), FormatName,
                       MemberName(CC.OutputFilename), FormatName);
    }

    SmallVector<char, 0> Buffer;
    raw_svector_ostream MemStream(Buffer);

    if (Error E = executeObjcopyOnBinary(Config, *ChildOrErr->get(), MemStream))
      return std::move(E);

    Expected<NewArchiveMember> Member = NewArchiveMember::getOldMember(
        Child, Config.getCommonConfig().DeterministicArchives);
    if (!Member)
      return createFileError(Ar.getFileName(), Member.takeError());

    Member->Buf = std::make_unique<SmallVectorMemoryBuffer>(
        std::move(Buffer), ChildNameOrErr.get());
    Member->MemberName = Member->Buf->getBufferIdentifier();
    NewArchiveMembers.push_back(std::move(*Member));
  }
  if (Err)
    return createFileError(Config.getCommonConfig().InputFilename,
                           std::move(Err));
  return std::move(NewArchiveMembers);
}

#ifndef _WIN32
// Archive headers can contain normalized or stale modes. Use the external
// file's ordinary permission bits, and never copy set-ID or sticky bits.
static Error writeRegularThinMember(const Archive::Child &Child,
                                    const NewArchiveMember &Member,
                                    const sys::fs::file_status &Dest) {
  namespace fs = sys::fs;
  Expected<std::string> Source = Child.getFullName();
  if (!Source)
    return Source.takeError();

  fs::file_status Input;
  if (auto EC = fs::status(*Source, Input))
    return createFileError(*Source, EC);
  StringRef Out = Member.MemberName;
  fs::perms Mode = Input.permissions() & fs::all_all;
  // In-place rewrites retain the existing mode even under a stricter umask.
  if (!fs::is_regular_file(Dest) || !fs::equivalent(Input, Dest))
    Mode = static_cast<fs::perms>(Mode & ~fs::getUmask());

  // Set the final mode on the open descriptor before publishing the file.
  // Do not require reopening the result for writing.
  auto Temp = fs::TempFile::create(Out + ".tmp%%%%%%%",
                                   fs::owner_read | fs::owner_write);
  if (!Temp)
    return createFileError(Out, Temp.takeError());
  std::error_code EC;
  {
    raw_fd_ostream OS(Temp->FD, /*shouldClose=*/false);
    OS << Member.Buf->getBuffer();
    OS.flush();
    EC = OS.error();
    OS.clear_error();
  }
  if (!EC)
    EC = fs::setPermissions(Temp->FD, Mode);
  if (EC)
    return joinErrors(createFileError(Out, EC), Temp->discard());
  return Temp->keep(Out);
}
#endif

static Error writeThinMember(const Archive::Child &Child,
                             const NewArchiveMember &Member) {
#ifndef _WIN32
  // Leave stdout and special files to FileOutputBuffer. In particular, never
  // replace a device with a regular file or change its permissions.
  if (Member.MemberName != "-") {
    sys::fs::file_status Dest;
    std::error_code EC = sys::fs::status(Member.MemberName, Dest);
    if (EC && EC != std::errc::no_such_file_or_directory)
      return createFileError(Member.MemberName, EC);
    if (EC || sys::fs::is_regular_file(Dest))
      return writeRegularThinMember(Child, Member, Dest);
  }
#endif
  Expected<std::unique_ptr<FileOutputBuffer>> FB =
      FileOutputBuffer::create(Member.MemberName, Member.Buf->getBufferSize(),
                               FileOutputBuffer::F_executable);
  if (!FB)
    return FB.takeError();
  std::copy(Member.Buf->getBufferStart(), Member.Buf->getBufferEnd(),
            (*FB)->getBufferStart());
  return (*FB)->commit();
}

// For regular archives this function simply calls llvm::writeArchive,
// For thin archives it writes the archive file itself as well as its members.
static Error deepWriteArchive(StringRef ArcName,
                              ArrayRef<NewArchiveMember> NewMembers,
                              SymtabWritingMode WriteSymtab,
                              const object::Archive &Ar, bool Deterministic) {
  object::Archive::Kind Kind = Ar.kind();
  bool Thin = Ar.isThin();
  if (Kind == object::Archive::K_BSD && !NewMembers.empty() &&
      NewMembers.front().detectKindFromObject() == object::Archive::K_DARWIN)
    Kind = object::Archive::K_DARWIN;

  if (Error E = writeArchive(ArcName, NewMembers, WriteSymtab, Kind,
                             Deterministic, Thin))
    return createFileError(ArcName, std::move(E));

  if (!Thin)
    return Error::success();

  Error Err = Error::success();
  for (const Archive::Child &Child : Ar.children(Err))
    if (Error E = writeThinMember(Child, NewMembers.consume_front()))
      return E;
  return Err;
}

Error objcopy::executeObjcopyOnArchive(const MultiFormatConfig &Config,
                                       const object::Archive &Ar) {
  Expected<std::vector<NewArchiveMember>> NewArchiveMembersOrErr =
      createNewArchiveMembers(Config, Ar);
  if (!NewArchiveMembersOrErr)
    return NewArchiveMembersOrErr.takeError();
  const CommonConfig &CommonConfig = Config.getCommonConfig();
  return deepWriteArchive(CommonConfig.OutputFilename, *NewArchiveMembersOrErr,
                          Ar.hasSymbolTable() ? SymtabWritingMode::NormalSymtab
                                              : SymtabWritingMode::NoSymtab,
                          Ar, CommonConfig.DeterministicArchives);
}
