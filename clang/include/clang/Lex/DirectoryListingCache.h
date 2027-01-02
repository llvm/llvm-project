//===- DirectoryListingCache.h ----------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// What the directories that the header search looks into contain, so that
// looking for a header in a directory that does not have it costs no system
// call.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_LEX_DIRECTORYLISTINGCACHE_H
#define LLVM_CLANG_LEX_DIRECTORYLISTINGCACHE_H

#include "clang/Basic/LLVM.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include <optional>

namespace clang {

class FileManager;

/// The names in each directory that the header search has looked into.
///
/// The header search of a translation unit looks for every header in every
/// search directory that comes before the one that has it. FileManager
/// remembers each path it has asked for, but those paths are all different:
/// with 224 search directories, one file of an Unreal Engine build finds 2,665
/// headers, and about 232,000 lookups fail.
///
/// A directory is listed the first time a header is looked up in it, through
/// the file system of the file manager. From then on a name that is not in
/// the list is known not to exist, and the file manager is not asked. A name
/// that is in the list always goes to the file manager.
///
/// A directory is listed once: a file that appears in it later is not seen.
/// Only the header search asks, and only where it accepts that a header that
/// was not found stays not found, which is what the file manager does for a
/// path already. What the compiler writes and reads back (module files,
/// precompiled headers) never comes here.
///
/// A directory that cannot be listed because it does not exist has nothing in
/// it. Neither has a directory whose name is not in the listing of the
/// directory above it.
///
/// Only a plain name is answered for: ASCII letters, digits and "_.-+", not
/// ending with a dot, and not a device name of Windows. Any other name may
/// reach a file that the listing shows under another name (a short name, a
/// trailing dot or space, a stream, another case of a letter outside ASCII),
/// so it goes to the file manager, and so does every name of a directory that
/// holds a name outside ASCII. Names are compared without case: where the
/// file system tells case apart, this passes on a few lookups that it could
/// have answered.
///
/// A path that the file manager already knows a file at goes to the file
/// manager: a virtual file, such as the unsaved buffer of an editor, is in no
/// directory.
///
/// A directory is listed as it is spelled, "..", links and all: the file
/// system resolves the spelling of the listing as it would resolve the
/// spelling of the file.
class DirectoryListingCache {
public:
  explicit DirectoryListingCache(FileManager &FileMgr) : FileMgr(FileMgr) {}

  /// Why a lookup has to go to the file manager.
  enum PassReason {
    /// The name has a character outside ASCII.
    PR_NonASCIIName,
    /// The name is not a plain one for another reason.
    PR_OddName,
    /// The directory could not be listed, and not because it does not exist.
    PR_NotListed,
    /// The directory holds a name with a character outside ASCII.
    PR_NonASCIIListing,
    /// The name is in the directory.
    PR_Present,
    /// The file manager knows a file at this path: one that an earlier lookup
    /// found, or a virtual file, which is in no directory.
    PR_SeenByFileManager,
    PR_NumReasons
  };

  /// Returns std::nullopt if no file is at \p Path, and otherwise why the
  /// listings cannot tell.
  std::optional<PassReason> classify(StringRef Path);

  /// Counts a lookup that went to the file manager, which found the file or,
  /// with \p Missing, did not.
  void notePassedOn(PassReason Reason, bool Missing) {
    ++NumPassedOn[Reason];
    if (Missing)
      ++NumPassedOnMissing[Reason];
  }

  unsigned getNumDirectoriesListed() const { return NumDirectoriesListed; }
  unsigned getNumAnswered() const { return NumAnswered; }

  void printStats(raw_ostream &OS) const;

private:
  struct Listing {
    /// PR_Present if the names are known. Otherwise, why lookups in this
    /// directory go to the file manager.
    PassReason State = PR_Present;
    /// The names in the directory, in lower case. None if the directory does
    /// not exist.
    llvm::StringSet<> Names;
  };

  Listing &getListing(StringRef Dir);
  bool isBelowMissingName(StringRef Dir) const;

  FileManager &FileMgr;
  llvm::StringMap<Listing> Listings;
  unsigned NumDirectoriesListed = 0;
  unsigned NumNamesListed = 0;
  unsigned NumMissingDirectories = 0;
  unsigned NumMissingDirectoriesAsked = 0;
  uint64_t ListingNanoseconds = 0;
  unsigned NumAnswered = 0;
  unsigned NumPassedOn[PR_NumReasons] = {};
  unsigned NumPassedOnMissing[PR_NumReasons] = {};
};

} // namespace clang

#endif // LLVM_CLANG_LEX_DIRECTORYLISTINGCACHE_H
