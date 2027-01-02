//===- DirectoryListingCache.cpp ------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The directory listings that the header search consults. See the header.
//
//===----------------------------------------------------------------------===//

#include "clang/Lex/DirectoryListingCache.h"
#include "clang/Basic/FileManager.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Errc.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/VirtualFileSystem.h"
#include "llvm/Support/raw_ostream.h"
#include <chrono>

using namespace clang;

/// \p Path without the "./" in front of it, so that a directory has one
/// listing whether or not it was reached through the search directory ".".
static StringRef withoutLeadingDot(StringRef Path) {
  while (Path.size() >= 2 && Path[0] == '.' &&
         llvm::sys::path::is_separator(Path[1])) {
    Path = Path.drop_front(2);
    while (!Path.empty() && llvm::sys::path::is_separator(Path[0]))
      Path = Path.drop_front();
  }
  return Path;
}

/// Whether a listing can tell that \p Name is not in a directory. The file
/// system has names that reach a file under another name, or something that
/// is not in any directory: a listing only speaks for the plain ones.
static bool isPlainName(StringRef Name) {
  if (Name.empty() || Name.back() == '.')
    return false;
  for (char C : Name)
    if (!llvm::isAlnum(C) && C != '_' && C != '.' && C != '-' && C != '+')
      return false;
  // The device names of Windows exist in every directory, with any extension.
  StringRef Stem = Name.take_until([](char C) { return C == '.'; });
  if (Stem.size() == 3)
    return !llvm::StringSwitch<bool>(Stem.lower())
                .Cases({"con", "prn", "aux", "nul"}, true)
                .Default(false);
  if (Stem.size() == 4 && llvm::isDigit(Stem[3]))
    return !Stem.take_front(3).equals_insensitive("com") &&
           !Stem.take_front(3).equals_insensitive("lpt");
  return true;
}

/// Whether a listing made earlier tells that \p Dir does not exist: the
/// nearest directory above it that has a listing does not have the next name
/// on the way down. Nothing is listed to find out.
///
/// Every name on the way has to be a plain one. This leaves out "..": where
/// the file system drops "a/.." from a path without looking at "a", the path
/// exists whether or not "a" does.
bool DirectoryListingCache::isBelowMissingName(StringRef Dir) const {
  for (StringRef Below = Dir;;) {
    StringRef Above = llvm::sys::path::parent_path(Below);
    StringRef Name = llvm::sys::path::filename(Below);
    if (Above.size() >= Below.size() || !isPlainName(Name) ||
        (Above.empty() && llvm::sys::path::has_root_path(Below)))
      return false;
    auto It = Listings.find(Above);
    if (It != Listings.end())
      return It->second.State == PR_Present &&
             !It->second.Names.contains(Name.lower());
    Below = Above;
  }
}

DirectoryListingCache::Listing &
DirectoryListingCache::getListing(StringRef Dir) {
  auto [It, Inserted] = Listings.try_emplace(Dir);
  Listing &L = It->second;
  if (!Inserted)
    return L;
  // An empty listing: every plain name is known not to be in it.
  if (isBelowMissingName(Dir)) {
    ++NumMissingDirectories;
    return L;
  }

  auto Start = std::chrono::steady_clock::now();
  // The file manager resolves a relative path against its working directory.
  SmallString<256> Path(Dir.empty() ? StringRef(".") : Dir);
  FileMgr.FixupRelativePath(Path);
  std::error_code EC;
  bool NonASCII = false;
  llvm::vfs::directory_iterator I = FileMgr.getVirtualFileSystem().dir_begin(
                                    Path, EC),
                                E;
  // Nothing is in a directory that does not exist, or that is a file.
  bool Missing = EC == llvm::errc::no_such_file_or_directory ||
                 EC == llvm::errc::not_a_directory;
  for (; !EC && I != E && !NonASCII; I.increment(EC)) {
    StringRef Name = llvm::sys::path::filename(I->path());
    // How the file system folds the case of other characters is its business.
    if (!llvm::isASCII(Name))
      NonASCII = true;
    else
      L.Names.insert(Name.lower());
  }
  ListingNanoseconds += std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - Start)
                            .count();
  if (Missing) {
    ++NumMissingDirectories;
    ++NumMissingDirectoriesAsked;
    return L;
  }
  if (EC || NonASCII) {
    L.Names.clear();
    L.State = EC ? PR_NotListed : PR_NonASCIIListing;
    return L;
  }
  ++NumDirectoriesListed;
  NumNamesListed += L.Names.size();
  return L;
}

std::optional<DirectoryListingCache::PassReason>
DirectoryListingCache::classify(StringRef Path) {
  StringRef AsAsked = Path;
  Path = withoutLeadingDot(Path);
  StringRef Name = llvm::sys::path::filename(Path);
  // Empty for a name in the working directory.
  StringRef Dir = llvm::sys::path::parent_path(Path);
  const Listing &L = getListing(Dir);
  if (L.State != PR_Present)
    return L.State;
  if (!llvm::isASCII(Name))
    return PR_NonASCIIName;
  if (!isPlainName(Name))
    return PR_OddName;
  // Compared without case: where the file system tells case apart, a name
  // that differs only by case is passed on, and the file system answers.
  if (L.Names.contains(Name.lower()))
    return PR_Present;
  // A virtual file is in no directory.
  if (FileMgr.hasSeenFile(AsAsked))
    return PR_SeenByFileManager;
  ++NumAnswered;
  return std::nullopt;
}

void DirectoryListingCache::printStats(raw_ostream &OS) const {
  static const char *const Reasons[PR_NumReasons] = {
      "for a name outside ASCII",
      "for a name that is not plain",
      "in a directory that could not be listed",
      "in a directory with a name outside ASCII",
      "for a name that is in its directory",
      "for a file that the file manager knows",
  };
  unsigned PassedOn = 0, Missing = 0;
  for (unsigned R = 0; R != PR_NumReasons; ++R) {
    PassedOn += NumPassedOn[R];
    Missing += NumPassedOnMissing[R];
  }
  OS << "\n*** Directory Listing Cache Stats:\n"
     << NumDirectoriesListed << " directories listed\n"
     << NumAnswered << " lookups answered from a listing\n"
     << NumNamesListed << " names listed, in "
     << llvm::format("%.1f", ListingNanoseconds / 1e6) << " ms\n"
     << NumMissingDirectories << " directories known not to exist, "
     << NumMissingDirectoriesAsked << " of them asked for\n"
     << PassedOn << " lookups passed on, " << Missing
     << " of them for something that does not exist:\n";
  for (unsigned R = 0; R != PR_NumReasons; ++R)
    OS << "  " << NumPassedOn[R] << " " << Reasons[R] << ", "
       << NumPassedOnMissing[R] << " that do not exist\n";
}
