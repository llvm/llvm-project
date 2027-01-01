//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares internal helpers shared between VirtualFileSystem.cpp and
// RedirectingFileSystem.cpp.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_SUPPORT_VFSINTERNAL_H
#define LLVM_LIB_SUPPORT_VFSINTERNAL_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/IntrusiveRefCntPtr.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/VirtualFileSystem.h"
#include <string>
#include <system_error>

namespace llvm::vfs::detail {

/// Combines and deduplicates directory entries across multiple file systems.
class CombiningDirIterImpl : public DirIterImpl {
  using FileSystemPtr = IntrusiveRefCntPtr<FileSystem>;

  /// Iterators to combine, processed in reverse order.
  SmallVector<directory_iterator, 8> IterList;
  /// The iterator currently being traversed.
  directory_iterator CurrentDirIter;
  /// The set of names already returned as entries.
  StringSet<> SeenNames;

  /// Sets \c CurrentDirIter to the next iterator in the list, or leaves it as
  /// is (at its end position) if we've already gone through them all.
  std::error_code incrementIter(bool IsFirstTime);
  std::error_code incrementDirIter(bool IsFirstTime);
  std::error_code incrementImpl(bool IsFirstTime);

public:
  CombiningDirIterImpl(ArrayRef<FileSystemPtr> FileSystems, std::string Dir,
                       std::error_code &EC);
  CombiningDirIterImpl(ArrayRef<directory_iterator> DirIters,
                       std::error_code &EC);

  std::error_code increment() override;
};

} // namespace llvm::vfs::detail

#endif // LLVM_LIB_SUPPORT_VFSINTERNAL_H
