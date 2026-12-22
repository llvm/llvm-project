//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_SUPPORT_LIBRARYOPTIONSCONTEXT_H
#define LLVM_SUPPORT_LIBRARYOPTIONSCONTEXT_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Allocator.h"
#include "llvm/Support/Compiler.h"

namespace llvm {

class Error;

namespace cl {

class LibraryOptions;

// The library options of one compilation context, such as an LLVMContext.
class LLVM_ABI LibraryOptionsContext {
public:
  // Replaces the library options with Other's by replaying its arguments.
  void assign(const LibraryOptionsContext &Other);

  /// Parses the options registered by cl::addLibraryOptions. Args excludes
  /// the program name. Stops at the first error, keeping earlier options.
  /// Does not consult tool options or cl::opt, or print diagnostics.
  ///
  /// After registration, calls on distinct contexts may run concurrently.
  /// As with the generated parsers, custom parsers must support concurrent
  /// const access. Do not concurrently register options, reset the command
  /// line parser, or parse a tool command line.
  Error parse(ArrayRef<const char *> Args);

  // Parses the option of L that Args[0] spells, keeping the other values.
  Error parse(const LibraryOptions &L, ArrayRef<const char *> Args,
              unsigned &Consumed);

  // The arguments assigned so far. Modifying this context may invalidate the
  // view.
  ArrayRef<const char *> args() const { return SavedArgs; }

  // T's values, or T::Default if none of its options is parsed.
  template <typename T> const T &get() const {
    auto It = Values.find(&T::Default);
    return It == Values.end() ? T::Default
                              : *static_cast<const T *>(It->second);
  }

  // C's values of T, or T::Default if C is null.
  template <typename T> static const T &get(const LibraryOptionsContext *C) {
    return C ? C->get<T>() : T::Default;
  }

private:
  DenseMap<const void *, void *> Values;
  SmallVector<const char *, 0> SavedArgs;
  SmallVector<const LibraryOptions *, 0> SavedLibraries;
  BumpPtrAllocator Alloc;
};

} // namespace cl
} // namespace llvm

#endif // LLVM_SUPPORT_LIBRARYOPTIONSCONTEXT_H
