//===-- ResourceScriptCppFilter.h ------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===---------------------------------------------------------------------===//
//
// This filters the input to llvm-rc for preprocessor markers, removing
// preprocessing directives that a preprocessor can output or leave behind.
//
// It also filters out any contribution from files named *.h or *.c, based
// on preprocessor line markers. When preprocessing RC files, the included
// headers can leave behind C declarations, that RC doesn't understand.
// Rc.exe simply discards anything that comes from files named *.h or *.h.
//
// While dropping those directives, the filter interprets the sole pragma
// that rc.exe implements, `#pragma code_page`, recording the code page that
// is in effect at each offset of its output. See CodePageTable below.
//
// https://msdn.microsoft.com/en-us/library/windows/desktop/aa381033(v=vs.85).aspx
// https://learn.microsoft.com/en-us/windows/win32/menurc/pragma-directives
//
//===---------------------------------------------------------------------===//

#ifndef LLVM_TOOLS_LLVMRC_RESOURCESCRIPTCPPFILTER_H
#define LLVM_TOOLS_LLVMRC_RESOURCESCRIPTCPPFILTER_H

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <cassert>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace llvm {
namespace rc {

// Records the code page that `#pragma code_page` puts in effect at each byte
// offset of a filtered resource script.
//
// rc.exe applies this pragma from its point of declaration onwards rather than
// to the script as a whole, so one script can mix encodings - even within a
// single resource. llvm-rc keeps resource strings as StringRefs into the
// filtered script and decodes them only when writing the .res file, so instead
// of tagging every string with a code page, the code page for a string is
// recovered from where that string sits in the script.
class CodePageTable {
public:
  // Records that CodePage takes effect at Offset. Offsets must be added in
  // increasing order.
  void add(size_t Offset, int CodePage) {
    assert((Transitions.empty() || Transitions.back().first <= Offset) &&
           "Code page transitions must be added in increasing offset order");
    // Consecutive directives are all stripped from the output, so several of
    // them can land on one offset. The last one is the one in effect.
    if (!Transitions.empty() && Transitions.back().first == Offset)
      Transitions.back().second = CodePage;
    else
      Transitions.emplace_back(Offset, CodePage);
  }

  // Returns the code page in effect at Offset, or Default if no pragma
  // preceded it.
  int lookup(size_t Offset, int Default) const;

  bool empty() const { return Transitions.empty(); }

private:
  // (offset, code page) pairs, ordered by increasing offset.
  std::vector<std::pair<size_t, int>> Transitions;
};

// Strips preprocessor artifacts from Input, collecting the code pages that its
// `#pragma code_page` directives declare into CodePages.
//
// DefaultCodePage is the code page in effect before any pragma is seen; it is
// also the one that `#pragma code_page(DEFAULT)` restores.
Expected<std::string> filterCppOutput(StringRef Input, int DefaultCodePage,
                                      CodePageTable &CodePages);

} // namespace rc
} // namespace llvm

#endif
