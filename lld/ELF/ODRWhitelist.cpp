//===- ODRWhitelist.cpp ---------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ODRWhitelist.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Path.h"

using namespace llvm;
using namespace lld::elf;

Error lld::elf::parseOdrWhitelist(MemoryBufferRef buffer,
                                  StringSet<> &whitelist) {
  StringRef data = buffer.getBuffer();
  data.consume_front("\xef\xbb\xbf");
  data = data.trim();
  bool isJson = sys::path::extension(buffer.getBufferIdentifier())
                    .equals_insensitive(".json") ||
                (!data.empty() && (data.front() == '{' || data.front() == '['));
  if (!isJson) {
    SmallVector<StringRef, 0> lines;
    data.split(lines, '\n');
    for (StringRef line : lines) {
      line = line.split('#').first.trim();
      if (!line.empty())
        whitelist.insert(line);
    }
    return Error::success();
  }

  auto report = json::parse(data);
  if (!report)
    return report.takeError();
  auto *object = report->getAsObject();
  auto *violations = object ? object->getArray("violations") : nullptr;
  if (!violations)
    return createStringError(
        inconvertibleErrorCode(),
        "expected a JSON object with a 'violations' array");

  // Validate the entire report before importing any symbols.
  StringSet<> symbols;
  for (size_t i = 0; i != violations->size(); ++i) {
    auto *violation = (*violations)[i].getAsObject();
    if (!violation)
      return createStringError(inconvertibleErrorCode(),
                               "violations[%zu] must be an object", i);
    auto symbol = violation->getString("mangled");
    if (!symbol || symbol->empty())
      symbol = violation->getString("symbol");
    if (!symbol || symbol->trim().empty())
      return createStringError(inconvertibleErrorCode(),
                               "violations[%zu] must contain a non-empty "
                               "'mangled' or 'symbol' string",
                               i);
    symbols.insert(*symbol);
  }
  for (const auto &symbol : symbols)
    whitelist.insert(symbol.getKey());
  return Error::success();
}
