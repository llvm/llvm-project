//===- ODRCheck.cpp -------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ODRCheck.h"
#include "Config.h"
#include "InputFiles.h"
#include "InputSection.h"
#include "SymbolTable.h"
#include "lld/Common/Memory.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/BinaryFormat/ODRHash.h"
#include "llvm/Demangle/Demangle.h"
#include "llvm/Support/Compression.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;
using namespace lld;
using namespace lld::elf;

namespace {
// Rebuild a complete checker table for each mode during -r. Concatenating
// independent grouped tables would make the resulting section undecodable.
class OdrCheckSection final : public SyntheticSection {
  SmallVector<uint8_t, 0> contents;

public:
  OdrCheckSection(Ctx &ctx, unsigned mode, SmallVector<ODRTabEntry, 0> entries)
      : SyntheticSection(
            ctx, ".llvm.odr", ELF::SHT_LLVM_ODRTAB,
            odr::sectionFlags(mode ? odr::HashMode::FullDefinition
                                   : odr::HashMode::TypeLayout),
            compression::zlib::isAvailable()
                ? (ctx.arg.is64 ? 8 : 4)
                : 1) {
    // Synthetic contents include their own compression header. Set this
    // after construction to avoid the base class parsing an input header.
    if (compression::zlib::isAvailable())
      flags |= ELF::SHF_COMPRESSED;
    llvm::sort(entries, [](const auto &lhs, const auto &rhs) {
      return std::tie(lhs.sourceFile, lhs.symName, lhs.line, lhs.odrHash) <
             std::tie(rhs.sourceFile, rhs.symName, rhs.line, rhs.odrHash);
    });
    SmallVector<uint8_t, 0> body;
    auto write32be = [](SmallVectorImpl<uint8_t> &data, uint32_t value) {
      size_t offset = data.size();
      data.resize(offset + 4);
      support::endian::write32be(data.data() + offset, value);
    };
    uint32_t numFiles = 0;
    for (size_t i = 0; i != entries.size(); ++i)
      numFiles += i == 0 || entries[i - 1].sourceFile != entries[i].sourceFile;
    write32be(body, numFiles);
    for (size_t begin = 0, end; begin != entries.size(); begin = end) {
      end = begin + 1;
      while (end != entries.size() &&
             entries[begin].sourceFile == entries[end].sourceFile)
        ++end;
      StringRef file = entries[begin].sourceFile;
      write32be(body, file.size());
      body.append(file.begin(), file.end());
      write32be(body, end - begin);
      for (size_t i = begin; i != end; ++i) {
        const auto &entry = entries[i];
        write32be(body, entry.line);
        write32be(body, entry.odrHash);
        write32be(body, entry.symName.size());
        body.append(entry.symName.begin(), entry.symName.end());
        write32be(body, entry.symbolName.size());
        body.append(entry.symbolName.begin(), entry.symbolName.end());
      }
    }
    if (compression::zlib::isAvailable()) {
      bool is64 = ctx.arg.is64;
      contents.resize(is64 ? 24 : 12, 0);
      support::endian::write32(contents.data(), ELF::ELFCOMPRESS_ZLIB,
                              ctx.arg.endianness);
      if (is64) {
        support::endian::write64(contents.data() + 8, body.size(),
                                ctx.arg.endianness);
        support::endian::write64(contents.data() + 16, 1, ctx.arg.endianness);
      } else {
        support::endian::write32(contents.data() + 4, body.size(),
                                ctx.arg.endianness);
        support::endian::write32(contents.data() + 8, 1, ctx.arg.endianness);
      }
      SmallVector<uint8_t, 0> compressed;
      compression::zlib::compress(body, compressed);
      llvm::append_range(contents, compressed);
    } else
      llvm::append_range(contents, body);
  }

  size_t getSize() const override { return contents.size(); }
  void writeTo(uint8_t *buf) override {
    memcpy(buf, contents.data(), contents.size());
  }
};
} // namespace

void elf::checkOdrViolations(Ctx &ctx) {
  // Serial ObjFile::parse has already populated the comparison map. Only
  // relocatable links retain per-object records to rebuild complete tables.
  if (ctx.arg.relocatable) {
    SmallVector<ODRTabEntry, 0> partialEntries[2];
    for (ELFFileBase *file : ctx.objectFiles) {
      for (ODRTabEntry &entry : file->odrTabEntries)
        partialEntries[entry.mode].push_back(std::move(entry));
      SmallVector<ODRTabEntry, 0>().swap(file->odrTabEntries);
    }
    for (unsigned mode = 0; mode != 2; ++mode)
      if (!partialEntries[mode].empty())
        ctx.inputSections.push_back(
            make<OdrCheckSection>(ctx, mode, std::move(partialEntries[mode])));
  }

  bool hasMember = false, hasFull = false;
  for (const auto &entry : ctx.symtab->odrTab) {
    hasMember |= !entry.second[0].empty();
    hasFull |= !entry.second[1].empty();
  }
  if (hasMember && hasFull)
    Warn(ctx)
        << "mixed ODR checker hash modes: TypeLayout "
           "(-fodr-type-check) and FullDefinition (-fodr-check); definitions "
           "in different modes are not compared, so ODR check coverage "
           "is incomplete; recompile checked inputs with the same ODR "
           "checker option";

  bool reportRequested = !ctx.arg.odrReport.empty();
  std::string odrErrors;
  json::Array violations;
  size_t whitelistedCount = 0;
  for (unsigned mode = 0; mode != 2; ++mode)
    for (const auto &entry : ctx.symtab->odrTab) {
      StringRef symbol = entry.getKey();
      const auto &buckets = entry.second[mode];
      if (buckets.size() <= 1)
        continue;
      std::string mangled = symbol.str();
      std::string name = demangle(mangled);
      if (StringRef(name).starts_with("typeinfo name for "))
        name.erase(0, 18);
      bool whitelisted = ctx.arg.odrWhitelist.count(symbol) ||
                         ctx.arg.odrWhitelist.count(name);
      SmallVector<unsigned, 0> hashes;
      for (const auto &bucket : buckets)
        hashes.push_back(bucket.first);
      llvm::sort(hashes);
      std::string output = "ODR violation detected: " + name;
      if (mangled != name)
        output += " [" + mangled + "]";
      json::Array hashesJson;
      for (unsigned hash : hashes) {
        const auto &definitions = buckets.find(hash)->second;
        auto location = [&](const OdrDefinition &definition) {
          return ctx.symtab->getOdrSourceFile(definition.sourceFileId).str() +
                 ':' + std::to_string(definition.line);
        };
        output += "\n>>> hash " + utohexstr(hash);
        output += "\n>>> defined in " + location(definitions.front()) +
                  "\n               " +
                  definitions.front().objectFile->getName().str();
        if (definitions.size() > 1)
          output += "\n>>> and " + std::to_string(definitions.size() - 1) +
                    " other file" + (definitions.size() == 2 ? "" : "s");
        json::Array definitionsJson;
        for (const auto &definition : definitions)
          definitionsJson.push_back(
              json::Object{{"location", location(definition)},
                           {"file", definition.objectFile->getName()}});
        hashesJson.push_back(
            json::Object{{"hash", utohexstr(hash)},
                         {"definitions", std::move(definitionsJson)}});
      }
      violations.push_back(
          json::Object{{"symbol", name},
                       {"mangled", mangled},
                       {"hash_mode", mode ? "FullDefinition" : "TypeLayout"},
                       {"hashes", std::move(hashesJson)},
                       {"whitelisted", whitelisted}});
      if (whitelisted) {
        ++whitelistedCount;
        continue;
      }
      if (!odrErrors.empty())
        odrErrors += '\n';
      odrErrors += output;
    }

  // Persist all conflicts, including suppressed ones, before issuing errors.
  if (reportRequested) {
    std::error_code ec;
    raw_fd_ostream os(ctx.arg.odrReport, ec, sys::fs::OF_None);
    if (ec)
      Err(ctx) << "--odr-report=: cannot open " << ctx.arg.odrReport
               << ": " << ec.message();
    else {
      os << formatv("{0:2}",
                    json::Value(json::Object{
                        {"odr_check_performed", true},
                        {"symbols_checked",
                         static_cast<int64_t>(ctx.symtab->odrTab.size())},
                        {"whitelisted_violations",
                         static_cast<int64_t>(whitelistedCount)},
                        {"violations", std::move(violations)}}));
      if (ctx.arg.odrReport == "-")
        os.flush();
      else
        os.close();
      if (os.has_error()) {
        ec = os.error();
        os.clear_error();
        Err(ctx) << "--odr-report=: cannot write " << ctx.arg.odrReport
                 << ": " << ec.message();
      }
    }
  }
  if (!odrErrors.empty()) {
    if (ctx.arg.odrError)
      Err(ctx) << odrErrors;
    else
      Warn(ctx) << odrErrors;
  } else if (!ctx.symtab->odrTab.empty()) {
    std::string result = whitelistedCount
                             ? "no unsuppressed violations detected"
                             : "no violations detected";
    result +=
        " (" + std::to_string(ctx.symtab->odrTab.size()) + " symbols checked";
    if (whitelistedCount)
      result +=
          ", " + std::to_string(whitelistedCount) + " whitelisted violations";
    ctx.e.message("ODR check completed: " + result + ")", ctx.e.errs());
  }
}
