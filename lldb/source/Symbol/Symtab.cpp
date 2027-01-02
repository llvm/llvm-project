//===-- Symtab.cpp --------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <array>
#include <bitset>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <thread>

#include "lldb/Core/DataFileCache.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/ModuleList.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Core/Section.h"
#include "lldb/Symbol/ObjectFile.h"
#include "lldb/Symbol/Symbol.h"
#include "lldb/Symbol/SymbolContext.h"
#include "lldb/Symbol/Symtab.h"
#include "lldb/Target/Language.h"
#include "lldb/Utility/BloomFilter.h"
#include "lldb/Utility/DataEncoder.h"
#include "lldb/Utility/Endian.h"
#include "lldb/Utility/LLDBAssert.h"
#include "lldb/Utility/LLDBLog.h"
#include "lldb/Utility/Log.h"
#include "lldb/Utility/RegularExpression.h"
#include "lldb/Utility/Stream.h"
#include "lldb/Utility/Timer.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/DJB.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/Threading.h"

using namespace lldb;
using namespace lldb_private;

Symtab::Symtab(ObjectFile *objfile)
    : m_objfile(objfile), m_file_addr_to_index(*this) {
  m_name_to_symbol_indices.emplace(std::make_pair(
      lldb::eFunctionNameTypeNone, UniqueCStringMap<uint32_t>()));
  m_name_to_symbol_indices.emplace(std::make_pair(
      lldb::eFunctionNameTypeBase, UniqueCStringMap<uint32_t>()));
  m_name_to_symbol_indices.emplace(std::make_pair(
      lldb::eFunctionNameTypeMethod, UniqueCStringMap<uint32_t>()));
  m_name_to_symbol_indices.emplace(std::make_pair(
      lldb::eFunctionNameTypeSelector, UniqueCStringMap<uint32_t>()));
}

Symtab::~Symtab() = default;

void Symtab::Reserve(size_t count) {
  EnsureSymbolsLoaded();
  // Clients should grab the mutex from this symbol table and lock it manually
  // when calling this function to avoid performance issues.
  m_symbols.reserve(count);
}

Symbol *Symtab::Resize(size_t count) {
  EnsureSymbolsLoaded();
  // Clients should grab the mutex from this symbol table and lock it manually
  // when calling this function to avoid performance issues.
  m_symbols.resize(count);
  m_pending_bloom_filter.reset();
  // Callers fill in the new symbols through the returned pointer, and one of
  // them may be a source file symbol. If we already know there are source
  // files, that stays true. Otherwise calculate this again when it is
  // requested, unless the object file plug-in sets it.
  if (!m_has_source_files.value_or(false))
    m_has_source_files.reset();
  return m_symbols.empty() ? nullptr : &m_symbols[0];
}

uint32_t Symtab::AddSymbol(const Symbol &symbol) {
  EnsureSymbolsLoaded();
  // Clients should grab the mutex from this symbol table and lock it manually
  // when calling this function to avoid performance issues.
  uint32_t symbol_idx = m_symbols.size();
  if (m_name_indexes_computed)
    ClearNameIndexes();
  m_pending_bloom_filter.reset();
  m_file_addr_to_index.Clear();
  m_symbols.push_back(symbol);
  m_file_addr_to_index_computed = false;
  if (symbol.GetType() == eSymbolTypeSourceFile)
    m_has_source_files = true;
  return symbol_idx;
}

size_t Symtab::GetNumSymbols() const {
  std::lock_guard<std::recursive_mutex> guard(m_mutex);
  // The loading thread sees the symbols it has added so far.
  if (!m_symbols_loaded && !IsLoadingSymbolsOnThisThread())
    return m_deferred_num_symbols;
  return m_symbols.size();
}

void Symtab::CalculateHasSourceFiles() const {
  m_has_source_files = llvm::any_of(m_symbols, [](const Symbol &symbol) {
    return symbol.GetType() == eSymbolTypeSourceFile;
  });
}

void Symtab::SetHasDebugMap(bool has_debug_map) {
  // A deferred load would replace this value, so load the symbols first.
  // SetHasSourceFiles(), SetHasFunctionStarts() and
  // SetEntryPointHasNonSyntheticSymbol() do the same.
  EnsureSymbolsLoaded();
  std::lock_guard<std::recursive_mutex> guard(m_mutex);
  m_has_debug_map = has_debug_map;
  m_pending_bloom_filter.reset();
}

bool Symtab::HasDebugMap() const {
  std::lock_guard<std::recursive_mutex> guard(m_mutex);
  if (!m_symbols_loaded && !IsLoadingSymbolsOnThisThread())
    return m_deferred_has_debugmap;
  return m_has_debug_map;
}

void Symtab::SetHasSourceFiles(bool has_source_files) {
  EnsureSymbolsLoaded();
  std::lock_guard<std::recursive_mutex> guard(m_mutex);
  m_has_source_files = has_source_files;
  m_pending_bloom_filter.reset();
}

bool Symtab::HasSourceFiles() const {
  std::lock_guard<std::recursive_mutex> guard(m_mutex);
  if (!m_symbols_loaded && !IsLoadingSymbolsOnThisThread())
    return m_deferred_has_source_files;
  if (!m_has_source_files)
    CalculateHasSourceFiles();
  return *m_has_source_files;
}

void Symtab::SetHasFunctionStarts(bool has_function_starts) {
  EnsureSymbolsLoaded();
  std::lock_guard<std::recursive_mutex> guard(m_mutex);
  m_has_function_starts = has_function_starts;
  m_pending_bloom_filter.reset();
}

bool Symtab::HasFunctionStarts() const {
  std::lock_guard<std::recursive_mutex> guard(m_mutex);
  if (!m_symbols_loaded && !IsLoadingSymbolsOnThisThread())
    return m_deferred_has_function_starts;
  return m_has_function_starts;
}

void Symtab::SetEntryPointHasNonSyntheticSymbol(
    bool entry_point_has_non_synthetic_symbol) {
  EnsureSymbolsLoaded();
  std::lock_guard<std::recursive_mutex> guard(m_mutex);
  m_entry_point_has_non_synthetic_symbol = entry_point_has_non_synthetic_symbol;
  m_pending_bloom_filter.reset();
}

bool Symtab::EntryPointHasNonSyntheticSymbol() const {
  std::lock_guard<std::recursive_mutex> guard(m_mutex);
  if (!m_symbols_loaded && !IsLoadingSymbolsOnThisThread())
    return m_deferred_entry_point_has_non_synthetic_symbol;
  return m_entry_point_has_non_synthetic_symbol;
}

void Symtab::SectionFileAddressesChanged() {
  m_file_addr_to_index.Clear();
  m_file_addr_to_index_computed = false;
}

void Symtab::SetSymbolFileAddedSymbols() {
  // No need to load deferred symbols: a symbol file loads them to change them.
  std::lock_guard<std::recursive_mutex> guard(m_mutex);
  SetStateFlags(lldb::eSymtabStateSymbolFileAddedSymbols);
  if (m_name_indexes_computed)
    ClearNameIndexes();
  m_pending_bloom_filter.reset();
}

void Symtab::ClearNameIndexes() {
  for (auto &pair : m_name_to_symbol_indices)
    pair.second.Clear();
  m_name_indexes_computed = false;
}

void Symtab::Dump(Stream *s, Target *target, SortOrder sort_order,
                  Mangled::NamePreference name_preference) {
  EnsureSymbolsLoaded();
  std::lock_guard<std::recursive_mutex> guard(m_mutex);

  //    s->Printf("%.*p: ", (int)sizeof(void*) * 2, this);
  s->Indent();
  const FileSpec &file_spec = m_objfile->GetFileSpec();
  llvm::StringRef object_name;
  if (m_objfile->GetModule())
    object_name = m_objfile->GetModule()->GetObjectName();

  if (file_spec)
    s->Format("Symtab, file = {0}{1}{2}{3}, num_symbols = {4}",
              file_spec.GetPath(), !object_name.empty() ? "(" : "",
              !object_name.empty() ? object_name : "",
              !object_name.empty() ? ")" : "", (uint64_t)m_symbols.size());
  else
    s->Printf("Symtab, num_symbols = %" PRIu64 "", (uint64_t)m_symbols.size());

  if (!m_symbols.empty()) {
    switch (sort_order) {
    case eSortOrderNone: {
      s->PutCString(":\n");
      DumpSymbolHeader(s);
      const_iterator begin = m_symbols.begin();
      const_iterator end = m_symbols.end();
      for (const_iterator pos = m_symbols.begin(); pos != end; ++pos) {
        s->Indent();
        pos->Dump(s, target, std::distance(begin, pos), name_preference);
      }
    } break;

    case eSortOrderByName: {
      // Although we maintain a lookup by exact name map, the table isn't
      // sorted by name. So we must make the ordered symbol list up ourselves.
      s->PutCString(" (sorted by name):\n");
      DumpSymbolHeader(s);

      std::multimap<llvm::StringRef, const Symbol *> name_map;
      for (const Symbol &symbol : m_symbols)
        name_map.emplace(symbol.GetName().GetStringRef(), &symbol);

      for (const auto &name_to_symbol : name_map) {
        const Symbol *symbol = name_to_symbol.second;
        s->Indent();
        symbol->Dump(s, target, symbol - &m_symbols[0], name_preference);
      }
    } break;

    case eSortOrderBySize: {
      s->PutCString(" (sorted by size):\n");
      DumpSymbolHeader(s);

      std::multimap<size_t, const Symbol *, std::greater<size_t>> size_map;
      for (const Symbol &symbol : m_symbols)
        size_map.emplace(symbol.GetByteSize(), &symbol);

      size_t idx = 0;
      for (const auto &size_to_symbol : size_map) {
        const Symbol *symbol = size_to_symbol.second;
        s->Indent();
        symbol->Dump(s, target, idx++, name_preference);
      }
    } break;

    case eSortOrderByAddress:
      s->PutCString(" (sorted by address):\n");
      DumpSymbolHeader(s);
      if (!m_file_addr_to_index_computed)
        InitAddressIndexes();
      const size_t num_entries = m_file_addr_to_index.GetSize();
      for (size_t i = 0; i < num_entries; ++i) {
        s->Indent();
        const uint32_t symbol_idx = m_file_addr_to_index.GetEntryRef(i).data;
        m_symbols[symbol_idx].Dump(s, target, symbol_idx, name_preference);
      }
      break;
    }
  } else {
    s->PutCString("\n");
  }
}

void Symtab::Dump(Stream *s, Target *target, std::vector<uint32_t> &indexes,
                  Mangled::NamePreference name_preference) const {
  EnsureSymbolsLoaded();
  std::lock_guard<std::recursive_mutex> guard(m_mutex);

  const size_t num_symbols = GetNumSymbols();
  // s->Printf("%.*p: ", (int)sizeof(void*) * 2, this);
  s->Indent();
  s->Printf("Symtab %" PRIu64 " symbol indexes (%" PRIu64 " symbols total):\n",
            (uint64_t)indexes.size(), (uint64_t)m_symbols.size());
  s->IndentMore();

  if (!indexes.empty()) {
    std::vector<uint32_t>::const_iterator pos;
    std::vector<uint32_t>::const_iterator end = indexes.end();
    DumpSymbolHeader(s);
    for (pos = indexes.begin(); pos != end; ++pos) {
      size_t idx = *pos;
      if (idx < num_symbols) {
        s->Indent();
        m_symbols[idx].Dump(s, target, idx, name_preference);
      }
    }
  }
  s->IndentLess();
}

void Symtab::DumpSymbolHeader(Stream *s) {
  s->Indent("               Debug symbol\n");
  s->Indent("               |Synthetic symbol\n");
  s->Indent("               ||Externally Visible\n");
  s->Indent("               |||\n");
  s->Indent("Index   UserID DSX Type            File Address/Value Load "
            "Address       Size               Flags      Name\n");
  s->Indent("------- ------ --- --------------- ------------------ "
            "------------------ ------------------ ---------- "
            "----------------------------------\n");
}

static int CompareSymbolID(const void *key, const void *p) {
  const user_id_t match_uid = *(const user_id_t *)key;
  const user_id_t symbol_uid = ((const Symbol *)p)->GetID();
  if (match_uid < symbol_uid)
    return -1;
  if (match_uid > symbol_uid)
    return 1;
  return 0;
}

Symbol *Symtab::FindSymbolByID(lldb::user_id_t symbol_uid) const {
  EnsureSymbolsLoaded();
  std::lock_guard<std::recursive_mutex> guard(m_mutex);

  Symbol *symbol =
      (Symbol *)::bsearch(&symbol_uid, &m_symbols[0], m_symbols.size(),
                          sizeof(m_symbols[0]), CompareSymbolID);
  return symbol;
}

Symbol *Symtab::SymbolAtIndex(size_t idx) {
  EnsureSymbolsLoaded();
  // Clients should grab the mutex from this symbol table and lock it manually
  // when calling this function to avoid performance issues.
  if (idx < m_symbols.size())
    return &m_symbols[idx];
  return nullptr;
}

const Symbol *Symtab::SymbolAtIndex(size_t idx) const {
  EnsureSymbolsLoaded();
  // Clients should grab the mutex from this symbol table and lock it manually
  // when calling this function to avoid performance issues.
  if (idx < m_symbols.size())
    return &m_symbols[idx];
  return nullptr;
}

void Symtab::InitNameIndexes() {
  // Protected function, no need to lock mutex...
  //
  // The cached Bloom filters have the names that this indexes, and nothing
  // checks that they match.  If the names that this indexes or their spelling
  // change, increment kBloomFilterCacheVersion, or Bloom filters cached before
  // the change will rule out names that the name indexes have.
  //
  // Callers hold m_mutex, so loading deferred symbols here would lock the
  // module's mutex after it, see GetMutex().  Builds without assertions load
  // them anyway, rather than index no symbols.
  lldbassert(m_symbols_loaded || IsLoadingSymbolsOnThisThread());
  EnsureSymbolsLoaded();
  if (m_name_indexes_computed)
    return;

  const bool first_build = !m_name_indexes_ever_built;
  m_name_indexes_ever_built = true;
  m_name_indexes_computed = true;
  // The module can be gone by the time of a deferred load. Hold it, as the
  // timer adds to its statistics when destroyed.
  ModuleSP module_sp = m_objfile->GetModule();
  std::optional<ElapsedTime> elapsed;
  if (module_sp)
    elapsed.emplace(module_sp->GetSymtabIndexTime());
  LLDB_SCOPED_TIMER();
  const auto start = std::chrono::steady_clock::now();

  // Collect all loaded language plugins.
  std::vector<Language *> languages;
  Language::ForEach([&languages](Language *l) {
    languages.push_back(l);
    return IterationAction::Continue;
  });

  auto &name_to_index = GetNameToSymbolIndexMap(lldb::eFunctionNameTypeNone);
  auto &basename_to_index =
      GetNameToSymbolIndexMap(lldb::eFunctionNameTypeBase);
  auto &method_to_index =
      GetNameToSymbolIndexMap(lldb::eFunctionNameTypeMethod);
  auto &selector_to_index =
      GetNameToSymbolIndexMap(lldb::eFunctionNameTypeSelector);
  // Create the name index vector to be able to quickly search by name
  const size_t num_symbols = m_symbols.size();
  name_to_index.Reserve(num_symbols);

  // The "const char *" in "class_contexts" and backlog::value_type::second
  // must come from a ConstString::GetCString()
  std::set<const char *> class_contexts;
  std::vector<std::pair<NameToIndexMap::Entry, const char *>> backlog;
  backlog.reserve(num_symbols / 2);

  // A single parser per mangling scheme handles all of its names, so that it
  // can reuse its demangler. Parsers are only created for the schemes that
  // occur, and a nullptr means that no language parses the scheme.
  std::array<std::unique_ptr<Language::MangledNameParser>,
             Mangled::g_num_mangling_schemes>
      parsers;
  std::bitset<Mangled::g_num_mangling_schemes> created_parsers;
  auto parse_function_name =
      [&](const Mangled &mangled) -> std::optional<Mangled::FunctionNameParts> {
    Mangled::ManglingScheme scheme =
        Mangled::GetManglingScheme(mangled.GetMangledName().GetStringRef());
    if (!created_parsers.test(scheme)) {
      created_parsers.set(scheme);
      if (Language *lang = Language::FindPluginForManglingScheme(scheme))
        parsers[scheme] = lang->CreateMangledNameParser(scheme);
    }
    if (!parsers[scheme])
      return std::nullopt;
    return parsers[scheme]->Parse(mangled);
  };
  for (size_t value = 0; value < num_symbols; ++value) {
    Symbol *symbol = &m_symbols[value];

    // Don't let trampolines get into the lookup by name map If we ever need
    // the trampoline symbols to be searchable by name we can remove this and
    // then possibly add a new bool to any of the Symtab functions that
    // lookup symbols by name to indicate if they want trampolines. We also
    // don't want any synthetic symbols with auto generated names in the
    // name lookups.
    if (symbol->IsTrampoline() || symbol->IsSyntheticWithAutoGeneratedName())
      continue;

    // If the symbol's name string matched a Mangled::ManglingScheme, it is
    // stored in the mangled field.
    Mangled &mangled = symbol->GetMangled();
    if (ConstString name = mangled.GetMangledName()) {
      name_to_index.Append(name, value);

      if (symbol->ContainsLinkerAnnotations()) {
        // If the symbol has linker annotations, also add the version without
        // the annotations.
        ConstString stripped = ConstString(
            m_objfile->StripLinkerSymbolAnnotations(name.GetStringRef()));
        name_to_index.Append(stripped, value);
      }

      const SymbolType type = symbol->GetType();
      if (type == eSymbolTypeCode || type == eSymbolTypeResolver) {
        if (std::optional<Mangled::FunctionNameParts> parts =
                parse_function_name(mangled)) {
          RegisterMangledNameEntry(value, *parts, class_contexts, backlog);
          continue;
        }
      }
    }

    // Symbol name strings that didn't match a Mangled::ManglingScheme, are
    // stored in the demangled field.
    if (ConstString name = mangled.GetDemangledName()) {
      name_to_index.Append(name, value);

      if (symbol->ContainsLinkerAnnotations()) {
        // If the symbol has linker annotations, also add the version without
        // the annotations.
        name = ConstString(
            m_objfile->StripLinkerSymbolAnnotations(name.GetStringRef()));
        name_to_index.Append(name, value);
      }

      // If the demangled name turns out to be an ObjC name, and is a category
      // name, add the version without categories to the index too.
      for (Language *lang : languages) {
        for (auto variant : lang->GetMethodNameVariants(name)) {
          if (variant.GetType() & lldb::eFunctionNameTypeSelector)
            selector_to_index.Append(ConstString(variant.GetName()), value);
          else if (variant.GetType() & lldb::eFunctionNameTypeFull)
            name_to_index.Append(ConstString(variant.GetName()), value);
          else if (variant.GetType() & lldb::eFunctionNameTypeMethod)
            method_to_index.Append(ConstString(variant.GetName()), value);
          else if (variant.GetType() & lldb::eFunctionNameTypeBase)
            basename_to_index.Append(ConstString(variant.GetName()), value);
        }
      }
    }
  }

  for (const auto &record : backlog)
    RegisterBacklogEntry(record.first, record.second, class_contexts);

  name_to_index.Sort();
  name_to_index.SizeToFit();
  selector_to_index.Sort();
  selector_to_index.SizeToFit();
  basename_to_index.Sort();
  basename_to_index.SizeToFit();
  method_to_index.Sort();
  method_to_index.SizeToFit();

  if (m_pending_bloom_filter)
    SavePendingBloomFilter();

  // A build during the deferred load, before it sets loaded, is part of the
  // load's time.
  if (first_build && m_deferred_load_stats && m_deferred_load_stats->loaded)
    m_deferred_load_stats->index_time =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
}

void Symtab::RegisterMangledNameEntry(
    uint32_t value, const Mangled::FunctionNameParts &parts,
    std::set<const char *> &class_contexts,
    std::vector<std::pair<NameToIndexMap::Entry, const char *>> &backlog) {
  // Only register functions that have a base name.
  if (!parts.basename)
    return;

  // The base name will be our entry's name.
  NameToIndexMap::Entry entry(parts.basename, value);

  switch (parts.kind) {
  case Mangled::FunctionNameKind::TopLevel:
    // This has to be a basename
    GetNameToSymbolIndexMap(lldb::eFunctionNameTypeBase).Append(entry);
    // If there is no context (no namespaces or class scopes that come before
    // the function name) then this also could be a fullname.
    GetNameToSymbolIndexMap(lldb::eFunctionNameTypeNone).Append(entry);
    return;

  case Mangled::FunctionNameKind::InNamespace:
    GetNameToSymbolIndexMap(lldb::eFunctionNameTypeBase).Append(entry);
    return;

  case Mangled::FunctionNameKind::Method:
    GetNameToSymbolIndexMap(lldb::eFunctionNameTypeMethod).Append(entry);
    return;

  // Register constructors and destructors. They are methods and create
  // declaration contexts.
  case Mangled::FunctionNameKind::ConstructorOrDestructor:
    GetNameToSymbolIndexMap(lldb::eFunctionNameTypeMethod).Append(entry);
    class_contexts.insert(parts.decl_context.GetCString());
    return;

  case Mangled::FunctionNameKind::Unknown: {
    const char *decl_context_ccstr = parts.decl_context.GetCString();

    // Register regular methods with a known declaration context.
    if (class_contexts.count(decl_context_ccstr)) {
      GetNameToSymbolIndexMap(lldb::eFunctionNameTypeMethod).Append(entry);
      return;
    }

    // Regular methods in unknown declaration contexts are put to the backlog.
    // We will revisit them once we processed all remaining symbols.
    backlog.push_back(std::make_pair(entry, decl_context_ccstr));
    return;
  }
  }
  llvm_unreachable("unknown function name kind");
}

void Symtab::RegisterBacklogEntry(
    const NameToIndexMap::Entry &entry, const char *decl_context,
    const std::set<const char *> &class_contexts) {
  auto &method_to_index =
      GetNameToSymbolIndexMap(lldb::eFunctionNameTypeMethod);
  auto it = class_contexts.find(decl_context);
  if (it != class_contexts.end()) {
    method_to_index.Append(entry);
  } else {
    // If we got here, we have something that had a context (was inside
    // a namespace or class) yet we don't know the entry
    method_to_index.Append(entry);
    auto &basename_to_index =
        GetNameToSymbolIndexMap(lldb::eFunctionNameTypeBase);
    basename_to_index.Append(entry);
  }
}

void Symtab::PreloadSymbols() {
  std::lock_guard<std::recursive_mutex> guard(m_mutex);
  // Preloading would undo the deferral.  A name lookup tests the Bloom filter
  // first, and whatever needs the symbols loads them.
  if (!m_symbols_loaded)
    return;
  InitNameIndexes();
}

uint32_t Symtab::AppendSymbolIndexesWithType(SymbolType symbol_type,
                                             std::vector<uint32_t> &indexes,
                                             uint32_t start_idx,
                                             uint32_t end_index) const {
  EnsureSymbolsLoaded();
  std::lock_guard<std::recursive_mutex> guard(m_mutex);

  uint32_t prev_size = indexes.size();

  const uint32_t count = std::min<uint32_t>(m_symbols.size(), end_index);

  for (uint32_t i = start_idx; i < count; ++i) {
    if (symbol_type == eSymbolTypeAny || m_symbols[i].GetType() == symbol_type)
      indexes.push_back(i);
  }

  return indexes.size() - prev_size;
}

uint32_t Symtab::AppendSymbolIndexesWithTypeAndFlagsValue(
    SymbolType symbol_type, uint32_t flags_value,
    std::vector<uint32_t> &indexes, uint32_t start_idx,
    uint32_t end_index) const {
  EnsureSymbolsLoaded();
  std::lock_guard<std::recursive_mutex> guard(m_mutex);

  uint32_t prev_size = indexes.size();

  const uint32_t count = std::min<uint32_t>(m_symbols.size(), end_index);

  for (uint32_t i = start_idx; i < count; ++i) {
    if ((symbol_type == eSymbolTypeAny ||
         m_symbols[i].GetType() == symbol_type) &&
        m_symbols[i].GetFlags() == flags_value)
      indexes.push_back(i);
  }

  return indexes.size() - prev_size;
}

uint32_t Symtab::AppendSymbolIndexesWithType(SymbolType symbol_type,
                                             Debug symbol_debug_type,
                                             Visibility symbol_visibility,
                                             std::vector<uint32_t> &indexes,
                                             uint32_t start_idx,
                                             uint32_t end_index) const {
  EnsureSymbolsLoaded();
  std::lock_guard<std::recursive_mutex> guard(m_mutex);

  uint32_t prev_size = indexes.size();

  const uint32_t count = std::min<uint32_t>(m_symbols.size(), end_index);

  for (uint32_t i = start_idx; i < count; ++i) {
    if (symbol_type == eSymbolTypeAny ||
        m_symbols[i].GetType() == symbol_type) {
      if (CheckSymbolAtIndex(i, symbol_debug_type, symbol_visibility))
        indexes.push_back(i);
    }
  }

  return indexes.size() - prev_size;
}

uint32_t Symtab::GetIndexForSymbol(const Symbol *symbol) const {
  EnsureSymbolsLoaded();
  if (!m_symbols.empty()) {
    const Symbol *first_symbol = &m_symbols[0];
    if (symbol >= first_symbol && symbol < first_symbol + m_symbols.size())
      return symbol - first_symbol;
  }
  return UINT32_MAX;
}

struct SymbolSortInfo {
  const bool sort_by_load_addr;
  const Symbol *symbols;
};

namespace {
struct SymbolIndexComparator {
  const std::vector<Symbol> &symbols;
  std::vector<lldb::addr_t> &addr_cache;

  // Getting from the symbol to the Address to the File Address involves some
  // work. Since there are potentially many symbols here, and we're using this
  // for sorting so we're going to be computing the address many times, cache
  // that in addr_cache. The array passed in has to be the same size as the
  // symbols array passed into the member variable symbols, and should be
  // initialized with LLDB_INVALID_ADDRESS.
  // NOTE: You have to make addr_cache externally and pass it in because
  // std::stable_sort
  // makes copies of the comparator it is initially passed in, and you end up
  // spending huge amounts of time copying this array...

  SymbolIndexComparator(const std::vector<Symbol> &s,
                        std::vector<lldb::addr_t> &a)
      : symbols(s), addr_cache(a) {
    assert(symbols.size() == addr_cache.size());
  }
  bool operator()(uint32_t index_a, uint32_t index_b) {
    addr_t value_a = addr_cache[index_a];
    if (value_a == LLDB_INVALID_ADDRESS) {
      value_a = symbols[index_a].GetAddressRef().GetFileAddress();
      addr_cache[index_a] = value_a;
    }

    addr_t value_b = addr_cache[index_b];
    if (value_b == LLDB_INVALID_ADDRESS) {
      value_b = symbols[index_b].GetAddressRef().GetFileAddress();
      addr_cache[index_b] = value_b;
    }

    if (value_a == value_b) {
      // The if the values are equal, use the original symbol user ID
      lldb::user_id_t uid_a = symbols[index_a].GetID();
      lldb::user_id_t uid_b = symbols[index_b].GetID();
      if (uid_a < uid_b)
        return true;
      if (uid_a > uid_b)
        return false;
      return false;
    } else if (value_a < value_b)
      return true;

    return false;
  }
};
} // namespace

void Symtab::SortSymbolIndexesByValue(std::vector<uint32_t> &indexes,
                                      bool remove_duplicates) const {
  EnsureSymbolsLoaded();
  std::lock_guard<std::recursive_mutex> guard(m_mutex);
  LLDB_SCOPED_TIMER();
  // No need to sort if we have zero or one items...
  if (indexes.size() <= 1)
    return;

  // Sort the indexes in place using std::stable_sort.
  // NOTE: The use of std::stable_sort instead of llvm::sort here is strictly
  // for performance, not correctness.  The indexes vector tends to be "close"
  // to sorted, which the stable sort handles better.

  std::vector<lldb::addr_t> addr_cache(m_symbols.size(), LLDB_INVALID_ADDRESS);

  SymbolIndexComparator comparator(m_symbols, addr_cache);
  llvm::stable_sort(indexes, comparator);

  // Remove any duplicates if requested
  if (remove_duplicates) {
    auto last = llvm::unique(indexes);
    indexes.erase(last, indexes.end());
  }
}

uint32_t Symtab::GetNameIndexes(ConstString symbol_name,
                                std::vector<uint32_t> &indexes) {
  auto &name_to_index = GetNameToSymbolIndexMap(lldb::eFunctionNameTypeNone);
  const uint32_t count = name_to_index.GetValues(symbol_name, indexes);
  if (count)
    return count;
  // Synthetic symbol names are not added to the name indexes, but they start
  // with a prefix and end with the symbol file address. This allows users to
  // find these symbols without having to add them to the name indexes. These
  // queries will not happen very often since the names don't mean anything, so
  // performance is not paramount in this case.
  llvm::StringRef name = symbol_name.GetStringRef();
  // String the synthetic prefix if the name starts with it.
  if (!name.consume_front(Symbol::GetSyntheticSymbolPrefix()))
    return 0; // Not a synthetic symbol name

  // Extract the file address from the symbol name
  unsigned long long file_address = 0;
  if (getAsUnsignedInteger(name, /*Radix=*/16, file_address))
    return 0; // Failed to extract the user ID as an integer

  const Symbol *symbol =
      FindSymbolAtFileAddress(static_cast<addr_t>(file_address));
  if (symbol == nullptr)
    return 0;
  const uint32_t symbol_idx = GetIndexForSymbol(symbol);
  if (symbol_idx == UINT32_MAX)
    return 0;
  indexes.push_back(symbol_idx);
  return 1;
}

uint32_t Symtab::AppendSymbolIndexesWithName(ConstString symbol_name,
                                             std::vector<uint32_t> &indexes) {
  if (!symbol_name || !PrepareForNameLookup(symbol_name))
    return 0;
  std::lock_guard<std::recursive_mutex> guard(m_mutex);
  InitNameIndexes();
  return GetNameIndexes(symbol_name, indexes);
}

uint32_t Symtab::AppendSymbolIndexesWithName(ConstString symbol_name,
                                             Debug symbol_debug_type,
                                             Visibility symbol_visibility,
                                             std::vector<uint32_t> &indexes) {
  if (!symbol_name || !PrepareForNameLookup(symbol_name))
    return 0;
  std::lock_guard<std::recursive_mutex> guard(m_mutex);

  LLDB_SCOPED_TIMER();
  const size_t old_size = indexes.size();
  InitNameIndexes();

  std::vector<uint32_t> all_name_indexes;
  const size_t name_match_count = GetNameIndexes(symbol_name, all_name_indexes);
  for (size_t i = 0; i < name_match_count; ++i) {
    if (CheckSymbolAtIndex(all_name_indexes[i], symbol_debug_type,
                           symbol_visibility))
      indexes.push_back(all_name_indexes[i]);
  }
  return indexes.size() - old_size;
}

uint32_t
Symtab::AppendSymbolIndexesWithNameAndType(ConstString symbol_name,
                                           SymbolType symbol_type,
                                           std::vector<uint32_t> &indexes) {
  if (!symbol_name || !PrepareForNameLookup(symbol_name))
    return indexes.size();
  std::lock_guard<std::recursive_mutex> guard(m_mutex);

  if (AppendSymbolIndexesWithName(symbol_name, indexes) > 0 &&
      symbol_type != eSymbolTypeAny) {
    llvm::erase_if(indexes, [this, symbol_type](uint32_t index) {
      return m_symbols[index].GetType() != symbol_type;
    });
  }
  return indexes.size();
}

uint32_t Symtab::AppendSymbolIndexesWithNameAndType(
    ConstString symbol_name, SymbolType symbol_type, Debug symbol_debug_type,
    Visibility symbol_visibility, std::vector<uint32_t> &indexes) {
  if (!symbol_name || !PrepareForNameLookup(symbol_name))
    return indexes.size();
  std::lock_guard<std::recursive_mutex> guard(m_mutex);

  if (AppendSymbolIndexesWithName(symbol_name, symbol_debug_type,
                                  symbol_visibility, indexes) > 0 &&
      symbol_type != eSymbolTypeAny) {
    llvm::erase_if(indexes, [this, symbol_type](uint32_t index) {
      return m_symbols[index].GetType() != symbol_type;
    });
  }
  return indexes.size();
}

uint32_t Symtab::AppendSymbolIndexesMatchingRegExAndType(
    const RegularExpression &regexp, SymbolType symbol_type,
    std::vector<uint32_t> &indexes, Mangled::NamePreference name_preference) {
  EnsureSymbolsLoaded();
  std::lock_guard<std::recursive_mutex> guard(m_mutex);

  uint32_t prev_size = indexes.size();
  uint32_t sym_end = m_symbols.size();

  for (uint32_t i = 0; i < sym_end; i++) {
    if (symbol_type == eSymbolTypeAny ||
        m_symbols[i].GetType() == symbol_type) {
      const char *name =
          m_symbols[i].GetMangled().GetName(name_preference).AsCString(nullptr);
      if (name) {
        if (regexp.Execute(name))
          indexes.push_back(i);
      }
    }
  }
  return indexes.size() - prev_size;
}

uint32_t Symtab::AppendSymbolIndexesMatchingRegExAndType(
    const RegularExpression &regexp, SymbolType symbol_type,
    Debug symbol_debug_type, Visibility symbol_visibility,
    std::vector<uint32_t> &indexes, Mangled::NamePreference name_preference) {
  EnsureSymbolsLoaded();
  std::lock_guard<std::recursive_mutex> guard(m_mutex);

  uint32_t prev_size = indexes.size();
  uint32_t sym_end = m_symbols.size();

  for (uint32_t i = 0; i < sym_end; i++) {
    if (symbol_type == eSymbolTypeAny ||
        m_symbols[i].GetType() == symbol_type) {
      if (!CheckSymbolAtIndex(i, symbol_debug_type, symbol_visibility))
        continue;

      const char *name =
          m_symbols[i].GetMangled().GetName(name_preference).AsCString(nullptr);
      if (name) {
        if (regexp.Execute(name))
          indexes.push_back(i);
      }
    }
  }
  return indexes.size() - prev_size;
}

Symbol *Symtab::FindSymbolWithType(SymbolType symbol_type,
                                   Debug symbol_debug_type,
                                   Visibility symbol_visibility,
                                   uint32_t &start_idx) {
  EnsureSymbolsLoaded();
  std::lock_guard<std::recursive_mutex> guard(m_mutex);

  const size_t count = m_symbols.size();
  for (size_t idx = start_idx; idx < count; ++idx) {
    if (symbol_type == eSymbolTypeAny ||
        m_symbols[idx].GetType() == symbol_type) {
      if (CheckSymbolAtIndex(idx, symbol_debug_type, symbol_visibility)) {
        start_idx = idx;
        return &m_symbols[idx];
      }
    }
  }
  return nullptr;
}

void Symtab::FindAllSymbolsWithNameAndType(
    ConstString name, SymbolType symbol_type,
    std::vector<uint32_t> &symbol_indexes) {
  if (!name || !PrepareForNameLookup(name))
    return;
  std::lock_guard<std::recursive_mutex> guard(m_mutex);

  AppendSymbolIndexesWithNameAndType(name, symbol_type, symbol_indexes);
}

void Symtab::FindAllSymbolsWithNameAndType(
    ConstString name, SymbolType symbol_type, Debug symbol_debug_type,
    Visibility symbol_visibility, std::vector<uint32_t> &symbol_indexes) {
  if (!name || !PrepareForNameLookup(name))
    return;
  std::lock_guard<std::recursive_mutex> guard(m_mutex);

  LLDB_SCOPED_TIMER();

  AppendSymbolIndexesWithNameAndType(name, symbol_type, symbol_debug_type,
                                     symbol_visibility, symbol_indexes);
}

void Symtab::FindAllSymbolsMatchingRexExAndType(
    const RegularExpression &regex, SymbolType symbol_type,
    Debug symbol_debug_type, Visibility symbol_visibility,
    std::vector<uint32_t> &symbol_indexes,
    Mangled::NamePreference name_preference) {
  EnsureSymbolsLoaded();
  std::lock_guard<std::recursive_mutex> guard(m_mutex);

  AppendSymbolIndexesMatchingRegExAndType(regex, symbol_type, symbol_debug_type,
                                          symbol_visibility, symbol_indexes,
                                          name_preference);
}

Symbol *Symtab::FindFirstSymbolWithNameAndType(ConstString name,
                                               SymbolType symbol_type,
                                               Debug symbol_debug_type,
                                               Visibility symbol_visibility) {
  if (!name || !PrepareForNameLookup(name))
    return nullptr;
  std::lock_guard<std::recursive_mutex> guard(m_mutex);
  LLDB_SCOPED_TIMER();

  std::vector<uint32_t> matching_indexes;
  if (AppendSymbolIndexesWithNameAndType(name, symbol_type, symbol_debug_type,
                                         symbol_visibility, matching_indexes)) {
    std::vector<uint32_t>::const_iterator pos, end = matching_indexes.end();
    for (pos = matching_indexes.begin(); pos != end; ++pos) {
      Symbol *symbol = SymbolAtIndex(*pos);

      if (symbol->Compare(name, symbol_type))
        return symbol;
    }
  }
  return nullptr;
}

typedef struct {
  const Symtab *symtab;
  const addr_t file_addr;
  Symbol *match_symbol;
  const uint32_t *match_index_ptr;
  addr_t match_offset;
} SymbolSearchInfo;

// Add all the section file start address & size to the RangeVector, recusively
// adding any children sections.
static void AddSectionsToRangeMap(SectionList *sectlist,
                                  RangeVector<addr_t, addr_t> &section_ranges) {
  const int num_sections = sectlist->GetNumSections(0);
  for (int i = 0; i < num_sections; i++) {
    SectionSP sect_sp = sectlist->GetSectionAtIndex(i);
    if (sect_sp) {
      SectionList &child_sectlist = sect_sp->GetChildren();

      // If this section has children, add the children to the RangeVector.
      // Else add this section to the RangeVector.
      if (child_sectlist.GetNumSections(0) > 0) {
        AddSectionsToRangeMap(&child_sectlist, section_ranges);
      } else {
        // Debug info sections can share addresses with the sections that
        // symbols are defined in.
        size_t size = sect_sp->GetByteSize();
        if (size > 0 && !sect_sp->ContainsOnlyDebugInfo()) {
          addr_t base_addr = sect_sp->GetFileAddress();
          RangeVector<addr_t, addr_t>::Entry entry;
          entry.SetRangeBase(base_addr);
          entry.SetByteSize(size);
          section_ranges.Append(entry);
        }
      }
    }
  }
}

void Symtab::InitAddressIndexes() {
  // Protected function, no need to lock mutex...
  //
  // The symbols must be loaded already, as in InitNameIndexes().
  lldbassert(m_symbols_loaded || IsLoadingSymbolsOnThisThread());
  EnsureSymbolsLoaded();
  if (!m_file_addr_to_index_computed && !m_symbols.empty()) {
    m_file_addr_to_index_computed = true;

    FileRangeToIndexMap::Entry entry;
    const_iterator begin = m_symbols.begin();
    const_iterator end = m_symbols.end();
    for (const_iterator pos = m_symbols.begin(); pos != end; ++pos) {
      if (pos->ValueIsAddress()) {
        entry.SetRangeBase(pos->GetAddressRef().GetFileAddress());
        entry.SetByteSize(pos->GetByteSize());
        entry.data = std::distance(begin, pos);
        m_file_addr_to_index.Append(entry);
      }
    }
    const size_t num_entries = m_file_addr_to_index.GetSize();
    if (num_entries > 0) {
      m_file_addr_to_index.Sort();

      // Create a RangeVector with the start & size of all the sections for
      // this objfile.  We'll need to check this for any FileRangeToIndexMap
      // entries with an uninitialized size, which could potentially be a large
      // number so reconstituting the weak pointer is busywork when it is
      // invariant information.
      SectionList *sectlist = m_objfile->GetSectionList();
      RangeVector<addr_t, addr_t> section_ranges;
      if (sectlist) {
        AddSectionsToRangeMap(sectlist, section_ranges);
        section_ranges.Sort();
      }

      // Iterate through the FileRangeToIndexMap and fill in the size for any
      // entries that didn't already have a size from the Symbol (e.g. if we
      // have a plain linker symbol with an address only, instead of debug info
      // where we get an address and a size and a type, etc.)
      for (size_t i = 0; i < num_entries; i++) {
        FileRangeToIndexMap::Entry *entry =
            m_file_addr_to_index.GetMutableEntryAtIndex(i);
        if (entry->GetByteSize() == 0) {
          addr_t curr_base_addr = entry->GetRangeBase();
          const RangeVector<addr_t, addr_t>::Entry *containing_section =
              section_ranges.FindEntryThatContains(curr_base_addr);

          // Use the end of the section as the default max size of the symbol
          addr_t sym_size = 0;
          if (containing_section) {
            sym_size =
                containing_section->GetByteSize() -
                (entry->GetRangeBase() - containing_section->GetRangeBase());
          }

          for (size_t j = i; j < num_entries; j++) {
            FileRangeToIndexMap::Entry *next_entry =
                m_file_addr_to_index.GetMutableEntryAtIndex(j);
            addr_t next_base_addr = next_entry->GetRangeBase();
            if (next_base_addr > curr_base_addr) {
              addr_t size_to_next_symbol = next_base_addr - curr_base_addr;

              // Take the difference between this symbol and the next one as
              // its size, if it is less than the size of the section.
              if (sym_size == 0 || size_to_next_symbol < sym_size) {
                sym_size = size_to_next_symbol;
              }
              break;
            }
          }

          if (sym_size > 0) {
            entry->SetByteSize(sym_size);
            Symbol &symbol = m_symbols[entry->data];
            symbol.SetByteSize(sym_size);
            symbol.SetSizeIsSynthesized(true);
          }
        }
      }

      // Sort again in case the range size changes the ordering
      m_file_addr_to_index.Sort();
    }
  }
}

void Symtab::Finalize() {
  EnsureSymbolsLoaded();
  std::lock_guard<std::recursive_mutex> guard(m_mutex);
  // Calculate the size of symbols inside InitAddressIndexes.
  InitAddressIndexes();
  // Shrink to fit the symbols so we don't waste memory
  m_symbols.shrink_to_fit();
}

Symbol *Symtab::FindSymbolAtFileAddress(addr_t file_addr) {
  EnsureSymbolsLoaded();
  std::lock_guard<std::recursive_mutex> guard(m_mutex);
  if (!m_file_addr_to_index_computed)
    InitAddressIndexes();

  const FileRangeToIndexMap::Entry *entry =
      m_file_addr_to_index.FindEntryStartsAt(file_addr);
  if (entry) {
    Symbol *symbol = SymbolAtIndex(entry->data);
    if (symbol->GetFileAddress() == file_addr)
      return symbol;
  }
  return nullptr;
}

Symbol *Symtab::FindSymbolContainingFileAddress(addr_t file_addr) {
  EnsureSymbolsLoaded();
  std::lock_guard<std::recursive_mutex> guard(m_mutex);

  if (!m_file_addr_to_index_computed)
    InitAddressIndexes();

  const FileRangeToIndexMap::Entry *entry =
      m_file_addr_to_index.FindEntryThatContains(file_addr);
  if (entry) {
    Symbol *symbol = SymbolAtIndex(entry->data);
    if (symbol->ContainsFileAddress(file_addr))
      return symbol;
  }
  return nullptr;
}

void Symtab::ForEachSymbolContainingFileAddress(
    addr_t file_addr, std::function<bool(Symbol *)> const &callback) {
  EnsureSymbolsLoaded();
  std::lock_guard<std::recursive_mutex> guard(m_mutex);

  if (!m_file_addr_to_index_computed)
    InitAddressIndexes();

  std::vector<uint32_t> all_addr_indexes;

  // Get all symbols with file_addr
  const size_t addr_match_count =
      m_file_addr_to_index.FindEntryIndexesThatContain(file_addr,
                                                       all_addr_indexes);

  for (size_t i = 0; i < addr_match_count; ++i) {
    Symbol *symbol = SymbolAtIndex(all_addr_indexes[i]);
    if (symbol->ContainsFileAddress(file_addr)) {
      if (!callback(symbol))
        break;
    }
  }
}

void Symtab::SymbolIndicesToSymbolContextList(
    std::vector<uint32_t> &symbol_indexes, SymbolContextList &sc_list) {
  // No need to protect this call using m_mutex all other method calls are
  // already thread safe.

  const bool merge_symbol_into_function = true;
  size_t num_indices = symbol_indexes.size();
  if (num_indices > 0) {
    SymbolContext sc;
    sc.module_sp = m_objfile->GetModule();
    for (size_t i = 0; i < num_indices; i++) {
      sc.symbol = SymbolAtIndex(symbol_indexes[i]);
      if (sc.symbol)
        sc_list.AppendIfUnique(sc, merge_symbol_into_function);
    }
  }
}

static Symtab::BloomFilterKind GetBloomFilterKind(lldb::FunctionNameType type) {
  switch (type) {
  case lldb::eFunctionNameTypeBase:
    return Symtab::eBloomFilterBaseNames;
  case lldb::eFunctionNameTypeMethod:
    return Symtab::eBloomFilterMethodNames;
  case lldb::eFunctionNameTypeSelector:
    return Symtab::eBloomFilterSelectors;
  default:
    return Symtab::eBloomFilterFullNames;
  }
}

// The name indexes that FindFunctionSymbols() searches for each name type: a
// base or full name lookup searches the full name index, and a base, method or
// selector lookup searches that type's own index too.  GetBloomFilterMask()
// must select the filters of the same indexes, or a lookup could skip a name
// that is in one of them.
static constexpr uint32_t kTypesLookedUpInFullNames =
    lldb::eFunctionNameTypeBase | lldb::eFunctionNameTypeFull;

static constexpr lldb::FunctionNameType kTypesLookedUpInOwnIndex[] = {
    lldb::eFunctionNameTypeBase, lldb::eFunctionNameTypeMethod,
    lldb::eFunctionNameTypeSelector};

static uint32_t GetBloomFilterMask(uint32_t name_type_mask) {
  uint32_t filter_mask = 0;
  if (name_type_mask & kTypesLookedUpInFullNames)
    filter_mask |= 1u << GetBloomFilterKind(lldb::eFunctionNameTypeNone);
  for (lldb::FunctionNameType type : kTypesLookedUpInOwnIndex)
    if (name_type_mask & type)
      filter_mask |= 1u << GetBloomFilterKind(type);
  return filter_mask;
}

void Symtab::FindFunctionSymbols(ConstString name, uint32_t name_type_mask,
                                 SymbolContextList &sc_list) {
  std::vector<uint32_t> symbol_indexes;

  // eFunctionNameTypeAuto should be pre-resolved by a call to
  // Module::LookupInfo::LookupInfo()
  assert((name_type_mask & eFunctionNameTypeAuto) == 0);

  if (!PrepareForNameLookup(name, GetBloomFilterMask(name_type_mask)))
    return;

  if (name_type_mask & kTypesLookedUpInFullNames) {
    std::vector<uint32_t> temp_symbol_indexes;
    FindAllSymbolsWithNameAndType(name, eSymbolTypeAny, temp_symbol_indexes);

    unsigned temp_symbol_indexes_size = temp_symbol_indexes.size();
    if (temp_symbol_indexes_size > 0) {
      std::lock_guard<std::recursive_mutex> guard(m_mutex);
      for (unsigned i = 0; i < temp_symbol_indexes_size; i++) {
        SymbolContext sym_ctx;
        sym_ctx.symbol = SymbolAtIndex(temp_symbol_indexes[i]);
        if (sym_ctx.symbol) {
          switch (sym_ctx.symbol->GetType()) {
          case eSymbolTypeCode:
          case eSymbolTypeResolver:
          case eSymbolTypeReExported:
          case eSymbolTypeAbsolute:
            symbol_indexes.push_back(temp_symbol_indexes[i]);
            break;
          default:
            break;
          }
        }
      }
    }
  }

  std::lock_guard<std::recursive_mutex> guard(m_mutex);
  InitNameIndexes();

  for (lldb::FunctionNameType type : kTypesLookedUpInOwnIndex) {
    if (name_type_mask & type) {
      const auto &map = GetNameToSymbolIndexMap(type);

      const UniqueCStringMap<uint32_t>::Entry *match;
      for (match = map.FindFirstValueForName(name); match != nullptr;
           match = map.FindNextValueForName(match)) {
        symbol_indexes.push_back(match->value);
      }
    }
  }

  if (!symbol_indexes.empty()) {
    llvm::sort(symbol_indexes);
    symbol_indexes.erase(llvm::unique(symbol_indexes), symbol_indexes.end());
    SymbolIndicesToSymbolContextList(symbol_indexes, sc_list);
  }
}

const Symbol *Symtab::GetParent(Symbol *child_symbol) const {
  uint32_t child_idx = GetIndexForSymbol(child_symbol);
  if (child_idx != UINT32_MAX && child_idx > 0) {
    for (uint32_t idx = child_idx - 1; idx != UINT32_MAX; --idx) {
      const Symbol *symbol = SymbolAtIndex(idx);
      const uint32_t sibling_idx = symbol->GetSiblingIndex();
      if (sibling_idx != UINT32_MAX && sibling_idx > child_idx)
        return symbol;
    }
  }
  return nullptr;
}

/// Returns a hash of the names of the enabled language plugins.
///
/// The language plugins decide how symbol names are demangled and which base
/// names, method names and selectors are indexed, so a cached symbol table is
/// only valid for an LLDB with the same language plugins. The names are sorted
/// so the hash doesn't depend on the order in which plugins were registered,
/// and the hash function is stable across LLDB builds.
static uint32_t GetLanguagePluginsHash() {
  const llvm::SmallVector<RegisteredPluginInfo> plugins =
      PluginManager::GetLanguagePluginInfo();
  llvm::SmallVector<llvm::StringRef, 16> names;
  for (const RegisteredPluginInfo &info : plugins)
    if (info.enabled)
      names.push_back(info.name);
  llvm::sort(names);
  // The same as djbHash(join(names, ",")), without building the joined
  // string.  The hash is in cache file names, so it must not change.
  uint32_t hash = llvm::djbHash("");
  for (auto [i, name] : llvm::enumerate(names)) {
    if (i != 0)
      hash = llvm::djbHash(",", hash);
    hash = llvm::djbHash(name, hash);
  }
  return hash;
}

/// Return the index cache key for data of type \a kind made from \a objfile's
/// symbol table.  \a kind includes the version of that data's cache file
/// format.  The key has a hash of the enabled language plugins and, if there
/// is one, ObjectFile::GetSymtabSourcesHash(), as both decide which names the
/// data holds.
static std::string GetCacheKeyForKind(ObjectFile *objfile,
                                      llvm::StringRef kind) {
  std::string key;
  llvm::raw_string_ostream strm(key);
  // Symbol table can come from different object files for the same module. A
  // module can have one object file as the main executable and might have
  // another object file in a separate symbol file.
  strm << objfile->GetModule()->GetCacheKey() << "-" << kind << "-"
       << llvm::format_hex(objfile->GetCacheHash(), 10) << "-"
       << llvm::format_hex(GetLanguagePluginsHash(), 10);
  if (uint32_t sources_hash = objfile->GetSymtabSourcesHash())
    strm << "-" << llvm::format_hex(sources_hash, 10);
  return key;
}

// The version of the symbol table cache file's format.  Increment it when
// Symtab::Encode() or Symbol::Encode() changes what it writes, or a
// kSymtabFlag bit changes its meaning.  It is in the cache key, so lldb builds
// with different versions don't remove each other's files.
constexpr uint32_t CURRENT_CACHE_VERSION = 6;

std::string Symtab::GetCacheKey() {
  return GetCacheKeyForKind(
      m_objfile, ("symtab-v" + llvm::Twine(CURRENT_CACHE_VERSION)).str());
}

// Increment this when the Bloom filter cache file's format changes, or which
// names are in the filters: the names that ObjectFile plug-ins give symbols,
// or the names that InitNameIndexes() indexes for them.  It is in the cache
// key, as is BloomFilter::kFormatVersion, so lldb versions that differ in
// either don't remove each other's files.
constexpr uint32_t kBloomFilterCacheVersion = 1;

// Flags in the encoded symbol table and in the Bloom filter cache file.
constexpr uint32_t kSymtabFlagHasDebugMap = 1u << 0;
constexpr uint32_t kSymtabFlagHasSourceFiles = 1u << 1;
constexpr uint32_t kSymtabFlagHasFunctionStarts = 1u << 2;
constexpr uint32_t kSymtabFlagEntryPointHasNonSyntheticSymbol = 1u << 3;

std::string Symtab::GetBloomFilterCacheKey() {
  return GetCacheKeyForKind(
      m_objfile, ("bloomfilter-v" + llvm::Twine(kBloomFilterCacheVersion) +
                  "." + llvm::Twine(BloomFilter::kFormatVersion))
                     .str());
}

/// Return the cache for \a objfile's symbol table, or null if the settings say
/// not to cache it or it is a memory module read from a corefile.
static DataFileCache *GetSymtabCacheForObjectFile(ObjectFile *objfile) {
  Module::LLDBIndexType type = Module::LLDBIndexType::eLLDBIndexTypeSymtab;
  if (objfile->IsInMemory()) {
    if (objfile->GetDisableMemorySymtabCaching())
      return nullptr;
    type = Module::LLDBIndexType::eLLDBIndexTypeMemoryModuleSymtab;
  }
  return Module::GetIndexCache(type);
}

// Return the object file's path for logging, or its module's if it has none.
static FileSpec GetFileSpecForLog(ObjectFile *objfile) {
  if (const FileSpec &file_spec = objfile->GetFileSpec())
    return file_spec;
  if (ModuleSP module_sp = objfile->GetModule())
    return module_sp->GetFileSpec();
  return FileSpec();
}

/// Return true for a memory module whose Process has been destroyed.
///
/// Process::IsAlive() can't be used here: it locks the process's state while
/// the caller usually holds the module's mutex, and it runs Python for a
/// ScriptedProcess.  A Process that still exists but can't be read, because it
/// exited or we detached, makes the object file's reads fail, and the object
/// file marks the symbol table incomplete.
static bool IsMemoryModuleWithoutProcess(ObjectFile *objfile) {
  return objfile->IsInMemory() && !objfile->HasProcess();
}

bool Symtab::SourcesChangedSinceLoad() const {
  if (m_objfile->GetSymtabSourcesGeneration() == m_loaded_sources_generation)
    return false;
  LLDB_LOG(GetLog(LLDBLog::Symbols | LLDBLog::Modules),
           "Symtab: not saving the symbols or a Bloom filter of {0} to the "
           "index cache, the files that the symbols come from changed while "
           "they were loaded",
           GetFileSpecForLog(m_objfile));
  return true;
}

void Symtab::SaveToCache() {
  EnsureSymbolsLoaded();
  std::lock_guard<std::recursive_mutex> guard(m_mutex);
  DataFileCache *cache = GetSymtabCacheForObjectFile(m_objfile);
  if (!cache)
    return; // Caching is not enabled.

  if (IsMemoryModuleWithoutProcess(m_objfile)) {
    LLDB_LOG(GetLog(LLDBLog::Symbols | LLDBLog::Modules),
             "Symtab: not saving the symbol table of the memory module {0} "
             "to the index cache, its process is gone",
             GetFileSpecForLog(m_objfile));
    return;
  }
  if (m_incomplete) {
    LLDB_LOG(GetLog(LLDBLog::Symbols | LLDBLog::Modules),
             "Symtab: not saving the symbol table of {0} to the index cache, "
             "the object file couldn't read all of it",
             GetFileSpecForLog(m_objfile));
    return;
  }

  LLDB_LOG(GetLog(LLDBLog::Symbols | LLDBLog::Modules),
           "Symtab: saving the symbol table of {0} to the index cache",
           GetFileSpecForLog(m_objfile));
  // Init the name indexes so we can cache them as well.
  InitNameIndexes();
  // Don't cache a symbol table without names, which includes one with only
  // unnamed synthetic symbols.  An object file plug-in may have failed to read
  // a memory module's symbols without marking the table incomplete, and later
  // sessions would reuse it empty.
  if (llvm::all_of(m_name_to_symbol_indices,
                   [](const auto &pair) { return pair.second.IsEmpty(); })) {
    LLDB_LOG(GetLog(LLDBLog::Symbols | LLDBLog::Modules),
             "Symtab: not saving the symbol table of {0} to the index cache, "
             "it has no names",
             GetFileSpecForLog(m_objfile));
    return;
  }
  // The cache file is in the host's byte order, as LoadFromCache() and
  // CheckSymtabCacheFileMatches() decode it.
  DataEncoder file(endian::InlHostByteOrder(), /*addr_size=*/8);
  // Encode will return false if the symbol table's object file doesn't have
  // anything to make a signature from.
  if (!Encode(file))
    return;
  // The name indexes took a while to build, enough for the files that the
  // symbols come from to change, so check after making the key.
  const std::string key = GetCacheKey();
  if (SourcesChangedSinceLoad())
    return;
  if (cache->SetCachedData(key, file.GetData()))
    SetWasSavedToCache();
}

// Each of the kNumBloomFilters filters gets a share of the 0.01% false
// positive rate, as a name lookup can check all of them.
constexpr double kBloomFilterFalsePositiveRate =
    1e-4 / static_cast<double>(Symtab::kNumBloomFilters);

Symtab::BloomFilters Symtab::BuildBloomFilters(double false_positive_rate) {
  EnsureSymbolsLoaded();
  std::lock_guard<std::recursive_mutex> guard(m_mutex);
  InitNameIndexes();
  return BuildBloomFiltersFromNameIndexes(false_positive_rate);
}

Symtab::BloomFilters
Symtab::BuildBloomFiltersFromNameIndexes(double false_positive_rate,
                                         size_t *num_names_out) const {
  // Each filter is sized for the distinct names in its index.  The index is
  // sorted, so a name is new unless it is the last one counted.  The first
  // pass marks the entries to insert, so the second doesn't read the symbols
  // again.
  size_t num_entries = 0;
  for (const auto &pair : m_name_to_symbol_indices)
    num_entries += pair.second.GetSize();
  llvm::BitVector inserts_name(num_entries);
  std::array<size_t, kNumBloomFilters> num_names{};
  size_t entry_index = 0;
  for (const auto &pair : m_name_to_symbol_indices) {
    assert(llvm::is_sorted(pair.second,
                           [](const auto &lhs, const auto &rhs) {
                             return uintptr_t(lhs.cstring.GetCString()) <
                                    uintptr_t(rhs.cstring.GetCString());
                           }) &&
           "the name indexes must be sorted by name");
    const BloomFilterKind kind = GetBloomFilterKind(pair.first);
    ConstString last_name;
    for (const auto &entry : pair.second) {
      const size_t index = entry_index++;
      if (entry.cstring == last_name)
        continue;
      const Symbol &symbol = m_symbols[entry.value];
      // Leave out undefined symbols that aren't weak, so that while the
      // symbols are deferred, name lookups don't find them.  Most modules
      // refer to the same common ones, like malloc, and a lookup of one would
      // load the symbols of every module that does.  Weak ones stay in: an
      // expression that uses one that nothing defines gets a null address
      // only if a lookup finds it, see ExternalSymbolResolver.
      if (symbol.GetType() == eSymbolTypeUndefined && !symbol.IsWeak())
        continue;
      last_name = entry.cstring;
      inserts_name.set(index);
      ++num_names[kind];
    }
  }

  BloomFilters filters;
  for (uint32_t kind = 0; kind < kNumBloomFilters; ++kind)
    filters[kind] = BloomFilter(num_names[kind], false_positive_rate);
  if (num_names_out)
    *num_names_out = llvm::sum_of(num_names);
  // The name indexes haven't changed, so the entries are in the same order.
  entry_index = 0;
  for (const auto &pair : m_name_to_symbol_indices) {
    BloomFilter &filter = filters[GetBloomFilterKind(pair.first)];
    for (const auto &entry : pair.second)
      if (inserts_name.test(entry_index++))
        filter.Insert(entry.cstring.GetStringRef());
  }
  return filters;
}

static DataFileCache *GetBloomFilterCacheForObjectFile(ObjectFile *objfile) {
  // Don't defer the symbols of relocatable object files: DWARF indexing
  // threads can relocate their sections using the symbol table, see
  // ObjectFileELF::RelocateSection(), while another thread holds the module's
  // mutex and waits for them, see SymbolFileDWARF::PreloadSymbols().
  // RelocatesSectionsUsingSymbols() also covers separate debug files, which
  // SymbolVendorELF makes eTypeDebugInfo.
  if (objfile->GetType() == ObjectFile::eTypeObjectFile ||
      objfile->RelocatesSectionsUsingSymbols())
    return nullptr;
  return Module::GetIndexCache(
      Module::LLDBIndexType::eLLDBIndexTypeBloomFilter);
}

/// The Bloom filter cache file is encoded as follows:
///
/// uint32_t version;      // kBloomFilterCacheVersion
/// uint32_t num_symbols;  // The number of symbols in the symbol table.
/// uint32_t flags;        // kSymtabFlagHasDebugMap, kSymtabFlagHasSourceFiles,
///                        // kSymtabFlagHasFunctionStarts,
///                        // kSymtabFlagEntryPointHasNonSyntheticSymbol
/// Signature signature;   // The object file's UUID and modification times.
/// BloomFilter filters[kNumBloomFilters]; // In BloomFilterKind order.  Each
///                        // one aligns its words to 8 bytes from the start of
///                        // the file, so the file can be memory mapped.
///
/// The file is in the host's byte order, so that a mapped file's filters can
/// be used in place.
///
/// This encodes everything before the filters, and SavePendingBloomFilter()
/// appends the filters once the name indexes are built.
void Symtab::SaveBloomFilterToCache() {
  DataFileCache *cache = GetBloomFilterCacheForObjectFile(m_objfile);
  if (!cache)
    return; // Disabled, or not for this kind of object file.
  // An incomplete symbol table's filter would rule out its missing names.
  if (m_incomplete) {
    LLDB_LOG(GetLog(LLDBLog::Symbols | LLDBLog::Modules),
             "Symtab: not saving a Bloom filter of the symbol table of {0} to "
             "the index cache, the object file couldn't read all of the "
             "symbol table",
             GetFileSpecForLog(m_objfile));
    return;
  }

  // Read the language plug-ins' hash before making the key: if the plug-ins
  // change in between, SavePendingBloomFilter() sees that the hash is older
  // than the key.  SetCachedData() never replaces a file, so stop if the cache
  // has one.
  const uint32_t language_plugins_hash = GetLanguagePluginsHash();
  const std::string key = GetBloomFilterCacheKey();
  if (SourcesChangedSinceLoad())
    return;
  if (cache->HasCachedData(key)) {
    SetStateFlags(lldb::eSymtabStateHasCachedBloomFilter);
    return;
  }

  DataEncoder file(endian::InlHostByteOrder(), /*addr_size=*/8);
  file.AppendU32(kBloomFilterCacheVersion);
  file.AppendU32(m_symbols.size());
  uint32_t flags = 0;
  if (HasDebugMap())
    flags |= kSymtabFlagHasDebugMap;
  if (HasSourceFiles())
    flags |= kSymtabFlagHasSourceFiles;
  if (HasFunctionStarts())
    flags |= kSymtabFlagHasFunctionStarts;
  if (EntryPointHasNonSyntheticSymbol())
    flags |= kSymtabFlagEntryPointHasNonSyntheticSymbol;
  file.AppendU32(flags);
  CacheSignature signature(m_objfile);
  // Encode() fails without a UUID, so such a file gets no Bloom filter.
  if (!signature.Encode(file))
    return;
  llvm::ArrayRef<uint8_t> header = file.GetData();
  m_pending_bloom_filter = PendingBloomFilter{
      key, std::vector<uint8_t>(header.begin(), header.end()),
      language_plugins_hash};
  if (m_name_indexes_computed)
    SavePendingBloomFilter();
}

void Symtab::SavePendingBloomFilter() {
  std::optional<PendingBloomFilter> pending;
  std::swap(pending, m_pending_bloom_filter);
  if (!pending)
    return;
  // The settings can change while the name indexes are built: save to the
  // cache that they name now.  Nothing to do if Bloom filters are off now.
  DataFileCache *cache = GetBloomFilterCacheForObjectFile(m_objfile);
  if (!cache)
    return;
  if (cache->HasCachedData(pending->key)) {
    // Another lldb, or another module for the same file, saved the filters
    // since.
    SetStateFlags(lldb::eSymtabStateHasCachedBloomFilter);
    return;
  }
  if (pending->language_plugins_hash != GetLanguagePluginsHash()) {
    LLDB_LOG(GetLog(LLDBLog::Symbols | LLDBLog::Modules),
             "Symtab: not saving the Bloom filter {0}, the language plug-ins "
             "changed since the symbols were loaded, so its names would be "
             "the wrong ones for its key",
             pending->key);
    return;
  }
  size_t num_names = 0;
  const BloomFilters filters = BuildBloomFiltersFromNameIndexes(
      kBloomFilterFalsePositiveRate, &num_names);
  // Filters without names would rule out every name, even in a later session
  // that can read symbols that this one couldn't, like a live process after a
  // corefile that left out __LINKEDIT: the cache key is the same.
  if (num_names == 0) {
    LLDB_LOG(GetLog(LLDBLog::Symbols | LLDBLog::Modules),
             "Symtab: not saving the Bloom filter {0}, the symbol table has "
             "no names to put in it",
             pending->key);
    return;
  }
  DataEncoder file(endian::InlHostByteOrder(), /*addr_size=*/8);
  // The filters align their words to the start of the file, so encode them
  // after the header, in the same encoder.
  file.AppendData(llvm::ArrayRef<uint8_t>(pending->header));
  for (const BloomFilter &filter : filters)
    filter.Encode(file);
  // SetCachedData() also fails if another LLDB saved the filter in the
  // meantime.
  if (cache->SetCachedData(pending->key, file.GetData()) ||
      cache->HasCachedData(pending->key))
    SetStateFlags(lldb::eSymtabStateHasCachedBloomFilter);
}

bool Symtab::LoadBloomFilterFromCache() {
  DataFileCache *cache = GetBloomFilterCacheForObjectFile(m_objfile);
  if (!cache)
    return false; // Disabled, or not for this kind of object file.

  Log *log = GetLog(LLDBLog::Symbols | LLDBLog::Modules);
  // Read the generations before the key, so that PrepareForNameLookup()
  // notices a later change of the symbols' files or of the language plug-ins.
  const uint32_t sources_generation = m_objfile->GetSymtabSourcesGeneration();
  const uint64_t plugin_generation =
      PluginManager::GetLanguagePluginsGeneration();
  const uint32_t plugins_hash = GetLanguagePluginsHash();
  const std::string key = GetBloomFilterCacheKey();
  std::shared_ptr<const llvm::MemoryBuffer> buffer_sp =
      cache->MapOrReadCachedData(key);
  if (!buffer_sp)
    return false;
  DataExtractor data(buffer_sp->getBufferStart(), buffer_sp->getBufferSize(),
                     endian::InlHostByteOrder(), /*addr_size=*/8);
  lldb::offset_t offset = 0;
  const uint32_t version = data.GetU32(&offset);
  const uint32_t num_symbols = data.GetU32(&offset);
  const uint32_t flags = data.GetU32(&offset);
  const bool has_debugmap = (flags & kSymtabFlagHasDebugMap) != 0;
  const bool has_source_files = (flags & kSymtabFlagHasSourceFiles) != 0;
  const bool has_function_starts = (flags & kSymtabFlagHasFunctionStarts) != 0;
  const bool entry_point_has_non_synthetic_symbol =
      (flags & kSymtabFlagEntryPointHasNonSyntheticSymbol) != 0;
  CacheSignature signature;
  BloomFilters filters;
  auto decode_filters = [&]() {
    for (BloomFilter &filter : filters)
      if (!filter.Decode(data, &offset, buffer_sp))
        return false;
    return true;
  };
  // Unmap the file before removing it, or a failed removal would stop
  // SetCachedData() from ever replacing the bad file.
  auto remove_file = [&]() {
    for (BloomFilter &filter : filters)
      filter.Clear();
    buffer_sp.reset();
    cache->RemoveCacheFile(key);
  };
  // The versions are in the cache key, so only a corrupt file has another.
  std::string problem;
  if (!data.ValidOffsetForDataOfSize(0, 3 * sizeof(uint32_t)))
    problem = "is truncated";
  else if (version != kBloomFilterCacheVersion)
    problem = llvm::formatv("has version {0} rather than {1}, so it is corrupt",
                            version, kBloomFilterCacheVersion)
                  .str();
  else if (!signature.Decode(data, &offset))
    problem = "is corrupt or truncated: its signature can't be decoded";
  else if (CacheSignature(m_objfile) != signature)
    problem = "has a signature that doesn't match the object file (it was "
              "probably rebuilt)";
  else if (!decode_filters())
    problem = "is corrupt or truncated: its Bloom filters can't be decoded";
  if (!problem.empty()) {
    LLDB_LOG(log,
             "Symtab: the Bloom filter cache file for {0} {1}, removing it so "
             "that it is replaced",
             GetFileSpecForLog(m_objfile), problem);
    remove_file();
    return false;
  }

  // MapOrReadCachedData() marked the Bloom filter's file as used, so pruning
  // keeps it.  A file module's symbol table cache file isn't read until the
  // symbols are loaded, so pruning can remove it: a file module's symbols can
  // always be parsed again.  A memory module's is checked below, which marks
  // it as used too.

  // A memory module's symbols are expensive to read, and its process might not
  // be readable by the time a lookup needs them, so when its symbol table is
  // cached, a deferred load reads that cache file.  Only defer if the file is
  // there and has the symbols that the filter was built from.  If not, remove
  // the Bloom filter and symbol table cache files and read the symbols now,
  // while the process can be read, so that both are rebuilt from the same read:
  // when they differ, either one could be from an incomplete read.  A file that
  // exists but can't be read might be readable later, so keep both then.
  // Without symbol table caching, the filter alone defers loading.
  std::optional<CacheFile> symtab_cache_file;
  if (m_objfile->IsInMemory()) {
    if (DataFileCache *symtab_cache = GetSymtabCacheForObjectFile(m_objfile)) {
      symtab_cache_file = CacheFile{symtab_cache, GetCacheKey()};
      bool unreadable = false;
      if (llvm::Error error = CheckSymtabCacheFileMatches(
              *symtab_cache_file, num_symbols, flags, unreadable)) {
        // Convert the error even if logging is off, it must be consumed.
        const std::string reason = llvm::toString(std::move(error));
        if (unreadable) {
          LLDB_LOG(log,
                   "Symtab: not deferring loading the symbols of the memory "
                   "module {0}, {1}, keeping its Bloom filter and symbol "
                   "table cache file, and reading the symbols from the "
                   "process",
                   GetFileSpecForLog(m_objfile), reason);
          return false;
        }
        LLDB_LOG(log,
                 "Symtab: not deferring loading the symbols of the memory "
                 "module {0}, {1}, removing its Bloom filter and symbol table "
                 "cache file, so that both are rebuilt from the symbols that "
                 "are read now",
                 GetFileSpecForLog(m_objfile), reason);
        remove_file();
        symtab_cache->RemoveCacheFile(symtab_cache_file->key);
        return false;
      }
    }
  }

  LLDB_LOG_VERBOSE(
      log,
      "Symtab: loaded the Bloom filter for {8} (bits for full, base, "
      "method, selector names): {0}, {1}, {2}, {3}; {4} hashes, {5} "
      "symbols, has_debugmap={6}, has_source_files={7}",
      filters[eBloomFilterFullNames].GetNumBits(),
      filters[eBloomFilterBaseNames].GetNumBits(),
      filters[eBloomFilterMethodNames].GetNumBits(),
      filters[eBloomFilterSelectors].GetNumBits(),
      filters[eBloomFilterFullNames].GetNumHashes(), num_symbols, has_debugmap,
      has_source_files, GetFileSpecForLog(m_objfile));
  std::lock_guard<std::recursive_mutex> guard(m_mutex);
  m_bloom_filters = std::move(filters);
  SetStateFlags(lldb::eSymtabStateHasCachedBloomFilter);
  m_deferred_num_symbols = num_symbols;
  m_deferred_has_debugmap = has_debugmap;
  m_deferred_has_source_files = has_source_files;
  m_deferred_has_function_starts = has_function_starts;
  m_deferred_entry_point_has_non_synthetic_symbol =
      entry_point_has_non_synthetic_symbol;
  m_deferred_bloom_filter_key = key;
  m_deferred_sources_generation = sources_generation;
  m_deferred_language_plugin_generation = plugin_generation;
  m_deferred_language_plugins_hash = plugins_hash;
  m_deferred_bloom_filter_cache = cache;
  m_deferred_symtab_cache_file = std::move(symtab_cache_file);
  // SymtabSourcesChanged() can defer the same symbols again.
  if (!m_deferred_load_stats)
    m_deferred_load_stats.emplace();
  m_symbols_loaded = false;
  return true;
}

bool Symtab::PrepareForNameLookup(ConstString name, uint32_t filter_mask) {
  // On the loading thread, the object file looks up names it has added so far.
  if (m_symbols_loaded || IsLoadingSymbolsOnThisThread())
    return true;
  // Don't trust the filter if the files that the symbols come from changed:
  // it might not be for them, and SymtabSourcesChanged() might be waiting for
  // a mutex that this thread holds.  Nor if the enabled language plug-ins
  // changed.  Load the symbols instead.
  bool filter_unusable = false;
  {
    // A load locks the module's mutex first, so m_mutex must be unlocked by
    // then.
    std::lock_guard<std::recursive_mutex> guard(m_mutex);
    // Another thread might have loaded the symbols while we waited.
    if (m_symbols_loaded)
      return true;
    filter_unusable = m_deferred_sources_generation !=
                      m_objfile->GetSymtabSourcesGeneration();
    // The name indexes use the language plug-ins that are enabled when they
    // are built, so a filter made for other plug-ins can lack names.  Only
    // hash the plug-ins if their generation changed, which is rare.
    const uint64_t plugin_generation =
        PluginManager::GetLanguagePluginsGeneration();
    if (plugin_generation != m_deferred_language_plugin_generation) {
      if (GetLanguagePluginsHash() != m_deferred_language_plugins_hash)
        filter_unusable = true;
      else
        m_deferred_language_plugin_generation = plugin_generation;
    }
    // Synthetic symbols' names are made up on demand, so no filter has them.
    if (!filter_unusable &&
        !name.GetStringRef().starts_with(Symbol::GetSyntheticSymbolPrefix())) {
      const uint64_t hash = BloomFilter::Hash(name.GetStringRef());
      bool may_contain = false;
      for (uint32_t kind = 0; kind < kNumBloomFilters && !may_contain; ++kind)
        may_contain = (filter_mask & (1u << kind)) &&
                      m_bloom_filters[kind].MayContainHash(hash);
      if (!may_contain)
        return false;
    }
  }
  LoadDeferredSymbols(/*caller=*/"PrepareForNameLookup",
                      filter_unusable ? llvm::StringRef()
                                      : name.GetStringRef());
  return true;
}

void Symtab::LoadSymbols() {
  // Keep the module alive while loading; a deferred load can find it gone.
  ModuleSP module_sp = m_objfile->GetModule();
  if (!module_sp)
    return;
  std::lock_guard<std::recursive_mutex> guard(m_mutex);
  Log *log = GetLog(LLDBLog::Symbols | LLDBLog::Modules);
  // If the symbols' source files change while they are loaded, like when
  // SymbolVendorELF finds a separate debug file, the symbols and the cache keys
  // might not match, so save nothing.
  m_loaded_sources_generation = m_objfile->GetSymtabSourcesGeneration();
  if (LoadFromCache()) {
    LLDB_LOG(log,
             "Symtab: loaded the symbol table ({0} symbols) for {1} from the "
             "index cache",
             m_symbols.size(), GetFileSpecForLog(m_objfile));
    // The cache might not have a Bloom filter for this symbol table yet.
    if (!SourcesChangedSinceLoad())
      SaveBloomFilterToCache();
    return;
  }
  LLDB_LOG(log, "Symtab: parsing the full symbol table for {0}",
           GetFileSpecForLog(m_objfile));
  {
    ElapsedTime elapsed(module_sp->GetSymtabParseTime());
    m_objfile->ParseSymtab(*this);
    SetWasParsedFromObjectFile();
    Finalize();
  }
  LLDB_LOG(log, "Symtab: parsed the full symbol table ({0} symbols) for {1}",
           m_symbols.size(), GetFileSpecForLog(m_objfile));
  if (SourcesChangedSinceLoad())
    return;
  SaveToCache();
  // Like SaveToCache(), don't save a filter once a memory module's process is
  // gone.  Symbols loaded from the cache, above, were complete when saved.
  if (GetBloomFilterCacheForObjectFile(m_objfile) &&
      !IsMemoryModuleWithoutProcess(m_objfile))
    SaveBloomFilterToCache();
}

namespace {
struct DeferredLoadDeadlockCheck {
  // Builds with assertions are slower, and stop with a fatal error at the
  // timeout, so give them longer.
#ifdef NDEBUG
  static constexpr std::chrono::milliseconds g_default_timeout =
      std::chrono::seconds(60);
#else
  static constexpr std::chrono::milliseconds g_default_timeout =
      std::chrono::seconds(240);
#endif
  std::mutex mutex;
  std::chrono::milliseconds timeout = g_default_timeout;
  std::function<void(llvm::StringRef message)> handler;
};
} // namespace

// Never destroyed, like other globals that threads can still use as LLDB exits.
static DeferredLoadDeadlockCheck &GetDeferredLoadDeadlockCheck() {
  static DeferredLoadDeadlockCheck *g_check = new DeferredLoadDeadlockCheck();
  return *g_check;
}

void Symtab::SetDeferredLoadDeadlockCheckForTesting(
    std::chrono::milliseconds timeout,
    std::function<void(llvm::StringRef message)> handler) {
  DeferredLoadDeadlockCheck &check = GetDeferredLoadDeadlockCheck();
  std::lock_guard<std::mutex> guard(check.mutex);
  check.timeout = timeout;
  check.handler = std::move(handler);
}

void Symtab::ResetDeferredLoadDeadlockCheckForTesting() {
  SetDeferredLoadDeadlockCheckForTesting(
      DeferredLoadDeadlockCheck::g_default_timeout, nullptr);
}

/// Locks \a module's mutex, to load its symbol table's deferred symbols.
///
/// A Debugger::GetThreadPool() worker deadlocks here if another thread holds
/// the module's mutex while it waits for the worker's task, see
/// Module::GetMutex().  Only modules with a cached Bloom filter get here, so
/// rather than hang without a trace, a worker that can't lock the mutex for a
/// long time reports a probable deadlock.  Other threads just wait.
static std::unique_lock<std::recursive_mutex>
LockModuleForDeferredLoad(Module &module) {
  std::unique_lock<std::recursive_mutex> lock(module.GetMutex(),
                                              std::try_to_lock);
  if (lock.owns_lock())
    return lock;
  if (Debugger::IsThreadPoolWorkerThread()) {
    std::chrono::milliseconds timeout;
    std::function<void(llvm::StringRef message)> handler;
    {
      DeferredLoadDeadlockCheck &check = GetDeferredLoadDeadlockCheck();
      std::lock_guard<std::mutex> guard(check.mutex);
      timeout = check.timeout;
      handler = check.handler;
    }
    // Block on the mutex rather than poll, so the worker wakes as soon as it is
    // unlocked.  A watchdog thread reports a worker that is still waiting at
    // the timeout.
    std::mutex watchdog_mutex;
    std::condition_variable watchdog_cv;
    bool locked = false;
    std::thread watchdog([&]() {
      {
        std::unique_lock<std::mutex> guard(watchdog_mutex);
        if (watchdog_cv.wait_for(guard, timeout, [&] { return locked; }))
          return;
      }
      const std::string message =
          llvm::formatv(
              "a thread pool worker has waited {0} ms for the mutex of "
              "module {1} to load the module's deferred symbols, so the "
              "thread that holds the mutex is probably waiting for this "
              "worker: don't hold a module's mutex while waiting for tasks "
              "that use its symbol table, see Module::GetMutex()",
              timeout.count(), module.GetFileSpec().GetPath())
              .str();
      {
        // The worker can get the lock while the message is made.
        std::lock_guard<std::mutex> guard(watchdog_mutex);
        if (locked)
          return;
      }
      if (handler) {
        handler(message);
        return;
      }
      LLDB_LOG(GetLog(LLDBLog::Symbols | LLDBLog::Modules), "{0}", message);
      // Every waiting worker logs its report, but warn the user only once per
      // process, whichever the module.
      static std::once_flag warned;
      Debugger::ReportWarning(
          llvm::formatv("LLDB may be hung: a thread pool worker has waited {0} "
                        "ms for the mutex of module {1} to load its symbols. "
                        "This is a bug in LLDB, please report it.",
                        timeout.count(), module.GetFileSpec().GetPath())
              .str(),
          /*debugger_id=*/std::nullopt, &warned);
      // Builds with assertions stop, so that testing catches it. Others let the
      // worker go on waiting, as it might not be a deadlock.
#ifndef NDEBUG
      llvm::report_fatal_error(llvm::Twine(message));
#endif
    });
    lock.lock();
    {
      std::lock_guard<std::mutex> guard(watchdog_mutex);
      locked = true;
    }
    watchdog_cv.notify_one();
    watchdog.join();
    return lock;
  }
  lock.lock();
  return lock;
}

void Symtab::LoadDeferredSymbols(const char *caller,
                                 llvm::StringRef matched_name) {
  // Lock the module's mutex before m_mutex: parsing the symbols locks the
  // module's mutex, like ObjectFileMachO::ParseSymtab() calling
  // Module::ResolveFileAddress(), and code that holds it calls into the symbol
  // table, like Module::GetNumCompileUnits() into HasSourceFiles().
  const auto start = std::chrono::steady_clock::now();
  ModuleSP module_sp = m_objfile->GetModule();
  std::unique_lock<std::recursive_mutex> module_guard;
  if (module_sp)
    module_guard = LockModuleForDeferredLoad(*module_sp);
  std::lock_guard<std::recursive_mutex> guard(m_mutex);
  const auto locked = std::chrono::steady_clock::now();
  // Another thread might have loaded the symbols while we waited, or this one
  // is loading them and the object file called back in.
  if (m_symbols_loaded || IsLoadingSymbolsOnThisThread())
    return;
  const bool has_bloom_filter =
      m_bloom_filters[eBloomFilterFullNames].IsValid();
  Log *log = GetLog(LLDBLog::Symbols | LLDBLog::Modules);
  if (matched_name.starts_with(Symbol::GetSyntheticSymbolPrefix()))
    LLDB_LOG_VERBOSE(
        log,
        "Symtab: \"{0}\" is a synthetic symbol name, which the Bloom "
        "filter doesn't cover, loading the full symbol table for {1}",
        matched_name, GetFileSpecForLog(m_objfile));
  else if (!matched_name.empty())
    LLDB_LOG_VERBOSE(
        log,
        "Symtab: the Bloom filter has a positive match for \"{0}\" in "
        "{1}, loading the full symbol table",
        matched_name, GetFileSpecForLog(m_objfile));
  else
    LLDB_LOG_VERBOSE(
        log,
        "Symtab: Symtab::{0}() needs the symbols, which the Bloom filter "
        "can't answer, loading the full symbol table for {1}",
        caller, GetFileSpecForLog(m_objfile));
  m_loading_thread = std::this_thread::get_id();
  LoadSymbols();
  // Until now, GetNumSymbols() and the flag accessors answered from the Bloom
  // filter's cache file, so a mismatch means the filter is out of date and
  // might rule out names that the symbols have.
  bool replace_bloom_filter = false;
  bool rebuild_bloom_filter = false;
  bool remove_symtab_cache_file = false;
  bool sources_changed = false;
  if (!module_sp)
    LLDB_LOG(log,
             "Symtab: can't load the deferred symbol table for {0}, its "
             "module is gone, so it is empty although its Bloom filter's "
             "cache file recorded {1} symbols",
             GetFileSpecForLog(m_objfile), m_deferred_num_symbols);
  else if (has_bloom_filter) {
    // On the loading thread, the accessors return the loaded values.
    std::string differences;
    auto compare = [&](llvm::StringRef name, auto loaded, auto recorded) {
      if (loaded == recorded)
        return;
      if (!differences.empty())
        differences += ", ";
      differences +=
          llvm::formatv("{0}={1} (recorded {2})", name, loaded, recorded).str();
    };
    compare("num_symbols", uint64_t(m_symbols.size()),
            uint64_t(m_deferred_num_symbols));
    compare("has_debugmap", HasDebugMap(), m_deferred_has_debugmap);
    compare("has_source_files", HasSourceFiles(), m_deferred_has_source_files);
    compare("has_function_starts", HasFunctionStarts(),
            m_deferred_has_function_starts);
    compare("entry_point_has_non_synthetic_symbol",
            EntryPointHasNonSyntheticSymbol(),
            m_deferred_entry_point_has_non_synthetic_symbol);
    if (!differences.empty()) {
      const bool loaded_from_cache =
          (GetState() & eSymtabStateLoadedFromCache) != 0;
      // A memory module's symbols might have been read incompletely, when the
      // filter was built or now, and there is no telling which, so remove the
      // filter rather than rebuild it, and the symbol table cache file too if
      // the symbols came from it.  The next session then reads the symbols
      // when it creates the module, and saves a new filter.  Other object files
      // are read from a file, so their filter is rebuilt from these symbols.
      //
      // Keep the filter if this read is the incomplete one: the symbols were
      // read from memory after the module's process was destroyed, or the
      // object file reported an incomplete read.  Also keep it, and the symbol
      // table cache file, if the cache key changed since the filter was
      // chosen: the symbols' files changed without SymtabSourcesChanged()
      // switching filters, or the enabled language plug-ins changed.  Then
      // they may be right for their own keys.  Save a filter for the new key
      // if there is none, unless this is a memory module.
      const bool in_memory = m_objfile->IsInMemory();
      sources_changed = m_deferred_bloom_filter_key != GetBloomFilterCacheKey();
      const bool read_without_process = in_memory && !loaded_from_cache &&
                                        IsMemoryModuleWithoutProcess(m_objfile);
      const bool read_incomplete = !loaded_from_cache && m_incomplete;
      replace_bloom_filter =
          !read_without_process && !read_incomplete && !sources_changed;
      rebuild_bloom_filter = !in_memory;
      remove_symtab_cache_file =
          in_memory && loaded_from_cache && !sources_changed;
      LLDB_LOG(log,
               "Symtab: the symbols loaded for {0} from {1} don't match what "
               "its Bloom filter's cache file recorded, which the symbol table "
               "answered with until now: {2}; {3}",
               GetFileSpecForLog(m_objfile),
               loaded_from_cache ? "the index cache" : "the object file",
               differences,
               sources_changed
                   ? "keeping the Bloom filter, which is for the files that "
                     "the symbols came from when it was chosen, not the ones "
                     "they came from now"
               : read_without_process
                   ? "keeping the Bloom filter, as the process can't be read, "
                     "so the symbols read now are incomplete"
               : read_incomplete
                   ? "keeping the Bloom filter, as the object file couldn't "
                     "read all of the symbols"
               : rebuild_bloom_filter ? "replacing the Bloom filter"
               : remove_symtab_cache_file
                   ? "removing the Bloom filter and the symbol table cache "
                     "file, so the next session reads the symbols again"
                   : "removing the Bloom filter, so the next session reads "
                     "the symbols again");
    }
  }
  const std::string deferred_bloom_filter_key = m_deferred_bloom_filter_key;
  DataFileCache *const deferred_bloom_filter_cache =
      m_deferred_bloom_filter_cache;
  const std::optional<CacheFile> deferred_symtab_cache_file =
      m_deferred_symtab_cache_file;
  ClearDeferredBloomFilter();
  m_symbols_loaded = true;
  // Only clear this after setting m_symbols_loaded: in between, this thread
  // would find the symbols neither loaded nor loading, and add them all again.
  m_loading_thread = std::thread::id();

  // Remove the out of date filter, which ClearDeferredBloomFilter() unmapped,
  // or later sessions would keep using it.
  if (replace_bloom_filter) {
    if (deferred_bloom_filter_cache)
      deferred_bloom_filter_cache->RemoveCacheFile(deferred_bloom_filter_key);
    ClearStateFlags(lldb::eSymtabStateHasCachedBloomFilter);
    if (rebuild_bloom_filter)
      SaveBloomFilterToCache();
    if (remove_symtab_cache_file && deferred_symtab_cache_file)
      deferred_symtab_cache_file->cache->RemoveCacheFile(
          deferred_symtab_cache_file->key);
  } else if (sources_changed && rebuild_bloom_filter) {
    SaveBloomFilterToCache();
  }

  if (m_deferred_load_stats) {
    using Seconds = std::chrono::duration<double>;
    m_deferred_load_stats->loaded = true;
    m_deferred_load_stats->time =
        Seconds(std::chrono::steady_clock::now() - start).count();
    m_deferred_load_stats->lock_wait_time = Seconds(locked - start).count();
    m_deferred_load_stats->reason = caller;
    m_deferred_load_stats->matched_name = matched_name.str();
    llvm::SmallString<64> thread_name;
    llvm::get_thread_name(thread_name);
    m_deferred_load_stats->thread =
        thread_name.empty()
            ? llvm::formatv("thread {0:x}", llvm::get_threadid()).str()
            : thread_name.str().str();
  }
}

std::optional<Symtab::DeferredLoadStats> Symtab::GetDeferredLoadStats() const {
  std::lock_guard<std::recursive_mutex> guard(m_mutex);
  return m_deferred_load_stats;
}

void Symtab::ClearDeferredBloomFilter() {
  for (BloomFilter &filter : m_bloom_filters)
    filter.Clear();
  m_deferred_num_symbols = 0;
  m_deferred_has_debugmap = false;
  m_deferred_has_source_files = false;
  m_deferred_has_function_starts = false;
  m_deferred_entry_point_has_non_synthetic_symbol = false;
  m_deferred_bloom_filter_key.clear();
  m_deferred_sources_generation = 0;
  m_deferred_language_plugin_generation = 0;
  m_deferred_language_plugins_hash = 0;
  m_deferred_bloom_filter_cache = nullptr;
  m_deferred_symtab_cache_file.reset();
}

void Symtab::SymtabSourcesChanged() {
  // Don't lock m_mutex for this: a parse in ObjectFile::GetSymtab() holds it
  // while it might wait for the module's mutex, which the caller might hold.
  if (m_symbols_loaded)
    return;
  ModuleSP module_sp = m_objfile->GetModule();
  if (!module_sp)
    return;
  // With the module's mutex held, no other thread is loading the symbols, and
  // others hold m_mutex only briefly.
  std::unique_lock<std::recursive_mutex> module_guard =
      LockModuleForDeferredLoad(*module_sp);
  std::lock_guard<std::recursive_mutex> guard(m_mutex);
  if (m_symbols_loaded || IsLoadingSymbolsOnThisThread())
    return;
  // Read before the key, like LoadBloomFilterFromCache() does.
  const uint32_t sources_generation = m_objfile->GetSymtabSourcesGeneration();
  if (GetBloomFilterCacheKey() == m_deferred_bloom_filter_key) {
    m_deferred_sources_generation = sources_generation;
    return;
  }
  ClearDeferredBloomFilter();
  // The old filter was for the old files. Loading the new files' filter, or
  // saving one for them, sets this again.
  ClearStateFlags(lldb::eSymtabStateHasCachedBloomFilter);
  if (LoadBloomFilterFromCache()) {
    LLDB_LOG(GetLog(LLDBLog::Symbols | LLDBLog::Modules),
             "Symtab: the files that the symbols of {0} come from changed, "
             "using their Bloom filter instead",
             GetFileSpecForLog(m_objfile));
    return;
  }
  LLDB_LOG(GetLog(LLDBLog::Symbols | LLDBLog::Modules),
           "Symtab: the files that the symbols of {0} come from changed, and "
           "there is no Bloom filter for them, loading the symbols",
           GetFileSpecForLog(m_objfile));
  LoadDeferredSymbols(/*caller=*/"SymtabSourcesChanged");
}

constexpr llvm::StringLiteral kIdentifierCStrMap("CMAP");

static void EncodeCStrMap(DataEncoder &encoder, ConstStringTable &strtab,
                          const UniqueCStringMap<uint32_t> &cstr_map) {
  encoder.AppendData(kIdentifierCStrMap);
  encoder.AppendU32(cstr_map.GetSize());
  for (const auto &entry: cstr_map) {
    // Make sure there are no empty strings.
    assert((bool)entry.cstring);
    encoder.AppendU32(strtab.Add(entry.cstring));
    encoder.AppendU32(entry.value);
  }
}

bool DecodeCStrMap(const DataExtractor &data, lldb::offset_t *offset_ptr,
                   const StringTableReader &strtab, uint32_t num_symbols,
                   UniqueCStringMap<uint32_t> &cstr_map) {
  // GetData() returns null if the file ends early.
  if (!data.ValidOffsetForDataOfSize(*offset_ptr, 4 + 4))
    return false;
  llvm::StringRef identifier((const char *)data.GetData(offset_ptr, 4), 4);
  if (identifier != kIdentifierCStrMap)
    return false;
  const uint32_t count = data.GetU32(offset_ptr);
  // A corrupt count must not cause a huge allocation: an entry is 4 + 4 bytes.
  if (count > data.BytesLeft(*offset_ptr) / (4 + 4))
    return false;
  cstr_map.Reserve(count);
  for (uint32_t i=0; i<count; ++i)
  {
    llvm::StringRef str(strtab.Get(data.GetU32(offset_ptr)));
    uint32_t value = data.GetU32(offset_ptr);
    // No empty strings in the name indexes in Symtab
    if (str.empty())
      return false;
    // Lookups and the Bloom filter build use this to index the symbols without
    // checking it.
    if (value >= num_symbols)
      return false;
    cstr_map.Append(ConstString(str), value);
  }
  // We must sort the UniqueCStringMap after decoding it since it is a vector
  // of UniqueCStringMap::Entry objects which contain a ConstString and type T.
  // ConstString objects are sorted by "const char *" and then type T and
  // the "const char *" are point values that will depend on the order in which
  // ConstString objects are created and in which of the 256 string pools they
  // are created in. So after we decode all of the entries, we must sort the
  // name map to ensure name lookups succeed. If we encode and decode within
  // the same process we wouldn't need to sort, so unit testing didn't catch
  // this issue when first checked in.
  cstr_map.Sort();
  return true;
}

constexpr llvm::StringLiteral kIdentifierSymbolTable("SYMB");

// If the size of the Symbol object changes, the serialized
// format likely also needs to change so the
// CURRENT_CACHE_VERSION number will need to be incremented.
#if __SIZEOF_POINTER__ == 8
static_assert(
    sizeof(lldb_private::Symbol) == 72,
    "Symbol size has changed, DataFileCache version likely needs updating");
#endif

/// The encoding format for the symbol table is as follows:
///
/// Signature signature;
/// ConstStringTable strtab;
/// Identifier four character code: 'SYMB'
/// uint32_t version;
/// uint32_t flags; // kSymtabFlagHasDebugMap, kSymtabFlagHasSourceFiles,
///                 // kSymtabFlagHasFunctionStarts,
///                 // kSymtabFlagEntryPointHasNonSyntheticSymbol
/// uint32_t num_symbols;
/// Symbol symbols[num_symbols];
/// uint8_t num_cstr_maps;
/// UniqueCStringMap<uint32_t> cstr_maps[num_cstr_maps]
bool Symtab::Encode(DataEncoder &encoder) const {
  // The symbols must be loaded, as a deferred symbol table would encode none.
  // Name indexes must be computed before calling this function.
  assert(m_symbols_loaded || IsLoadingSymbolsOnThisThread());
  assert(m_name_indexes_computed);

  // Encode the object file's signature
  CacheSignature signature(m_objfile);
  if (!signature.Encode(encoder))
    return false;
  ConstStringTable strtab;

  // Encode the symbol table into a separate encoder first. This allows us
  // gather all of the strings we will need in "strtab" as we will need to
  // write the string table out before the symbol table.
  DataEncoder symtab_encoder(encoder.GetByteOrder(),
                              encoder.GetAddressByteSize());
  symtab_encoder.AppendData(kIdentifierSymbolTable);
  // Encode the symtab data version.
  symtab_encoder.AppendU32(CURRENT_CACHE_VERSION);
  // Encode the values the object file plug-in found when it parsed the symbol
  // table, so they don't need to be calculated after decoding.
  uint32_t symtab_flags = 0;
  if (m_has_debug_map)
    symtab_flags |= kSymtabFlagHasDebugMap;
  if (HasSourceFiles())
    symtab_flags |= kSymtabFlagHasSourceFiles;
  if (m_has_function_starts)
    symtab_flags |= kSymtabFlagHasFunctionStarts;
  if (m_entry_point_has_non_synthetic_symbol)
    symtab_flags |= kSymtabFlagEntryPointHasNonSyntheticSymbol;
  symtab_encoder.AppendU32(symtab_flags);
  // Encode the number of symbols.
  symtab_encoder.AppendU32(m_symbols.size());
  // Encode the symbol data for all symbols.
  for (const auto &symbol: m_symbols)
    symbol.Encode(symtab_encoder, strtab);

  // Emit a byte for how many C string maps we emit. We will fix this up after
  // we emit the C string maps since we skip emitting C string maps if they are
  // empty.
  size_t num_cmaps_offset = symtab_encoder.GetByteSize();
  uint8_t num_cmaps = 0;
  symtab_encoder.AppendU8(0);
  for (const auto &pair: m_name_to_symbol_indices) {
    if (pair.second.IsEmpty())
      continue;
    ++num_cmaps;
    symtab_encoder.AppendU8(pair.first);
    EncodeCStrMap(symtab_encoder, strtab, pair.second);
  }
  if (num_cmaps > 0)
    symtab_encoder.PutU8(num_cmaps_offset, num_cmaps);

  // Now that all strings have been gathered, we will emit the string table.
  strtab.Encode(encoder);
  // Followed by the symbol table data.
  encoder.AppendData(symtab_encoder.GetData());
  return true;
}

/// Decode a symbol table cache file up to its symbols.  Return false unless
/// the signature matches \a objfile and the version is current.  The string
/// table's strings aren't read.
static bool
DecodeSymtabCacheHeader(ObjectFile *objfile, const DataExtractor &data,
                        lldb::offset_t *offset_ptr, StringTableReader &strtab,
                        uint32_t &symtab_flags, uint32_t &num_symbols) {
  CacheSignature signature;
  if (!signature.Decode(data, offset_ptr))
    return false;
  if (CacheSignature(objfile) != signature)
    return false;
  if (!strtab.Decode(data, offset_ptr))
    return false;

  // A file that ends early would read as a null identifier and zeros.
  if (!data.ValidOffsetForDataOfSize(*offset_ptr, 4 + 4 + 4 + 4))
    return false;
  llvm::StringRef identifier((const char *)data.GetData(offset_ptr, 4), 4);
  if (identifier != kIdentifierSymbolTable)
    return false;
  if (data.GetU32(offset_ptr) != CURRENT_CACHE_VERSION)
    return false;
  symtab_flags = data.GetU32(offset_ptr);
  num_symbols = data.GetU32(offset_ptr);
  return true;
}

bool Symtab::Decode(const DataExtractor &data, lldb::offset_t *offset_ptr) {
  if (!m_symbols_loaded && !IsLoadingSymbolsOnThisThread()) {
    LLDB_LOG(GetLog(LLDBLog::Symbols),
             "Symtab: not decoding into the symbol table of {0}, a Bloom "
             "filter deferred loading its symbols",
             GetFileSpecForLog(m_objfile));
    return false;
  }
  StringTableReader strtab;
  // Only set these once the symbol table has been decoded successfully.
  bool has_debug_map = false;
  bool has_source_files = false;
  bool has_function_starts = false;
  bool entry_point_has_non_synthetic_symbol = false;
  { // Scope for "elapsed" object below so it can measure the time parse.
    ElapsedTime elapsed(m_objfile->GetModule()->GetSymtabParseTime());
    uint32_t symtab_flags = 0;
    uint32_t num_symbols = 0;
    if (!DecodeSymtabCacheHeader(m_objfile, data, offset_ptr, strtab,
                                 symtab_flags, num_symbols))
      return false;
    has_debug_map = (symtab_flags & kSymtabFlagHasDebugMap) != 0;
    has_source_files = (symtab_flags & kSymtabFlagHasSourceFiles) != 0;
    has_function_starts = (symtab_flags & kSymtabFlagHasFunctionStarts) != 0;
    entry_point_has_non_synthetic_symbol =
        (symtab_flags & kSymtabFlagEntryPointHasNonSyntheticSymbol) != 0;
    if (num_symbols == 0) {
      m_has_debug_map = has_debug_map;
      m_has_source_files = has_source_files;
      m_has_function_starts = has_function_starts;
      m_entry_point_has_non_synthetic_symbol =
          entry_point_has_non_synthetic_symbol;
      return true;
    }
    // A corrupt count must not cause a huge allocation: Symbol::Encode()
    // writes at least 8 + 1 bytes per symbol.
    if (num_symbols > data.BytesLeft(*offset_ptr) / (8 + 1))
      return false;
    m_symbols.resize(num_symbols);
    SectionList *sections = m_objfile->GetModule()->GetSectionList();
    for (uint32_t i=0; i<num_symbols; ++i) {
      if (!m_symbols[i].Decode(data, offset_ptr, sections, strtab)) {
        // Don't leave partially decoded symbols behind for the caller to
        // parse the symbol table on top of.
        m_symbols.clear();
        return false;
      }
    }
  }

  { // Scope for "elapsed" object below so it can measure the time to index.
    ElapsedTime elapsed(m_objfile->GetModule()->GetSymtabIndexTime());
    // A file that ends here would read as having no name indexes.
    if (!data.ValidOffsetForDataOfSize(*offset_ptr, 1)) {
      m_symbols.clear();
      return false;
    }
    const uint8_t num_cstr_maps = data.GetU8(offset_ptr);
    for (uint8_t i=0; i<num_cstr_maps; ++i) {
      uint8_t type = data.GetU8(offset_ptr);
      auto cstr_map =
          m_name_to_symbol_indices.find((lldb::FunctionNameType)type);
      if (cstr_map == m_name_to_symbol_indices.end() ||
          !DecodeCStrMap(data, offset_ptr, strtab, m_symbols.size(),
                         cstr_map->second)) {
        // Don't leave decoded symbols or name indexes behind for the caller
        // to parse the symbol table on top of.
        m_symbols.clear();
        for (auto &pair : m_name_to_symbol_indices)
          pair.second.Clear();
        return false;
      }
    }
    m_name_indexes_computed = true;
    m_name_indexes_ever_built = true;
  }
  m_has_debug_map = has_debug_map;
  m_has_source_files = has_source_files;
  m_has_function_starts = has_function_starts;
  m_entry_point_has_non_synthetic_symbol = entry_point_has_non_synthetic_symbol;
  return true;
}

bool Symtab::LoadFromCache() {
  DataFileCache *cache;
  std::string key;
  // The file that matched the Bloom filter, whatever the settings say now.
  if (m_deferred_symtab_cache_file) {
    cache = m_deferred_symtab_cache_file->cache;
    key = m_deferred_symtab_cache_file->key;
  } else {
    cache = GetSymtabCacheForObjectFile(m_objfile);
    if (!cache)
      return false;
    key = GetCacheKey();
  }

  std::unique_ptr<llvm::MemoryBuffer> mem_buffer_up = cache->GetCachedData(key);
  if (!mem_buffer_up)
    return false;
  // The cache file is lldb's own data, in the host's byte order whatever the
  // object file's is, see SaveToCache().
  DataExtractor data(mem_buffer_up->getBufferStart(),
                     mem_buffer_up->getBufferSize(), endian::InlHostByteOrder(),
                     /*addr_size=*/8);
  lldb::offset_t offset = 0;
  const bool result = Decode(data, &offset);
  // SaveToCache won't overwrite an existing cache file, so remove any file
  // that can't be used or it will stop this symbol table from being cached.
  if (!result) {
    LLDB_LOG(GetLog(LLDBLog::Symbols | LLDBLog::Modules),
             "Symtab: the symbol table cache file for {0} can't be used, its "
             "signature doesn't match the object file (it was probably "
             "rebuilt) or it is out of date or corrupt, removing it so that "
             "it is replaced",
             GetFileSpecForLog(m_objfile));
    cache->RemoveCacheFile(key);
  }
  if (result)
    SetWasLoadedFromCache();
  return result;
}

llvm::Error Symtab::CheckSymtabCacheFileMatches(const CacheFile &file,
                                                uint32_t num_symbols,
                                                uint32_t flags,
                                                bool &unreadable) {
  unreadable = false;
  // Map it rather than read it: only the pages of the signature and the
  // headers are touched, as the string table's strings aren't read.
  std::shared_ptr<const llvm::MemoryBuffer> buffer_sp =
      file.cache->MapOrReadCachedData(file.key);
  if (!buffer_sp) {
    // MapOrReadCachedData() keeps a file that it can't map or read, as that
    // might be temporary, like a lack of address space.
    unreadable = file.cache->HasCachedData(file.key);
    return llvm::createStringError(
        unreadable ? "its symbol table's cache file can't be mapped or read"
                   : "its symbol table isn't in the index cache");
  }
  DataExtractor data(buffer_sp->getBufferStart(), buffer_sp->getBufferSize(),
                     endian::InlHostByteOrder(), /*addr_size=*/8);
  lldb::offset_t offset = 0;
  StringTableReader strtab;
  uint32_t symtab_flags = 0;
  uint32_t file_num_symbols = 0;
  if (!DecodeSymtabCacheHeader(m_objfile, data, &offset, strtab, symtab_flags,
                               file_num_symbols))
    return llvm::createStringError(
        "its symbol table's cache file can't be used, its signature doesn't "
        "match the object file or it is out of date or corrupt");
  if (file_num_symbols != num_symbols)
    return llvm::createStringError(
        "its symbol table's cache file has %u symbols, but its Bloom filter "
        "was built from %u",
        file_num_symbols, num_symbols);
  // Both files hold the same kSymtabFlag* bits.
  if (symtab_flags != flags)
    return llvm::createStringError(
        "its symbol table's cache file and its Bloom filter disagree about "
        "whether it has a debug map, source files, function starts or an "
        "entry point symbol");
  return llvm::Error::success();
}
