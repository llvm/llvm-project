//===-- Symtab.h ------------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SYMBOL_SYMTAB_H
#define LLDB_SYMBOL_SYMTAB_H

#include "lldb/Core/UniqueCStringMap.h"
#include "lldb/Symbol/Symbol.h"
#include "lldb/Utility/BloomFilter.h"
#include "lldb/Utility/RangeMap.h"
#include "lldb/lldb-private.h"
#include "llvm/Support/Error.h"
#include <array>
#include <atomic>
#include <chrono>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace lldb_private {

class Symtab {
public:
  typedef std::vector<uint32_t> IndexCollection;
  typedef UniqueCStringMap<uint32_t> NameToIndexMap;

  enum Debug {
    eDebugNo,  // Not a debug symbol
    eDebugYes, // A debug symbol
    eDebugAny
  };

  enum Visibility { eVisibilityAny, eVisibilityExtern, eVisibilityPrivate };

  Symtab(ObjectFile *objfile);
  ~Symtab();

  /// Builds the name indexes. Does nothing while the symbols are deferred.
  void PreloadSymbols();
  void Reserve(size_t count);
  Symbol *Resize(size_t count);
  uint32_t AddSymbol(const Symbol &symbol);

  /// The number of symbols. If loading the symbols is deferred, this is the
  /// number that the Bloom filter's cache file recorded, and doesn't load them.
  /// Once they are loaded it is the number that was loaded, which can differ
  /// (LoadDeferredSymbols() logs that and uses the loaded symbols). So a count
  /// taken before the symbols were loaded doesn't bound later SymbolAtIndex()
  /// calls.
  size_t GetNumSymbols() const;

  /// Set whether this symbol table has a debug map.
  ///
  /// A debug map is a set of symbols that refer to object files containing
  /// the debug information, such as the N_OSO entries in a Mach-O symbol
  /// table. Object file plug-ins whose formats have debug maps set this when
  /// they parse the symbol table, so clients can find out if it is worth
  /// searching the symbol table for those symbols without needing to iterate
  /// over all of the symbols themselves. This value is saved in the symbol
  /// table cache.
  ///
  /// AddSymbol() doesn't change this value, so code that adds debug map
  /// symbols after the symbol table is parsed, such as a SymbolFile's
  /// AddOrModifySymbols(), must call this as well.
  void SetHasDebugMap(bool has_debug_map);

  /// Check if this symbol table has a debug map, see SetHasDebugMap().
  ///
  /// This, HasSourceFiles(), HasFunctionStarts(),
  /// EntryPointHasNonSyntheticSymbol() and GetNumSymbols() don't load deferred
  /// symbols: the Bloom filter's cache file has the answers.
  ///
  /// \return
  ///   True if the object file plug-in found a debug map when it parsed this
  ///   symbol table, false otherwise.
  bool HasDebugMap() const;

  /// Set whether this symbol table contains any source file symbols.
  ///
  /// Object file plug-ins that know this when they parse the symbol table
  /// can set it, so HasSourceFiles() doesn't need to iterate over all of the
  /// symbols. This value is saved in the symbol table cache.
  void SetHasSourceFiles(bool has_source_files);

  /// Check if this symbol table contains any source file symbols.
  ///
  /// If the object file plug-in didn't set this value with
  /// SetHasSourceFiles(), it is calculated the first time it is requested and
  /// then cached. AddSymbol() updates the value, and Resize() clears it so it
  /// is calculated again. Modifying symbols directly, through the pointer
  /// returned by Resize() or SymbolAtIndex(), does not update the value.
  ///
  /// \return
  ///   True if any symbol is an eSymbolTypeSourceFile symbol, false otherwise.
  bool HasSourceFiles() const;

  /// Set by ObjectFile plug-ins when they parse the symbol table, if they used
  /// the object file's list of function starts to give every function a symbol
  /// at its start: where the object file has no symbol for a function, because
  /// it was stripped, the plug-in adds a synthetic one. ObjectFileMachO does
  /// this with LC_FUNCTION_STARTS and eh_frame. ObjectFileELF adds synthetic
  /// symbols for eh_frame functions as well, but doesn't set this: nothing
  /// needs to know, so false doesn't mean that there are no such symbols.
  void SetHasFunctionStarts(bool has_function_starts);

  /// See SetHasFunctionStarts().
  bool HasFunctionStarts() const;

  /// Set whether a non-synthetic symbol contains the executable's entry point:
  /// one that the object file defines, as opposed to a synthetic symbol or one
  /// that a symbol file adds later. Only ObjectFileELF sets this, for ET_EXEC
  /// files, so false doesn't mean that there is no such symbol.
  void
  SetEntryPointHasNonSyntheticSymbol(bool entry_point_has_non_synthetic_symbol);

  /// See SetEntryPointHasNonSyntheticSymbol().
  bool EntryPointHasNonSyntheticSymbol() const;

  /// ObjectFile plug-ins call this from ObjectFile::ParseSymtab() when they
  /// couldn't read all of the symbol table, for a reason that might not happen
  /// again, like unreadable process memory. The symbols are used, but neither
  /// they nor their Bloom filter are saved to the index cache. Don't call this
  /// for a corrupt or truncated file: it gives the same symbols every time.
  void SetIsIncomplete(bool incomplete) { m_incomplete = incomplete; }

  bool IsIncomplete() const { return m_incomplete; }

  void SectionFileAddressesChanged();

  void
  Dump(Stream *s, Target *target, SortOrder sort_type,
       Mangled::NamePreference name_preference = Mangled::ePreferDemangled);
  void Dump(Stream *s, Target *target, std::vector<uint32_t> &indexes,
            Mangled::NamePreference name_preference =
                Mangled::ePreferDemangled) const;
  uint32_t GetIndexForSymbol(const Symbol *symbol) const;

  /// Reserve(), Resize(), AddSymbol() and SymbolAtIndex() don't lock this
  /// mutex, so that callers that add or look at many symbols can lock it once.
  ///
  /// Lock order: the module's mutex, then this one, except while
  /// ObjectFile::GetSymtab() creates a symbol table whose symbols aren't
  /// deferred: it holds this mutex while ObjectFile::ParseSymtab() runs, which
  /// can lock the module's mutex. The first method that needs deferred symbols
  /// loads them, locking the module's mutex and then this one, so calling such
  /// a method with only this mutex locked can deadlock.
  /// ObjectFile::ParseSymtab() implementations don't need to lock anything:
  /// they are called with this mutex locked, and with the module's mutex locked
  /// too if the symbols were deferred.
  std::recursive_mutex &GetMutex() { return m_mutex; }
  Symbol *FindSymbolByID(lldb::user_id_t uid) const;
  Symbol *SymbolAtIndex(size_t idx);
  const Symbol *SymbolAtIndex(size_t idx) const;
  Symbol *FindSymbolWithType(lldb::SymbolType symbol_type,
                             Debug symbol_debug_type,
                             Visibility symbol_visibility, uint32_t &start_idx);
  /// Get the parent symbol for the given symbol.
  ///
  /// Many symbols in symbol tables are scoped by other symbols that
  /// contain one or more symbol. This function will look for such a
  /// containing symbol and return it if there is one.
  const Symbol *GetParent(Symbol *symbol) const;
  uint32_t AppendSymbolIndexesWithType(lldb::SymbolType symbol_type,
                                       std::vector<uint32_t> &indexes,
                                       uint32_t start_idx = 0,
                                       uint32_t end_index = UINT32_MAX) const;
  uint32_t AppendSymbolIndexesWithTypeAndFlagsValue(
      lldb::SymbolType symbol_type, uint32_t flags_value,
      std::vector<uint32_t> &indexes, uint32_t start_idx = 0,
      uint32_t end_index = UINT32_MAX) const;
  uint32_t AppendSymbolIndexesWithType(lldb::SymbolType symbol_type,
                                       Debug symbol_debug_type,
                                       Visibility symbol_visibility,
                                       std::vector<uint32_t> &matches,
                                       uint32_t start_idx = 0,
                                       uint32_t end_index = UINT32_MAX) const;
  uint32_t AppendSymbolIndexesWithName(ConstString symbol_name,
                                       std::vector<uint32_t> &matches);
  uint32_t AppendSymbolIndexesWithName(ConstString symbol_name,
                                       Debug symbol_debug_type,
                                       Visibility symbol_visibility,
                                       std::vector<uint32_t> &matches);
  uint32_t AppendSymbolIndexesWithNameAndType(ConstString symbol_name,
                                              lldb::SymbolType symbol_type,
                                              std::vector<uint32_t> &matches);
  uint32_t AppendSymbolIndexesWithNameAndType(ConstString symbol_name,
                                              lldb::SymbolType symbol_type,
                                              Debug symbol_debug_type,
                                              Visibility symbol_visibility,
                                              std::vector<uint32_t> &matches);
  uint32_t AppendSymbolIndexesMatchingRegExAndType(
      const RegularExpression &regex, lldb::SymbolType symbol_type,
      std::vector<uint32_t> &indexes,
      Mangled::NamePreference name_preference = Mangled::ePreferDemangled);
  uint32_t AppendSymbolIndexesMatchingRegExAndType(
      const RegularExpression &regex, lldb::SymbolType symbol_type,
      Debug symbol_debug_type, Visibility symbol_visibility,
      std::vector<uint32_t> &indexes,
      Mangled::NamePreference name_preference =
          Mangled::NamePreference::ePreferDemangled);
  void FindAllSymbolsWithNameAndType(ConstString name,
                                     lldb::SymbolType symbol_type,
                                     std::vector<uint32_t> &symbol_indexes);
  void FindAllSymbolsWithNameAndType(ConstString name,
                                     lldb::SymbolType symbol_type,
                                     Debug symbol_debug_type,
                                     Visibility symbol_visibility,
                                     std::vector<uint32_t> &symbol_indexes);
  void FindAllSymbolsMatchingRexExAndType(
      const RegularExpression &regex, lldb::SymbolType symbol_type,
      Debug symbol_debug_type, Visibility symbol_visibility,
      std::vector<uint32_t> &symbol_indexes,
      Mangled::NamePreference name_preference = Mangled::ePreferDemangled);
  Symbol *FindFirstSymbolWithNameAndType(ConstString name,
                                         lldb::SymbolType symbol_type,
                                         Debug symbol_debug_type,
                                         Visibility symbol_visibility);
  Symbol *FindSymbolAtFileAddress(lldb::addr_t file_addr);
  Symbol *FindSymbolContainingFileAddress(lldb::addr_t file_addr);
  void ForEachSymbolContainingFileAddress(
      lldb::addr_t file_addr, std::function<bool(Symbol *)> const &callback);
  void FindFunctionSymbols(ConstString name, uint32_t name_type_mask,
                           SymbolContextList &sc_list);

  void SortSymbolIndexesByValue(std::vector<uint32_t> &indexes,
                                bool remove_duplicates) const;

  static void DumpSymbolHeader(Stream *s);

  /// Builds the address index and releases unused memory, once symbols have
  /// been added. This doesn't save to the index cache: a symbol file calls it
  /// after adding symbols, which must not be saved under the object file's
  /// cache key.
  void Finalize();

  ObjectFile *GetObjectFile() const { return m_objfile; }

  /// Decode a serialized version of this object from data.
  ///
  /// \param data
  ///   The decoder object that references the serialized data.
  ///
  /// \param offset_ptr
  ///   A pointer that contains the offset from which the data will be decoded
  ///   from that gets updated as data gets decoded.
  ///
  /// \return
  ///   True if the symbol table is successfully decoded and can be used,
  ///   false otherwise. Always false while loading the symbols is deferred.
  bool Decode(const DataExtractor &data, lldb::offset_t *offset_ptr);

  /// Encode this object into a data encoder object.
  ///
  /// This allows this object to be serialized to disk. The object file must
  /// have a valid Signature in order to be serialized as it is used to make
  /// sure the cached information matches when cached data is loaded at a later
  /// time. If the object file doesn't have a valid signature false will be
  /// returned and it will indicate we should not cache this data.
  ///
  /// \param encoder
  ///   A data encoder object that serialized bytes will be encoded into.
  ///
  /// \return
  ///   True if the symbol table's object file can generate a valid signature
  ///   and all data for the symbol table was encoded, false otherwise.
  bool Encode(DataEncoder &encoder) const;

  /// Get the cache key string for this symbol table.
  ///
  /// The cache key must start with the module's cache key and is followed
  /// by information that indicates this key is for caching the symbol table
  /// contents and should also include the has of the object file. A module can
  /// be represented by an ObjectFile object for the main executable, but can
  /// also have a symbol file that is from the same or a different object file.
  /// This means we might have two symbol tables cached in the index cache, one
  /// for the main executable and one for the symbol file.
  ///
  /// The key has the symbol table cache file format version after "-symtab-v",
  /// so LLDBs with different versions use different cache files, rather than
  /// removing each other's.
  ///
  /// The key ends with a hash of the names of the enabled language plugins,
  /// as they determine how symbol names are demangled and indexed. An LLDB
  /// with different language plugins, for example one that supports Swift,
  /// uses its own cache file for the same object file. A hash of any other
  /// files that the symbols are parsed from follows, see
  /// ObjectFile::GetSymtabSourcesHash().
  ///
  /// \return
  ///   The unique cache key used to save and retrieve data from the index
  ///   cache.
  std::string GetCacheKey();

  /// Save the symbol table data out into a cache.
  ///
  /// The symbol table will only be saved to a cache file if caching is enabled.
  /// It isn't saved if it is incomplete, has no names, or belongs to a memory
  /// module whose process is gone.
  ///
  /// We cache the contents of the symbol table since symbol tables in LLDB take
  /// some time to initialize. This is due to the many sources for data that are
  /// used to create a symbol table:
  /// - standard symbol table
  /// - dynamic symbol table (ELF)
  /// - compressed debug info sections
  /// - unwind information
  /// - function pointers found in runtimes for global constructor/destructors
  /// - other sources.
  /// All of the above sources are combined and one symbol table results after
  /// all sources have been considered.
  ///
  /// LoadSymbols() calls this right after the object file parses the symbols,
  /// so the cache file has only those, not symbols that a symbol file adds
  /// later. Loads the symbols first if they were deferred.
  void SaveToCache();

  /// The Bloom filter cache file's key: the module's, the cache and filter
  /// format versions, the enabled language plug-ins and the symbol sources.
  std::string GetBloomFilterCacheKey();

  /// One Bloom filter per name index. FullNames is the eFunctionNameTypeNone
  /// index, with mangled and demangled names. A name lookup only checks the
  /// filters of the indexes that it searches.
  enum BloomFilterKind : uint32_t {
    eBloomFilterFullNames = 0,
    eBloomFilterBaseNames,
    eBloomFilterMethodNames,
    eBloomFilterSelectors,
    kNumBloomFilters
  };
  using BloomFilters = std::array<BloomFilter, kNumBloomFilters>;

  static constexpr uint32_t kBloomFilterMaskFullNames =
      1u << eBloomFilterFullNames;

  /// Build a Bloom filter of the names in each name index, indexed by
  /// BloomFilterKind. Names of undefined symbols that aren't weak are left out,
  /// see the implementation. This loads the symbols and builds the name indexes
  /// if needed. For tests, which choose the rate: SaveBloomFilterToCache() and
  /// SavePendingBloomFilter() build the filters that are saved.
  BloomFilters BuildBloomFilters(double false_positive_rate);

  /// Call this when the files that the symbols would be parsed from change,
  /// see ObjectFile::GetSymtabSourcesHash(). If loading the symbols is
  /// deferred with a Bloom filter for the old files, which could rule out
  /// names that only the new files have, this switches to the new files'
  /// filter if the index cache has one, and loads the symbols now otherwise.
  ///
  /// Callers should call ObjectFile::SymtabSourcesChanged() instead, which
  /// also covers a symbol table that is being created. This locks the module's
  /// mutex, see GetMutex().
  void SymtabSourcesChanged();

  /// False while a Bloom filter defers loading the symbols.
  bool AreSymbolsLoaded() const { return m_symbols_loaded; }

  /// Statistics about loading the symbols that a Bloom filter deferred, for
  /// "statistics dump".
  struct DeferredLoadStats {
    bool loaded = false;
    /// Seconds that loading the symbols took, including lock_wait_time.
    double time = 0.0;
    /// Seconds spent waiting for the module's mutex and this symbol table's.
    double lock_wait_time = 0.0;
    /// Seconds that the first build of the name indexes after the load took,
    /// including saving a pending Bloom filter. Zero if they haven't been built
    /// since, or if the load built them (part of \a time). Rebuilds after a
    /// symbol file adds symbols don't count.
    double index_time = 0.0;
    /// The function that needed the symbols.
    std::string reason;
    /// The name that a name lookup looked up, if one loaded the symbols: one
    /// that a Bloom filter might have, or a synthetic symbol's name.
    std::string matched_name;
    /// The thread that loaded the symbols: its name, or its ID if it has none.
    std::string thread;
  };

  /// Returns nothing if a Bloom filter never deferred loading the symbols.
  std::optional<DeferredLoadStats> GetDeferredLoadStats() const;

  /// Call this before changing anything that the object file plug-in reads
  /// when it parses the symbols, like the file addresses of the module's
  /// sections, so that a deferred load doesn't parse the changed state. This
  /// locks the module's mutex, see GetMutex(): don't call this with only this
  /// symbol table's mutex locked. \a caller is the function that needs the
  /// symbols, for the deferred load's log and statistics.
  void LoadSymbolsIfDeferred(const char *caller = __builtin_FUNCTION()) {
    EnsureSymbolsLoaded(caller);
  }

  /// A thread pool worker (Debugger::GetThreadPool()) that waits for a module's
  /// mutex to load its deferred symbols for 60 seconds (240 in builds with
  /// assertions) has probably deadlocked with a thread that holds the mutex
  /// while it waits for the worker, see Module::GetMutex(). A watchdog thread
  /// reports the module in the logs and as a warning to every debugger. Builds
  /// with assertions then call llvm::report_fatal_error(); other builds let the
  /// worker wait.
  ///
  /// For tests: wait for \a timeout instead, and call \a handler with the
  /// description, on the watchdog thread, instead of reporting it.
  /// ResetDeferredLoadDeadlockCheckForTesting() restores the defaults.
  static void SetDeferredLoadDeadlockCheckForTesting(
      std::chrono::milliseconds timeout,
      std::function<void(llvm::StringRef message)> handler);
  static void ResetDeferredLoadDeadlockCheckForTesting();

  /// Accessors for the bool that indicates if the debug info index was loaded
  /// from, or saved to the module index cache.
  ///
  /// In statistics it is handy to know if a module's debug info was loaded from
  /// or saved to the cache. When the debug info index is loaded from the cache
  /// startup times can be faster. When the cache is enabled and the debug info
  /// index is saved to the cache, debug sessions can be slower. These accessors
  /// can be accessed by the statistics and emitted to help track these costs.
  /// \{
  void SetWasLoadedFromCache() {
    SetStateFlags(lldb::eSymtabStateLoadedFromCache);
  }
  void SetWasSavedToCache() { SetStateFlags(lldb::eSymtabStateSavedToCache); }
  /// \}

  /// Returns a bitmask of lldb::SymtabState flags describing the state of this
  /// symbol table.
  ///
  /// This doesn't take the symbol table's mutex, so it doesn't wait for a
  /// parse on another thread to finish.
  uint32_t GetState() const { return m_state.load(); }
  void SetWasParsedFromObjectFile() {
    SetStateFlags(lldb::eSymtabStateParsedFromObjectFile);
  }

  /// Call this after a symbol file adds or changes symbols, see
  /// SymbolFileCommon::GetSymtab(). Besides recording
  /// lldb::eSymtabStateSymbolFileAddedSymbols, this discards the name indexes,
  /// as symbols can be renamed in place, and cancels a pending Bloom filter
  /// save: filters must describe only the symbols that loading produces.
  void SetSymbolFileAddedSymbols();

protected:
  typedef std::vector<Symbol> collection;
  typedef collection::iterator iterator;
  typedef collection::const_iterator const_iterator;
  class FileRangeToIndexMapCompare {
  public:
    FileRangeToIndexMapCompare(const Symtab &symtab) : m_symtab(symtab) {}
    bool operator()(const uint32_t a_data, const uint32_t b_data) const {
      return rank(a_data) > rank(b_data);
    }

  private:
    // How much preferred is this symbol?
    int rank(const uint32_t data) const {
      const Symbol &symbol = *m_symtab.SymbolAtIndex(data);
      if (symbol.IsExternal())
        return 3;
      if (symbol.IsWeak())
        return 2;
      if (symbol.IsDebug())
        return 0;
      return 1;
    }
    const Symtab &m_symtab;
  };
  typedef RangeDataVector<lldb::addr_t, lldb::addr_t, uint32_t, 0,
                          FileRangeToIndexMapCompare>
      FileRangeToIndexMap;
  void InitNameIndexes();
  void InitAddressIndexes();
  void CalculateHasSourceFiles() const;

  /// Load the symbols if loading them was deferred. Everything that looks at or
  /// changes the symbols must call this first, see GetMutex() for the locking.
  /// It returns straight away on the loading thread, as
  /// ObjectFile::ParseSymtab() uses the methods that call this.
  void EnsureSymbolsLoaded(const char *caller = __builtin_FUNCTION()) const {
    if (!m_symbols_loaded && !IsLoadingSymbolsOnThisThread())
      const_cast<Symtab *>(this)->LoadDeferredSymbols(caller);
  }

  /// Returns true if this thread is in LoadDeferredSymbols(). It needs no lock,
  /// as only the loading thread can see its own ID in m_loading_thread.
  ///
  /// So during the load (ObjectFile::ParseSymtab(), InitNameIndexes(),
  /// Finalize(), SaveToCache(), building the Bloom filters), other threads must
  /// not be made to call this symbol table's methods: they would wait for the
  /// module's mutex, which the loading thread holds while it waits for them.
  bool IsLoadingSymbolsOnThisThread() const {
    return m_loading_thread.load() == std::this_thread::get_id();
  }

  /// Provide thread safety for this symbol table.
  mutable std::recursive_mutex m_mutex;

  ObjectFile *m_objfile;
  collection m_symbols;
  FileRangeToIndexMap m_file_addr_to_index;

  /// Maps function names to symbol indices (grouped by FunctionNameTypes)
  std::map<lldb::FunctionNameType, UniqueCStringMap<uint32_t>>
      m_name_to_symbol_indices;
  bool m_file_addr_to_index_computed = false;
  bool m_name_indexes_computed = false;

  /// Set by the object file plug-in, see SetHasDebugMap().
  bool m_has_debug_map = false;

  bool m_has_function_starts = false;
  bool m_entry_point_has_non_synthetic_symbol = false;
  /// Atomic, as IsIncomplete() doesn't lock m_mutex.
  std::atomic<bool> m_incomplete{false};

  /// Set by the object file plug-in, or calculated and cached by
  /// HasSourceFiles(). Unset when neither has happened yet.
  mutable std::optional<bool> m_has_source_files;

  /// A bitmask of lldb::SymtabState flags.
  std::atomic<uint32_t> m_state = lldb::eSymtabStateNone;

  /// LoadBloomFilterFromCache() sets this to false when it defers loading the
  /// symbols, before ObjectFile::GetSymtab() returns the symbol table.
  /// SymtabSourcesChanged() can call it again while other threads use the
  /// symbol table, but only while this is still false, and it changes the
  /// filter and the m_deferred_* members with m_mutex held. This only becomes
  /// true, with m_mutex held, once all of the symbols are loaded.
  std::atomic<bool> m_symbols_loaded{true};

  /// The thread in LoadDeferredSymbols(), if any. Set and cleared with m_mutex
  /// held, and cleared after m_symbols_loaded is set. Atomic so that
  /// IsLoadingSymbolsOnThisThread() needs no lock.
  std::atomic<std::thread::id> m_loading_thread{std::thread::id()};

  // m_bloom_filters, the m_deferred_* members through
  // m_deferred_bloom_filter_key are only set while loading the symbols is
  // deferred, see ClearDeferredBloomFilter(). m_deferred_load_stats, which
  // comes after them, is not.
  BloomFilters m_bloom_filters;

  uint32_t m_deferred_num_symbols = 0;
  bool m_deferred_has_debugmap = false;
  bool m_deferred_has_source_files = false;
  bool m_deferred_has_function_starts = false;
  bool m_deferred_entry_point_has_non_synthetic_symbol = false;

  /// ObjectFile::GetSymtabSourcesGeneration() when LoadSymbols() started. The
  /// cache keys are for the files that the symbols come from now, so saving to
  /// the cache checks that the files haven't changed since, after making the
  /// key: SourcesChangedSinceLoad().
  uint32_t m_loaded_sources_generation = 0;

  /// ObjectFile::GetSymtabSourcesGeneration() when the Bloom filter was chosen.
  /// If it has changed, the filter might not match the files that the symbols
  /// would come from now, even if SymtabSourcesChanged() hasn't run yet, so
  /// name lookups load the symbols.
  uint32_t m_deferred_sources_generation = 0;

  /// PluginManager::GetLanguagePluginsGeneration() and the hash of the enabled
  /// language plug-ins when the Bloom filter was chosen. The plug-ins decide
  /// which names the name indexes have, so a filter made for other plug-ins
  /// can rule out names that they would index. When the generation changes,
  /// name lookups compare the hash and load the symbols if it differs.
  uint64_t m_deferred_language_plugin_generation = 0;
  uint32_t m_deferred_language_plugins_hash = 0;

  /// The cache that the Bloom filter was loaded from, which a load removes it
  /// from if the filter is out of date, whatever the settings say by then.
  /// Index caches are never destroyed, see Module::GetIndexCache().
  DataFileCache *m_deferred_bloom_filter_cache = nullptr;

  /// For a memory module, the symbol table cache file that was checked against
  /// the Bloom filter, which the deferred load reads rather than whatever the
  /// settings and the cache key say at symtab-loading-time.
  struct CacheFile {
    DataFileCache *cache = nullptr;
    std::string key;
  };
  std::optional<CacheFile> m_deferred_symtab_cache_file;

  std::string m_deferred_bloom_filter_key;

  /// A Bloom filter cache file that SaveBloomFilterToCache() started, which
  /// SavePendingBloomFilter() finishes once the name indexes are built, in the
  /// cache that the settings name then.
  struct PendingBloomFilter {
    std::string key;
    std::vector<uint8_t> header;
    /// GetLanguagePluginsHash() when the key was made. The filters aren't saved
    /// if the plug-ins changed since, as their names wouldn't match the key.
    uint32_t language_plugins_hash = 0;
  };

  /// Set while the Bloom filters wait for the name indexes to be built.
  /// Cleared if the symbols change, see SetSymbolFileAddedSymbols().
  std::optional<PendingBloomFilter> m_pending_bloom_filter;

  /// Never cleared, so that only the first build of the name indexes after a
  /// deferred load counts toward DeferredLoadStats::index_time.
  bool m_name_indexes_ever_built = false;

  /// Not cleared by ClearDeferredBloomFilter(): it describes the load that
  /// happened after the symbols were deferred.
  std::optional<DeferredLoadStats> m_deferred_load_stats;

private:
  /// The object file's path for logging, or its module's if it has none.
  FileSpec GetFileSpecForLog() const;

  /// Load the symbol table from the index cache.
  ///
  /// Quickly load the finalized symbol table from the index cache. This saves
  /// time when the debugger starts up. The index cache file for the symbol
  /// table has the modification time set to the same time as the main module.
  /// If the cache file exists and the modification times match, we will load
  /// the symbol table from the serialized cache file. Only LoadSymbols()
  /// calls this: it adds the symbols, which a deferred load would add again.
  ///
  /// \return
  ///   True if the symbol table was successfully loaded from the index cache,
  ///   false if the symbol table wasn't cached or was out of date.
  bool LoadFromCache();

  /// For ObjectFile::GetSymtab() to call LoadBloomFilterFromCache() and
  /// LoadSymbols().
  friend class ObjectFile;

  void SetStateFlags(lldb::SymtabState state) { m_state.fetch_or(state); }
  void ClearStateFlags(lldb::SymtabState state) {
    m_state.fetch_and(~static_cast<uint32_t>(state));
  }

  /// Load the Bloom filters from the index cache and, if they are valid, defer
  /// loading the symbols until something needs them. Returns true if it did.
  ///
  /// Call this before anything else can use the symbol table: methods that
  /// see the symbols as loaded don't check again. SymtabSourcesChanged() also
  /// calls it, for a symbol table whose symbols are already deferred.
  bool LoadBloomFilterFromCache();

  /// Load the symbols, saving them and their Bloom filter to the index cache if
  /// enabled. Call this only once per symbol table, before anything has added
  /// symbols: it doesn't check whether they are already loaded.
  void LoadSymbols();

  /// Save this symbol table's Bloom filters to the index cache, unless Bloom
  /// filters are disabled, the cache already has them, or there are no names.
  ///
  /// Building the filters mostly costs building the name indexes. If those
  /// aren't built yet, this only encodes the start of the cache file, and
  /// SavePendingBloomFilter() finishes it once something builds them. Nothing
  /// is saved if the symbols change before then.
  ///
  /// Call this right after the symbols are loaded, where LoadSymbols() can
  /// call into the object file and the module.
  void SaveBloomFilterToCache();

  /// Returns true, and logs that nothing is saved, if the files that the
  /// symbols come from changed since LoadSymbols() started, so a cache key
  /// made now isn't the symbols' key. Call it after making the key.
  bool SourcesChangedSinceLoad() const;

  /// Build and save the Bloom filters that SaveBloomFilterToCache() left
  /// pending. This doesn't call into the object file or the module, so
  /// InitNameIndexes() can call it with m_mutex locked whether or not the
  /// module's mutex is, see LoadDeferredSymbols().
  void SavePendingBloomFilter();

  /// BuildBloomFilters() for name indexes that are already built.
  BloomFilters
  BuildBloomFiltersFromNameIndexes(double false_positive_rate,
                                   size_t *num_names_out = nullptr) const;

  /// Check that the symbol table cache file can be used by LoadFromCache() and
  /// has the symbols that a Bloom filter was built from, given the values that
  /// the Bloom filter's cache file recorded. Only the signature, the string
  /// table and the symbol table's header are decoded, so this doesn't find
  /// damage to the symbols themselves. Reading the file marks it as used, see
  /// DataFileCache::MapOrReadCachedData().
  ///
  /// \param[out] unreadable
  ///   Set if the file exists but couldn't be mapped or read, which might not
  ///   happen again, rather than not matching or not being there.
  llvm::Error CheckSymtabCacheFileMatches(const CacheFile &file,
                                          uint32_t num_symbols, uint32_t flags,
                                          bool &unreadable);

  /// Load the deferred symbols. This locks the module's mutex before m_mutex,
  /// see GetMutex().
  void LoadDeferredSymbols(const char *caller,
                           llvm::StringRef matched_name = {});

  void ClearNameIndexes();

  void ClearDeferredBloomFilter();

  /// Called before looking up \a name in the name indexes, before m_mutex is
  /// locked, as it might load the symbols.
  ///
  /// \return
  ///   False if the lookup can be skipped: \a name is definitely not in the
  ///   name indexes that \a filter_mask selects, except perhaps as the name of
  ///   an undefined symbol that isn't weak, which the filters leave out.
  ///   Otherwise the symbols are loaded, and the name indexes can be used.
  ///
  /// \param[in] filter_mask
  ///   A mask of (1 << BloomFilterKind) values, not a lldb::FunctionNameType
  ///   mask, see GetBloomFilterMask() in Symtab.cpp.
  bool PrepareForNameLookup(ConstString name,
                            uint32_t filter_mask = kBloomFilterMaskFullNames);

  UniqueCStringMap<uint32_t> &
  GetNameToSymbolIndexMap(lldb::FunctionNameType type) {
    auto map = m_name_to_symbol_indices.find(type);
    assert(map != m_name_to_symbol_indices.end());
    return map->second;
  }
  bool CheckSymbolAtIndex(size_t idx, Debug symbol_debug_type,
                          Visibility symbol_visibility) const {
    switch (symbol_debug_type) {
    case eDebugNo:
      if (m_symbols[idx].IsDebug())
        return false;
      break;

    case eDebugYes:
      if (!m_symbols[idx].IsDebug())
        return false;
      break;

    case eDebugAny:
      break;
    }

    switch (symbol_visibility) {
    case eVisibilityAny:
      return true;

    case eVisibilityExtern:
      return m_symbols[idx].IsExternal();

    case eVisibilityPrivate:
      return !m_symbols[idx].IsExternal();
    }
    return false;
  }

  /// A helper function that looks up full function names.
  ///
  /// We generate unique names for synthetic symbols so that users can look
  /// them up by name when needed. But because doing so is uncommon in normal
  /// debugger use, we trade off some performance at lookup time for faster
  /// symbol table building by detecting these symbols and generating their
  /// names lazily, rather than adding them to the normal symbol indexes. This
  /// function does the job of first consulting the name indexes, and if that
  /// fails it extracts the information it needs from the synthetic name and
  /// locates the symbol.
  ///
  /// @param[in] symbol_name The symbol name to search for.
  ///
  /// @param[out] indexes The vector if symbol indexes to update with results.
  ///
  /// @returns The number of indexes added to the index vector. Zero if no
  /// matches were found.
  uint32_t GetNameIndexes(ConstString symbol_name,
                          std::vector<uint32_t> &indexes);

  void SymbolIndicesToSymbolContextList(std::vector<uint32_t> &symbol_indexes,
                                        SymbolContextList &sc_list);

  void RegisterMangledNameEntry(
      uint32_t value, const Mangled::FunctionNameParts &parts,
      std::set<const char *> &class_contexts,
      std::vector<std::pair<NameToIndexMap::Entry, const char *>> &backlog);

  void RegisterBacklogEntry(const NameToIndexMap::Entry &entry,
                            const char *decl_context,
                            const std::set<const char *> &class_contexts);

  Symtab(const Symtab &) = delete;
  const Symtab &operator=(const Symtab &) = delete;
};

} // namespace lldb_private

#endif // LLDB_SYMBOL_SYMTAB_H
