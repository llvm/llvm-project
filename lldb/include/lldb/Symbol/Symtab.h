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

  /// Build the name indexes, unless the symbols are deferred: until something
  /// needs them, the Bloom filter answers name lookups.
  void PreloadSymbols();
  void Reserve(size_t count);
  Symbol *Resize(size_t count);
  uint32_t AddSymbol(const Symbol &symbol);

  /// Return the number of symbols.
  ///
  /// While the symbols are deferred, this is the number that the Bloom
  /// filter's cache file recorded, and it doesn't load them.  The number
  /// loaded can differ (LoadDeferredSymbols() logs that), so a count taken
  /// before the symbols are loaded doesn't bound later SymbolAtIndex() calls.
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
  /// While the symbols are deferred, this, HasSourceFiles(),
  /// HasFunctionStarts(), EntryPointHasNonSyntheticSymbol() and GetNumSymbols()
  /// answer from the Bloom filter's cache file without loading them.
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

  /// Set whether the object file lists its functions' start addresses, which
  /// give the bounds of every function even if the file was stripped of its
  /// symbols.
  ///
  /// ObjectFileMachO sets this once it has parsed the symbol table, from
  /// LC_FUNCTION_STARTS and eh_frame (LC_FUNCTION_STARTS alone if there is
  /// no LC_SYMTAB), for AllowAssemblyEmulationUnwindPlans().  This value is
  /// saved in the symbol table cache, as the plug-in doesn't parse symbols
  /// that come from there.  ObjectFileELF adds synthetic symbols for
  /// eh_frame functions too, but doesn't set this, so false doesn't mean
  /// that there are no function starts.
  void SetHasFunctionStarts(bool has_function_starts);

  /// See SetHasFunctionStarts().
  bool HasFunctionStarts() const;

  /// Set whether a symbol that the object file defines contains the
  /// executable's entry point.  Synthetic symbols, like eh_frame's, and
  /// symbols that a symbol file adds later don't count.
  ///
  /// ObjectFileELF sets this for ET_EXEC files once it has parsed the symbol
  /// table, and if it is false, gives the entry point an address class of
  /// its own.  This value is saved in the symbol table cache.  Other
  /// plug-ins don't set it, so false doesn't mean that there is no such
  /// symbol.
  void
  SetEntryPointHasNonSyntheticSymbol(bool entry_point_has_non_synthetic_symbol);

  /// See SetEntryPointHasNonSyntheticSymbol().
  bool EntryPointHasNonSyntheticSymbol() const;

  /// Mark the symbol table as incomplete.  ObjectFile plug-ins call this from
  /// ParseSymtab() when they couldn't read all of the symbols, for a reason
  /// that may not happen again, like unreadable process memory.  The symbols
  /// are used, but neither they nor their Bloom filter are saved to the index
  /// cache, or a later session that could read them all would load this
  /// partial table from the cache instead.  Don't call this for a corrupt or
  /// truncated file: it gives the same symbols every time.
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

  /// Return the mutex that protects this symbol table.  Reserve(), Resize(),
  /// AddSymbol() and SymbolAtIndex() don't lock it, so that a caller that adds
  /// or looks at many symbols can lock it once around all of them.
  ///
  /// Lock the module's mutex before this one.  The first method that needs
  /// deferred symbols loads them, locking the module's mutex and then this
  /// one, so calling such a method with only this mutex locked can deadlock.
  /// The exception is ObjectFile::GetSymtab() creating a symbol table whose
  /// symbols aren't deferred: it holds this mutex while
  /// ObjectFile::ParseSymtab() runs, which can lock the module's mutex.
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

  /// Build the address index, which also sizes the symbols that have no size,
  /// and release unused memory, once the symbols have been added.  This
  /// doesn't save to the index cache: symbol files call it after adding their
  /// symbols, which must not be saved under the object file's cache key.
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
  ///   false otherwise.  Always false while the symbols are deferred, as
  ///   loading them would add them again.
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
  /// so lldb builds with different versions use different cache files, rather
  /// than removing each other's.
  ///
  /// After the object file's hash comes a hash of the names of the enabled
  /// language plugins, as they determine how symbol names are demangled and
  /// indexed.  An lldb with different language plugins, for example one that
  /// supports Swift, uses its own cache file for the same object file.
  ///
  /// If the symbols are parsed from another file, e.g. an ELF file's separate
  /// debug file, the key ends with a hash of that file, see
  /// ObjectFile::GetSymtabSourcesHash().  So a module with the debug file
  /// doesn't load the symbol table that was cached without it.
  ///
  /// \return
  ///   The unique cache key used to save and retrieve data from the index
  ///   cache.
  std::string GetCacheKey();

  /// Save the symbol table data out into a cache.
  ///
  /// The symbol table will only be saved to a cache file if caching is enabled.
  /// It isn't saved if it is incomplete, has no names, belongs to a memory
  /// module whose process is gone, or if the files that the symbols come from
  /// changed since LoadSymbols() started.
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
  /// LoadSymbols() calls this right after the object file parses the symbols.
  /// Finalize() doesn't, as symbol files call it after adding symbols, which
  /// don't belong in the object file's cache file.  This loads deferred
  /// symbols first.
  void SaveToCache();

  /// Return the Bloom filter cache file's key.  It is made like GetCacheKey(),
  /// with "bloomfilter" and the versions of the cache file and of BloomFilter's
  /// encoding in place of "symtab" and the symbol table cache file's version.
  std::string GetBloomFilterCacheKey();

  /// One Bloom filter per name index.  FullNames is the eFunctionNameTypeNone
  /// index, with mangled and demangled names.  A name lookup only checks the
  /// filters of the indexes that it searches.
  ///
  /// The cache file has the filters in this order, so a change here needs a
  /// new kBloomFilterCacheVersion in Symtab.cpp.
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
  /// BloomFilterKind.  Names of undefined symbols that aren't weak are left
  /// out, see BuildBloomFiltersFromNameIndexes().  This loads the symbols and
  /// builds the name indexes if needed.
  ///
  /// Only tests call this, with a rate of their choosing.  The filters that
  /// are saved to the cache are built by SavePendingBloomFilter().
  BloomFilters BuildBloomFilters(double false_positive_rate);

  /// Call this when the files that the symbols would be parsed from change,
  /// see ObjectFile::GetSymtabSourcesHash().  If the symbols are deferred with
  /// a Bloom filter for the old files, which could rule out names that only
  /// the new files have, this switches to the new files' filter if the index
  /// cache has one, and loads the symbols otherwise.
  ///
  /// Call ObjectFile::SymtabSourcesChanged() instead, which also covers a
  /// symbol table that GetSymtab() is still creating.  This locks the module's
  /// mutex, see GetMutex().
  void SymtabSourcesChanged();

  /// Return false while a Bloom filter defers loading the symbols.
  bool AreSymbolsLoaded() const { return m_symbols_loaded; }

  /// Statistics about loading the symbols that a Bloom filter deferred, for
  /// `statistics dump`.
  struct DeferredLoadStats {
    bool loaded = false;
    /// Seconds that loading the symbols took, including lock_wait_time.
    double time = 0.0;
    /// Seconds spent waiting for the module's mutex and this symbol table's.
    double lock_wait_time = 0.0;
    /// Seconds that the first build of the name indexes after the load took,
    /// including saving a pending Bloom filter.  Zero if they haven't been
    /// built since, or if the load built them (part of time).  Rebuilds after
    /// a symbol file adds symbols don't count.
    double index_time = 0.0;
    /// The function that needed the symbols: a Symtab method, or the caller
    /// of LoadSymbolsIfDeferred().
    std::string reason;
    /// The name that a name lookup looked up, if one loaded the symbols: one
    /// that a Bloom filter might have, or a synthetic symbol's name.  Empty
    /// if something else loaded them, or if the filter couldn't be used.
    std::string matched_name;
    /// The thread that loaded the symbols: its name, or its ID if it has none.
    std::string thread;
  };

  /// Return the statistics of the deferred load, or nothing if a Bloom filter
  /// never deferred loading the symbols.  This waits for a load in progress,
  /// which holds m_mutex.
  std::optional<DeferredLoadStats> GetDeferredLoadStats() const;

  /// Load the symbols now if loading them was deferred.
  ///
  /// Call this before changing anything that the object file plug-in reads
  /// when it parses the symbols, like the file addresses of the module's
  /// sections, so that a deferred load doesn't parse the changed state.  Call
  /// it before walking the symbols by index too, so that GetNumSymbols() is
  /// the number loaded, not the number that a Bloom filter's cache file
  /// recorded.
  ///
  /// This locks the module's mutex, see GetMutex(): don't call it with only
  /// this symbol table's mutex locked.  \a caller is the function that needs
  /// the symbols, for the deferred load's log and statistics.
  void LoadSymbolsIfDeferred(const char *caller = __builtin_FUNCTION()) {
    EnsureSymbolsLoaded(caller);
  }

  /// Make the watchdog for deferred loads wait \a timeout, and pass its
  /// message to \a handler, on the watchdog thread, instead of reporting a
  /// probable deadlock.  For tests.
  /// ResetDeferredLoadDeadlockCheckForTesting() restores the defaults.
  ///
  /// By default, a thread pool worker (Debugger::GetThreadPool()) that has
  /// waited 60 seconds (240 in builds with assertions) for a module's mutex,
  /// to load its deferred symbols, has probably deadlocked with a thread that
  /// holds the mutex while it waits for the worker, see Module::GetMutex().
  /// The watchdog logs each one, and warns every debugger once per process.
  /// Builds with assertions then call llvm::report_fatal_error(); other
  /// builds let the worker go on waiting.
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

  /// Record that a symbol file added or changed symbols, see
  /// SymbolFileCommon::GetSymtab().  This sets
  /// lldb::eSymtabStateSymbolFileAddedSymbols and discards the name indexes,
  /// which a symbol renamed in place through SymbolAtIndex() doesn't update.
  /// It also cancels a pending Bloom filter save: the filters must describe
  /// only the symbols that loading produces.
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

  /// Load the symbols if loading them was deferred.  Every method that looks
  /// at or changes the symbols must call this before it locks m_mutex, see
  /// GetMutex(), except a name lookup, which calls PrepareForNameLookup()
  /// instead.  On the loading thread this returns straight away, as
  /// ObjectFile::ParseSymtab() calls those methods.
  void EnsureSymbolsLoaded(const char *caller = __builtin_FUNCTION()) const {
    if (!m_symbols_loaded && !IsLoadingSymbolsOnThisThread())
      const_cast<Symtab *>(this)->LoadDeferredSymbols(caller);
  }

  /// Return true if this thread is in LoadDeferredSymbols().  This needs no
  /// lock: only the loading thread can find its own ID in m_loading_thread.
  ///
  /// The loading thread holds the module's mutex for the whole load
  /// (ObjectFile::ParseSymtab(), Finalize(), InitNameIndexes(),
  /// SaveToCache(), building the Bloom filters), so it must not wait for
  /// other threads that call this symbol table's methods: they would wait for
  /// the module's mutex.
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
  /// SymtabSourcesChanged() can call LoadBloomFilterFromCache() again while
  /// other threads use the symbol table, but only while this is still false,
  /// and with m_mutex held.  This only becomes true, with m_mutex held, once
  /// all of the symbols are loaded.
  std::atomic<bool> m_symbols_loaded{true};

  /// The thread in LoadDeferredSymbols(), if any.  Set and cleared with
  /// m_mutex held, and cleared only after m_symbols_loaded is set.  Atomic so
  /// that IsLoadingSymbolsOnThisThread() needs no lock.
  std::atomic<std::thread::id> m_loading_thread{std::thread::id()};

  // m_bloom_filters and the m_deferred_* members through
  // m_deferred_bloom_filter_key are only set while the symbols are deferred,
  // see ClearDeferredBloomFilter().  m_deferred_load_stats, which comes after
  // them, is not.  m_mutex guards all of them.
  BloomFilters m_bloom_filters;

  uint32_t m_deferred_num_symbols = 0;
  bool m_deferred_has_debugmap = false;
  bool m_deferred_has_source_files = false;
  bool m_deferred_has_function_starts = false;
  bool m_deferred_entry_point_has_non_synthetic_symbol = false;

  /// ObjectFile::GetSymtabSourcesGeneration() when LoadSymbols() started.  A
  /// cache key is for the files that the symbols come from when it is made,
  /// so a save makes its key and then checks that the files haven't changed
  /// since, see SourcesChangedSinceLoad().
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

  /// The cache that the Bloom filter was loaded from.  If the loaded symbols
  /// show that the filter is out of date, it is removed from this cache,
  /// whatever the settings say by then.  Index caches are never destroyed, so
  /// the pointer stays valid; see Module::GetIndexCache().
  DataFileCache *m_deferred_bloom_filter_cache = nullptr;

  /// For a memory module, the symbol table cache file that was checked against
  /// the Bloom filter.  The deferred load reads this file, not the one that the
  /// settings and the cache key name by then.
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

  /// Set while the Bloom filters wait for the name indexes to be built.  The
  /// header has the symbol count and the flags from the load, and the filters
  /// must have the names of the same symbols, so this is cleared if anything
  /// changes the symbols or their flags first: AddSymbol(), Resize(), the flag
  /// setters, SetSymbolFileAddedSymbols().
  std::optional<PendingBloomFilter> m_pending_bloom_filter;

  /// Set when the name indexes are first built, or decoded from the symbol
  /// table cache, and never cleared, so that only the first build after a
  /// deferred load counts toward DeferredLoadStats::index_time.
  bool m_name_indexes_ever_built = false;

  /// Set when a Bloom filter first defers loading the symbols.  Not cleared by
  /// ClearDeferredBloomFilter(): it describes the load that happened after
  /// the symbols were deferred.
  std::optional<DeferredLoadStats> m_deferred_load_stats;

private:
  /// Load the symbol table from the index cache.
  ///
  /// The cache file's signature has the object file's UUID and modification
  /// times, and the cache file is used only if they still match.  Only
  /// LoadSymbols() may call this: it adds the symbols, and a deferred load
  /// would add them again.  A deferred memory module reads
  /// m_deferred_symtab_cache_file.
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
  /// loading the symbols until something needs them.  A corrupt or out of date
  /// cache file is removed, so that a new one is saved.
  ///
  /// Call this before anything else can use the symbol table: methods that
  /// see the symbols as loaded don't check again.  SymtabSourcesChanged() also
  /// calls it, for a symbol table whose symbols are already deferred.
  ///
  /// When the settings cache a memory module's symbol table, loading is only
  /// deferred if that cache file has the symbols that the filter was built
  /// from, see CheckSymtabCacheFileMatches().  If it doesn't, or is missing,
  /// this removes both files.
  ///
  /// \return
  ///     True if loading the symbols is deferred.
  bool LoadBloomFilterFromCache();

  /// Load the symbols, saving them and their Bloom filter to the index cache if
  /// enabled. Call this only once per symbol table, before anything has added
  /// symbols: it doesn't check whether they are already loaded.
  void LoadSymbols();

  /// Save this symbol table's Bloom filters to the index cache, unless Bloom
  /// filters are disabled for this object file, the symbol table is
  /// incomplete, the object file has no UUID, the cache already has them,
  /// there are no names, or the files that the symbols come from changed
  /// since LoadSymbols() started.
  ///
  /// Building the filters mostly costs building the name indexes.  If those
  /// aren't built yet, this only encodes the start of the cache file, and
  /// SavePendingBloomFilter() finishes it once something builds them.
  /// Nothing is saved if the symbols change before then.
  ///
  /// Call this right after the symbols are loaded, like LoadSymbols() does,
  /// where it can call into the object file and the module.
  void SaveBloomFilterToCache();

  /// Return true, and log that nothing is saved, if the files that the symbols
  /// come from changed since LoadSymbols() started: a cache key made now might
  /// not be the symbols' key.  Call this after making the key.
  bool SourcesChangedSinceLoad() const;

  /// Build and save the Bloom filters that SaveBloomFilterToCache() left
  /// pending.  This doesn't lock the module's mutex, and only asks the object
  /// file what kind of file it is, which locks nothing, so InitNameIndexes()
  /// can call it with m_mutex locked whether or not the module's mutex is, see
  /// LoadDeferredSymbols().
  void SavePendingBloomFilter();

  /// BuildBloomFilters() for name indexes that are already built.  If
  /// \a num_names_out isn't null, it gets the number of names in all of the
  /// filters.
  BloomFilters
  BuildBloomFiltersFromNameIndexes(double false_positive_rate,
                                   size_t *num_names_out = nullptr) const;

  /// Check that the symbol table cache \a file can be used by LoadFromCache()
  /// and has the symbols that the Bloom filter was built from.  Only the
  /// signature, the string table and the symbol table's header are decoded,
  /// so this doesn't find damage to the symbols themselves.  Mapping or
  /// reading the file marks it as used, see
  /// DataFileCache::MapOrReadCachedData().
  ///
  /// \param[in] num_symbols
  ///     The number of symbols that the Bloom filter's cache file recorded.
  ///
  /// \param[in] flags
  ///     The kSymtabFlag* bits that the Bloom filter's cache file recorded.
  ///
  /// \param[out] unreadable
  ///     Set if the file exists but couldn't be mapped or read, which might
  ///     not happen again, rather than not matching or not being there.
  ///
  /// \return
  ///     Why the file can't be used, for the log.
  llvm::Error CheckSymtabCacheFileMatches(const CacheFile &file,
                                          uint32_t num_symbols, uint32_t flags,
                                          bool &unreadable);

  /// Load the deferred symbols.  This locks the module's mutex before m_mutex,
  /// see GetMutex().  \a caller is the function that needs the symbols, and
  /// \a matched_name the name that a name lookup looked up, if one did; both
  /// are for the log and statistics.
  void LoadDeferredSymbols(const char *caller,
                           llvm::StringRef matched_name = {});

  /// Discard all of the name indexes, so that the next lookup builds them
  /// again.  InitNameIndexes() appends to every map, so each one must be
  /// cleared first or the rebuild adds duplicate entries.
  void ClearNameIndexes();

  void ClearDeferredBloomFilter();

  /// Load the deferred symbols if \a name might be in the name indexes that
  /// \a filter_mask selects.  Call this before looking \a name up in those
  /// indexes, not with only m_mutex locked, as a load locks the module's mutex
  /// first.  With only m_mutex locked, a call is safe after an earlier call
  /// returned true.
  ///
  /// \param[in] filter_mask
  ///     A mask of (1 << BloomFilterKind) values, not a lldb::FunctionNameType
  ///     mask, see GetBloomFilterMask() in Symtab.cpp.
  ///
  /// \return
  ///     False if the lookup can be skipped: \a name is definitely not in
  ///     those indexes, except perhaps as the name of an undefined symbol that
  ///     isn't weak, which the filters leave out.  Otherwise the symbols are
  ///     loaded, and the name indexes can be used.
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
