//===-- DataFileCache.h -----------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_CORE_DATAFILECACHE_H
#define LLDB_CORE_DATAFILECACHE_H

#include "lldb/Utility/FileSpec.h"
#include "lldb/Utility/Status.h"
#include "lldb/Utility/UUID.h"
#include "lldb/lldb-forward.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/CachePruning.h"
#include "llvm/Support/Caching.h"
#include "llvm/Support/MemoryBuffer.h"

#include <chrono>
#include <mutex>
#include <optional>

namespace llvm::sys::fs {
class file_status;
} // namespace llvm::sys::fs

namespace lldb_private {

/// This class enables data to be cached into a directory using the llvm
/// caching code. Data can be stored and accessed using a unique string key.
/// The data will be stored in the directory that is specified in the
/// DataFileCache constructor. The data will be stored in files that start with
/// "llvmcache-<key>" where <key> is the key name specified when getting to
/// setting cached data.
///
/// Sample code for how to use the cache:
///
///   DataFileCache cache("/tmp/lldb-test-cache");
///   StringRef key("Key1");
///   auto mem_buffer_up = cache.GetCachedData(key);
///   if (mem_buffer_up) {
///     printf("cached data:\n%s", mem_buffer_up->getBufferStart());
///   } else {
///     std::vector<uint8_t> data = { 'h', 'e', 'l', 'l', 'o', '\n' };
///     cache.SetCachedData(key, data);
///   }

class DataFileCache {
public:
  /// Create a data file cache in the directory path that is specified, using
  /// the specified policy.
  ///
  /// Data will be cached in files created in this directory when clients call
  /// DataFileCache::SetCacheData.
  DataFileCache(llvm::StringRef path,
                llvm::CachePruningPolicy policy =
                    DataFileCache::GetLLDBIndexCachePolicy());

  /// Gets the default LLDB index cache policy, which is controlled by the
  /// "symbols.lldb-index-cache" settings.
  static llvm::CachePruningPolicy GetLLDBIndexCachePolicy();

  /// Return how long a cache file can go unused before MapOrReadCachedData()
  /// marks it used again: a day, or half the policy's expiration time if the
  /// policy has one and that is shorter.
  static std::chrono::seconds
  GetMarkUsedInterval(const llvm::CachePruningPolicy &policy);

  /// Return true if MapOrReadCachedData() should mark a file that was last
  /// accessed at \a last_access as used at \a now, i.e. if \a interval or
  /// more has passed.  A file used more recently is left alone, so sessions
  /// that use the same files don't each write its access time, and so is one
  /// whose access time is in the future, e.g. after the clock was set back.
  static bool ShouldMarkUsed(std::chrono::system_clock::time_point now,
                             std::chrono::system_clock::time_point last_access,
                             std::chrono::seconds interval);

  /// Get cached data from the cache directory for the specified key.
  ///
  /// Keys must be unique for any given data. This function attempts to see if
  /// the data is available for the specified key and will return a valid memory
  /// buffer is data is available.
  ///
  /// \param key
  ///   The unique string key that identifies data being cached.
  ///
  /// \return
  ///   A valid unique pointer to a memory buffer if the data is available, or
  ///   a unique pointer that contains NULL if the data is not available.
  std::unique_ptr<llvm::MemoryBuffer> GetCachedData(llvm::StringRef key);

  /// Get the cached data for the specified key as a read-only buffer that
  /// callers can share and keep alive, and mark the cache file used.
  ///
  /// Unlike GetCachedData(), which reads small files into heap memory, this
  /// maps the file read-only whatever its size, so its pages stay clean and
  /// the system can drop them under memory pressure.  But on systems whose
  /// pages are at least kLargePageSize, a file smaller than kSmallFileSize is
  /// read into heap memory, and so is a file that the file system can't map.
  /// Either way the data is aligned to at least 8 bytes, so callers can use
  /// it in place as 64-bit words.
  ///
  /// Pruning removes the files with the oldest access times, and reading or
  /// mapping a file doesn't reliably update its access time, so this sets it
  /// if ShouldMarkUsed() says so.
  ///
  /// \param[in] key
  ///     The unique string key that identifies data being cached.
  ///
  /// \return
  ///     The buffer, or null if the data isn't cached or can't be mapped or
  ///     read.  The data is valid for as long as the buffer is alive.  An
  ///     empty cache file is removed so the data can be cached again; a file
  ///     that can be neither mapped nor read is kept, as that might be
  ///     temporary.
  std::shared_ptr<const llvm::MemoryBuffer>
  MapOrReadCachedData(llvm::StringRef key);

  /// On systems whose page size is at least kLargePageSize,
  /// MapOrReadCachedData() reads files smaller than this into heap memory:
  /// mapping one would take a whole page, and the VM system would keep a
  /// reference to the file.
  static constexpr uint64_t kSmallFileSize = 8 * 1024;
  static constexpr uint64_t kLargePageSize = 16 * 1024;

  /// Set cached data for the specified key.
  ///
  /// Setting the cached data will save a file in the cache directory to contain
  /// the specified data.
  ///
  /// \param key
  ///   The unique string key that identifies data being cached.
  ///
  /// \return
  ///   True if the data was successfully cached. False if it was already
  ///   cached, or could not be written (e.g. when the disk is full).
  bool SetCachedData(llvm::StringRef key, llvm::ArrayRef<uint8_t> data);

  /// Remove the cache file associated with the key.
  Status RemoveCacheFile(llvm::StringRef key);

  /// Return true if there is a cache file for the key, whether or not its
  /// data is valid.  This doesn't mark the file used.
  bool HasCachedData(llvm::StringRef key);

private:
  /// Return the cache file that is associated with the key.
  FileSpec GetCacheFilePath(llvm::StringRef key);

  /// Set the access time of the open cache file \a fd to now if
  /// ShouldMarkUsed() says so, keeping the modification time.  \a status is
  /// the file's status from before it was read or mapped.
  void RefreshAccessTime(int fd, const llvm::sys::fs::file_status &status,
                         llvm::StringRef key);

  llvm::FileCache m_cache_callback;
  FileSpec m_cache_dir;
  /// MapOrReadCachedData() sets a file's access time, for least-recently-used
  /// pruning, only if it is at least this old, so sessions that use the same
  /// files don't each write it.
  std::chrono::seconds m_mark_used_interval;
  std::mutex m_mutex;
  std::unique_ptr<llvm::MemoryBuffer> m_mem_buff_up;
  bool m_take_ownership = false;
};

/// A signature for a given file on disk.
///
/// There are two hashes for each file in the LLDB Index Cache.  One
/// hash uniquely identifies the binary, incorporating the name/filepath,
/// triple, architecture -- things that do not change as the same binary
/// is recompiled with update code.  ObjectFile::GetCacheHash() and
/// Module::GetHash() provide these hashes.
///
/// The second hash, calculated in this class, is based on the mod date
/// and UUID of the binary and does change on every recompile of the same
/// binary.
///
/// The two hashes allow us to identify a file uniquely in the LLDB Index
/// Cache and re-use the cache if the existing entry is a match for both.
/// It also allows us to remove the entry for a previous build of a specific
/// file, and save the new recompiled binary's symbol table in the LLDB Index
/// Cache in its place.
struct CacheSignature {
  /// UUID of object file or module.
  std::optional<UUID> m_uuid;
  /// Modification time of file on disk.
  std::optional<std::time_t> m_mod_time;
  /// If this describes a .o file with a BSD archive, the BSD archive's
  /// modification time will be in m_mod_time, and the .o file's modification
  /// time will be in this m_obj_mod_time.
  std::optional<std::time_t> m_obj_mod_time;

  CacheSignature() = default;

  /// Create a signature from a module.
  CacheSignature(lldb_private::Module *module);

  /// Create a signature from an object file.
  CacheSignature(lldb_private::ObjectFile *objfile);

  void Clear() {
    m_uuid = std::nullopt;
    m_mod_time = std::nullopt;
    m_obj_mod_time = std::nullopt;
  }

  /// Return true only if the CacheSignature is valid.
  ///
  /// Cache signatures are considered valid only if there is a UUID in the file
  /// that can uniquely identify the file. Some build systems play with
  /// modification times of file so we can not trust them without using valid
  /// unique idenifier like the UUID being valid.
  bool IsValid() const { return m_uuid.has_value(); }

  /// Check if two signatures are the same.
  bool operator==(const CacheSignature &rhs) const {
    return m_uuid == rhs.m_uuid && m_mod_time == rhs.m_mod_time &&
           m_obj_mod_time == rhs.m_obj_mod_time;
  }

  /// Check if two signatures differ.
  bool operator!=(const CacheSignature &rhs) const { return !(*this == rhs); }
  /// Encode this object into a data encoder object.
  ///
  /// This allows this object to be serialized to disk. The CacheSignature
  /// object must have at least one member variable that has a value in order to
  /// be serialized so that we can match this data to when the cached file is
  /// loaded at a later time.
  ///
  /// \param encoder
  ///   A data encoder object that serialized bytes will be encoded into.
  ///
  /// \return
  ///   True if a signature was encoded, and false if there were no member
  ///   variables that had value. False indicates this data should not be
  ///   cached to disk because we were unable to encode a valid signature.
  bool Encode(DataEncoder &encoder) const;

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
  ///   True if the signature was successfully decoded, false otherwise.
  bool Decode(const DataExtractor &data, lldb::offset_t *offset_ptr);
};

/// Many cache files require string tables to store data efficiently. This
/// class helps create string tables.
class ConstStringTable {
public:
  ConstStringTable() = default;
  /// Add a string into the string table.
  ///
  /// Add a string to the string table will only add the same string one time
  /// and will return the offset in the string table buffer to that string.
  /// String tables are easy to build with ConstString objects since most LLDB
  /// classes for symbol or debug info use them already and they provide
  /// permanent storage for the string.
  ///
  /// \param s
  ///   The string to insert into the string table.
  ///
  /// \return
  ///   The byte offset from the start of the string table for the inserted
  ///   string. Duplicate strings that get inserted will return the same
  ///   byte offset.
  uint32_t Add(ConstString s);

  bool Encode(DataEncoder &encoder);

private:
  std::vector<ConstString> m_strings;
  llvm::DenseMap<ConstString, uint32_t> m_string_to_offset;
  /// Skip one byte to start the string table off with an empty string.
  uint32_t m_next_offset = 1;
};

/// Many cache files require string tables to store data efficiently. This
/// class helps give out strings from a string table that was read from a
/// cache file.
class StringTableReader {
public:
  StringTableReader() = default;

  llvm::StringRef Get(uint32_t offset) const;

  bool Decode(const DataExtractor &data, lldb::offset_t *offset_ptr);

protected:
  /// All of the strings in the string table are contained in m_data.
  llvm::StringRef m_data;
};

} // namespace lldb_private

#endif // LLDB_CORE_DATAFILECACHE_H
