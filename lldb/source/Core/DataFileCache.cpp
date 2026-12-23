//===-- DataFileCache.cpp -------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Core/DataFileCache.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/ModuleList.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Symbol/ObjectFile.h"
#include "lldb/Utility/DataEncoder.h"
#include "lldb/Utility/LLDBLog.h"
#include "lldb/Utility/Log.h"
#include "llvm/Support/CachePruning.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <chrono>

using namespace lldb_private;


llvm::CachePruningPolicy DataFileCache::GetLLDBIndexCachePolicy() {
  static llvm::CachePruningPolicy policy;
  static llvm::once_flag once_flag;

  llvm::call_once(once_flag, []() {
    // Prune the cache based off of the LLDB settings each time we create a
    // cache object.
    ModuleListProperties &properties =
        ModuleList::GetGlobalModuleListProperties();
    // Only scan once an hour. If we have lots of debug sessions we don't want
    // to scan this directory too often. A timestamp file is written to the
    // directory to ensure different processes don't scan the directory too
    // often. This setting doesn't mean that a thread will continually scan the
    // cache directory within this process.
    policy.Interval = std::chrono::hours(1);
    // Get the user settings for pruning.
    policy.MaxSizeBytes = properties.GetLLDBIndexCacheMaxByteSize();
    policy.MaxSizePercentageOfAvailableSpace =
        properties.GetLLDBIndexCacheMaxPercent();
    policy.Expiration =
        std::chrono::hours(properties.GetLLDBIndexCacheExpirationDays() * 24);
  });
  return policy;
}

std::chrono::seconds
DataFileCache::GetMarkUsedInterval(const llvm::CachePruningPolicy &policy) {
  // A file used again within the interval keeps its older access time, so
  // pruning by age can remove it up to one interval early.  With half the
  // expiration, a file is kept for at least that long after its last use.  A
  // day at most keeps the least recently used order, which pruning by size
  // goes by, about right.
  std::chrono::seconds interval = std::chrono::hours(24);
  if (policy.Expiration != std::chrono::seconds(0))
    interval = std::min(interval, policy.Expiration / 2);
  return interval;
}

bool DataFileCache::ShouldMarkUsed(
    std::chrono::system_clock::time_point now,
    std::chrono::system_clock::time_point last_access,
    std::chrono::seconds interval) {
  return now - last_access >= interval;
}

DataFileCache::DataFileCache(llvm::StringRef path, llvm::CachePruningPolicy policy) {
  m_cache_dir.SetPath(path);
  m_mark_used_interval = GetMarkUsedInterval(policy);
  llvm::Expected<bool> err_or_pruned = pruneCache(path, policy);
  if (!err_or_pruned) {
    Log *log = GetLog(LLDBLog::Modules);
    LLDB_LOG_ERROR(log, err_or_pruned.takeError(),
                   "failed to prune lldb index cache directory: {0}");
  }

  // This lambda will get called when the data is gotten from the cache and
  // also after the data was set for a given key. We only need to take
  // ownership of the data if we are geting the data, so we use the
  // m_take_ownership member variable to indicate if we need to take
  // ownership.

  auto add_buffer = [this](unsigned task, const llvm::Twine &moduleName,
                           std::unique_ptr<llvm::MemoryBuffer> m) {
    if (m_take_ownership)
      m_mem_buff_up = std::move(m);
  };
  llvm::Expected<llvm::FileCache> cache_or_err =
      llvm::localCache("LLDBModuleCache", "lldb-module", path, add_buffer);
  if (cache_or_err)
    m_cache_callback = std::move(*cache_or_err);
  else {
    Log *log = GetLog(LLDBLog::Modules);
    LLDB_LOG_ERROR(log, cache_or_err.takeError(),
                   "failed to create lldb index cache directory: {0}");
  }
}

std::unique_ptr<llvm::MemoryBuffer>
DataFileCache::GetCachedData(llvm::StringRef key) {
  std::lock_guard<std::mutex> guard(m_mutex);

  const unsigned task = 1;
  m_take_ownership = true;
  // If we call the "m_cache_callback" function and the data is cached, it will
  // call the "add_buffer" lambda function from the constructor which will in
  // turn take ownership of the member buffer that is passed to the callback and
  // put it into a member variable.
  llvm::Expected<llvm::AddStreamFn> add_stream_or_err =
      m_cache_callback(task, key, "");
  m_take_ownership = false;
  // At this point we either already called the "add_buffer" lambda with
  // the data or we haven't. We can tell if we got the cached data by checking
  // the add_stream function pointer value below.
  if (add_stream_or_err) {
    llvm::AddStreamFn &add_stream = *add_stream_or_err;
    // If the "add_stream" is nullptr, then the data was cached and we already
    // called the "add_buffer" lambda. If it is valid, then if we were to call
    // the add_stream function it would cause a cache file to get generated
    // and we would be expected to fill in the data. In this function we only
    // want to check if the data was cached, so we don't want to call
    // "add_stream" in this function.
    if (!add_stream)
      return std::move(m_mem_buff_up);
  } else {
    Log *log = GetLog(LLDBLog::Modules);
    LLDB_LOG_ERROR(log, add_stream_or_err.takeError(),
                   "failed to get the cache add stream callback for key: {0}");
  }
  // Data was not cached.
  return std::unique_ptr<llvm::MemoryBuffer>();
}

namespace {
class MappedCacheFile : public llvm::MemoryBuffer {
public:
  explicit MappedCacheFile(llvm::sys::fs::mapped_file_region region)
      : m_region(std::move(region)) {
    init(m_region.const_data(), m_region.const_data() + m_region.size(),
         /*RequiresNullTerminator=*/false);
  }

  BufferKind getBufferKind() const override { return MemoryBuffer_MMap; }

private:
  llvm::sys::fs::mapped_file_region m_region;
};
} // namespace

static std::error_code ReadCacheFile(int fd,
                                     llvm::MutableArrayRef<char> buffer) {
  const llvm::sys::fs::file_t file = llvm::sys::fs::convertFDToNativeFile(fd);
  while (!buffer.empty()) {
    llvm::Expected<size_t> num_read =
        llvm::sys::fs::readNativeFile(file, buffer);
    if (!num_read)
      return llvm::errorToErrorCode(num_read.takeError());
    // The file is shorter than its status said.
    if (*num_read == 0)
      return std::make_error_code(std::errc::io_error);
    buffer = buffer.drop_front(*num_read);
  }
  return std::error_code();
}

std::shared_ptr<const llvm::MemoryBuffer>
DataFileCache::MapOrReadCachedData(llvm::StringRef key) {
  // No lock: m_mutex serializes the use of m_cache_callback and
  // m_mem_buff_up, which this doesn't touch, and other lldb processes use the
  // same directory anyway.
  const std::string path = GetCacheFilePath(key).GetPath();
  // Whether reading or mapping a file updates its access time depends on the
  // file system, so RefreshAccessTime() sets it explicitly, through the
  // descriptor. On Windows that needs write access to the file's attributes,
  // which OF_UpdateAttributes asks for without writing the access time at every
  // open, as OF_UpdateAtime does.
  int fd = -1;
  if (llvm::sys::fs::openFileForRead(path, fd,
                                     llvm::sys::fs::OF_UpdateAttributes))
    return nullptr; // Not being cached is the expected way to fail.
  llvm::sys::fs::file_status status;
  std::shared_ptr<const llvm::MemoryBuffer> buffer_sp;
  const std::error_code status_ec = llvm::sys::fs::status(fd, status);
  std::error_code ec = status_ec;
  const uint64_t size = ec ? 0 : status.getSize();
  const bool empty = !ec && size == 0;
  if (empty)
    ec = std::make_error_code(std::errc::invalid_argument);
  bool read_into_heap =
      size < kSmallFileSize &&
      llvm::sys::Process::getPageSizeEstimate() >= kLargePageSize;
  auto read_into_memory = [&]() -> std::error_code {
    std::unique_ptr<llvm::WritableMemoryBuffer> heap_buffer_up =
        llvm::WritableMemoryBuffer::getNewUninitMemBuffer(size, key,
                                                          llvm::Align(8));
    if (!heap_buffer_up)
      return std::make_error_code(std::errc::not_enough_memory);
    std::error_code read_ec = ReadCacheFile(fd, heap_buffer_up->getBuffer());
    if (!read_ec)
      buffer_sp = std::move(heap_buffer_up);
    return read_ec;
  };
  if (!ec && read_into_heap) {
    ec = read_into_memory();
  } else if (!ec) {
    // The mapping stays valid after the file is closed.
    llvm::sys::fs::mapped_file_region region(
        llvm::sys::fs::convertFDToNativeFile(fd),
        llvm::sys::fs::mapped_file_region::readonly, size, 0, ec);
    if (!ec) {
      buffer_sp = std::make_shared<MappedCacheFile>(std::move(region));
    } else {
      // Some file systems can't be mapped, so read the file instead.
      read_into_heap = true;
      ec = read_into_memory();
    }
  }
  if (buffer_sp)
    RefreshAccessTime(fd, status, key);
  llvm::sys::Process::SafelyCloseFileDescriptor(fd);
  if (empty) {
    // SetCachedData() never replaces an existing file, so an empty one would
    // keep this key from ever being cached.
    LLDB_LOG(GetLog(LLDBLog::Modules),
             "removing the cache file for key {0}, it is empty", key);
    RemoveCacheFile(key);
  } else if (!buffer_sp) {
    // Keep the file: the failure may be temporary (e.g. no address space).
    LLDB_LOG(GetLog(LLDBLog::Modules),
             "can't {0} the cache file for key {1}: {2}",
             status_ec ? "get the size of"
                       : (read_into_heap ? "read" : "memory map"),
             key, ec.message());
  }
  return buffer_sp;
}

bool DataFileCache::SetCachedData(llvm::StringRef key,
                                  llvm::ArrayRef<uint8_t> data) {
  std::lock_guard<std::mutex> guard(m_mutex);
  const unsigned task = 2;
  // If we call this function and the data is cached, it will call the
  // add_buffer lambda function from the constructor which will ignore the
  // data.
  llvm::Expected<llvm::AddStreamFn> add_stream_or_err =
      m_cache_callback(task, key, "");
  // If we reach this code then we either already called the callback with
  // the data or we haven't. We can tell if we had the cached data by checking
  // the CacheAddStream function pointer value below.
  if (add_stream_or_err) {
    llvm::AddStreamFn &add_stream = *add_stream_or_err;
    // If the "add_stream" is nullptr, then the data was cached. If it is
    // valid, then if we call the add_stream function with a task it will
    // cause the file to get generated, but we only want to check if the data
    // is cached here, so we don't want to call it here. Note that the
    // add_buffer will also get called in this case after the data has been
    // provided, but we won't take ownership of the memory buffer as we just
    // want to write the data.
    if (add_stream) {
      llvm::Expected<std::unique_ptr<llvm::CachedFileStream>> file_or_err =
          add_stream(task, "");
      if (file_or_err) {
        llvm::CachedFileStream *cfs = file_or_err->get();
        // raw_fd_ostream calls reportFatalUsageError() if it is destroyed with
        // a write error (e.g. a full disk), which would end lldb, so check for
        // the error, which may only show up at the flush, and clear it first.
        // llvm::localCache() streams to a raw_fd_ostream unless it is asked to
        // rename files into the cache (CacheRename), which the constructor
        // doesn't do; see Caching.cpp.
        assert(cfs->OS && "the cache file's stream is missing");
        auto &os = static_cast<llvm::raw_fd_ostream &>(*cfs->OS);
        os.write((const char *)data.data(), data.size());
        os.flush();
        if (os.has_error()) {
          Log *log = GetLog(LLDBLog::Modules);
          LLDB_LOG(log, "failed to write the cache file for key {0}: {1}", key,
                   os.error().message());
          os.clear_error();
          if (llvm::Error err = cfs->abort())
            LLDB_LOG_ERROR(log, std::move(err),
                           "failed to discard the cache file for key: {0}");
          return false;
        }
        if (llvm::Error err = cfs->commit()) {
          Log *log = GetLog(LLDBLog::Modules);
          LLDB_LOG_ERROR(log, std::move(err),
                         "failed to commit to the cache for key: {0}");
          return false;
        }
        return true;
      } else {
        Log *log = GetLog(LLDBLog::Modules);
        LLDB_LOG_ERROR(log, file_or_err.takeError(),
                       "failed to get the cache file stream for key: {0}");
      }
    }
  } else {
    Log *log = GetLog(LLDBLog::Modules);
    LLDB_LOG_ERROR(log, add_stream_or_err.takeError(),
                   "failed to get the cache add stream callback for key: {0}");
  }
  return false;
}

FileSpec DataFileCache::GetCacheFilePath(llvm::StringRef key) {
  FileSpec cache_file(m_cache_dir);
  std::string filename("llvmcache-");
  filename += key.str();
  cache_file.AppendPathComponent(filename);
  return cache_file;
}

Status DataFileCache::RemoveCacheFile(llvm::StringRef key) {
  FileSpec cache_file = GetCacheFilePath(key);
  FileSystem &fs = FileSystem::Instance();
  if (!fs.Exists(cache_file))
    return Status();
  return fs.RemoveFile(cache_file);
}

bool DataFileCache::HasCachedData(llvm::StringRef key) {
  return FileSystem::Instance().Exists(GetCacheFilePath(key));
}

void DataFileCache::RefreshAccessTime(int fd,
                                      const llvm::sys::fs::file_status &status,
                                      llvm::StringRef key) {
  const auto now = std::chrono::system_clock::now();
  if (!ShouldMarkUsed(
          now,
          std::chrono::time_point_cast<std::chrono::system_clock::duration>(
              status.getLastAccessedTime()),
          m_mark_used_interval))
    return;
  if (std::error_code ec = llvm::sys::fs::setLastAccessAndModificationTime(
          fd, now, status.getLastModificationTime()))
    LLDB_LOG(GetLog(LLDBLog::Modules),
             "failed to mark the cache file for key {0} as used: {1}", key,
             ec.message());
}

CacheSignature::CacheSignature(lldb_private::Module *module) {
  Clear();
  UUID uuid = module->GetUUID();
  if (uuid.IsValid())
    m_uuid = uuid;

  std::time_t mod_time = 0;
  mod_time = llvm::sys::toTimeT(module->GetModificationTime());
  if (mod_time != 0)
    m_mod_time = mod_time;

  mod_time = llvm::sys::toTimeT(module->GetObjectModificationTime());
  if (mod_time != 0)
    m_obj_mod_time = mod_time;
}

CacheSignature::CacheSignature(lldb_private::ObjectFile *objfile) {
  Clear();
  UUID uuid = objfile->GetUUID();
  if (uuid.IsValid())
    m_uuid = uuid;

  std::time_t mod_time = 0;
  // Grab the modification time of the object file's file. It isn't always the
  // same as the module's file when you have a executable file as the main
  // executable, and you have a object file for a symbol file.
  FileSystem &fs = FileSystem::Instance();
  mod_time = llvm::sys::toTimeT(fs.GetModificationTime(objfile->GetFileSpec()));
  if (mod_time != 0)
    m_mod_time = mod_time;

  mod_time =
      llvm::sys::toTimeT(objfile->GetModule()->GetObjectModificationTime());
  if (mod_time != 0)
    m_obj_mod_time = mod_time;
}

enum SignatureEncoding {
  eSignatureUUID = 1u,
  eSignatureModTime = 2u,
  eSignatureObjectModTime = 3u,
  eSignatureEnd = 255u,
};

bool CacheSignature::Encode(DataEncoder &encoder) const {
  if (!IsValid())
    return false; // Invalid signature, return false!

  if (m_uuid) {
    llvm::ArrayRef<uint8_t> uuid_bytes = m_uuid->GetBytes();
    encoder.AppendU8(eSignatureUUID);
    encoder.AppendU8(uuid_bytes.size());
    encoder.AppendData(uuid_bytes);
  }
  if (m_mod_time) {
    encoder.AppendU8(eSignatureModTime);
    encoder.AppendU32(*m_mod_time);
  }
  if (m_obj_mod_time) {
    encoder.AppendU8(eSignatureObjectModTime);
    encoder.AppendU32(*m_obj_mod_time);
  }
  encoder.AppendU8(eSignatureEnd);
  return true;
}

bool CacheSignature::Decode(const lldb_private::DataExtractor &data,
                            lldb::offset_t *offset_ptr) {
  Clear();
  while (uint8_t sig_encoding = data.GetU8(offset_ptr)) {
    switch (sig_encoding) {
    case eSignatureUUID: {
      const uint8_t length = data.GetU8(offset_ptr);
      const uint8_t *bytes = (const uint8_t *)data.GetData(offset_ptr, length);
      if (bytes != nullptr && length > 0)
        m_uuid = UUID(llvm::ArrayRef<uint8_t>(bytes, length));
    } break;
    case eSignatureModTime: {
      uint32_t mod_time = data.GetU32(offset_ptr);
      if (mod_time > 0)
        m_mod_time = mod_time;
    } break;
    case eSignatureObjectModTime: {
      uint32_t mod_time = data.GetU32(offset_ptr);
      if (mod_time > 0)
        m_obj_mod_time = mod_time;
    } break;
    case eSignatureEnd:
      // The definition of is valid changed to only be valid if the UUID is
      // valid so make sure that if we attempt to decode an old cache file
      // that we will fail to decode the cache file if the signature isn't
      // considered valid.
      return IsValid();
    default:
      break;
    }
  }
  return false;
}

uint32_t ConstStringTable::Add(ConstString s) {
  auto [pos, inserted] = m_string_to_offset.try_emplace(s, m_next_offset);
  if (inserted) {
    m_strings.push_back(s);
    m_next_offset += s.GetLength() + 1;
  }
  return pos->second;
}

static const llvm::StringRef kStringTableIdentifier("STAB");

bool ConstStringTable::Encode(DataEncoder &encoder) {
  // Write a 4 character code into the stream. This will help us when decoding
  // to make sure we find this identifier when decoding the string table.
  // It also helps to identify the string table when dumping the hex bytes
  // in a cache file.
  encoder.AppendData(kStringTableIdentifier);
  size_t length_offset = encoder.GetByteSize();
  encoder.AppendU32(0); // Total length of all strings which will be fixed up.
  size_t strtab_offset = encoder.GetByteSize();
  encoder.AppendU8(0); // Start the string table with an empty string.
  for (auto s: m_strings) {
    // Make sure all of the offsets match up with what we handed out!
    assert(m_string_to_offset.find(s)->second ==
           encoder.GetByteSize() - strtab_offset);
    // Append the C string into the encoder
    encoder.AppendCString(s.GetStringRef());
  }
  // Fixup the string table length.
  encoder.PutU32(length_offset, encoder.GetByteSize() - strtab_offset);
  return true;
}

bool StringTableReader::Decode(const lldb_private::DataExtractor &data,
                               lldb::offset_t *offset_ptr) {
  // A truncated file makes GetData() return null.
  if (!data.ValidOffsetForDataOfSize(*offset_ptr, 4 + 4))
    return false;
  llvm::StringRef identifier((const char *)data.GetData(offset_ptr, 4), 4);
  if (identifier != kStringTableIdentifier)
    return false;
  const uint32_t length = data.GetU32(offset_ptr);
  // We always have at least one byte for the empty string at offset zero.
  if (length == 0)
    return false;
  const char *bytes = (const char *)data.GetData(offset_ptr, length);
  if (bytes == nullptr)
    return false;
  // Get() reads a string up to its terminator, so the table has to end in one.
  if (bytes[length - 1] != '\0')
    return false;
  m_data = llvm::StringRef(bytes, length);
  return true;
}

llvm::StringRef StringTableReader::Get(uint32_t offset) const {
  if (offset >= m_data.size())
    return llvm::StringRef();
  return llvm::StringRef(m_data.data() + offset);
}

