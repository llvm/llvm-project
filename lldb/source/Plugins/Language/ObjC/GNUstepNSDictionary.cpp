//===-- GNUstepNSDictionary.cpp -------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// gnustep-base's GSDictionary, GSSet and GSCountedSet all embed a
// `GSIMapTable_t map` (Headers/GNUstepBase/GSIMap.h): `bucketCount` buckets,
// each `{ nodeCount, firstNode }`, chaining nodes `{ nextInBucket, key
// [, value] }` through nextInBucket. Sets instantiate the map without the
// value member, so the layout is taken from the debug-info types rather than
// assumed.
//
//===----------------------------------------------------------------------===//

#include "GNUstepFormatters.h"
#include "NSDictionary.h"

#include "Plugins/TypeSystem/Clang/TypeSystemClang.h"
#include "lldb/DataFormatters/FormattersHelpers.h"
#include "lldb/DataFormatters/TypeSummary.h"
#include "lldb/DataFormatters/TypeSynthetic.h"
#include "lldb/Target/Language.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/Target.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "lldb/Utility/DataExtractor.h"
#include "lldb/Utility/Status.h"
#include "lldb/Utility/Stream.h"
#include "lldb/ValueObject/ValueObject.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/Endian.h"

#include <vector>

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::formatters;

namespace {

struct MapEntry {
  addr_t key = 0;
  addr_t value = 0;
};

struct Field {
  uint64_t offset;
  CompilerType type;
};

/// Field \p name of \p type, if it has one.
std::optional<Field> FindField(const CompilerType &type, llvm::StringRef name) {
  const uint32_t num_fields = type.GetNumFields();
  for (uint32_t i = 0; i < num_fields; ++i) {
    std::string field_name;
    uint64_t bit_offset = 0;
    CompilerType field_type =
        type.GetFieldAtIndex(i, field_name, &bit_offset, nullptr, nullptr);
    if (field_name == name)
      return Field{bit_offset / 8, field_type};
  }
  return std::nullopt;
}

/// A GNUstep collection's GSIMap table starts with a zone pointer, two
/// uintptr_t counts and the bucket pointer. The complete table is eight
/// pointer-sized words in gnustep-base's dictionary and set instantiations.
struct MapHeader {
  uint64_t node_count;
  uint64_t bucket_count;
  addr_t buckets;
};

/// Use the runtime ivar location only for the known Foundation classes and
/// when the runtime reports the expected table size. In particular, a PDB
/// may describe _GSIMapTable without giving LLDB an Objective-C class with a
/// named 'map' child.
std::optional<MapHeader> ReadRuntimeMapHeader(ValueObject &valobj,
                                              bool want_value) {
  if (want_value
          ? !GNUstepClassMatches(valobj, {"GSDictionary", "GSMutableDictionary",
                                          "GSCachedDictionary"})
          : !GNUstepClassMatches(valobj,
                                 {"GSSet", "GSMutableSet", "GSCountedSet"}))
    return std::nullopt;
  ProcessSP process_sp = valobj.GetProcessSP();
  if (!process_sp)
    return std::nullopt;
  const uint32_t ptr_size = process_sp->GetAddressByteSize();
  if (ptr_size != 4 && ptr_size != 8)
    return std::nullopt;
  auto map = GNUstepGetIvarAddress(valobj, "map", 8 * ptr_size);
  if (!map || *map >= LLDB_INVALID_ADDRESS - 4 * ptr_size)
    return std::nullopt;

  uint8_t bytes[4 * sizeof(uint64_t)];
  Status error;
  const size_t size = 4 * ptr_size;
  if (process_sp->ReadMemory(*map, bytes, size, error) != size || error.Fail())
    return std::nullopt;
  DataExtractor data(bytes, size, process_sp->GetByteOrder(), ptr_size);
  lldb::offset_t offset = ptr_size; // skip zone
  return MapHeader{data.GetAddress(&offset), data.GetAddress(&offset),
                   data.GetAddress(&offset)};
}

std::optional<uint64_t> ReadNodeCount(ValueObject &valobj, bool want_value) {
  if (ValueObjectSP map_sp = GNUstepGetIvar(valobj, "map")) {
    if (ValueObjectSP count = map_sp->GetChildMemberWithName("nodeCount")) {
      bool success = false;
      uint64_t value = count->GetValueAsUnsigned(0, &success);
      if (success)
        return value;
      return std::nullopt;
    }
  }
  if (auto header = ReadRuntimeMapHeader(valobj, want_value))
    return header->node_count;
  return std::nullopt;
}

/// Walks the map's buckets on demand, in bucket order (which is hash order,
/// like -objectEnumerator), so that showing the first few children of a large
/// table reads only as much of it as those children need. The layout comes
/// from the table's debug-info types, because sets instantiate GSIMap without
/// the value member (GSSet.m sets GSI_MAP_HAS_VALUE to 0); the contents are
/// read as raw memory.
class MapWalker {
public:
  /// Reads the table header. Returns false if \p valobj has no readable map.
  bool Init(ValueObject &valobj, bool want_value) {
    *this = MapWalker();
    ProcessSP process_sp = valobj.GetProcessSP();
    if (!process_sp)
      return false;
    m_process_wp = process_sp;
    m_ptr_size = process_sp->GetAddressByteSize();
    ValueObjectSP map_sp = GNUstepGetIvar(valobj, "map");
    ValueObjectSP count_sp, bucket_count_sp, buckets_sp;
    if (map_sp) {
      count_sp = map_sp->GetChildMemberWithName("nodeCount");
      bucket_count_sp = map_sp->GetChildMemberWithName("bucketCount");
      buckets_sp = map_sp->GetChildMemberWithName("buckets");
    }
    const bool has_named_fields = count_sp && bucket_count_sp && buckets_sp;
    if (has_named_fields) {
      bool count_ok = false, bucket_count_ok = false, buckets_ok = false;
      m_node_count = count_sp->GetValueAsUnsigned(0, &count_ok);
      m_bucket_count = bucket_count_sp->GetValueAsUnsigned(0, &bucket_count_ok);
      m_buckets = buckets_sp->GetValueAsUnsigned(0, &buckets_ok);
      if (!count_ok || !bucket_count_ok || !buckets_ok)
        return false;
    } else {
      auto header = ReadRuntimeMapHeader(valobj, want_value);
      if (!header)
        return false;
      m_node_count = header->node_count;
      m_bucket_count = header->bucket_count;
      m_buckets = header->buckets;
    }
    if (m_node_count == 0)
      return true;
    // The counts are inferior data, so a garbage header must not turn into
    // a walk over gigabytes. Four million buckets is a table far larger
    // than anything a debugger user expands.
    constexpr uint64_t g_max_buckets = 1ULL << 22;
    if (m_bucket_count == 0 || m_bucket_count > g_max_buckets ||
        m_node_count > g_max_buckets || m_buckets == 0)
      return false;

    if (!has_named_fields) {
      // These Foundation instantiations do not use GSI_MAP_NODE_CLASS.
      // They have one pointer-sized key, and dictionaries also have a value.
      m_bucket_stride = 2 * m_ptr_size;
      m_first_node_offset = m_ptr_size;
      m_next_offset = 0;
      m_key_offset = m_ptr_size;
      m_value_offset = want_value ? 2 * m_ptr_size : 0;
      m_want_value = want_value;
      return true;
    }

    // GSIBucket is { nodeCount, firstNode }; a node is { nextInBucket, key
    // [, value] }, where the key and value are unions of pointer-sized
    // members.
    const CompilerType bucket_type =
        buckets_sp->GetCompilerType().GetPointeeType();
    llvm::Expected<uint64_t> stride = bucket_type.GetByteSize(nullptr);
    if (!stride) {
      llvm::consumeError(stride.takeError());
      return false;
    }
    m_bucket_stride = *stride;
    std::optional<Field> first_node = FindField(bucket_type, "firstNode");
    if (!first_node || !IsPlausibleGSIMapBucket(m_bucket_stride,
                                                first_node->offset, m_ptr_size))
      return false;
    const CompilerType node_type = first_node->type.GetPointeeType();
    std::optional<Field> next = FindField(node_type, "nextInBucket");
    std::optional<Field> key = FindField(node_type, "key");
    std::optional<Field> value =
        want_value ? FindField(node_type, "value") : std::nullopt;
    if (!next || !key || (want_value && !value))
      return false;
    // The members are pointers or unions of pointer-sized members, so a node
    // is at most four pointers: an optional isa (GSI_MAP_NODE_CLASS),
    // nextInBucket, key and value.
    const uint64_t max_member_offset = 3 * m_ptr_size;
    if (next->offset > max_member_offset || key->offset > max_member_offset ||
        (want_value && value->offset > max_member_offset))
      return false;
    m_first_node_offset = first_node->offset;
    m_next_offset = next->offset;
    m_key_offset = key->offset;
    m_value_offset = want_value ? value->offset : 0;
    m_want_value = want_value;
    return true;
  }

  uint64_t GetNodeCount() const { return m_node_count; }

  /// Returns entry \p idx, reading only as much more of the table as that
  /// takes: the walk stops part-way through a bucket's chain, so asking for
  /// one child of a table with long chains reads one node, not the chain.
  /// Bounded by the bucket count, by nodeCount, and by never revisiting a
  /// node.
  std::optional<MapEntry> GetEntry(size_t idx) {
    ProcessSP process_sp = m_process_wp.lock();
    if (!process_sp)
      return std::nullopt;
    while (m_entries.size() <= idx && !m_done) {
      if (m_entries.size() >= m_node_count) {
        m_done = true;
        break;
      }
      if (m_chain_node != 0) {
        const addr_t node = m_chain_node;
        if (!m_seen.insert(node).second) {
          m_done = true; // a cycle: the table is corrupt or being mutated
          break;
        }
        MapEntry entry;
        entry.key = ReadPointer(*process_sp, node + m_key_offset);
        if (m_want_value)
          entry.value = ReadPointer(*process_sp, node + m_value_offset);
        m_entries.push_back(entry);
        m_chain_node = ReadPointer(*process_sp, node + m_next_offset);
        continue;
      }
      if (m_chunk_pos == m_chunk_buckets && !ReadNextChunk(*process_sp)) {
        m_done = true;
        break;
      }
      DataExtractor data(m_chunk.data(), m_chunk.size(),
                         process_sp->GetByteOrder(), m_ptr_size);
      lldb::offset_t offset =
          m_chunk_pos * m_bucket_stride + m_first_node_offset;
      ++m_chunk_pos;
      m_chain_node = data.GetAddress(&offset);
    }
    if (idx < m_entries.size())
      return m_entries[idx];
    return std::nullopt;
  }

private:
  static addr_t ReadPointer(Process &process, addr_t addr) {
    return llvm::expectedToOptional(process.ReadPointerFromMemory(addr))
        .value_or(0);
  }

  /// Reads the next run of buckets in one go. Returns false at the end of the
  /// table or if the memory is unreadable.
  bool ReadNextChunk(Process &process) {
    constexpr uint64_t g_buckets_per_read = 256;
    if (m_next_bucket >= m_bucket_count)
      return false;
    const uint64_t num_buckets =
        std::min(g_buckets_per_read, m_bucket_count - m_next_bucket);
    // Init limits the stride to a bucket's real size, so this is small.
    m_chunk.assign(num_buckets * m_bucket_stride, 0);
    Status error;
    const addr_t base = m_buckets + m_next_bucket * m_bucket_stride;
    if (process.ReadMemory(base, m_chunk.data(), m_chunk.size(), error) !=
        m_chunk.size())
      return false;
    m_next_bucket += num_buckets;
    m_chunk_buckets = num_buckets;
    m_chunk_pos = 0;
    return true;
  }

  // Weak, because the walker lives in a synthetic front end that can outlive
  // the process.
  lldb::ProcessWP m_process_wp;
  uint32_t m_ptr_size = 8;
  uint64_t m_node_count = 0;
  uint64_t m_bucket_count = 0;
  addr_t m_buckets = 0;
  uint64_t m_bucket_stride = 0;
  uint64_t m_first_node_offset = 0;
  uint64_t m_next_offset = 0;
  uint64_t m_key_offset = 0;
  uint64_t m_value_offset = 0;
  bool m_want_value = false;

  uint64_t m_next_bucket = 0;
  // The buckets read last, and where the walk is in them.
  std::vector<uint8_t> m_chunk;
  uint64_t m_chunk_buckets = 0;
  uint64_t m_chunk_pos = 0;
  // The next node of the chain being walked, or 0 between chains.
  addr_t m_chain_node = 0;
  bool m_done = false;
  std::vector<MapEntry> m_entries;
  llvm::DenseSet<addr_t> m_seen;
};

/// Presents each entry as `[i] = { key, value }` (dictionaries) or as the
/// key object itself (sets).
class GNUstepMapSyntheticFrontEnd : public SyntheticChildrenFrontEnd {
public:
  GNUstepMapSyntheticFrontEnd(ValueObjectSP valobj_sp, bool is_dictionary)
      : SyntheticChildrenFrontEnd(*valobj_sp), m_is_dictionary(is_dictionary) {
    if (valobj_sp) {
      m_exe_ctx_ref = valobj_sp->GetExecutionContextRef();
      if (ProcessSP process_sp = valobj_sp->GetProcessSP()) {
        m_ptr_size = process_sp->GetAddressByteSize();
        m_order = process_sp->GetByteOrder();
      }
      if (TargetSP target_sp = valobj_sp->GetTargetSP()) {
        if (TypeSystemClangSP scratch_ts_sp =
                ScratchTypeSystemClang::GetForTarget(*target_sp))
          m_id_type = scratch_ts_sp->GetBasicType(eBasicTypeObjCID);
        if (m_is_dictionary)
          m_pair_type = GetLLDBNSPairType(target_sp);
      }
    }
  }

  llvm::Expected<uint32_t> CalculateNumChildren() override {
    return m_num_children;
  }

  ValueObjectSP GetChildAtIndex(uint32_t idx) override {
    if (idx >= m_num_children)
      return {};
    if (auto it = m_children.find(idx); it != m_children.end())
      return it->second;
    std::optional<MapEntry> maybe_entry = m_walker.GetEntry(idx);
    if (!maybe_entry)
      return {};
    const MapEntry &entry = *maybe_entry;
    StreamString name;
    name.Printf("[%u]", idx);
    if (!m_is_dictionary) {
      // A set element is the key object itself.
      m_children[idx] =
          CreateChildFromWords(name.GetString(), {entry.key}, m_id_type);
      return m_children[idx];
    }
    if (!m_pair_type.IsValid())
      return {};
    m_children[idx] = CreateChildFromWords(
        name.GetString(), {entry.key, entry.value}, m_pair_type);
    return m_children[idx];
  }

  lldb::ChildCacheState Update() override {
    m_children.clear();
    m_num_children = 0;
    // libobjc2 has only 32- and 64-bit targets, and the children are built
    // from words of one of those widths.
    if (m_ptr_size != 4 && m_ptr_size != 8)
      return lldb::ChildCacheState::eRefetch;
    if (m_walker.Init(m_backend, m_is_dictionary))
      m_num_children = m_walker.GetNodeCount();
    return lldb::ChildCacheState::eRefetch;
  }

  llvm::Expected<size_t>
  GetIndexOfChildWithName(llvm::StringRef name) override {
    if (std::optional<size_t> idx = ExtractIndexFromString(name))
      if (*idx < m_num_children)
        return *idx;
    return llvm::createStringErrorV("type has no child named '{0}'", name);
  }

private:
  ValueObjectSP CreateChildFromWords(llvm::StringRef name,
                                     std::initializer_list<addr_t> words,
                                     CompilerType type) {
    WritableDataBufferSP buffer_sp(
        new DataBufferHeap(words.size() * m_ptr_size, 0));
    uint8_t *bytes = buffer_sp->GetBytes();
    // In the target's byte order, which the DataExtractor below reads them
    // in, not the host's.
    const llvm::endianness endian = m_order == lldb::eByteOrderBig
                                        ? llvm::endianness::big
                                        : llvm::endianness::little;
    for (addr_t word : words) {
      if (m_ptr_size == 8)
        llvm::support::endian::write<uint64_t>(bytes, word, endian);
      else
        llvm::support::endian::write<uint32_t>(
            bytes, static_cast<uint32_t>(word), endian);
      bytes += m_ptr_size;
    }
    DataExtractor data(buffer_sp, m_order, m_ptr_size);
    return CreateChildValueObjectFromData(name.str(), data, m_exe_ctx_ref,
                                          type);
  }

  bool m_is_dictionary;
  ExecutionContextRef m_exe_ctx_ref;
  uint8_t m_ptr_size = 8;
  lldb::ByteOrder m_order = lldb::eByteOrderLittle;
  CompilerType m_id_type;
  CompilerType m_pair_type;
  MapWalker m_walker;
  uint32_t m_num_children = 0;
  llvm::DenseMap<uint32_t, ValueObjectSP> m_children;
};

} // namespace

bool lldb_private::formatters::IsPlausibleGSIMapBucket(
    uint64_t stride, uint64_t first_node_offset, uint32_t pointer_size) {
  return stride == 2 * uint64_t(pointer_size) &&
         first_node_offset == pointer_size;
}

bool lldb_private::formatters::GNUstepNSDictionarySummaryProvider(
    ValueObject &valobj, Stream &stream, const TypeSummaryOptions &options) {
  if (!IsGNUstepObjCRuntime(valobj))
    return false;
  std::optional<uint64_t> count = ReadNodeCount(valobj, /*want_value=*/true);
  if (!count)
    return false;
  stream.Printf("%" PRIu64 " key/value pair%s", *count, *count == 1 ? "" : "s");
  return true;
}

bool lldb_private::formatters::GNUstepNSSetSummaryProvider(
    ValueObject &valobj, Stream &stream, const TypeSummaryOptions &options) {
  if (!IsGNUstepObjCRuntime(valobj))
    return false;
  std::optional<uint64_t> count = ReadNodeCount(valobj, /*want_value=*/false);
  if (!count)
    return false;
  stream.Printf("%" PRIu64 " element%s", *count, *count == 1 ? "" : "s");
  return true;
}

SyntheticChildrenFrontEnd *
lldb_private::formatters::GNUstepNSDictionarySyntheticFrontEndCreator(
    CXXSyntheticChildren *, lldb::ValueObjectSP valobj_sp) {
  // The abstract Foundation formatter can also send user subclasses here.
  // Decline unknown layouts so the debugger can show their real children.
  if (!valobj_sp ||
      !GNUstepClassMatches(*valobj_sp, {"GSDictionary", "GSMutableDictionary",
                                        "GSCachedDictionary"}))
    return nullptr;
  return new GNUstepMapSyntheticFrontEnd(valobj_sp, /*is_dictionary=*/true);
}

SyntheticChildrenFrontEnd *
lldb_private::formatters::GNUstepNSSetSyntheticFrontEndCreator(
    CXXSyntheticChildren *, lldb::ValueObjectSP valobj_sp) {
  // The abstract Foundation formatter can also send user subclasses here.
  // Decline unknown layouts so the debugger can show their real children.
  if (!valobj_sp || !GNUstepClassMatches(
                        *valobj_sp, {"GSSet", "GSMutableSet", "GSCountedSet"}))
    return nullptr;
  return new GNUstepMapSyntheticFrontEnd(valobj_sp, /*is_dictionary=*/false);
}
