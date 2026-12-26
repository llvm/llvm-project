//===-- ProcessElfCore.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <algorithm>
#include <cstdlib>

#include <memory>
#include <vector>

#include "lldb/Core/Module.h"
#include "lldb/Core/ModuleSpec.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Core/Section.h"
#include "lldb/Target/DynamicLoader.h"
#include "lldb/Target/MemoryRegionInfo.h"
#include "lldb/Target/Target.h"
#include "lldb/Target/UnixSignals.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "lldb/Utility/DataEncoder.h"
#include "lldb/Utility/LLDBLog.h"
#include "lldb/Utility/Log.h"
#include "lldb/Utility/State.h"

#include "llvm/ADT/AddressRanges.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/BinaryFormat/ELF.h"

#include "Plugins/DynamicLoader/POSIX-DYLD/DynamicLoaderPOSIXDYLD.h"
#include "Plugins/DynamicLoader/Static/DynamicLoaderStatic.h"
#include "Plugins/ObjectFile/ELF/ObjectFileELF.h"
#include "Plugins/ObjectFile/Placeholder/ObjectFilePlaceholder.h"
#include "Plugins/Process/elf-core/RegisterUtilities.h"
#include "ProcessElfCore.h"
#include "ThreadElfCore.h"

using namespace lldb_private;
namespace ELF = llvm::ELF;

LLDB_PLUGIN_DEFINE(ProcessElfCore)

llvm::StringRef ProcessElfCore::GetPluginDescriptionStatic() {
  return "ELF core dump plug-in.";
}

void ProcessElfCore::Terminate() {
  PluginManager::UnregisterPlugin(ProcessElfCore::CreateInstance);
}

lldb::ProcessSP ProcessElfCore::CreateInstance(lldb::TargetSP target_sp,
                                               lldb::ListenerSP listener_sp,
                                               const FileSpec *crash_file,
                                               bool can_connect) {
  lldb::ProcessSP process_sp;
  if (crash_file && !can_connect) {
    // Read enough data for an ELF32 header or ELF64 header Note: Here we care
    // about e_type field only, so it is safe to ignore possible presence of
    // the header extension.
    const size_t header_size = sizeof(llvm::ELF::Elf64_Ehdr);

    auto data_sp = FileSystem::Instance().CreateDataBuffer(
        crash_file->GetPath(), header_size, 0);
    if (data_sp && data_sp->GetByteSize() == header_size &&
        elf::ELFHeader::MagicBytesMatch(data_sp->GetBytes())) {
      elf::ELFHeader elf_header;
      DataExtractor data(data_sp, lldb::eByteOrderLittle, 4);
      lldb::offset_t data_offset = 0;
      if (elf_header.Parse(data, &data_offset)) {
        // Check whether we're dealing with a raw FreeBSD "full memory dump"
        // ELF vmcore that needs to be handled via FreeBSDKernel plugin instead.
        if (elf_header.e_ident[7] == 0xFF && elf_header.e_version == 0)
          return process_sp;
        if (elf_header.e_type == llvm::ELF::ET_CORE)
          process_sp = std::make_shared<ProcessElfCore>(target_sp, listener_sp,
                                                        *crash_file);
      }
    }
  }
  return process_sp;
}

bool ProcessElfCore::CanDebug(lldb::TargetSP target_sp,
                              bool plugin_specified_by_name) {
  // For now we are just making sure the file exists for a given module
  if (!m_core_module_sp && FileSystem::Instance().Exists(m_core_file)) {
    ModuleSpec core_module_spec(m_core_file, target_sp->GetArchitecture());
    core_module_spec.SetTarget(target_sp);
    Status error(ModuleList::GetSharedModule(core_module_spec, m_core_module_sp,
                                             nullptr, nullptr));
    if (m_core_module_sp) {
      ObjectFile *core_objfile = m_core_module_sp->GetObjectFile();
      if (core_objfile && core_objfile->GetType() == ObjectFile::eTypeCoreFile)
        return true;
    }
  }
  return false;
}

// ProcessElfCore constructor
ProcessElfCore::ProcessElfCore(lldb::TargetSP target_sp,
                               lldb::ListenerSP listener_sp,
                               const FileSpec &core_file)
    : PostMortemProcess(target_sp, listener_sp, core_file), m_uuids() {}

// Destructor
ProcessElfCore::~ProcessElfCore() {
  Clear();
  // We need to call finalize on the process before destroying ourselves to
  // make sure all of the broadcaster cleanup goes as planned. If we destruct
  // this class, then Process::~Process() might have problems trying to fully
  // destroy the broadcaster.
  Finalize(true /* destructing */);
}

lldb::addr_t ProcessElfCore::AddAddressRangeFromLoadSegment(
    const elf::ELFProgramHeader &header) {
  const lldb::addr_t addr = header.p_vaddr;
  FileRange file_range(header.p_offset, header.p_filesz);
  VMRangeToFileOffset::Entry range_entry(addr, header.p_memsz, file_range);

  // Only add to m_core_aranges if the file size is non zero. Some core files
  // have PT_LOAD segments for all address ranges, but set f_filesz to zero for
  // the .text sections since they can be retrieved from the object files.
  if (header.p_filesz > 0) {
    VMRangeToFileOffset::Entry *last_entry = m_core_aranges.Back();
    if (last_entry && last_entry->GetRangeEnd() == range_entry.GetRangeBase() &&
        last_entry->data.GetRangeEnd() == range_entry.data.GetRangeBase() &&
        last_entry->GetByteSize() == last_entry->data.GetByteSize()) {
      last_entry->SetRangeEnd(range_entry.GetRangeEnd());
      last_entry->data.SetRangeEnd(range_entry.data.GetRangeEnd());
    } else {
      m_core_aranges.Append(range_entry);
    }
  }
  // Keep mapped regions separate from m_core_aranges and uncoalesced so each
  // PT_LOAD's permissions are preserved.
  const uint32_t permissions =
      ((header.p_flags & llvm::ELF::PF_R) ? lldb::ePermissionsReadable : 0u) |
      ((header.p_flags & llvm::ELF::PF_W) ? lldb::ePermissionsWritable : 0u) |
      ((header.p_flags & llvm::ELF::PF_X) ? lldb::ePermissionsExecutable : 0u);

  MemoryRegionInfo region_info;
  region_info.GetRange() = MemoryRegionInfo::RangeType(addr, header.p_memsz);
  region_info.SetLLDBPermissions(permissions);
  region_info.SetMapped(eLazyBoolYes);
  region_info.SetMemoryTagged(eLazyBoolNo);
  m_core_range_infos.push_back(std::move(region_info));

  return addr;
}

lldb::addr_t ProcessElfCore::AddAddressRangeFromMemoryTagSegment(
    const elf::ELFProgramHeader &header) {
  // If lldb understood multiple kinds of tag segments we would record the type
  // of the segment here also. As long as there is only 1 type lldb looks for,
  // there is no need.
  FileRange file_range(header.p_offset, header.p_filesz);
  m_core_tag_ranges.Append(
      VMRangeToFileOffset::Entry(header.p_vaddr, header.p_memsz, file_range));

  return header.p_vaddr;
}

// Process Control
Status ProcessElfCore::DoLoadCore() {
  Status error;
  if (!m_core_module_sp) {
    error = Status::FromErrorString("invalid core module");
    return error;
  }

  ObjectFileELF *core = (ObjectFileELF *)(m_core_module_sp->GetObjectFile());
  if (core == nullptr) {
    error = Status::FromErrorString("invalid core object file");
    return error;
  }

  llvm::ArrayRef<elf::ELFProgramHeader> segments = core->ProgramHeaders();
  if (segments.size() == 0) {
    error = Status::FromErrorString("core file has no segments");
    return error;
  }

  // Even if the architecture is set in the target, we need to override it to
  // match the core file which is always single arch.
  ArchSpec arch(m_core_module_sp->GetArchitecture());

  ArchSpec target_arch = GetTarget().GetArchitecture();
  ArchSpec core_arch(m_core_module_sp->GetArchitecture());
  target_arch.MergeFrom(core_arch);
  GetTarget().SetArchitecture(target_arch, /*set_platform*/ true);

  SetUnixSignals(UnixSignals::Create(GetArchitecture()));

  SetCanJIT(false);

  m_thread_data_valid = true;

  m_core_range_infos.reserve(segments.size());
  bool ranges_are_sorted = true;
  lldb::addr_t vm_addr = 0;
  lldb::addr_t tag_addr = 0;
  /// Walk through segments and Thread and Address Map information.
  /// PT_NOTE - Contains Thread and Register information
  /// PT_LOAD - Contains a contiguous range of Process Address Space
  /// PT_AARCH64_MEMTAG_MTE - Contains AArch64 MTE memory tags for a range of
  ///                         Process Address Space.
  for (const elf::ELFProgramHeader &H : segments) {

    // Parse thread contexts and auxv structure
    if (H.p_type == llvm::ELF::PT_NOTE) {
      DataExtractor data = core->GetSegmentData(H);
      if (llvm::Error error = ParseThreadContextsFromNoteSegment(H, data))
        return Status::FromError(std::move(error));
    }
    // PT_LOAD segments contains address map
    if (H.p_type == llvm::ELF::PT_LOAD) {
      lldb::addr_t last_addr = AddAddressRangeFromLoadSegment(H);
      if (vm_addr > last_addr)
        ranges_are_sorted = false;
      vm_addr = last_addr;
    } else if (H.p_type == llvm::ELF::PT_AARCH64_MEMTAG_MTE) {
      lldb::addr_t last_addr = AddAddressRangeFromMemoryTagSegment(H);
      if (tag_addr > last_addr)
        ranges_are_sorted = false;
      tag_addr = last_addr;
    }
  }

  if (!ranges_are_sorted) {
    m_core_aranges.Sort();
    m_core_tag_ranges.Sort();
  }

  FinalizeMemoryRegionInfos();

  // Ensure we found at least one thread that was stopped on a signal.
  bool siginfo_signal_found = false;
  bool prstatus_signal_found = false;
  // Check we found a signal in a SIGINFO note.
  for (const auto &thread_data : m_thread_data) {
    if (!thread_data.siginfo_bytes.empty() || thread_data.signo != 0)
      siginfo_signal_found = true;
    if (thread_data.prstatus_sig != 0)
      prstatus_signal_found = true;
  }
  if (!siginfo_signal_found) {
    // If we don't have signal from SIGINFO use the signal from each threads
    // PRSTATUS note.
    if (prstatus_signal_found) {
      for (auto &thread_data : m_thread_data)
        thread_data.signo = thread_data.prstatus_sig;
    } else if (m_thread_data.size() > 0) {
      // If all else fails force the first thread to be SIGSTOP
      m_thread_data.begin()->signo =
          GetUnixSignals()->GetSignalNumberFromName("SIGSTOP");
    }
  }

  // Try to find gnu build id before we load the executable.
  UpdateBuildIdForNTFileEntries();

  // Core files are useless without the main executable. See if we can locate
  // the main executable using data we found in the core file notes.
  lldb::ModuleSP exe_module_sp = GetTarget().GetExecutableModule();
  if (!exe_module_sp) {
    ModuleSpec exe_module_spec;
    if (GetMainExecutableModuleSpec(exe_module_spec)) {
      exe_module_sp =
          GetTarget().GetOrCreateModule(exe_module_spec, true /* notify */);
      if (!exe_module_sp) {
        // Create an ELF file from memory for the main executable. The dynamic
        // loader requires the main executable so that it can extract the
        // DT_DEBUG key/value pair from the dynamic section and get the list
        // of shared libraries.
        std::optional<NT_FILE_Entry> exe_header =
            GetNTFileEntryForExecutableELFHeader();
        if (exe_header) {
          if (llvm::Expected<lldb::ModuleSP> module_sp_or_err =
                  ReadModuleFromMemory(exe_module_spec.GetFileSpec(),
                                       exe_header->start,
                                       exe_header->end - exe_header->start))
            exe_module_sp = *module_sp_or_err;
          else
            llvm::consumeError(module_sp_or_err.takeError());
        }
        // Create a placeholder module for the main executable if we failed to
        // create an ELF module from memory.
        if (!exe_module_sp) {
          lldb::addr_t load_addr =
              exe_header ? exe_header->start : LLDB_INVALID_ADDRESS;
          lldb::addr_t size =
              exe_header ? (exe_header->end - exe_header->start) : 0;
          exe_module_sp =
              Module::CreateModuleFromObjectFile<ObjectFilePlaceholder>(
                  exe_module_spec, load_addr, size);
          if (exe_module_spec.GetPlatformFileSpec())
            exe_module_sp->SetPlatformFileSpec(
                exe_module_spec.GetPlatformFileSpec());
        }
      }
      if (exe_module_sp)
        GetTarget().RebuildModuleListWithExecutable(exe_module_sp,
                                                    eLoadDependentsNo);
    }
  }
  return error;
}

void ProcessElfCore::UpdateBuildIdForNTFileEntries() {
  Log *log = GetLog(LLDBLog::Process);
  m_uuids.clear();
  for (NT_FILE_Entry &entry : m_nt_file_entries) {
    UUID uuid = FindBuidIdInCoreMemory(entry.start);
    if (uuid.IsValid()) {
      // Assert that either the path is not in the map or the UUID matches
      assert(m_uuids.count(entry.path) == 0 || m_uuids[entry.path] == uuid);
      m_uuids[entry.path] = uuid;
      LLDB_LOGF(log, "%s found UUID @ %16.16" PRIx64 ": %s \"%s\"",
                __FUNCTION__, entry.start, uuid.GetAsString().c_str(),
                entry.path.c_str());
    }
  }
}

void ProcessElfCore::FinalizeMemoryRegionInfos() {
  // Most kernels emit PT_LOAD segments in ascending p_vaddr order, but the
  // ELF gABI leaves ET_CORE contents unspecified. Check both base and size
  // since lookups prefer the shorter range when two segments share a base.
  auto &regions = m_core_range_infos;
  if (!llvm::is_sorted(regions))
    llvm::stable_sort(regions);

  // Keep the first header for identical ranges, even if permissions differ.
  auto last = llvm::unique(regions, [](const auto &a, const auto &b) {
    return a.GetRange() == b.GetRange();
  });
  regions.erase(last, regions.end());

  if (!m_core_tag_ranges.IsEmpty()) {
    for (MemoryRegionInfo &region : regions) {
      const auto &range = region.GetRange();
      const auto *tags =
          m_core_tag_ranges.FindEntryStartsAt(range.GetRangeBase());
      if (tags && tags->GetRangeEnd() == range.GetRangeEnd())
        region.SetMemoryTagged(eLazyBoolYes);
    }
  }

  if (m_nt_file_entries.empty())
    return;

  // The first NT_FILE entry with a matching start supplies the name, even
  // when its range differs from the PT_LOAD range.
  for (const auto &file : llvm::reverse(m_nt_file_entries)) {
    auto [first, end] =
        std::equal_range(regions.begin(), regions.end(), file.start);
    for (; first != end; ++first)
      first->SetName(file.path.empty() ? nullptr : file.path.c_str());
  }

  // Resolve overlapping NT_FILE entries in note order before filling gaps
  // in the PT_LOAD coverage. Earlier entries take precedence.
  llvm::AddressRangesMap files;
  files.reserve(m_nt_file_entries.size());
  for (auto [i, file] : llvm::enumerate(m_nt_file_entries))
    if (file.start < file.end)
      files.insert({file.start, file.end}, i);

  // Walk both lists in address order. Append new regions separately so
  // inserting a gap never shifts the remaining PT_LOAD regions.
  const size_t num_loads = regions.size();
  size_t i = 0;
  for (const auto &file : files) {
    lldb::addr_t cursor = file.Range.start();
    auto add_gap = [&](lldb::addr_t end) {
      MemoryRegionInfo &region = regions.emplace_back();
      region.GetRange() = MemoryRegionInfo::RangeType(cursor, end - cursor);
      region.SetMapped(eLazyBoolYes);
      const auto &path = m_nt_file_entries[file.Value].path;
      if (!path.empty())
        region.SetName(path.c_str());
    };
    for (; i < num_loads; ++i) {
      const auto range = regions[i].GetRange();
      if (range.GetRangeEnd() <= cursor)
        continue;
      if (range.GetRangeBase() >= file.Range.end())
        break;
      if (cursor < range.GetRangeBase())
        add_gap(range.GetRangeBase());
      cursor = range.GetRangeEnd();
      if (cursor >= file.Range.end())
        break;
    }
    if (cursor < file.Range.end())
      add_gap(file.Range.end());
  }
  std::inplace_merge(regions.begin(), regions.begin() + num_loads,
                     regions.end());
}

/// Correctly create a FileSpec from a path found in a core file.
///
/// This method will guess the path style more intelligently that specifying
/// a native path style since core files can contain paths from a different
/// system than the host system.
static FileSpec CreateFileSpecFromPath(llvm::StringRef path) {
  FileSpec::Style path_style = FileSpec::Style::native;
  if (auto guessed_style = FileSpec::GuessPathStyle(path))
    path_style = *guessed_style;
  return FileSpec(path, path_style);
}

bool ProcessElfCore::GetMainExecutableModuleSpec(ModuleSpec &exe_spec) {
  AuxVector aux_vector(m_auxv);
  exe_spec.GetArchitecture() = GetTarget().GetArchitecture();

  // Find the NT_FILE_Entry for the main executable's ELF header.
  std::optional<NT_FILE_Entry> exe_header =
      GetNTFileEntryForExecutableELFHeader();
  if (exe_header) {
    exe_spec.GetFileSpec() = CreateFileSpecFromPath(exe_header->path);
    exe_spec.SetLoadAddress(exe_header->start);
  }

  // If we failed to find the executable program in the NT_FILE list with the
  // program header address, then we can read the executable name from the value
  // of the AUXV_AT_EXECFN in the AUX vector. The reason we don't use this file
  // all of the time is if the program is launched using a symlink, the value of
  // the AUXV_AT_EXECFN string will be the symlink itself. The same goes for the
  // m_executable_name found in the NT_PRPSINFO section, it will be the name of
  // the symlink. Even if we did find a path above, we want to fill in this path
  // if it is different from main executable's path in the platform file name
  // in case someone needs to know how the executable was launched.
  if (auto execfn = aux_vector.GetAuxValue(AuxVector::AUXV_AT_EXECFN)) {
    Status error;
    std::string execfn_str;
    if (ReadCStringFromMemory(*execfn, execfn_str, error)) {
      // This path can be a symlink path. Set it as the main file spec if one
      // hasn't been set, else set the platform file spec.
      FileSpec execfn_spec = CreateFileSpecFromPath(execfn_str);
      if (exe_spec.GetFileSpec()) {
        // Fill in the platform file spec if it differs from the main path from
        // the resolved file info in the NT_FILE note.
        if (exe_spec.GetFileSpec() != execfn_spec)
          exe_spec.GetPlatformFileSpec() = execfn_spec;
      } else {
        // We don't have an executable file spec yet, lets set it.
        exe_spec.GetFileSpec() = execfn_spec;
      }
    }
  }

  // If we didn't set the executable file spec yet, lets set it from the info
  // from the NT_PRPSINFO. This usually is just a basename of the actual path
  // used to launch the binary, so this can be a symlink basename. But it will
  // be better than nothing since we will create a placeholder module for any
  // files that don't exist.
  if (!exe_spec.GetFileSpec() && !m_executable_name.empty())
    exe_spec.GetFileSpec() = CreateFileSpecFromPath(m_executable_name);

  // Try and find the UUID after the module spec was filled in.
  FindModuleUUID(exe_spec);

  // We succeeded if we got a path.
  return (bool)exe_spec.GetFileSpec();
}

bool ProcessElfCore::FindModuleUUID(ModuleSpec &spec) {
  if (spec.GetUUID().IsValid())
    return true;
  // Lookup the UUID for the given path in the map.
  // Note that this could be called by multiple threads so make sure
  // we access the map in a thread safe way (i.e. don't use operator[]).
  std::string path;
  // Sometimes the path to a file or shared library from the dynamic loader,
  // one of the main clients of this function, is a symlink. The information
  // in the NT_FILE note contains resolved paths and might not match. The
  // best way for us to find a module is by load address, so use this trick
  // if the load address is set in the module specification.
  if (std::optional<lldb::addr_t> load_addr = spec.GetLoadAddress()) {
    if (std::optional<NT_FILE_Entry> nt =
            GetNTFileEntryContainingAddress(*load_addr))
      path = nt->path;
  }
  // If we didn't find a file spec from the load address, fall back to using
  // the file spec.
  if (path.empty())
    path = spec.GetFileSpec().GetPath();

  auto it = m_uuids.find(path);
  if (it != m_uuids.end()) {
    Log *log = GetLog(LLDBLog::Process);
    spec.GetUUID() = it->second;
    LLDB_LOGF(log, "ProcessElfCore::FindModuleUUID() found UUID for %s: %s",
              spec.GetFileSpec().GetPath().c_str(),
              it->second.GetAsString().c_str());
  }
  return spec.GetUUID().IsValid();
}

lldb_private::DynamicLoader *ProcessElfCore::GetDynamicLoader() {
  if (!m_dyld_up) {
    llvm::StringRef dyld_name;
    if (GetTarget().GetArchitecture().GetMachine() == llvm::Triple::riscv32 &&
        GetTarget().GetArchitecture().GetTriple().getOS() ==
            llvm::Triple::UnknownOS)
      dyld_name = DynamicLoaderStatic::GetPluginNameStatic();
    else
      dyld_name = DynamicLoaderPOSIXDYLD::GetPluginNameStatic();
    m_dyld_up.reset(DynamicLoader::FindPlugin(this, dyld_name));
  }
  return m_dyld_up.get();
}

bool ProcessElfCore::DoUpdateThreadList(ThreadList &old_thread_list,
                                        ThreadList &new_thread_list) {
  const uint32_t num_threads = GetNumThreadContexts();
  if (!m_thread_data_valid)
    return false;

  for (lldb::tid_t tid = 0; tid < num_threads; ++tid) {
    const ThreadData &td = m_thread_data[tid];
    lldb::ThreadSP thread_sp(new ThreadElfCore(*this, td));
    new_thread_list.AddThread(thread_sp);
  }
  return new_thread_list.GetSize(false) > 0;
}

void ProcessElfCore::RefreshStateAfterStop() {}

Status ProcessElfCore::DoDestroy() { return Status(); }

// Process Queries

bool ProcessElfCore::IsAlive() { return true; }

// Process Memory
bool ProcessElfCore::ShouldUseMemoryCache(const ProcessAddress &process_addr) {
  // The core file is already a local copy of this memory.
  return false;
}

Status ProcessElfCore::DoGetMemoryRegionInfo(lldb::addr_t load_addr,
                                             MemoryRegionInfo &region_info) {
  region_info.Clear();
  auto following = llvm::upper_bound(m_core_range_infos, load_addr);
  // PT_LOAD ranges can overlap, so the immediate predecessor is not
  // necessarily the range containing load_addr.
  auto range_entry = std::find_if(m_core_range_infos.begin(), following,
                                  [load_addr](const auto &entry) {
                                    return entry.GetRange().Contains(load_addr);
                                  });
  if (range_entry != following) {
    region_info = *range_entry;
    return Status();
  }

  region_info.GetRange().SetRangeBase(load_addr);
  region_info.GetRange().SetRangeEnd(
      following == m_core_range_infos.end()
          ? LLDB_INVALID_ADDRESS
          : following->GetRange().GetRangeBase());
  region_info.SetReadable(eLazyBoolNo);
  region_info.SetWritable(eLazyBoolNo);
  region_info.SetExecutable(eLazyBoolNo);
  region_info.SetMapped(eLazyBoolNo);
  region_info.SetMemoryTagged(eLazyBoolNo);
  return Status();
}

size_t ProcessElfCore::DoReadMemory(const ProcessAddress &process_addr,
                                    void *buf, size_t size, Status &error) {
  lldb::addr_t addr = process_addr.GetValue();
  ObjectFile *core_objfile = m_core_module_sp->GetObjectFile();

  if (core_objfile == nullptr) {
    error = Status::FromErrorString("core file is not loaded");
    return 0;
  }

  // Get the address range
  const VMRangeToFileOffset::Entry *address_range =
      m_core_aranges.FindEntryThatContains(addr);
  if (address_range == nullptr || address_range->GetRangeEnd() < addr) {
    error = Status::FromErrorStringWithFormat(
        "core file does not contain 0x%" PRIx64, addr);
    return 0;
  }

  // Convert the address into core file offset
  const lldb::addr_t offset = addr - address_range->GetRangeBase();
  const lldb::addr_t file_start = address_range->data.GetRangeBase();
  const lldb::addr_t file_end = address_range->data.GetRangeEnd();
  size_t bytes_to_read = size; // Number of bytes to read from the core file
  size_t bytes_copied = 0;   // Number of bytes actually read from the core file
  lldb::addr_t bytes_left =
      0; // Number of bytes available in the core file from the given address

  // Figure out how many on-disk bytes remain in this segment starting at the
  // given offset
  if (file_end > file_start + offset)
    bytes_left = file_end - (file_start + offset);

  if (bytes_to_read > bytes_left)
    bytes_to_read = bytes_left;

  // If there is data available on the core file read it
  if (bytes_to_read)
    bytes_copied =
        core_objfile->CopyData(offset + file_start, bytes_to_read, buf);

  // A segment can have less data in the core file than it covers in memory,
  // for example when the kernel leaves out pages that were never touched.
  if (bytes_copied == 0) {
    const lldb::addr_t end =
        addr +
        std::min<lldb::addr_t>(size, address_range->GetRangeEnd() - addr);
    error = Status::FromErrorStringWithFormat(
        "core file does not contain data for [0x%" PRIx64 ", 0x%" PRIx64 ")",
        addr, end);
  }

  return bytes_copied;
}

llvm::Expected<std::vector<lldb::addr_t>>
ProcessElfCore::ReadMemoryTags(lldb::addr_t addr, size_t len) {
  ObjectFile *core_objfile = m_core_module_sp->GetObjectFile();
  if (core_objfile == nullptr)
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "No core object file.");

  llvm::Expected<const MemoryTagManager *> tag_manager_or_err =
      GetMemoryTagManager();
  if (!tag_manager_or_err)
    return tag_manager_or_err.takeError();

  // LLDB only supports AArch64 MTE tag segments so we do not need to worry
  // about the segment type here. If you got here then you must have a tag
  // manager (meaning you are debugging AArch64) and all the segments in this
  // list will have had type PT_AARCH64_MEMTAG_MTE.
  const VMRangeToFileOffset::Entry *tag_entry =
      m_core_tag_ranges.FindEntryThatContains(addr);
  // If we don't have a tag segment or the range asked for extends outside the
  // segment.
  if (!tag_entry || (addr + len) >= tag_entry->GetRangeEnd())
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "No tag segment that covers this range.");

  const MemoryTagManager *tag_manager = *tag_manager_or_err;
  return tag_manager->UnpackTagsFromCoreFileSegment(
      [core_objfile](lldb::offset_t offset, size_t length, void *dst) {
        return core_objfile->CopyData(offset, length, dst);
      },
      tag_entry->GetRangeBase(), tag_entry->data.GetRangeBase(), addr, len);
}

void ProcessElfCore::Clear() {
  m_thread_list.Clear();

  SetUnixSignals(std::make_shared<UnixSignals>());
}

void ProcessElfCore::Initialize() {
  PluginManager::RegisterPlugin(GetPluginNameStatic(),
                                GetPluginDescriptionStatic(), CreateInstance);
}

lldb::addr_t ProcessElfCore::GetImageInfoAddress() {
  lldb::ModuleSP executable_sp = GetTarget().GetExecutableModule();
  if (!executable_sp)
    return LLDB_INVALID_ADDRESS;
  ObjectFile *obj_file = executable_sp->GetObjectFile();
  Address addr = obj_file->GetImageInfoAddress(&GetTarget());

  if (addr.IsValid())
    return addr.GetLoadAddress(&GetTarget());
  return LLDB_INVALID_ADDRESS;
}

// Parse a FreeBSD NT_PRSTATUS note - see FreeBSD sys/procfs.h for details.
static void ParseFreeBSDPrStatus(ThreadData &thread_data,
                                 const DataExtractor &data,
                                 bool lp64) {
  lldb::offset_t offset = 0;
  int pr_version = data.GetU32(&offset);

  Log *log = GetLog(LLDBLog::Process);
  if (pr_version > 1)
    LLDB_LOGF(log, "FreeBSD PRSTATUS unexpected version %d", pr_version);

  // Skip padding, pr_statussz, pr_gregsetsz, pr_fpregsetsz, pr_osreldate
  if (lp64)
    offset += 32;
  else
    offset += 16;

  thread_data.signo = data.GetU32(&offset); // pr_cursig
  thread_data.tid = data.GetU32(&offset);   // pr_pid
  if (lp64)
    offset += 4;

  size_t len = data.GetByteSize() - offset;
  thread_data.gpregset = DataExtractor(data, offset, len);
}

// Parse a FreeBSD NT_PRPSINFO note - see FreeBSD sys/procfs.h for details.
static void ParseFreeBSDPrPsInfo(ProcessElfCore &process,
                                 const DataExtractor &data,
                                 bool lp64) {
  lldb::offset_t offset = 0;
  int pr_version = data.GetU32(&offset);

  Log *log = GetLog(LLDBLog::Process);
  if (pr_version > 1)
    LLDB_LOGF(log, "FreeBSD PRPSINFO unexpected version %d", pr_version);

  // Skip pr_psinfosz, pr_fname, pr_psargs
  offset += 108;
  if (lp64)
    offset += 4;

  process.SetID(data.GetU32(&offset)); // pr_pid
}

static llvm::Error ParseNetBSDProcInfo(const DataExtractor &data,
                                       uint32_t &cpi_nlwps,
                                       uint32_t &cpi_signo,
                                       uint32_t &cpi_siglwp,
                                       uint32_t &cpi_pid) {
  lldb::offset_t offset = 0;

  uint32_t version = data.GetU32(&offset);
  if (version != 1)
    return llvm::createStringError(
        "Error parsing NetBSD core(5) notes: Unsupported procinfo version");

  uint32_t cpisize = data.GetU32(&offset);
  if (cpisize != NETBSD::NT_PROCINFO_SIZE)
    return llvm::createStringError(
        "Error parsing NetBSD core(5) notes: Unsupported procinfo size");

  cpi_signo = data.GetU32(&offset); /* killing signal */

  offset += NETBSD::NT_PROCINFO_CPI_SIGCODE_SIZE;
  offset += NETBSD::NT_PROCINFO_CPI_SIGPEND_SIZE;
  offset += NETBSD::NT_PROCINFO_CPI_SIGMASK_SIZE;
  offset += NETBSD::NT_PROCINFO_CPI_SIGIGNORE_SIZE;
  offset += NETBSD::NT_PROCINFO_CPI_SIGCATCH_SIZE;
  cpi_pid = data.GetU32(&offset);
  offset += NETBSD::NT_PROCINFO_CPI_PPID_SIZE;
  offset += NETBSD::NT_PROCINFO_CPI_PGRP_SIZE;
  offset += NETBSD::NT_PROCINFO_CPI_SID_SIZE;
  offset += NETBSD::NT_PROCINFO_CPI_RUID_SIZE;
  offset += NETBSD::NT_PROCINFO_CPI_EUID_SIZE;
  offset += NETBSD::NT_PROCINFO_CPI_SVUID_SIZE;
  offset += NETBSD::NT_PROCINFO_CPI_RGID_SIZE;
  offset += NETBSD::NT_PROCINFO_CPI_EGID_SIZE;
  offset += NETBSD::NT_PROCINFO_CPI_SVGID_SIZE;
  cpi_nlwps = data.GetU32(&offset); /* number of LWPs */

  offset += NETBSD::NT_PROCINFO_CPI_NAME_SIZE;
  cpi_siglwp = data.GetU32(&offset); /* LWP target of killing signal */

  return llvm::Error::success();
}

/// Return the killing signal from an OpenBSD NT_OPENBSD_PROCINFO note, or 0.
static int ParseOpenBSDProcInfo(const DataExtractor &data) {
  lldb::offset_t offset = 0;

  int version = data.GetU32(&offset);
  if (version != 1)
    return 0;

  offset += 4;
  return data.GetU32(&offset);
}

llvm::Expected<std::vector<CoreNote>>
ProcessElfCore::parseSegment(const DataExtractor &segment) {
  lldb::offset_t offset = 0;
  std::vector<CoreNote> result;

  while (offset < segment.GetByteSize()) {
    ELFNote note = ELFNote();
    if (!note.Parse(segment, &offset))
      return llvm::createStringError("unable to parse note segment");

    if (!segment.ValidOffsetForDataOfSize(offset, note.n_descsz))
      return llvm::createStringError("truncated ELF note descriptor");

    // Only the distance to the next note includes alignment padding.
    result.push_back({note, DataExtractor(segment, offset, note.n_descsz)});
    offset += llvm::alignTo(note.n_descsz, 4);
  }

  return std::move(result);
}

llvm::Error ProcessElfCore::parseFreeBSDNotes(llvm::ArrayRef<CoreNote> notes) {
  ArchSpec arch = GetArchitecture();
  bool lp64 = (arch.GetMachine() == llvm::Triple::aarch64 ||
               arch.GetMachine() == llvm::Triple::ppc64 ||
               arch.GetMachine() == llvm::Triple::x86_64);
  bool have_prstatus = false;
  bool have_prpsinfo = false;
  ThreadData thread_data;
  for (const auto &note : notes) {
    if (note.info.n_name != "FreeBSD")
      continue;

    if ((note.info.n_type == ELF::NT_PRSTATUS && have_prstatus) ||
        (note.info.n_type == ELF::NT_PRPSINFO && have_prpsinfo)) {
      assert(thread_data.gpregset.GetByteSize() > 0);
      // Add the new thread to thread list
      m_thread_data.push_back(thread_data);
      thread_data = ThreadData();
      have_prstatus = false;
      have_prpsinfo = false;
    }

    switch (note.info.n_type) {
    case ELF::NT_PRSTATUS:
      have_prstatus = true;
      ParseFreeBSDPrStatus(thread_data, note.data, lp64);
      break;
    case ELF::NT_PRPSINFO:
      have_prpsinfo = true;
      ParseFreeBSDPrPsInfo(*this, note.data, lp64);
      break;
    case ELF::NT_FREEBSD_THRMISC: {
      lldb::offset_t offset = 0;
      thread_data.name = note.data.GetCStr(&offset, 20);
      break;
    }
    case ELF::NT_FREEBSD_PROCSTAT_AUXV:
      // FreeBSD prefixes the vector with sizeof(Elf_Auxinfo) as a 32-bit int.
      m_auxv = DataExtractor(note.data, 4, note.data.BytesLeft(4));
      break;
    default:
      thread_data.notes.push_back(note);
      break;
    }
  }
  if (!have_prstatus) {
    return llvm::createStringError(
        "Could not find NT_PRSTATUS note in core file.");
  }
  m_thread_data.push_back(thread_data);
  return llvm::Error::success();
}

/// NetBSD specific Thread context from PT_NOTE segment
///
/// NetBSD ELF core files use notes to provide information about
/// the process's state.  The note name is "NetBSD-CORE" for
/// information that is global to the process, and "NetBSD-CORE@nn",
/// where "nn" is the lwpid of the LWP that the information belongs
/// to (such as register state).
///
/// NetBSD uses the following note identifiers:
///
///      ELF_NOTE_NETBSD_CORE_PROCINFO (value 1)
///             Note is a "netbsd_elfcore_procinfo" structure.
///      ELF_NOTE_NETBSD_CORE_AUXV     (value 2; since NetBSD 8.0)
///             Note is an array of AuxInfo structures.
///
/// NetBSD also uses ptrace(2) request numbers (the ones that exist in
/// machine-dependent space) to identify register info notes.  The
/// info in such notes is in the same format that ptrace(2) would
/// export that information.
///
/// For more information see /usr/include/sys/exec_elf.h
///
llvm::Error ProcessElfCore::parseNetBSDNotes(llvm::ArrayRef<CoreNote> notes) {
  ThreadData thread_data;
  bool had_nt_regs = false;

  // To be extracted from struct netbsd_elfcore_procinfo
  // Used to sanity check of the LWPs of the process
  uint32_t nlwps = 0;
  uint32_t signo = 0;  // killing signal
  uint32_t siglwp = 0; // LWP target of killing signal
  uint32_t pr_pid = 0;

  for (const auto &note : notes) {
    llvm::StringRef name = note.info.n_name;

    if (name == "NetBSD-CORE") {
      if (note.info.n_type == NETBSD::NT_PROCINFO) {
        llvm::Error error = ParseNetBSDProcInfo(note.data, nlwps, signo,
                                                siglwp, pr_pid);
        if (error)
          return error;
        SetID(pr_pid);
      } else if (note.info.n_type == NETBSD::NT_AUXV) {
        m_auxv = note.data;
      }
    } else if (name.consume_front("NetBSD-CORE@")) {
      lldb::tid_t tid;
      if (name.getAsInteger(10, tid))
        return llvm::createStringError(
            "Error parsing NetBSD core(5) notes: Cannot convert LWP ID "
            "to integer");

      switch (GetArchitecture().GetMachine()) {
      case llvm::Triple::aarch64: {
        // Assume order PT_GETREGS, PT_GETFPREGS
        if (note.info.n_type == NETBSD::AARCH64::NT_REGS) {
          // If this is the next thread, push the previous one first.
          if (had_nt_regs) {
            m_thread_data.push_back(thread_data);
            thread_data = ThreadData();
            had_nt_regs = false;
          }

          thread_data.gpregset = note.data;
          thread_data.tid = tid;
          if (thread_data.gpregset.GetByteSize() == 0)
            return llvm::createStringError(
                "Could not find general purpose registers note in core file.");
          had_nt_regs = true;
        } else if (note.info.n_type == NETBSD::AARCH64::NT_FPREGS) {
          if (!had_nt_regs || tid != thread_data.tid)
            return llvm::createStringError(
                "Error parsing NetBSD core(5) notes: Unexpected order "
                "of NOTEs PT_GETFPREG before PT_GETREG");
          thread_data.notes.push_back(note);
        }
      } break;
      case llvm::Triple::x86: {
        // Assume order PT_GETREGS, PT_GETFPREGS
        if (note.info.n_type == NETBSD::I386::NT_REGS) {
          // If this is the next thread, push the previous one first.
          if (had_nt_regs) {
            m_thread_data.push_back(thread_data);
            thread_data = ThreadData();
            had_nt_regs = false;
          }

          thread_data.gpregset = note.data;
          thread_data.tid = tid;
          if (thread_data.gpregset.GetByteSize() == 0)
            return llvm::createStringError(
                "Could not find general purpose registers note in core file.");
          had_nt_regs = true;
        } else if (note.info.n_type == NETBSD::I386::NT_FPREGS) {
          if (!had_nt_regs || tid != thread_data.tid)
            return llvm::createStringError(
                "Error parsing NetBSD core(5) notes: Unexpected order "
                "of NOTEs PT_GETFPREG before PT_GETREG");
          thread_data.notes.push_back(note);
        }
      } break;
      case llvm::Triple::x86_64: {
        // Assume order PT_GETREGS, PT_GETFPREGS
        if (note.info.n_type == NETBSD::AMD64::NT_REGS) {
          // If this is the next thread, push the previous one first.
          if (had_nt_regs) {
            m_thread_data.push_back(thread_data);
            thread_data = ThreadData();
            had_nt_regs = false;
          }

          thread_data.gpregset = note.data;
          thread_data.tid = tid;
          if (thread_data.gpregset.GetByteSize() == 0)
            return llvm::createStringError(
                "Could not find general purpose registers note in core file.");
          had_nt_regs = true;
        } else if (note.info.n_type == NETBSD::AMD64::NT_FPREGS) {
          if (!had_nt_regs || tid != thread_data.tid)
            return llvm::createStringError(
                "Error parsing NetBSD core(5) notes: Unexpected order "
                "of NOTEs PT_GETFPREG before PT_GETREG");
          thread_data.notes.push_back(note);
        }
      } break;
      default:
        break;
      }
    }
  }

  // Push the last thread.
  if (had_nt_regs)
    m_thread_data.push_back(thread_data);

  if (m_thread_data.empty())
    return llvm::createStringError(
        "Error parsing NetBSD core(5) notes: No threads information "
        "specified in notes");

  if (m_thread_data.size() != nlwps)
    return llvm::createStringError(
        "Error parsing NetBSD core(5) notes: Mismatch between the number "
        "of LWPs in netbsd_elfcore_procinfo and the number of LWPs specified "
        "by MD notes");

  // Signal targeted at the whole process.
  if (siglwp == 0) {
    for (auto &data : m_thread_data)
      data.signo = signo;
  }
  // Signal destined for a particular LWP.
  else {
    bool passed = false;

    for (auto &data : m_thread_data) {
      if (data.tid == siglwp) {
        data.signo = signo;
        passed = true;
        break;
      }
    }

    if (!passed)
      return llvm::createStringError(
          "Error parsing NetBSD core(5) notes: Signal passed to unknown LWP");
  }

  return llvm::Error::success();
}

/// On 64-bit platforms, each OpenBSD auxv entry is two 64-bit words, but the
/// id is a 32-bit value in the first 4 bytes of the first word, followed by 4
/// bytes of padding. AuxVector reads the id as the whole 64-bit word, like
/// Elf64_auxv_t, which only gives the right value on little-endian platforms,
/// so convert the entries.
static DataExtractor ConvertOpenBSDAuxv(const DataExtractor &data) {
  if (data.GetAddressByteSize() != 8)
    return DataExtractor(data);

  DataEncoder encoder(data.GetByteOrder(), data.GetAddressByteSize());
  lldb::offset_t offset = 0;
  while (data.ValidOffsetForDataOfSize(offset, 16)) {
    uint32_t id = data.GetU32(&offset);
    offset += 4;
    uint64_t value = data.GetU64(&offset);
    encoder.AppendU64(id);
    encoder.AppendU64(value);
  }

  lldb::DataBufferSP buffer_sp = encoder.GetDataBuffer();
  return DataExtractor(buffer_sp, data.GetByteOrder(),
                       data.GetAddressByteSize());
}

/// OpenBSD/riscv64's struct reg holds ra, sp, gp, tp, t0-t6, s0-s11, a0-a7,
/// sepc and sstatus. The riscv64 register context expects the layout of the
/// Linux registers, pc followed by x1-x31, so convert the registers.
static DataExtractor ConvertOpenBSDRISCV64Regs(const DataExtractor &data) {
  enum { RA, SP, GP, TP, T0, S0 = T0 + 7, A0 = S0 + 12, SEPC = A0 + 8 };
  if (!data.ValidOffsetForDataOfSize(0, (SEPC + 1) * 8))
    return DataExtractor(data);

  uint64_t regs[SEPC + 1];
  lldb::offset_t offset = 0;
  for (uint64_t &reg : regs)
    reg = data.GetU64(&offset);

  DataEncoder encoder(data.GetByteOrder(), data.GetAddressByteSize());
  encoder.AppendU64(regs[SEPC]);
  for (int reg : {RA, SP, GP, TP})
    encoder.AppendU64(regs[reg]);
  for (int i = 0; i < 3; i++) // t0-t2
    encoder.AppendU64(regs[T0 + i]);
  for (int i = 0; i < 2; i++) // s0-s1
    encoder.AppendU64(regs[S0 + i]);
  for (int i = 0; i < 8; i++) // a0-a7
    encoder.AppendU64(regs[A0 + i]);
  for (int i = 2; i < 12; i++) // s2-s11
    encoder.AppendU64(regs[S0 + i]);
  for (int i = 3; i < 7; i++) // t3-t6
    encoder.AppendU64(regs[T0 + i]);

  lldb::DataBufferSP buffer_sp = encoder.GetDataBuffer();
  return DataExtractor(buffer_sp, data.GetByteOrder(),
                       data.GetAddressByteSize());
}

llvm::Error ProcessElfCore::parseOpenBSDNotes(llvm::ArrayRef<CoreNote> notes) {
  int signo = 0;
  for (const auto &note : notes) {
    llvm::StringRef name = note.info.n_name;

    // Process-wide notes are named "OpenBSD".
    if (name == "OpenBSD") {
      switch (note.info.n_type) {
      case OPENBSD::NT_PROCINFO:
        signo = ParseOpenBSDProcInfo(note.data);
        break;
      case OPENBSD::NT_AUXV:
        m_auxv = ConvertOpenBSDAuxv(note.data);
        break;
      default:
        break;
      }
      continue;
    }

    // Per-thread notes are named "OpenBSD@<tid>".  All the notes of a thread
    // are written together, the thread that caused the core dump first.
    if (!name.consume_front("OpenBSD@"))
      continue;

    lldb::tid_t tid;
    if (name.getAsInteger(10, tid))
      return llvm::createStringError(
          "Error parsing OpenBSD core notes: Cannot convert thread ID to "
          "integer");

    if (m_thread_data.empty() || m_thread_data.back().tid != tid) {
      ThreadData thread_data = {};
      thread_data.tid = tid;
      m_thread_data.push_back(thread_data);
    }

    ThreadData &thread_data = m_thread_data.back();
    switch (note.info.n_type) {
    case OPENBSD::NT_REGS:
      if (GetArchitecture().GetMachine() == llvm::Triple::riscv64)
        thread_data.gpregset = ConvertOpenBSDRISCV64Regs(note.data);
      else
        thread_data.gpregset = note.data;
      break;
    default:
      thread_data.notes.push_back(note);
      break;
    }
  }

  if (m_thread_data.empty())
    return llvm::createStringError(
        "Error parsing OpenBSD core notes: No thread notes found");

  for (const ThreadData &thread_data : m_thread_data) {
    if (thread_data.gpregset.GetByteSize() == 0)
      return llvm::createStringError(
          "Error parsing OpenBSD core notes: No general purpose registers "
          "for thread " +
          llvm::Twine(thread_data.tid));
  }

  m_thread_data.front().signo = signo;
  return llvm::Error::success();
}

/// A description of a linux process usually contains the following NOTE
/// entries:
/// - NT_PRPSINFO - General process information like pid, uid, name, ...
/// - NT_SIGINFO - Information about the signal that terminated the process
/// - NT_AUXV - Process auxiliary vector
/// - NT_FILE - Files mapped into memory
///
/// Additionally, for each thread in the process the core file will contain at
/// least the NT_PRSTATUS note, containing the thread id and general purpose
/// registers. It may include additional notes for other register sets (floating
/// point and vector registers, ...). The tricky part here is that some of these
/// notes have "CORE" in their owner fields, while other set it to "LINUX".
llvm::Error ProcessElfCore::parseLinuxNotes(llvm::ArrayRef<CoreNote> notes) {
  const ArchSpec &arch = GetArchitecture();
  bool have_prstatus = false;
  bool have_prpsinfo = false;
  ThreadData thread_data;
  for (const auto &note : notes) {
    if (note.info.n_name != "CORE" && note.info.n_name != "LINUX")
      continue;

    if ((note.info.n_type == ELF::NT_PRSTATUS && have_prstatus) ||
        (note.info.n_type == ELF::NT_PRPSINFO && have_prpsinfo)) {
      assert(thread_data.gpregset.GetByteSize() > 0);
      // Add the new thread to thread list
      m_thread_data.push_back(thread_data);
      thread_data = ThreadData();
      have_prstatus = false;
      have_prpsinfo = false;
    }

    switch (note.info.n_type) {
    case ELF::NT_PRSTATUS: {
      have_prstatus = true;
      ELFLinuxPrStatus prstatus;
      Status status = prstatus.Parse(note.data, arch);
      if (status.Fail())
        return status.ToError();
      thread_data.prstatus_sig = prstatus.pr_cursig;
      thread_data.tid = prstatus.pr_pid;
      uint32_t header_size = ELFLinuxPrStatus::GetSize(arch);
      size_t len = note.data.GetByteSize() - header_size;
      thread_data.gpregset = DataExtractor(note.data, header_size, len);
      break;
    }
    case ELF::NT_PRPSINFO: {
      have_prpsinfo = true;
      ELFLinuxPrPsInfo prpsinfo;
      Status status = prpsinfo.Parse(note.data, arch);
      if (status.Fail())
        return status.ToError();
      thread_data.name.assign (prpsinfo.pr_fname, strnlen (prpsinfo.pr_fname, sizeof (prpsinfo.pr_fname)));
      SetID(prpsinfo.pr_pid);
      m_executable_name = thread_data.name;
      auto core_arg = llvm::StringRef(prpsinfo.pr_psargs,
                                      strnlen(prpsinfo.pr_psargs,
                                              sizeof(prpsinfo.pr_psargs)))
                          .str();
      // pr_psargs's char array used to represent arguments is only 80 character
      // long (\0 included), for a total of 79.
      // We set core_arg's m_might_be_truncated = true if its size
      // is the maximum (79).
      m_process_args =
          CoreArgs(core_arg, /*might_be_truncated=*/core_arg.size() ==
                                 sizeof(prpsinfo.pr_psargs) - 1);
      break;
    }
    case ELF::NT_SIGINFO: {
      lldb::offset_t size = note.data.GetByteSize();
      lldb::offset_t offset = 0;
      const char *bytes =
          static_cast<const char *>(note.data.GetData(&offset, size));
      thread_data.siginfo_bytes = llvm::StringRef(bytes, size);
      break;
    }
    case ELF::NT_FILE: {
      m_nt_file_entries.clear();
      lldb::offset_t offset = 0;
      const uint64_t count = note.data.GetAddress(&offset);
      const lldb::addr_t page_size =
          note.data.GetAddress(&offset); // Skip page size
      for (uint64_t i = 0; i < count; ++i) {
        NT_FILE_Entry entry;
        entry.start = note.data.GetAddress(&offset);
        entry.end = note.data.GetAddress(&offset);
        entry.original_file_offset = note.data.GetAddress(&offset) * page_size;
        m_nt_file_entries.push_back(entry);
      }
      for (uint64_t i = 0; i < count; ++i) {
        const char *path = note.data.GetCStr(&offset);
        if (path && path[0])
          m_nt_file_entries[i].path.assign(path);
      }
      break;
    }
    case ELF::NT_AUXV:
      m_auxv = note.data;
      break;
    default:
      thread_data.notes.push_back(note);
      break;
    }
  }
  // Add last entry in the note section
  if (have_prstatus)
    m_thread_data.push_back(thread_data);
  return llvm::Error::success();
}

/// Parse Thread context from PT_NOTE segment and store it in the thread list
/// A note segment consists of one or more NOTE entries, but their types and
/// meaning differ depending on the OS.
llvm::Error ProcessElfCore::ParseThreadContextsFromNoteSegment(
    const elf::ELFProgramHeader &segment_header,
    const DataExtractor &segment_data) {
  assert(segment_header.p_type == llvm::ELF::PT_NOTE);

  auto notes_or_error = parseSegment(segment_data);
  if(!notes_or_error)
    return notes_or_error.takeError();
  switch (GetArchitecture().GetTriple().getOS()) {
  case llvm::Triple::FreeBSD:
    return parseFreeBSDNotes(*notes_or_error);
  case llvm::Triple::Linux:
    return parseLinuxNotes(*notes_or_error);
  case llvm::Triple::NetBSD:
    return parseNetBSDNotes(*notes_or_error);
  case llvm::Triple::OpenBSD:
    return parseOpenBSDNotes(*notes_or_error);
  default:
    // Treat bare-metal 32-bit RISC-V like Linux.
    if (GetTarget().GetArchitecture().GetMachine() == llvm::Triple::riscv32 &&
        GetTarget().GetArchitecture().GetTriple().getOS() ==
            llvm::Triple::UnknownOS)
      return parseLinuxNotes(*notes_or_error);
    else
      return llvm::createStringError(
          "don't know how to parse core file: unsupported OS");
  }
}

std::optional<lldb::addr_t>
ProcessElfCore::FindAddressForFileOffset(lldb::addr_t elf_header_addr,
                                         lldb::addr_t file_offset) {

  // Find the ELF header entry for the ELF header address. That gives us the
  // name of the file we are looking for, and we only want to look at those
  // entries when looking for the file_offset that was passed in.
  if (std::optional<ProcessElfCore::NT_FILE_Entry> header_entry =
          GetNTFileEntryContainingAddress(elf_header_addr)) {
    // Check if this entry contains the file offset and return if it does.
    if (auto result = header_entry->GetLoadAddressForFileOffset(file_offset))
      return result;

    // The NT_FILE_Entry for the ELF header address doesn't contain the file
    // offset. We need to find all of the NT_FILE_Entry structs that match the
    // path and search for the correct entry since the NT_FILE_Entry objects
    // know their original file offset. A file can be mapped more than once.
    // The lowest matching address at or above the ELF header belongs to the
    // same load of the file. The returned entries are sorted by low address.
    std::vector<ProcessElfCore::NT_FILE_Entry> matching_entries =
        GetNTFileEntriesForMatchingPath(header_entry->path);

    for (const NT_FILE_Entry &entry : matching_entries) {
      if (entry.start < elf_header_addr)
        continue;
      if (auto result = entry.GetLoadAddressForFileOffset(file_offset))
        return result;
    }
  }
  return std::nullopt;
}

UUID ProcessElfCore::FindBuidIdInCoreMemory(lldb::addr_t address) {
  UUID invalid_uuid;
  const uint32_t addr_size = GetAddressByteSize();
  const size_t elf_header_size = addr_size == 4 ? sizeof(llvm::ELF::Elf32_Ehdr)
                                                : sizeof(llvm::ELF::Elf64_Ehdr);

  std::vector<uint8_t> elf_header_bytes;
  elf_header_bytes.resize(elf_header_size);
  Status error;
  size_t byte_read =
      ReadMemory(address, elf_header_bytes.data(), elf_header_size, error);
  if (byte_read != elf_header_size ||
      !elf::ELFHeader::MagicBytesMatch(elf_header_bytes.data()))
    return invalid_uuid;
  DataExtractor elf_header_data(elf_header_bytes.data(), elf_header_size,
                                GetByteOrder(), addr_size);
  lldb::offset_t offset = 0;

  elf::ELFHeader elf_header;
  elf_header.Parse(elf_header_data, &offset);

  // e_phoff is an offset in the file, not from the load address. They are
  // the same when the program headers are in the first PT_LOAD, but tools
  // such as patchelf can move them to a segment at the end of the file
  // that is mapped elsewhere. Before the program headers are read, only
  // NT_FILE maps file offsets to addresses.
  std::optional<lldb::addr_t> ph_addr_or_none =
      FindAddressForFileOffset(address, elf_header.e_phoff);
  if (!ph_addr_or_none)
    return invalid_uuid;
  const lldb::addr_t ph_addr = *ph_addr_or_none;

  std::vector<uint8_t> ph_bytes;
  ph_bytes.resize(elf_header.e_phentsize);
  lldb::addr_t base_addr = 0;
  bool found_first_load_segment = false;
  for (unsigned int i = 0; i < elf_header.e_phnum; ++i) {
    byte_read = ReadMemory(ph_addr + i * elf_header.e_phentsize,
                           ph_bytes.data(), elf_header.e_phentsize, error);
    if (byte_read != elf_header.e_phentsize)
      break;
    DataExtractor program_header_data(ph_bytes.data(), elf_header.e_phentsize,
                                      GetByteOrder(), addr_size);
    offset = 0;
    elf::ELFProgramHeader program_header;
    program_header.Parse(program_header_data, &offset);
    if (program_header.p_type == llvm::ELF::PT_LOAD &&
        !found_first_load_segment) {
      base_addr = program_header.p_vaddr;
      found_first_load_segment = true;
    }
    if (program_header.p_type != llvm::ELF::PT_NOTE)
      continue;

    std::vector<uint8_t> note_bytes;
    note_bytes.resize(program_header.p_memsz);

    // We need to slide the address of the p_vaddr as these values don't get
    // relocated in memory.
    const lldb::addr_t vaddr = program_header.p_vaddr + address - base_addr;
    byte_read =
        ReadMemory(vaddr, note_bytes.data(), program_header.p_memsz, error);
    if (byte_read != program_header.p_memsz)
      continue;
    DataExtractor segment_data(note_bytes.data(), note_bytes.size(),
                               GetByteOrder(), addr_size);
    auto notes_or_error = parseSegment(segment_data);
    if (!notes_or_error) {
      llvm::consumeError(notes_or_error.takeError());
      return invalid_uuid;
    }
    for (const CoreNote &note : *notes_or_error) {
      if (note.info.n_namesz == 4 &&
          note.info.n_type == llvm::ELF::NT_GNU_BUILD_ID &&
          "GNU" == note.info.n_name &&
          note.data.ValidOffsetForDataOfSize(0, note.info.n_descsz))
        return UUID(note.data.GetData().take_front(note.info.n_descsz));
    }
  }
  return invalid_uuid;
}

uint32_t ProcessElfCore::GetNumThreadContexts() {
  if (!m_thread_data_valid)
    DoLoadCore();
  return m_thread_data.size();
}

ArchSpec ProcessElfCore::GetArchitecture() {
  ArchSpec arch = m_core_module_sp->GetObjectFile()->GetArchitecture();

  ArchSpec target_arch = GetTarget().GetArchitecture();
  arch.MergeFrom(target_arch);

  // On MIPS there is no way to differentiate betwenn 32bit and 64bit core
  // files and this information can't be merged in from the target arch so we
  // fail back to unconditionally returning the target arch in this config.
  if (target_arch.IsMIPS()) {
    return target_arch;
  }

  return arch;
}

DataExtractor ProcessElfCore::GetAuxvData() {
  assert(m_auxv.GetByteSize() == 0 ||
         (m_auxv.GetByteOrder() == GetByteOrder() &&
          m_auxv.GetAddressByteSize() == GetAddressByteSize()));
  return DataExtractor(m_auxv);
}
std::optional<Process::CoreArgs> ProcessElfCore::GetCoreFileArgs() {
  if (m_process_args.empty())
    return std::nullopt;
  return m_process_args;
}

bool ProcessElfCore::GetProcessInfo(ProcessInstanceInfo &info) {
  info.Clear();
  info.SetProcessID(GetID());
  info.SetArchitecture(GetArchitecture());
  ModuleSpec exe_module_spec;
  bool added_executable = false;
  lldb::ModuleSP module_sp = GetTarget().GetExecutableModule();
  const bool add_exe_file_as_first_arg = true;
  if (module_sp) {
    info.SetExecutableFile(GetTarget().GetExecutableModule()->GetFileSpec(),
                           add_exe_file_as_first_arg);
    added_executable = true;
  } else {
    ModuleSpec exe_module_spec;
    if (GetMainExecutableModuleSpec(exe_module_spec)) {
      if (exe_module_spec.GetFileSpec()) {
        info.SetExecutableFile(exe_module_spec.GetFileSpec(),
                               add_exe_file_as_first_arg);
        added_executable = true;
      }
    }
  }
  Args process_args = m_process_args.as_args();
  bool first_arg_is_executable = true;
  if (added_executable) {
    // Strip the executable name from the process args as it can be a symlink
    // that doesn't match the executable we would have created from a call to
    // GetMainExecutableModuleSpec(...).
    first_arg_is_executable = false;
    info.SetArg0(process_args.GetArgumentAtIndex(0));
    process_args.DeleteArgumentAtIndex(0);
  }
  info.SetArguments(process_args, first_arg_is_executable);
  return true;
}

/// Find the NT_FILE entry that contains an address.
std::optional<ProcessElfCore::NT_FILE_Entry>
ProcessElfCore::GetNTFileEntryContainingAddress(lldb::addr_t addr) {
  for (const NT_FILE_Entry &file_entry : m_nt_file_entries) {
    if (file_entry.start <= addr && addr < file_entry.end)
      return file_entry;
  }
  return std::nullopt;
}

std::vector<ProcessElfCore::NT_FILE_Entry>
ProcessElfCore::GetNTFileEntriesForMatchingPath(const std::string &path) {
  std::vector<ProcessElfCore::NT_FILE_Entry> matching_entries;
  // There must be a valid path.
  if (path.empty())
    return matching_entries;
  for (const NT_FILE_Entry &e : m_nt_file_entries) {
    if (path == e.path)
      matching_entries.push_back(e);
  }

  // Sort by start address before returning.
  llvm::sort(matching_entries,
             [](const NT_FILE_Entry &LHS, const NT_FILE_Entry &RHS) {
               return LHS.start < RHS.start;
             });

  return matching_entries;
}

std::optional<ProcessElfCore::NT_FILE_Entry>
ProcessElfCore::GetNTFileEntryForExecutableELFHeader() {
  /// This method will search for the first NT_FILE entry that contains the
  /// executable's ELF header. We use the AUXV_AT_PHDR from the aux vector to
  /// find the address of the main executable's program headers and then find
  /// the NT_FILE entry that contains this address.
  ///
  /// Previously we would try to find the first NT_FILE entry that had a path
  /// that ended with the executable name found in the NT_PRPSINFO note, but
  /// this basename can be the name of a symlink and not the actual resolved
  /// executable file found in the NT_FILE entry so this could fail for cases
  /// where a symlink was used to launch the program, and that symlink's
  /// base name was different from the resolved executable file's name in
  /// the NT_FILE entry.
  if (m_nt_file_entries.empty())
    return std::nullopt;
  // The AUX vector has the load address of the program headers from the main
  // executable as the value for AUXV_AT_PHDR. We can use this value to find
  // the NT_FILE entry that contains this address and this will locate the main
  // executable's mapping that contains the ELF header.
  AuxVector aux_vector(m_auxv);
  if (std::optional<uint64_t> opt_value =
          aux_vector.GetAuxValue(AuxVector::AUXV_AT_PHDR)) {
    if (std::optional<NT_FILE_Entry> nt =
            GetNTFileEntryContainingAddress(*opt_value))
      return *nt;
  }
  // Fall back to trying to find the first NT_FILE entry that contains the entry
  // point address.
  if (std::optional<uint64_t> opt_value =
          aux_vector.GetAuxValue(AuxVector::AUXV_AT_ENTRY)) {
    if (std::optional<NT_FILE_Entry> nt =
            GetNTFileEntryContainingAddress(*opt_value))
      return *nt;
  }
  return std::nullopt;
}
