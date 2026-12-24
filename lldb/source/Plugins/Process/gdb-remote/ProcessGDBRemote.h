//===-- ProcessGDBRemote.h --------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_PROCESS_GDB_REMOTE_PROCESSGDBREMOTE_H
#define LLDB_SOURCE_PLUGINS_PROCESS_GDB_REMOTE_PROCESSGDBREMOTE_H

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "lldb/Core/Diagnostics.h"
#include "lldb/Core/LoadedModuleInfoList.h"
#include "lldb/Core/ModuleSpec.h"
#include "lldb/Core/ThreadSafeValue.h"
#include "lldb/Host/HostThread.h"
#include "lldb/Target/DynamicRegisterInfo.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/Thread.h"
#include "lldb/Utility/ArchSpec.h"
#include "lldb/Utility/Broadcaster.h"
#include "lldb/Utility/ConstString.h"
#include "lldb/Utility/GDBRemote.h"
#include "lldb/Utility/Locked.h"
#include "lldb/Utility/RegisterType.h"
#include "lldb/Utility/Status.h"
#include "lldb/Utility/StreamString.h"
#include "lldb/Utility/StringExtractor.h"
#include "lldb/Utility/StringList.h"
#include "lldb/Utility/StructuredData.h"
#include "lldb/lldb-private-forward.h"

#include "GDBRemoteCommunicationClient.h"
#include "GDBRemoteRegisterContext.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/Error.h"

namespace lldb_private {
namespace process_gdb_remote {

class ThreadGDBRemote;

class ProcessGDBRemote : public Process,
                         private GDBRemoteClientBase::ContinueDelegate {
public:
  ~ProcessGDBRemote() override;

  static lldb::ProcessSP CreateInstance(lldb::TargetSP target_sp,
                                        lldb::ListenerSP listener_sp,
                                        const FileSpec *crash_file_path,
                                        bool can_connect);

  static void Initialize();

  static void DebuggerInitialize(Debugger &debugger);

  static void Terminate();

  static llvm::StringRef GetPluginNameStatic() { return "gdb-remote"; }

  static llvm::StringRef GetPluginDescriptionStatic();

  static std::chrono::seconds GetPacketTimeout();

  static std::chrono::milliseconds GetPacketTestDelay();

  ArchSpec GetSystemArchitecture() override;

  // Check if a given Process
  bool CanDebug(lldb::TargetSP target_sp,
                bool plugin_specified_by_name) override;

  CommandObject *GetPluginCommandObject() override;
  
  void DumpPluginHistory(Stream &s) override;

  // Creating a new process, or attaching to an existing one
  Status DoWillLaunch(Module *module) override;

  Status DoLaunch(Module *exe_module, ProcessLaunchInfo &launch_info) override;

  void DidLaunch() override;

  Status DoWillAttachToProcessWithID(lldb::pid_t pid) override;

  Status DoWillAttachToProcessWithName(const char *process_name,
                                       bool wait_for_launch) override;

  Status DoConnectRemote(llvm::StringRef remote_url) override;

  Status WillLaunchOrAttach();

  Status DoAttachToProcessWithID(lldb::pid_t pid,
                                 const ProcessAttachInfo &attach_info) override;

  Status
  DoAttachToProcessWithName(const char *process_name,
                            const ProcessAttachInfo &attach_info) override;

  void DidAttach(ArchSpec &process_arch) override;

  // PluginInterface protocol
  llvm::StringRef GetPluginName() override { return GetPluginNameStatic(); }

  // Process Control
  Status WillResume() override;

  void DidResume() override;

  bool SupportsReverseDirection() override;

  Status DoResume(lldb::RunDirection direction) override;

  Status DoHalt(bool &caused_stop) override;

  Status DoDetach(bool keep_stopped) override;

  bool DetachRequiresHalt() override { return true; }

  Status DoSignal(int signal) override;

  Status DoDestroy() override;

  void RefreshStateAfterStop() override;

  void SetUnixSignals(const lldb::UnixSignalsSP &signals_sp);

  // Process Queries
  bool IsAlive() override;

  lldb::addr_t GetImageInfoAddress() override;

  void WillPublicStop() override;

  // Process Memory
  size_t DoReadMemory(const ProcessAddress &process_addr, void *buf,
                      size_t size, Status &error) override;

  /// Override of DoReadMemoryRanges that uses MultiMemRead to perform this
  /// operation in a single packet.
  llvm::SmallVector<llvm::MutableArrayRef<uint8_t>>
  DoReadMemoryRanges(llvm::ArrayRef<Range<lldb::addr_t, size_t>> ranges,
                     llvm::MutableArrayRef<uint8_t> buf) override;

private:
  llvm::Expected<StringExtractorGDBRemote>
  SendMultiMemReadPacket(llvm::ArrayRef<Range<lldb::addr_t, size_t>> ranges);

  llvm::Error ParseMultiMemReadPacket(
      llvm::StringRef response_str, llvm::MutableArrayRef<uint8_t> buffer,
      unsigned expected_num_ranges,
      llvm::SmallVectorImpl<llvm::MutableArrayRef<uint8_t>> &memory_regions);

public:
  Status
  WriteObjectFile(std::vector<ObjectFile::LoadableData> entries) override;

  size_t DoWriteMemory(lldb::addr_t addr, const void *buf, size_t size,
                       Status &error) override;

  lldb::addr_t DoAllocateMemory(size_t size, uint32_t permissions,
                                Status &error) override;

  bool DoCanAllocateMemory() override;

  Status DoDeallocateMemory(lldb::addr_t ptr) override;

  // Process STDIO
  size_t PutSTDIN(const char *buf, size_t buf_size, Status &error) override;

  InferiorInterruptGuard InterruptInferior() override;

  // Process Breakpoints
  Status EnableBreakpointSite(BreakpointSite *bp_site) override;

  llvm::Error UpdateBreakpointSites(
      const BreakpointSiteToActionMap &site_to_action) override;

  Status DisableBreakpointSite(BreakpointSite *bp_site) override;

  // Process Watchpoints
  Status EnableWatchpoint(lldb::WatchpointSP wp_sp,
                          bool notify = true) override;

  Status DisableWatchpoint(lldb::WatchpointSP wp_sp,
                           bool notify = true) override;

  std::optional<uint32_t> GetWatchpointSlotCount() override;

  llvm::Expected<TraceSupportedResponse> TraceSupported() override;

  llvm::Error TraceStop(const TraceStopRequest &request) override;

  llvm::Error TraceStart(const llvm::json::Value &request) override;

  llvm::Expected<std::string> TraceGetState(llvm::StringRef type) override;

  llvm::Expected<std::vector<uint8_t>>
  TraceGetBinaryData(const TraceGetBinaryDataRequest &request) override;

  std::optional<bool> DoGetWatchpointReportedAfter() override;

  bool StartNoticingNewThreads() override;

  bool StopNoticingNewThreads() override;

  GDBRemoteCommunicationClient &GetGDBRemote() { return m_gdb_comm; }

  Status SendEventData(const char *data) override;

  // Override DidExit so we can disconnect from the remote GDB server
  void DidExit() override;

  void SetUserSpecifiedMaxMemoryTransferSize(uint64_t user_specified_max);

  bool GetModuleSpec(const FileSpec &module_file_spec, const ArchSpec &arch,
                     ModuleSpec &module_spec) override;

  void PrefetchModuleSpecs(llvm::ArrayRef<FileSpec> module_file_specs,
                           const llvm::Triple &triple) override;

  llvm::VersionTuple GetHostOSVersion() override;
  llvm::VersionTuple GetHostMacCatalystVersion() override;

  llvm::Error LoadModules() override;

  llvm::Expected<LoadedModuleInfoList> GetLoadedModuleList() override;

  Status GetFileLoadAddress(const FileSpec &file, bool &is_loaded,
                            lldb::addr_t &load_addr) override;

  void ModulesDidLoad(ModuleList &module_list) override;

  StructuredData::ObjectSP
  GetLoadedDynamicLibrariesInfos(lldb::addr_t image_list_address,
                                 lldb::addr_t image_count) override;

  Status
  ConfigureStructuredData(llvm::StringRef type_name,
                          const StructuredData::ObjectSP &config_sp) override;

  StructuredData::ObjectSP GetLoadedDynamicLibrariesInfos(
      lldb::BinaryInformationLevel info_level) override;

  StructuredData::ObjectSP GetLoadedDynamicLibrariesInfos(
      lldb::BinaryInformationLevel info_level,
      const std::vector<lldb::addr_t> &load_addresses) override;

  StructuredData::ObjectSP
  GetLoadedDynamicLibrariesInfos_sender(StructuredData::ObjectSP args);

  StructuredData::ObjectSP GetSharedCacheInfo() override;

  StructuredData::ObjectSP GetDynamicLoaderProcessState() override;

  std::string HarmonizeThreadIdsForProfileData(
      StringExtractorGDBRemote &inputStringExtractor);

  void DidFork(lldb::pid_t child_pid, lldb::tid_t child_tid,
               bool is_expression_fork = false) override;
  void DidVFork(lldb::pid_t child_pid, lldb::tid_t child_tid,
                bool is_expression_fork = false) override;
  void DidVForkDone() override;
  void DidExec() override;

  llvm::Expected<bool> SaveCore(llvm::StringRef outfile) override;

protected:
  friend class ThreadGDBRemote;
  friend class GDBRemoteCommunicationClient;
  friend class GDBRemoteRegisterContext;

  ProcessGDBRemote(lldb::TargetSP target_sp, lldb::ListenerSP listener_sp);

  virtual std::shared_ptr<ThreadGDBRemote> CreateThread(lldb::tid_t tid);

  /// Get the address that names \a process_addr in a packet that has no field
  /// for an address space. Fails for an address such a packet cannot name.
  virtual llvm::Expected<lldb::addr_t>
  GetWireAddress(const ProcessAddress &process_addr);

  bool SupportsMemoryTagging() override;

  /// Broadcaster event bits definitions.
  enum {
    eBroadcastBitAsyncContinue = (1 << 0),
    eBroadcastBitAsyncThreadShouldExit = (1 << 1),
    eBroadcastBitAsyncThreadDidExit = (1 << 2)
  };

  GDBRemoteCommunicationClient m_gdb_comm;
  std::atomic<lldb::pid_t> m_debugserver_pid;

  /// Registration for the packet-history diagnostics provider, if enabled.
  std::optional<Diagnostics::ArtifactProviderID> m_diagnostics_artifact_id;

  std::optional<StringExtractorGDBRemote> m_last_stop_packet;
  std::recursive_mutex m_last_stop_packet_mutex;

  lldb::DynamicRegisterInfoSP m_register_info_sp;
  Broadcaster m_async_broadcaster;
  lldb::ListenerSP m_async_listener_sp;
  HostThread m_async_thread;
  std::recursive_mutex m_async_thread_state_mutex;
  typedef std::vector<lldb::tid_t> tid_collection;
  typedef std::vector<std::pair<lldb::tid_t, int>> tid_sig_collection;
  typedef std::map<lldb::addr_t, lldb::addr_t> MMapMap;
  typedef std::map<uint32_t, std::string> ExpeditedRegisterMap;

  /// A "jstopinfo" or "jThreadsInfo" reply, indexed by thread ID.
  class ThreadInfos {
  public:
    /// Index \a json_sp, which must not be null, by thread ID. The index is
    /// empty if the reply is not an array of thread dictionaries.
    explicit ThreadInfos(StructuredData::ObjectSP json_sp);

    /// The reply as an array, or null if it is not one.
    StructuredData::Array *GetArray() const { return m_json_sp->GetAsArray(); }

    /// The dictionary of thread \a tid, or null if the reply has none.
    StructuredData::Dictionary *FindThread(lldb::tid_t tid) const;

  private:
    StructuredData::ObjectSP m_json_sp;
    /// Each thread's dictionary in m_json_sp, by thread ID.
    std::unordered_map<lldb::tid_t, StructuredData::Dictionary *>
        m_thread_dicts;
  };
  using ThreadInfosSP = std::shared_ptr<const ThreadInfos>;

  tid_collection m_thread_ids; // Thread IDs for all threads. This list gets
                               // updated after stopping
  std::vector<lldb::addr_t> m_thread_pcs;     // PC values for all the threads.
  /// The position of each ID in m_thread_ids, for FindThreadIDIndex.
  std::unordered_map<lldb::tid_t, size_t> m_thread_id_positions;
  /// Stop info caches filled at a stop and reset by WillResume, which runs on
  /// another thread. Hold the lock only long enough to copy the shared pointer
  /// out. The copy keeps the JSON alive past a reset, and reading the JSON
  /// takes the real thread list mutex, which a reader may already hold.
  /// @{
  /// Stop info for the threads that have one, from a stop reply's "jstopinfo".
  Guarded<ThreadInfosSP, std::mutex> m_jstopinfo;
  /// Full stop info, expedited registers and memory for all threads, from the
  /// "jThreadsInfo" packet.
  Guarded<ThreadInfosSP, std::mutex> m_jthreadsinfo;
  /// @}
  /// Shared cache image list from the "jGetSharedCacheInfo" packet.
  Guarded<StructuredData::ObjectSP, std::mutex> m_shared_cache_info;
  tid_collection m_continue_c_tids;           // 'c' for continue
  tid_sig_collection m_continue_C_tids;       // 'C' for continue with signal
  tid_collection m_continue_s_tids;           // 's' for step
  tid_sig_collection m_continue_S_tids;       // 'S' for step with signal
  uint64_t m_max_memory_size; // The maximum number of bytes to read/write when
                              // reading and writing memory
  uint64_t m_remote_stub_max_memory_size; // The maximum memory size the remote
                                          // gdb stub can handle
  MMapMap m_addr_to_mmap_size;
  lldb::BreakpointSP m_thread_create_bp_sp;
  bool m_waiting_for_attach;
  lldb::CommandObjectSP m_command_sp;
  int64_t m_breakpoint_pc_offset;
  lldb::tid_t m_initial_tid; // The initial thread ID, given by stub on attach
  lldb::tid_t m_last_stop_primary_tid =
      LLDB_INVALID_THREAD_ID; // Thread ID from the most recent
                              // T-packet's "thread:<tid>" key.
  bool m_use_g_packet_for_reading;

  bool m_allow_flash_writes;
  using FlashRangeVector = lldb_private::RangeVector<lldb::addr_t, size_t>;
  using FlashRange = FlashRangeVector::Entry;
  FlashRangeVector m_erased_flash_ranges;

  // Number of vfork() operations being handled.
  uint32_t m_vfork_in_progress_count;

  // Accessors
  bool IsRunning(lldb::StateType state) {
    return state == lldb::eStateRunning || IsStepping(state);
  }

  bool IsStepping(lldb::StateType state) {
    return state == lldb::eStateStepping;
  }

  bool CanResume(lldb::StateType state) { return state == lldb::eStateStopped; }

  bool HasExited(lldb::StateType state) { return state == lldb::eStateExited; }

  void Clear();

  bool DoUpdateThreadList(ThreadList &old_thread_list,
                          ThreadList &new_thread_list) override;

  Status EstablishConnectionIfNeeded(const ProcessInfo &process_info);

  Status LaunchAndConnectToDebugserver(const ProcessInfo &process_info);

  void KillDebugserverProcess();

  void BuildDynamicRegisterInfo(bool force);

  void SetLastStopPacket(const StringExtractorGDBRemote &response);

  void SetExitStatusFromStopReply(StringExtractorGDBRemote &response);

  bool ParsePythonTargetDefinition(const FileSpec &target_definition_fspec);

  DataExtractor GetAuxvData() override;

  StructuredData::ObjectSP GetExtendedInfoForThread(lldb::tid_t tid);

  void GetMaxMemorySize();

  bool CalculateThreadStopInfo(ThreadGDBRemote *thread);

  size_t UpdateThreadPCsFromStopReplyThreadsValue(llvm::StringRef value);

  size_t UpdateThreadIDsFromStopReplyThreadsValue(llvm::StringRef value);

  bool StartAsyncThread();

  void StopAsyncThread();

  lldb::thread_result_t AsyncThread();

  static void
  MonitorDebugserverProcess(std::weak_ptr<ProcessGDBRemote> process_wp,
                            lldb::pid_t pid, int signo, int exit_status);

  lldb::StateType SetThreadStopInfo(StringExtractor &stop_packet);

  void AddStopReplyMemoryToCache(llvm::StringRef value);

  void AddStopReplyMemoryToCache(StringExtractor &stop_packet);

  bool GetThreadStopInfoFromJSON(ThreadGDBRemote *thread,
                                 const ThreadInfosSP &thread_infos_sp);

  /// Index a "jstopinfo" or "jThreadsInfo" reply by thread ID.
  ///
  /// \return
  ///     Null if \a json_sp is null. Otherwise the indexed reply.
  static ThreadInfosSP IndexThreadInfos(StructuredData::ObjectSP json_sp);

  /// Set the stop info of the thread that \a thread_dict describes.
  ///
  /// \param[in] thread_sp
  ///     The thread that \a thread_dict describes, if the caller already has
  ///     it, which saves searching the thread list. A caller that sets stop
  ///     info for every thread at a stop should pass it. If it is null or a
  ///     different thread, the thread is found by its ID, or created.
  lldb::ThreadSP SetThreadStopInfo(StructuredData::Dictionary *thread_dict,
                                   lldb::ThreadSP thread_sp = nullptr);

  /// Set the stop info of thread \a tid.
  ///
  /// \param[in] thread_sp
  ///     The thread with ID \a tid, if the caller already has it, as in the
  ///     overload above.
  lldb::ThreadSP
  SetThreadStopInfo(lldb::tid_t tid,
                    ExpeditedRegisterMap &expedited_register_map, uint8_t signo,
                    const std::string &thread_name, const std::string &reason,
                    const std::string &description, uint32_t exc_type,
                    const std::vector<lldb::addr_t> &exc_data,
                    lldb::addr_t thread_dispatch_qaddr, bool queue_vars_valid,
                    lldb_private::LazyBool associated_with_libdispatch_queue,
                    lldb::addr_t dispatch_queue_t, std::string &queue_name,
                    lldb::QueueKind queue_kind, uint64_t queue_serial,
                    std::vector<lldb::addr_t> &added_binaries,
                    StructuredData::ObjectSP &detailed_binaries_info,
                    lldb::ThreadSP thread_sp = nullptr);

  void ClearThreadIDList();

  bool UpdateThreadIDList();

  void DidLaunchOrAttach(ArchSpec &process_arch);
  void LoadStubBinaries();
  void MaybeLoadExecutableModule();

  Status ConnectToDebugserver(llvm::StringRef host_port);

  const char *GetDispatchQueueNameForThread(lldb::addr_t thread_dispatch_qaddr,
                                            std::string &dispatch_queue_name);

  DynamicLoader *GetDynamicLoader() override;

  bool GetGDBServerRegisterInfoXMLAndProcess(
      ArchSpec &arch_to_use, std::string xml_filename,
      std::vector<DynamicRegisterInfo::Register> &registers,
      uint32_t &next_regnum);

  // Convert DynamicRegisterInfo::Registers into RegisterInfos and add
  // to the dynamic register list.
  void AddRemoteRegisters(std::vector<DynamicRegisterInfo::Register> &registers,
                          const ArchSpec &arch_to_use);
  // Query remote GDBServer for register information
  llvm::Error GetGDBServerRegisterInfo(ArchSpec &arch);

  lldb::ModuleSP LoadModuleAtAddress(const FileSpec &file,
                                     lldb::addr_t link_map,
                                     lldb::addr_t base_addr,
                                     bool value_is_offset);

  Status UpdateAutomaticSignalFiltering() override;

  Status FlashErase(lldb::addr_t addr, size_t size);

  Status FlashDone();

  bool HasErased(FlashRange range);

  llvm::Expected<std::vector<uint8_t>>
  DoReadMemoryTags(lldb::addr_t addr, size_t len, int32_t type) override;

  Status DoWriteMemoryTags(lldb::addr_t addr, size_t len, int32_t type,
                           const std::vector<uint8_t> &tags) override;

  Status DoGetMemoryRegionInfo(lldb::addr_t load_addr,
                               MemoryRegionInfo &region_info) override;

private:
  friend class ProcessGDBRemoteSyncStateTest;

  /// Tracks a server stop reply until that same stop has successfully resumed.
  /// Accelerator actions use the server's stop identifier because LLDB's
  /// public process state can be published later on another thread.
  class SyncState {
  public:
    void Reset();
    void Cancel();
    void SetStopped(uint32_t stop_id);
    void PrepareToResume();
    void SetResumed();

    llvm::Error WaitForResume(uint32_t stop_id,
                              std::chrono::steady_clock::duration timeout);

  private:
    enum class State { Unknown, Stopped, Running };

    struct PendingResume {
      uint64_t stop_generation;
      uint64_t resume_generation;
    };

    /// Stop identifiers are monotonically increasing modulo 2^32. Their
    /// distance is expected to remain less than half of that range.
    static int32_t CompareStopIDs(uint32_t lhs, uint32_t rhs) {
      return static_cast<int32_t>(lhs - rhs);
    }

    std::mutex m_mutex;
    std::condition_variable m_cv;
    std::optional<uint32_t> m_stop_id;
    State m_state = State::Unknown;
    uint64_t m_stop_generation = 0;
    uint64_t m_resume_generation = 0;
    uint64_t m_completed_resume_generation = 0;
    uint64_t m_cancel_generation = 0;
    bool m_cancelled = false;
    std::optional<PendingResume> m_pending_resume;
  };

  // For ProcessGDBRemote only
  std::string m_partial_profile_data;
  std::map<uint64_t, uint32_t> m_thread_id_to_used_usec_map;
  uint64_t m_last_signals_version = 0;

  /// Enable a single breakpoint site by trying Z0 (software), then Z1
  /// (hardware), then manual memory write as a last resort.
  llvm::Error DoEnableBreakpointSite(BreakpointSite &bp_site);

  /// Disable a single breakpoint site directly by sending the appropriate
  /// z packet or restoring the original instruction.
  llvm::Error DoDisableBreakpointSite(BreakpointSite &bp_site);

  llvm::Error UpdateBreakpointSitesNotBatched(
      const BreakpointSiteToActionMap &site_to_action);

  static bool NewThreadNotifyBreakpointHit(void *baton,
                                           StoppointCallbackContext *context,
                                           lldb::user_id_t break_id,
                                           lldb::user_id_t break_loc_id);

  /// Remove the breakpoints associated with thread creation from the Target.
  void RemoveNewThreadBreakpoints();

  /// Handle a set of actions requested by an accelerator plugin.
  llvm::Error HandleAcceleratorActions(const AcceleratorActions &actions);

  /// Find the gdb-remote process for the accelerator target associated with
  /// \p plugin_name in this CPU target's CPU-and-accelerators group.
  llvm::Expected<std::shared_ptr<ProcessGDBRemote>>
  GetAcceleratorProcess(llvm::StringRef plugin_name);

  /// Set the breakpoints requested by an accelerator plugin as internal
  /// breakpoints with a callback that notifies the plugin when they are hit.
  /// Returns an error if any breakpoint could not be set; the remaining
  /// breakpoints are still set.
  llvm::Error HandleAcceleratorBreakpoints(const AcceleratorActions &actions);

  /// Create a new target for an accelerator and connect it to the GDB server
  /// described by the action's connection info.
  llvm::Error HandleAcceleratorConnection(const AcceleratorActions &actions);

  /// Breakpoint callback invoked when an accelerator-plugin-requested
  /// breakpoint is hit. Resolves any requested symbol values, notifies the
  /// plugin via the "jAcceleratorPluginBreakpointHit" packet, and handles the
  /// response.
  static bool AcceleratorBreakpointHitCallback(
      void *baton, StoppointCallbackContext *context, lldb::user_id_t break_id,
      lldb::user_id_t break_loc_id);

  bool AcceleratorBreakpointHit(void *baton, StoppointCallbackContext *context,
                                lldb::user_id_t break_id,
                                lldb::user_id_t break_loc_id);

  /// Tracks the last action identifier handled per accelerator plugin. A
  /// plugin can repeat its current actions in initialization or breakpoint-hit
  /// responses, so this prevents repeating their side effects.
  std::map<std::string, int64_t> m_processed_accelerator_actions;

  SyncState m_accelerator_sync_state;

  // ContinueDelegate interface
  void HandleAsyncStdout(llvm::StringRef out) override;
  void HandleAsyncMisc(llvm::StringRef data) override;
  void HandleStopReply() override;
  void HandleAsyncStructuredDataPacket(llvm::StringRef data) override;

  lldb::ThreadSP
  HandleThreadAsyncInterrupt(uint8_t signo,
                             const std::string &description) override;

  void SetThreadPc(const lldb::ThreadSP &thread_sp, uint64_t index);

  std::optional<size_t> FindThreadIDIndex(lldb::tid_t tid);

  using ModuleCacheKey = std::pair<std::string, std::string>;
  // KeyInfo for the cached module spec DenseMap.
  // The invariant is that all real keys will have the file and architecture
  // set.
  // The comparison and hash functions take the file name and architecture
  // triple into account.
  struct ModuleCacheInfo {
    static unsigned getHashValue(const ModuleCacheKey &key) {
      return llvm::hash_combine(key.first, key.second);
    }

    static bool isEqual(const ModuleCacheKey &LHS, const ModuleCacheKey &RHS) {
      return LHS == RHS;
    }
  };

  llvm::DenseMap<ModuleCacheKey, ModuleSpec, ModuleCacheInfo>
      m_cached_module_specs;

  ProcessGDBRemote(const ProcessGDBRemote &) = delete;
  const ProcessGDBRemote &operator=(const ProcessGDBRemote &) = delete;

  // fork helpers
  void DidForkSwitchSoftwareBreakpoints(bool enable,
                                        bool is_expression_fork = false);
  void DidForkSwitchHardwareTraps(bool enable);

  void ParseExpeditedRegisters(ExpeditedRegisterMap &expedited_register_map,
                               lldb::ThreadSP thread_sp);

  // RegisterInfo and nested register types contain non-owning pointers to these
  // objects. Keep every parsed type alive for the lifetime of this process.
  std::vector<std::unique_ptr<RegisterType>> m_register_types;
};

} // namespace process_gdb_remote
} // namespace lldb_private

#endif // LLDB_SOURCE_PLUGINS_PROCESS_GDB_REMOTE_PROCESSGDBREMOTE_H
