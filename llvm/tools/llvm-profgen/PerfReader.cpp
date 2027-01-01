//===-- PerfReader.cpp - perfscript reader  ---------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "PerfReader.h"
#include "ErrorHandling.h"
#include "Options.h"
#include "ProfileGenerator.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ProfileData/ETMTraceDecoder.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/LineIterator.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/Timer.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"
#include <cctype>

#define DEBUG_TYPE "perf-reader"

namespace llvm {

cl::opt<bool> SkipSymbolization("skip-symbolization",
                                cl::desc("Dump the unsymbolized profile to the "
                                         "output file. It will show unwinder "
                                         "output for CS profile generation."),
                                cl::cat(ProfGenCategory));

static cl::opt<bool> ShowMmapEvents("show-mmap-events",
                                    cl::desc("Print binary load events."),
                                    cl::cat(ProfGenCategory));

static cl::opt<bool>
    UseOffset("use-offset", cl::init(true),
              cl::desc("Work with `--skip-symbolization` or "
                       "`--unsymbolized-profile` to write/read the "
                       "offset instead of virtual address."),
              cl::cat(ProfGenCategory));

static cl::opt<bool> UseLoadableSegmentAsBase(
    "use-first-loadable-segment-as-base",
    cl::desc("Use first loadable segment address as base address "
             "for offsets in unsymbolized profile. By default "
             "first executable segment address is used"),
    cl::cat(ProfGenCategory));

static cl::opt<bool>
    IgnoreStackSamples("ignore-stack-samples",
                       cl::desc("Ignore call stack samples for hybrid samples "
                                "and produce context-insensitive profile."),
                       cl::cat(ProfGenCategory));
cl::opt<bool> ShowDetailedWarning("show-detailed-warning",
                                  cl::desc("Show detailed warning message."),
                                  cl::cat(ProfGenCategory));

static cl::opt<int> CSProfMaxUnsymbolizedCtxDepth(
    "csprof-max-unsymbolized-context-depth", cl::init(-1),
    cl::desc("Keep the last K contexts while merging unsymbolized profile. -1 "
             "means no depth limit."),
    cl::cat(ProfGenCategory));

cl::opt<bool> TimeProfGen("time-profgen", cl::desc("Time llvm-profgen phases"),
                          cl::init(false), cl::cat(ProfGenCategory));

static const char *TimerGroupName = "profgen";
static const char *TimerGroupDesc = "llvm-profgen";

static cl::opt<std::string> FilterBuildID(
    "filter-build-id",
    cl::desc("Override auto-detected build ID for filtering perfscript "
             "addresses in [buildid:]addr format. When set, only addresses "
             "with a matching build ID prefix are kept."),
    cl::cat(ProfGenCategory));

namespace sampleprof {

void VirtualUnwinder::unwindCall(UnwindState &State) {
  uint64_t Source = State.getCurrentLBRSource();
  auto *ParentFrame = State.getParentFrame();
  // The 2nd frame after leaf could be missing if stack sample is
  // taken when IP is within prolog/epilog, as frame chain isn't
  // setup yet. Fill in the missing frame in that case.
  // TODO: Currently we just assume all the addr that can't match the
  // 2nd frame is in prolog/epilog. In the future, we will switch to
  // pro/epi tracker(Dwarf CFI) for the precise check.
  if (ParentFrame == State.getDummyRootPtr() ||
      ParentFrame->Address != Source) {
    State.switchToFrame(Source);
    if (ParentFrame != State.getDummyRootPtr()) {
      if (Source == ExternalAddr)
        NumMismatchedExtCallBranch++;
      else
        NumMismatchedProEpiBranch++;
    }
  } else {
    State.popFrame();
  }
  State.InstPtr.update(Source);
}

Error VirtualUnwinder::unwindLinear(UnwindState &State, uint64_t Repeat) {
  InstructionPointer &IP = State.InstPtr;
  uint64_t Target = State.getCurrentLBRTarget();
  uint64_t End = IP.Address;

  if (End == ExternalAddr && Target == ExternalAddr) {
    // Filter out the case when leaf external frame matches the external LBR
    // target, this is a valid state, it happens that the code run into external
    // address then return back.  The call frame under the external frame
    // remains valid and can be unwound later, just skip recording this range.
    NumPairedExtAddr++;
    return Error::success();
  }

  if (End == ExternalAddr || Target == ExternalAddr) {
    // Range is invalid if only one point is external address. This means LBR
    // traces contains a standalone external address failing to pair another
    // one, likely due to interrupt jmp or broken perf script. Set the
    // state to invalid.
    NumUnpairedExtAddr++;
    State.setInvalid();
    return Error::success();
  }

  if (!isValidFallThroughRange(Target, End, Binary)) {
    // Skip unwinding the rest of LBR trace when a bogus range is seen.
    State.setInvalid();
    return Error::success();
  }

  if (Binary->usePseudoProbes()) {
    // We don't need to top frame probe since it should be extracted
    // from the range.
    // The outcome of the virtual unwinding with pseudo probes is a
    // map from a context key to the address range being unwound.
    // This means basically linear unwinding is not needed for pseudo
    // probes. The range will be simply recorded here and will be
    // converted to a list of pseudo probes to report in ProfileGenerator.
    State.getParentFrame()->recordRangeCount(Target, End, Repeat);
  } else {
    // Unwind linear execution part.
    // Split and record the range by different inline context. For example:
    // [0x01] ... main:1          # Target
    // [0x02] ... main:2
    // [0x03] ... main:3 @ foo:1
    // [0x04] ... main:3 @ foo:2
    // [0x05] ... main:3 @ foo:3
    // [0x06] ... main:4
    // [0x07] ... main:5          # End
    // It will be recorded:
    // [main:*]         : [0x06, 0x07], [0x01, 0x02]
    // [main:3 @ foo:*] : [0x03, 0x05]
    while (IP.Address > Target) {
      uint64_t PrevIP = IP.Address;
      IP.backward();
      // Break into segments for implicit call/return due to inlining
      auto SameInlineeOrErr = Binary->inlineContextEqual(PrevIP, IP.Address);
      if (!SameInlineeOrErr)
        return SameInlineeOrErr.takeError();
      if (!*SameInlineeOrErr) {
        State.switchToFrame(PrevIP);
        State.CurrentLeafFrame->recordRangeCount(PrevIP, End, Repeat);
        End = IP.Address;
      }
    }
    assert(IP.Address == Target && "The last one must be the target address.");
    // Record the remaining range, [0x01, 0x02] in the example
    State.switchToFrame(IP.Address);
    State.CurrentLeafFrame->recordRangeCount(IP.Address, End, Repeat);
  }
  return Error::success();
}

void VirtualUnwinder::unwindReturn(UnwindState &State) {
  // Add extra frame as we unwind through the return
  const LBREntry &LBR = State.getCurrentLBR();
  uint64_t CallAddr = Binary->getCallAddrFromFrameAddr(LBR.Target);
  State.switchToFrame(CallAddr);
  State.pushFrame(LBR.Source);
  State.InstPtr.update(LBR.Source);
}

void VirtualUnwinder::unwindBranch(UnwindState &State) {
  // TODO: Tolerate tail call for now, as we may see tail call from libraries.
  // This is only for intra function branches, excluding tail calls.
  uint64_t Source = State.getCurrentLBRSource();
  State.switchToFrame(Source);
  State.InstPtr.update(Source);
}

Expected<std::shared_ptr<StringBasedCtxKey>> FrameStack::getContextKey() {
  std::shared_ptr<StringBasedCtxKey> KeyStr =
      std::make_shared<StringBasedCtxKey>();
  auto ContextOrErr = Binary->getExpandedContext(Stack, KeyStr->WasLeafInlined);
  if (!ContextOrErr)
    return ContextOrErr.takeError();
  KeyStr->Context = std::move(*ContextOrErr);
  return KeyStr;
}

Expected<std::shared_ptr<AddrBasedCtxKey>> AddressStack::getContextKey() {
  std::shared_ptr<AddrBasedCtxKey> KeyStr = std::make_shared<AddrBasedCtxKey>();
  KeyStr->Context = Stack;
  CSProfileGenerator::compressRecursionContext<uint64_t>(KeyStr->Context);
  // MaxContextDepth(--csprof-max-context-depth) is used to trim both symbolized
  // and unsymbolized profile context. Sometimes we want to at least preserve
  // the inlinings for the leaf frame(the profiled binary inlining),
  // --csprof-max-context-depth may not be flexible enough, in this case,
  // --csprof-max-unsymbolized-context-depth is used to limit the context for
  // unsymbolized profile. If both are set, use the minimum of them.
  int Depth = CSProfileGenerator::MaxContextDepth != -1
                  ? CSProfileGenerator::MaxContextDepth
                  : KeyStr->Context.size();
  Depth = CSProfMaxUnsymbolizedCtxDepth != -1
              ? std::min(static_cast<int>(CSProfMaxUnsymbolizedCtxDepth), Depth)
              : Depth;
  CSProfileGenerator::trimContext<uint64_t>(KeyStr->Context, Depth);
  return KeyStr;
}

template <typename T>
Error VirtualUnwinder::collectSamplesFromFrame(UnwindState::ProfiledFrame *Cur,
                                               T &Stack) {
  if (Cur->RangeSamples.empty() && Cur->BranchSamples.empty())
    return Error::success();

  auto KeyOrErr = Stack.getContextKey();
  if (!KeyOrErr)
    return KeyOrErr.takeError();
  std::shared_ptr<ContextKey> Key = std::move(*KeyOrErr);
  if (Key == nullptr)
    return Error::success();
  auto Ret = CtxCounterMap->try_emplace(Hashable<ContextKey>(Key));
  SampleCounter &SCounter = Ret.first->second;
  for (auto &I : Cur->RangeSamples)
    SCounter.recordRangeCount(std::get<0>(I), std::get<1>(I), std::get<2>(I));

  for (auto &I : Cur->BranchSamples)
    SCounter.recordBranchCount(std::get<0>(I), std::get<1>(I), std::get<2>(I));
  return Error::success();
}

template <typename T>
Error VirtualUnwinder::collectSamplesFromFrameTrie(
    UnwindState::ProfiledFrame *Cur, T &Stack) {
  if (!Cur->isDummyRoot()) {
    // Truncate the context for external frame since this isn't a real call
    // context the compiler will see.
    if (Cur->isExternalFrame() || !Stack.pushFrame(Cur)) {
      // Process truncated context
      // Start a new traversal ignoring its bottom context
      T EmptyStack(Binary);
      if (Error E = collectSamplesFromFrame(Cur, EmptyStack))
        return E;
      for (const auto &Item : Cur->Children) {
        if (Error E =
                collectSamplesFromFrameTrie(Item.second.get(), EmptyStack))
          return E;
      }

      // Keep note of untracked call site and deduplicate them
      // for warning later.
      if (!Cur->isLeafFrame())
        UntrackedCallsites.insert(Cur->Address);

      return Error::success();
    }
  }

  if (Error E = collectSamplesFromFrame(Cur, Stack))
    return E;
  // Process children frame
  for (const auto &Item : Cur->Children) {
    if (Error E = collectSamplesFromFrameTrie(Item.second.get(), Stack))
      return E;
  }
  // Recover the call stack
  Stack.popFrame();
  return Error::success();
}

Error VirtualUnwinder::collectSamplesFromFrameTrie(
    UnwindState::ProfiledFrame *Cur) {
  if (Binary->usePseudoProbes()) {
    AddressStack Stack(Binary);
    return collectSamplesFromFrameTrie<AddressStack>(Cur, Stack);
  }
  FrameStack Stack(Binary);
  return collectSamplesFromFrameTrie<FrameStack>(Cur, Stack);
}

void VirtualUnwinder::recordBranchCount(const LBREntry &Branch,
                                        UnwindState &State, uint64_t Repeat) {
  if (Branch.Target == ExternalAddr)
    return;

  // Record external-to-internal pattern on the trie root, it later can be
  // used for generating head samples.
  if (Branch.Source == ExternalAddr) {
    State.getDummyRootPtr()->recordBranchCount(Branch.Source, Branch.Target,
                                               Repeat);
    return;
  }

  if (Binary->usePseudoProbes()) {
    // Same as recordRangeCount, We don't need to top frame probe since we will
    // extract it from branch's source address
    State.getParentFrame()->recordBranchCount(Branch.Source, Branch.Target,
                                              Repeat);
  } else {
    State.CurrentLeafFrame->recordBranchCount(Branch.Source, Branch.Target,
                                              Repeat);
  }
}

Error VirtualUnwinder::unwind(const PerfSample *Sample, uint64_t Repeat) {
  // Capture initial state as starting point for unwinding.
  UnwindState State(Sample, Binary);

  NumTotalBranches += State.LBRStack.size();
  // Now process the LBR samples in parrallel with stack sample
  // Note that we do not reverse the LBR entry order so we can
  // unwind the sample stack as we walk through LBR entries.
  while (State.hasNextLBR()) {
    State.checkStateConsistency();

    // Do not attempt linear unwind for the leaf range as it's incomplete.
    if (!State.IsLastLBR()) {
      // Unwind implicit calls/returns from inlining, along the linear path,
      // break into smaller sub section each with its own calling context.
      if (Error E = unwindLinear(State, Repeat))
        return E;
    }

    // Save the LBR branch before it gets unwound.
    const LBREntry &Branch = State.getCurrentLBR();
    if (isCallState(State)) {
      // Unwind calls - we know we encountered call if LBR overlaps with
      // transition between leaf the 2nd frame. Note that for calls that
      // were not in the original stack sample, we should have added the
      // extra frame when processing the return paired with this call.
      unwindCall(State);
    } else if (isReturnState(State)) {
      // Unwind returns - check whether the IP is indeed at a return
      // instruction
      unwindReturn(State);
    } else if (isValidState(State)) {
      // Unwind branches
      unwindBranch(State);
    } else {
      // Skip unwinding the rest of LBR trace. Reset the stack and update the
      // state so that the rest of the trace can still be processed as if they
      // do not have stack samples.
      State.clearCallStack();
      State.InstPtr.update(State.getCurrentLBRSource());
      State.pushFrame(State.InstPtr.Address);
    }

    State.advanceLBR();
    // Record `branch` with calling context after unwinding.
    recordBranchCount(Branch, State, Repeat);
  }
  // As samples are aggregated on trie, record them into counter map
  return collectSamplesFromFrameTrie(State.getDummyRootPtr());
}

Expected<std::unique_ptr<PerfReaderBase>>
PerfReaderBase::create(ProfiledBinary *Binary, InputFile &Input,
                       std::optional<int32_t> PIDFilter) {
  std::unique_ptr<PerfReaderBase> PerfReader;

  if (Input.Format == InputFormat::UnsymbolizedProfile) {
    PerfReader.reset(
        new UnsymbolizedProfileReader(Binary, Input.InputFilePath));
    return std::move(PerfReader);
  }

  // For perf data input, we need to convert them into perf script first.
  // If this is a kernel perf file, there is no need for retrieving PIDs.
  if (Input.Format == InputFormat::PerfData) {
    auto ConvertedOrErr = PerfScriptReader::convertPerfDataToTrace(
        Binary, Binary->isKernel(), Input, PIDFilter);
    if (!ConvertedOrErr)
      return ConvertedOrErr.takeError();
    Input = std::move(*ConvertedOrErr);
  }

  assert((Input.Format == InputFormat::PerfScript) &&
         "Should be a perfscript!");

  auto ContentOrErr =
      PerfScriptReader::checkPerfScriptType(Input.InputFilePath);
  if (!ContentOrErr)
    return ContentOrErr.takeError();
  Input.Content = *ContentOrErr;
  if (Input.Content == PerfContent::LBRStack) {
    PerfReader.reset(
        new HybridPerfReader(Binary, Input.InputFilePath, PIDFilter));
  } else if (Input.Content == PerfContent::LBR) {
    PerfReader.reset(new LBRPerfReader(Binary, Input.InputFilePath, PIDFilter));
  } else {
    return makeProfgenError("Unsupported perfscript!");
  }

  return std::move(PerfReader);
}

Error PerfReaderBase::parseDataAccessPerfTraces(
    StringRef DataAccessPerfTraceFile, std::optional<int32_t> PIDFilter) {
  // A perf_record_sample line is like
  // . 1282514022939813 0x87b0 [0x60]: PERF_RECORD_SAMPLE(IP, 0x4002):
  // 3446532/3446532: 0x2608a2 period: 233 addr: 0x3b3fb0
  constexpr static StringRef DataAccessSamplePattern =
      "PERF_RECORD_SAMPLE\\([A-Za-z]+, 0x[0-9a-fA-F]+\\): "
      "([0-9]+)\\/[0-9]+: 0x([0-9a-fA-F]+) period: [0-9]+ addr: "
      "0x([0-9a-fA-F]+)";

  llvm::Regex LogRegex(DataAccessSamplePattern);

  auto BufferOrErr = MemoryBuffer::getFile(DataAccessPerfTraceFile);
  std::error_code EC = BufferOrErr.getError();
  if (EC)
    return make_error<StringError>("Failed to open perf trace file: " +
                                       DataAccessPerfTraceFile,
                                   inconvertibleErrorCode());

  assert(!SampleCounters.empty() && "Sample counters should not be empty!");
  SampleCounter &Counter = SampleCounters.begin()->second;
  line_iterator LineIt(*BufferOrErr.get(), true);

  for (; !LineIt.is_at_eof(); ++LineIt) {
    StringRef Line = *LineIt;

    MMapEvent MMap;
    if (Line.contains("PERF_RECORD_MMAP2")) {
      if (PerfScriptReader::extractMMapEventForBinary(Binary, Line, MMap)) {
        if (!MMap.MemProtectionFlag.contains("x")) {
          if (Error E = Binary->addMMapNonTextEvent(MMap)) {
            return E;
          }
        }
      }
      continue;
    }

    SmallVector<StringRef> Fields;
    if (LogRegex.match(Line, &Fields)) {
      int32_t PID = 0;
      if (Fields[1].getAsInteger(10, PID))
        return make_error<StringError>(
            "Failed to parse PID from perf trace line: " + Line,
            inconvertibleErrorCode());

      if (PIDFilter.has_value() && *PIDFilter != PID) {
        continue;
      }

      uint64_t DataAddress = 0;
      if (Fields[3].getAsInteger(16, DataAddress))
        return make_error<StringError>(
            "Failed to parse data address from perf trace line: " + Line,
            inconvertibleErrorCode());
      // Out of all the memory access events, the vtable accesses are used to
      // construct type profiles. We assume that this is under the Itanium
      // C++ ABI so we can use `_ZTV` prefix to identify vtable.
      auto DataSymbolOrErr = Binary->symbolizeDataAddress(
          Binary->CanonicalizeNonTextAddress(DataAddress));
      if (!DataSymbolOrErr)
        return DataSymbolOrErr.takeError();
      StringRef DataSymbol = *DataSymbolOrErr;
      if (DataSymbol.starts_with("_ZTV")) {
        uint64_t IP = 0;
        Fields[2].getAsInteger(16, IP);
        Counter.recordVTableAccessCount(Binary->canonicalizeVirtualAddress(IP),
                                        DataSymbol, 1);
      }
    }
  }
  return Error::success();
}

Expected<InputFile>
PerfScriptReader::convertPerfDataToTrace(ProfiledBinary *Binary, bool SkipPID,
                                         InputFile &File,
                                         std::optional<int32_t> PIDFilter) {
  StringRef PerfData = File.InputFilePath;
  // Run perf script to retrieve PIDs matching binary we're interested in.
  auto PerfExecutable = sys::Process::FindInEnvPath("PATH", "perf");
  if (!PerfExecutable)
    return makeProfgenError("Perf not found.");
  std::string PerfExecutablePath = *PerfExecutable;
  SmallString<128> PerfTraceFile;
  sys::fs::createUniquePath("perf-script-%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%.tmp",
                            PerfTraceFile, /*MakeAbsolute=*/true);
  std::string ErrorFile = std::string(PerfTraceFile) + ".err";
  std::optional<StringRef> Redirects[] = {std::nullopt,             // Stdin
                                          StringRef(PerfTraceFile), // Stdout
                                          StringRef(ErrorFile)};    // Stderr
  PerfScriptReader::TempFileCleanups.emplace_back(PerfTraceFile);
  PerfScriptReader::TempFileCleanups.emplace_back(ErrorFile);

  auto RunPerfScript = [&](ArrayRef<StringRef> Args) -> Error {
    // ExecuteAndWait does not truncate redirected output files on Unix. Remove
    // both files so a shorter invocation cannot retain output from the
    // previous perf script invocation.
    for (StringRef Path : {StringRef(PerfTraceFile), StringRef(ErrorFile)}) {
      if (std::error_code EC = sys::fs::remove(Path))
        return makeProfgenError(EC, Path);
    }

    std::string ExecutionError;
    bool ExecutionFailed = false;
    int ExitCode =
        sys::ExecuteAndWait(PerfExecutablePath, Args, std::nullopt, Redirects,
                            /*SecondsToWait=*/0, /*MemoryLimit=*/0,
                            &ExecutionError, &ExecutionFailed);
    if (!ExecutionFailed && ExitCode == 0)
      return Error::success();

    std::string Message;
    raw_string_ostream OS(Message);
    if (ExecutionFailed || ExitCode == -1)
      OS << "Failed to execute perf script";
    else if (ExitCode == -2)
      OS << "Perf script terminated abnormally";
    else
      OS << "Perf script failed with exit code " << ExitCode;
    if (!ExecutionError.empty())
      OS << ": " << ExecutionError;

    if (auto ErrorBuffer = MemoryBuffer::getFile(ErrorFile)) {
      StringRef Stderr = ErrorBuffer.get()->getBuffer().trim();
      if (!Stderr.empty())
        OS << "\n" << Stderr;
    }
    return makeProfgenError(OS.str());
  };

  std::string PIDs;
  if (!SkipPID) {
    StringRef ScriptMMapArgs[] = {PerfExecutablePath,
                                  "script",
                                  "--show-mmap-events",
                                  "-F",
                                  "comm,pid",
                                  "-i",
                                  PerfData};
    if (Error E = RunPerfScript(ScriptMMapArgs))
      return E;

    // Collect the PIDs
    auto TraceOrErr = TraceStream::create(PerfTraceFile);
    if (!TraceOrErr)
      return TraceOrErr.takeError();
    TraceStream &TraceIt = *TraceOrErr;
    DenseSet<int32_t> PIDSet;
    while (!TraceIt.isAtEoF()) {
      MMapEvent MMap;
      if (isMMapEvent(TraceIt.getCurrentLine()) &&
          extractMMapEventForBinary(Binary, TraceIt.getCurrentLine(), MMap)) {
        auto It = PIDSet.insert(MMap.PID);
        if (It.second && (!PIDFilter || MMap.PID == *PIDFilter)) {
          if (!PIDs.empty()) {
            PIDs.append(",");
          }
          PIDs.append(utostr(MMap.PID));
        }
      }
      TraceIt.advance();
    }

    if (PIDs.empty())
      return makeProfgenError("No relevant mmap event is found in perf data.");
  }

  // Run perf script again to retrieve events for PIDs collected above
  SmallVector<StringRef, 8> ScriptSampleArgs;
  ScriptSampleArgs.push_back(PerfExecutablePath);
  ScriptSampleArgs.push_back("script");
  ScriptSampleArgs.push_back("--show-mmap-events");
  ScriptSampleArgs.push_back("-F");
  ScriptSampleArgs.push_back("ip,brstack");
  ScriptSampleArgs.push_back("-i");
  ScriptSampleArgs.push_back(PerfData);
  if (!PIDs.empty()) {
    ScriptSampleArgs.push_back("--pid");
    ScriptSampleArgs.push_back(PIDs);
  }
  if (Error E = RunPerfScript(ScriptSampleArgs))
    return E;

  return InputFile{std::string(PerfTraceFile), InputFormat::PerfScript,
                   PerfContent::UnknownContent};
}

static StringRef filename(StringRef Path, bool UseBackSlash) {
  llvm::sys::path::Style PathStyle =
      UseBackSlash ? llvm::sys::path::Style::windows_backslash
                   : llvm::sys::path::Style::native;
  StringRef FileName = llvm::sys::path::filename(Path, PathStyle);

  // In case this file use \r\n as newline.
  if (UseBackSlash && !FileName.empty() && FileName.back() == '\r')
    return FileName.drop_back();

  return FileName;
}

Error PerfScriptReader::updateBinaryAddress(const MMapEvent &Event) {
  // Drop the event which doesn't belong to user-provided binary
  StringRef BinaryName = filename(Event.BinaryPath, Binary->isCOFF());
  bool IsKernel = Binary->isKernel();
  if (!IsKernel && Binary->getName() != BinaryName)
    return Error::success();
  if (IsKernel && !Binary->isKernelImageName(BinaryName))
    return Error::success();

  // Drop the event if process does not match pid filter
  if (PIDFilter && Event.PID != *PIDFilter)
    return Error::success();

  Binary->addMMapRange(Event.Address, Event.Size);

  // Check if the FileOffset falls within the [Event.Offset, Event.Offset +
  // Event.Size) range.
  auto MMapContainsFileOffset = [&](uint64_t FileOffset) {
    return Event.Offset <= FileOffset &&
           (FileOffset - Event.Offset) < Event.Size;
  };

  if (IsKernel || MMapContainsFileOffset(Binary->getTextSegmentOffset())) {
    // For ELF, subtract the file offset to get the runtime address
    // corresponding to file offset zero. Kernel mmap events report the text
    // address as Event.Offset, so use the text segment offset from the ELF
    // instead.
    const uint64_t RuntimeBaseAddress =
        Binary->isCOFF()
            ? Event.Address
            : Event.Address -
                  (IsKernel ? Binary->getTextSegmentOffset() : Event.Offset);
    // A binary image could be unloaded and then reloaded at different
    // place, so update binary load address.
    // Only update for the first executable segment and assume all other
    // segments are loaded at consecutive memory addresses, which is the case on
    // X64.
    Binary->setBaseAddress(RuntimeBaseAddress);
    Binary->setIsLoadedByMMap(true);
  } else {
    // Verify segments are loaded consecutively.
    const auto &Offsets = Binary->getTextSegmentOffsets();
    auto IsContiguousMMapForSegment = [&](auto SegmentIt, uint64_t FileOffset,
                                          uint64_t RuntimeAddress) {
      auto I = std::distance(Offsets.begin(), SegmentIt);
      const auto &PreferredAddrs = Binary->getPreferredTextSegmentAddresses();
      return PreferredAddrs[I] + (FileOffset - *SegmentIt) ==
             Binary->canonicalizeVirtualAddress(RuntimeAddress);
    };

    auto It = llvm::lower_bound(Offsets, Event.Offset);
    if (It != Offsets.end() && MMapContainsFileOffset(*It)) {
      // The event is for loading a separate executable segment.
      uint64_t RuntimeSegmentAddress = Event.Address + (*It - Event.Offset);
      if (!IsContiguousMMapForSegment(It, *It, RuntimeSegmentAddress))
        return makeProfgenError("Executable segments not loaded consecutively");
    } else {
      if (It == Offsets.begin())
        return makeProfgenError("File offset not found");
      // Find the segment the event falls in. A large segment could be loaded
      // via multiple mmap calls with consecutive memory addresses.
      --It;
      assert(*It < Event.Offset);
      if (!IsContiguousMMapForSegment(It, Event.Offset, Event.Address))
        return makeProfgenError("Segment not loaded by consecutive mmaps");
    }
  }
  return Error::success();
}

static std::string getContextKeyStr(ContextKey *K,
                                    const ProfiledBinary *Binary) {
  if (const auto *CtxKey = dyn_cast<StringBasedCtxKey>(K)) {
    return SampleContext::getContextString(CtxKey->Context);
  } else if (const auto *CtxKey = dyn_cast<AddrBasedCtxKey>(K)) {
    std::ostringstream OContextStr;
    for (uint32_t I = 0; I < CtxKey->Context.size(); I++) {
      if (OContextStr.str().size())
        OContextStr << " @ ";
      uint64_t Address = CtxKey->Context[I];
      if (UseOffset) {
        if (UseLoadableSegmentAsBase)
          Address -= Binary->getFirstLoadableAddress();
        else
          Address -= Binary->getPreferredBaseAddress();
      }
      OContextStr << "0x"
                  << utohexstr(Address,
                               /*LowerCase=*/true);
    }
    return OContextStr.str();
  } else {
    llvm_unreachable("unexpected key type");
  }
}

Error HybridPerfReader::unwindSamples() {
  NamedRegionTimer T("unwind", "Unwind samples", TimerGroupName, TimerGroupDesc,
                     TimeProfGen);
  VirtualUnwinder Unwinder(&SampleCounters, Binary);
  for (const auto &Item : AggregatedSamples) {
    const PerfSample *Sample = Item.first.getPtr();
    if (Error E = Unwinder.unwind(Sample, Item.second))
      return E;
  }

  // Warn about untracked frames due to missing probes.
  if (ShowDetailedWarning) {
    for (auto Address : Unwinder.getUntrackedCallsites())
      WithColor::warning() << "Profile context truncated due to missing probe "
                           << "for call instruction at "
                           << format("0x%" PRIx64, Address) << "\n";
  }

  emitWarningSummary(Unwinder.getUntrackedCallsites().size(),
                     SampleCounters.size(),
                     "of profiled contexts are truncated due to missing probe "
                     "for call instruction.");

  emitWarningSummary(
      Unwinder.NumMismatchedExtCallBranch, Unwinder.NumTotalBranches,
      "of branches'source is a call instruction but doesn't match call frame "
      "stack, likely due to unwinding error of external frame.");

  emitWarningSummary(Unwinder.NumPairedExtAddr * 2, Unwinder.NumTotalBranches,
                     "of branches containing paired external address.");

  emitWarningSummary(Unwinder.NumUnpairedExtAddr, Unwinder.NumTotalBranches,
                     "of branches containing external address but doesn't have "
                     "another external address to pair, likely due to "
                     "interrupt jmp or broken perf script.");

  emitWarningSummary(
      Unwinder.NumMismatchedProEpiBranch, Unwinder.NumTotalBranches,
      "of branches'source is a call instruction but doesn't match call frame "
      "stack, likely due to frame in prolog/epilog.");

  emitWarningSummary(Unwinder.NumMissingExternalFrame,
                     Unwinder.NumExtCallBranch,
                     "of artificial call branches but doesn't have an external "
                     "frame to match.");

  emitWarningSummary(NumBogusTrace, NumTotalHybridSample,
                     "of hybrid samples had a callchain leaf that disagreed "
                     "with the newest LBR target (bogus trace).");
  if (NumBogusTrace * 100 > NumTotalHybridSample)
    WithColor::warning() << "Bogus trace rate exceeds 1%: the profile has high "
                            "sample skid and may not be suitable for "
                            "optimization.\n";
  return Error::success();
}

/// Parse a hex address from \p Str.
/// Parse an optional [buildid:] prefix into \p BuildID.
static bool parseAddress(StringRef Str, uint64_t &Addr, bool HasPrefix,
                         StringRef &BuildID) {
  Str = Str.take_while([](char C) { return !isspace(C); });
  size_t ColonPos = Str.find(':');
  if (ColonPos != StringRef::npos) {
    BuildID = Str.substr(0, ColonPos);
    Str = Str.substr(ColonPos + 1);
  }
  if (Str.consume_front("0x") != HasPrefix)
    return true;
  return Str.getAsInteger(16, Addr);
}

/// Return the build ID to use for filtering perfscript addresses.
/// If --filter-build-id is specified, use it as an override (with a warning
/// if it doesn't match the binary's auto-detected build ID).
/// Otherwise, use the auto-detected value from the binary.
static StringRef getFilterBuildID(const ProfiledBinary *Binary) {
  StringRef BinaryBuildID = Binary->getFilterBuildID();
  if (FilterBuildID.getNumOccurrences() == 0)
    return BinaryBuildID;
  static bool Warned = false;
  if (!Warned && !BinaryBuildID.empty() && FilterBuildID != BinaryBuildID) {
    WithColor::warning() << "--filter-build-id=" << FilterBuildID
                         << " does not match binary build ID " << BinaryBuildID
                         << "\n";
    Warned = true;
  }
  return FilterBuildID;
}

bool PerfScriptReader::extractLBRStack(TraceStream &TraceIt,
                                       SmallVectorImpl<LBREntry> &LBRStack) {
  // The raw format of LBR stack is like:
  // 0x4005c8/0x4005dc/P/-/-/0 0x40062f/0x4005b0/P/-/-/0 ...
  //                           ... 0x4005c8/0x4005dc/P/-/-/0
  // It's in FIFO order and separated by whitespace.
  SmallVector<StringRef, 32> Records;
  TraceIt.getCurrentLine().rtrim().split(Records, " ", -1, false);
  auto WarnInvalidLBR = [](TraceStream &TraceIt) {
    WithColor::warning() << "Invalid address in LBR record at line "
                         << TraceIt.getLineNumber() << ": "
                         << TraceIt.getCurrentLine() << "\n";
  };

  // Skip the leading instruction pointer.
  size_t Index = 0;
  uint64_t LeadingAddr;
  StringRef LeadingBuildID;
  if (!Records.empty() && !Records[0].contains('/')) {
    if (parseAddress(Records[0], LeadingAddr, false, LeadingBuildID)) {
      WarnInvalidLBR(TraceIt);
      TraceIt.advance();
      return false;
    }
    Index = 1;
  }

  // Now extract LBR samples - note that we do not reverse the
  // LBR entry order so we can unwind the sample stack as we walk
  // through LBR entries.
  StringRef BinaryBuildID = getFilterBuildID(Binary);
  while (Index < Records.size()) {
    auto &Token = Records[Index++];
    if (Token.size() == 0)
      continue;

    SmallVector<StringRef, 8> Addresses;
    Token.split(Addresses, "/");
    uint64_t Src;
    uint64_t Dst;
    StringRef SrcBuildID, DstBuildID;

    // Stop at broken LBR records.
    if (Addresses.size() < 2 ||
        parseAddress(Addresses[0], Src, true, SrcBuildID) ||
        parseAddress(Addresses[1], Dst, true, DstBuildID)) {
      WarnInvalidLBR(TraceIt);
      break;
    }

    // Canonicalize to use preferred load address as base address.
    Src = Binary->canonicalizeVirtualAddress(Src);
    Dst = Binary->canonicalizeVirtualAddress(Dst);
    bool SrcIsCode = Binary->addressIsCode(Src);
    bool DstIsCode = Binary->addressIsCode(Dst);
    checkLBREntry(Src, SrcBuildID, SrcIsCode, Dst, DstBuildID, DstIsCode);
    // Filter by build ID.
    bool SrcIsInternal = SrcBuildID == BinaryBuildID && SrcIsCode;
    bool DstIsInternal = DstBuildID == BinaryBuildID && DstIsCode;
    if (!SrcIsInternal)
      Src = ExternalAddr;
    if (!DstIsInternal)
      Dst = ExternalAddr;
    // Filter external-to-external case to reduce LBR trace size.
    if (!SrcIsInternal && !DstIsInternal)
      continue;

    LBRStack.emplace_back(LBREntry(Src, Dst));
  }
  TraceIt.advance();
  return !LBRStack.empty();
}

bool PerfScriptReader::extractCallstack(TraceStream &TraceIt,
                                        SmallVectorImpl<uint64_t> &CallStack) {
  // The raw format of call stack is like:
  //            4005dc               # leaf frame (no buildid)
  //	          400634
  //	          deadbeef:400684      # root frame (with buildid prefix)
  // It's in bottom-up order with each frame in one line.

  // Extract stack frames from sample
  while (!TraceIt.isAtEoF() && !isLBRSample(TraceIt.getCurrentLine(), true)) {
    StringRef FrameStr = TraceIt.getCurrentLine().ltrim();
    uint64_t FrameAddr = 0;
    StringRef FrameBuildID;
    if (parseAddress(FrameStr, FrameAddr, false, FrameBuildID)) {
      // We might parse a non-perf sample line like empty line and comments,
      // skip it
      TraceIt.advance();
      return false;
    }
    // FrameBuildID points into the current line, so compare it before
    // advancing.
    bool BuildIDMatches = FrameBuildID == getFilterBuildID(Binary);
    TraceIt.advance();

    FrameAddr = Binary->canonicalizeVirtualAddress(FrameAddr);
    // Currently intermixed frame from different binaries is not supported.
    if (!BuildIDMatches || !Binary->addressIsCode(FrameAddr)) {
      if (CallStack.empty())
        NumLeafExternalFrame++;
      // Push a special value(ExternalAddr) for the external frames so that
      // unwinder can still work on this with artificial Call/Return branch.
      // After unwinding, the context will be truncated for external frame.
      // Also deduplicate the consecutive external addresses.
      if (CallStack.empty() || CallStack.back() != ExternalAddr)
        CallStack.emplace_back(ExternalAddr);
      continue;
    }

    // We need to translate return address to call address for non-leaf frames.
    if (!CallStack.empty()) {
      auto CallAddr = Binary->getCallAddrFromFrameAddr(FrameAddr);
      if (!CallAddr) {
        // Stop at an invalid return address caused by bad unwinding. This could
        // happen to frame-pointer-based unwinding and the callee functions that
        // do not have the frame pointer chain set up.
        InvalidReturnAddresses.insert(FrameAddr);
        break;
      }
      FrameAddr = CallAddr;
    }

    CallStack.emplace_back(FrameAddr);
  }

  // Strip out the bottom external addr.
  if (CallStack.size() > 1 && CallStack.back() == ExternalAddr)
    CallStack.pop_back();

  // Skip other unrelated line, find the next valid LBR line
  // Note that even for empty call stack, we should skip the address at the
  // bottom, otherwise the following pass may generate a truncated callstack
  while (!TraceIt.isAtEoF() && !isLBRSample(TraceIt.getCurrentLine(), true)) {
    TraceIt.advance();
  }
  // Filter out broken stack sample. We may not have complete frame info
  // if sample end up in prolog/epilog, the result is dangling context not
  // connected to entry point. This should be relatively rare thus not much
  // impact on overall profile quality. However we do want to filter them
  // out to reduce the number of different calling contexts. One instance
  // of such case - when sample landed in prolog/epilog, somehow stack
  // walking will be broken in an unexpected way that higher frames will be
  // missing.
  return !CallStack.empty() &&
         !Binary->addressInPrologEpilog(CallStack.front());
}

void PerfScriptReader::warnIfMissingMMap() {
  if (!Binary->getMissingMMapWarned() && !Binary->getIsLoadedByMMap()) {
    WithColor::warning() << "No relevant mmap event is matched for "
                         << Binary->getName()
                         << ", will use preferred address ("
                         << format("0x%" PRIx64,
                                   Binary->getPreferredBaseAddress())
                         << ") as the base loading address!\n";
    // Avoid redundant warning, only warn at the first unmatched sample.
    Binary->setMissingMMapWarned(true);
  }
}

// The unwinder requires that LBR tip belong to the leaf frame.
// External addresses are not checked.
static bool isValidTrace(ProfiledBinary *Binary, uint64_t StackLeaf,
                         uint64_t LBRLeaf) {
  if (StackLeaf == ExternalAddr || LBRLeaf == ExternalAddr)
    return true;
  return Binary->findFuncRange(LBRLeaf) == Binary->findFuncRange(StackLeaf);
}

Error HybridPerfReader::parseSample(TraceStream &TraceIt, uint64_t Count) {
  // The raw hybird sample started with call stack in FILO order and followed
  // intermediately by LBR sample
  // e.g.
  // 	          4005dc    # call stack leaf
  //	          400634
  //	          400684    # call stack root
  // 0x4005c8/0x4005dc/P/-/-/0   0x40062f/0x4005b0/P/-/-/0 ...
  //          ... 0x4005c8/0x4005dc/P/-/-/0    # LBR Entries
  //
  std::shared_ptr<PerfSample> Sample = std::make_shared<PerfSample>();
#ifndef NDEBUG
  Sample->Linenum = TraceIt.getLineNumber();
#endif
  // Parsing call stack and populate into PerfSample.CallStack
  if (!extractCallstack(TraceIt, Sample->CallStack)) {
    // Skip the next LBR line matched current call stack
    if (!TraceIt.isAtEoF() && isLBRSample(TraceIt.getCurrentLine(), true))
      TraceIt.advance();
    return Error::success();
  }

  warnIfMissingMMap();

  if (!TraceIt.isAtEoF() && isLBRSample(TraceIt.getCurrentLine(), true)) {
    // Parsing LBR stack and populate into PerfSample.LBRStack
    if (extractLBRStack(TraceIt, Sample->LBRStack)) {
      if (IgnoreStackSamples) {
        Sample->CallStack.clear();
      } else {
        NumTotalHybridSample++;
        // Drop samples whose callchain and LBR disagree before the
        // canonicalization below hides the disagreement.
        uint64_t StackLeaf = Sample->CallStack.front();
        uint64_t LBRLeaf = Sample->LBRStack[0].Target;
        if (!isValidTrace(Binary, StackLeaf, LBRLeaf)) {
          NumBogusTrace++;
          if (ShowDetailedWarning)
            WithColor::warning()
                << "Bogus trace: stack tip = " << format_hex(StackLeaf, 10)
                << ", LBR tip = " << format_hex(LBRLeaf, 10) << "\n";
          return Error::success();
        }
        // Canonicalize stack leaf to avoid 'random' IP from leaf frame skew LBR
        // ranges
        Sample->CallStack.front() = Sample->LBRStack[0].Target;
      }
      // Record samples by aggregation
      AggregatedSamples[Hashable<PerfSample>(Sample)] += Count;
    }
  } else {
    // LBR sample is encoded in single line after stack sample
    return makeProfgenError(
        "'Hybrid perf sample is corrupted, No LBR sample line");
  }
  return Error::success();
}

Error PerfScriptReader::writeUnsymbolizedProfile(StringRef Filename) {
  std::error_code EC;
  raw_fd_ostream OS(Filename, EC, llvm::sys::fs::OF_TextWithCRLF);
  if (EC)
    return makeProfgenError(EC, Filename);
  writeUnsymbolizedProfile(OS);
  return Error::success();
}

// Use ordered map to make the output deterministic
using OrderedCounterForPrint = std::map<std::string, SampleCounter *>;

void PerfScriptReader::writeUnsymbolizedProfile(raw_fd_ostream &OS) {
  OrderedCounterForPrint OrderedCounters;
  for (auto &CI : SampleCounters) {
    OrderedCounters[getContextKeyStr(CI.first.getPtr(), Binary)] = &CI.second;
  }

  auto SCounterPrinter = [&](RangeSample &Counter, StringRef Separator,
                             uint32_t Indent) {
    OS.indent(Indent);
    OS << Counter.size() << "\n";
    for (auto &I : Counter) {
      uint64_t Start = I.first.first;
      uint64_t End = I.first.second;

      if (UseOffset) {
        if (UseLoadableSegmentAsBase) {
          Start -= Binary->getFirstLoadableAddress();
          End -= Binary->getFirstLoadableAddress();
        } else {
          Start -= Binary->getPreferredBaseAddress();
          End -= Binary->getPreferredBaseAddress();
        }
      }

      OS.indent(Indent);
      OS << Twine::utohexstr(Start) << Separator << Twine::utohexstr(End) << ":"
         << I.second << "\n";
    }
  };

  for (auto &CI : OrderedCounters) {
    uint32_t Indent = 0;
    if (ProfileIsCS) {
      // Context string key
      OS << "[" << CI.first << "]\n";
      Indent = 2;
    }

    SampleCounter &Counter = *CI.second;
    SCounterPrinter(Counter.RangeCounter, "-", Indent);
    SCounterPrinter(Counter.BranchCounter, "->", Indent);
  }
}

static void skipCommentLines(TraceStream &TraceIt) {
  while (!TraceIt.isAtEoF() &&
         TraceIt.getCurrentLine().ltrim().starts_with("//"))
    TraceIt.advance();
}

static Error makeErrorForTraceLine(TraceStream &TraceIt,
                                   StringRef Hint = StringRef()) {
  if (TraceIt.isAtEoF())
    return makeProfgenError("Invalid raw profile!", /*Whence=*/StringRef(),
                            Hint);
  return makeProfgenError("Invalid raw profile at line " +
                              Twine(TraceIt.getLineNumber()) + ": " +
                              TraceIt.getCurrentLine(),
                          /*Whence=*/StringRef(), Hint);
}

// Format of input:
// number of entries in RangeCounter
// from_1-to_1:count_1
// from_2-to_2:count_2
// ......
// from_n-to_n:count_n
// number of entries in BranchCounter
// src_1->dst_1:count_1
// src_2->dst_2:count_2
// ......
// src_n->dst_n:count_n
Error UnsymbolizedProfileReader::readSampleCounters(TraceStream &TraceIt,
                                                    SampleCounter &SCounters) {
  auto ReadNumber = [&](uint64_t &Num) -> Error {
    skipCommentLines(TraceIt);
    if (TraceIt.isAtEoF())
      return makeErrorForTraceLine(TraceIt);
    if (TraceIt.getCurrentLine().ltrim().getAsInteger(10, Num))
      return makeErrorForTraceLine(TraceIt);
    TraceIt.advance();
    return Error::success();
  };

  auto ReadCounter = [&](RangeSample &Counter, StringRef Separator) -> Error {
    uint64_t Num = 0;
    if (Error E = ReadNumber(Num))
      return E;
    while (Num--) {
      skipCommentLines(TraceIt);
      if (TraceIt.isAtEoF())
        return makeErrorForTraceLine(TraceIt);
      StringRef Line = TraceIt.getCurrentLine().ltrim();

      uint64_t Count = 0;
      auto LineSplit = Line.split(":");
      if (LineSplit.second.empty() || LineSplit.second.getAsInteger(10, Count))
        return makeErrorForTraceLine(TraceIt);

      uint64_t Source = 0;
      uint64_t Target = 0;
      auto Range = LineSplit.first.split(Separator);
      if (Range.second.empty() || Range.first.getAsInteger(16, Source) ||
          Range.second.getAsInteger(16, Target))
        return makeErrorForTraceLine(TraceIt);

      if (UseOffset) {
        if (UseLoadableSegmentAsBase) {
          Source += Binary->getFirstLoadableAddress();
          Target += Binary->getFirstLoadableAddress();
        } else {
          Source += Binary->getPreferredBaseAddress();
          Target += Binary->getPreferredBaseAddress();
        }
      }

      Counter[{Source, Target}] += Count;
      TraceIt.advance();
    }
    return Error::success();
  };

  if (Error E = ReadCounter(SCounters.RangeCounter, "-"))
    return E;
  return ReadCounter(SCounters.BranchCounter, "->");
}

Error UnsymbolizedProfileReader::readUnsymbolizedProfile(StringRef FileName) {
  auto TraceOrErr = TraceStream::create(FileName);
  if (!TraceOrErr)
    return TraceOrErr.takeError();
  TraceStream &TraceIt = *TraceOrErr;
  while (true) {
    skipCommentLines(TraceIt);
    if (TraceIt.isAtEoF())
      break;
    StringRef Line = TraceIt.getCurrentLine();
    // Non-CS profiles only contain a single counter block; once read, only
    // trailing comment lines may appear before EOF. In CS profiles, every
    // block must begin with a `[context]` header.
    if (!SampleCounters.empty()) {
      if (!ProfileIsCS)
        return makeErrorForTraceLine(
            TraceIt,
            "Unexpected content after the single sample counter block in a "
            "non-CS profile; only '//' comments may follow");
      if (!Line.starts_with("["))
        return makeErrorForTraceLine(
            TraceIt,
            "Expected a '[context]' header in a CS unsymbolized profile");
    }
    std::shared_ptr<StringBasedCtxKey> Key =
        std::make_shared<StringBasedCtxKey>();
    // Read context stack for CS profile.
    if (Line.starts_with("[")) {
      ProfileIsCS = true;
      auto I = ContextStrSet.insert(Line);
      SampleContext::createCtxVectorFromStr(I.first->getKey(), Key->Context);
      TraceIt.advance();
    }
    auto Ret = SampleCounters.try_emplace(Hashable<ContextKey>(Key));
    if (Error E = readSampleCounters(TraceIt, Ret.first->second))
      return E;
  }
  // Initialize an empty counter entry when the input has no sample blocks
  // (e.g. an empty or comment-only file), matching PerfScriptReader and
  // ETMReader so non-CS ProfileGenerator always sees a single entry.
  if (SampleCounters.empty()) {
    std::shared_ptr<StringBasedCtxKey> Key =
        std::make_shared<StringBasedCtxKey>();
    SampleCounters.try_emplace(Hashable<ContextKey>(Key));
  }
  return Error::success();
}

Error UnsymbolizedProfileReader::parsePerfTraces() {
  return readUnsymbolizedProfile(PerfTraceFile);
}

void PerfScriptReader::computeCounterFromLBR(const PerfSample *Sample,
                                             uint64_t Repeat) {
  SampleCounter &Counter = SampleCounters.begin()->second;
  uint64_t EndAddress = 0;
  for (const LBREntry &LBR : Sample->LBRStack) {
    uint64_t SourceAddress = LBR.Source;
    uint64_t TargetAddress = LBR.Target;

    // Record the branch if its SourceAddress is external. It can be the case an
    // external source call an internal function, later this branch will be used
    // to generate the function's head sample.
    if (Binary->addressIsCode(TargetAddress)) {
      Counter.recordBranchCount(SourceAddress, TargetAddress, Repeat);
    }

    // If this not the first LBR, update the range count between TO of current
    // LBR and FROM of next LBR.
    uint64_t StartAddress = TargetAddress;
    if (Binary->addressIsCode(StartAddress) &&
        Binary->addressIsCode(EndAddress) &&
        isValidFallThroughRange(StartAddress, EndAddress, Binary))
      Counter.recordRangeCount(StartAddress, EndAddress, Repeat);
    EndAddress = SourceAddress;
  }
}

Error LBRPerfReader::parseSample(TraceStream &TraceIt, uint64_t Count) {
  std::shared_ptr<PerfSample> Sample = std::make_shared<PerfSample>();
  // Parsing LBR stack and populate into PerfSample.LBRStack
  if (extractLBRStack(TraceIt, Sample->LBRStack)) {
    warnIfMissingMMap();
    // Record LBR only samples by aggregation
    AggregatedSamples[Hashable<PerfSample>(Sample)] += Count;
  }
  return Error::success();
}

Error PerfScriptReader::generateUnsymbolizedProfile() {
  // There is no context for LBR only sample, so initialize one entry with
  // fake "empty" context key.
  assert(SampleCounters.empty() &&
         "Sample counter map should be empty before raw profile generation");
  std::shared_ptr<StringBasedCtxKey> Key =
      std::make_shared<StringBasedCtxKey>();
  SampleCounters.try_emplace(Hashable<ContextKey>(Key));
  for (const auto &Item : AggregatedSamples) {
    const PerfSample *Sample = Item.first.getPtr();
    computeCounterFromLBR(Sample, Item.second);
  }
  return Error::success();
}

uint64_t PerfScriptReader::parseAggregatedCount(TraceStream &TraceIt) {
  // The aggregated count is optional, so do not skip the line and return 1 if
  // it's unmatched
  uint64_t Count = 1;
  if (!TraceIt.getCurrentLine().getAsInteger(10, Count))
    TraceIt.advance();
  return Count;
}

Error PerfScriptReader::parseSample(TraceStream &TraceIt) {
  NumTotalSample++;
  uint64_t Count = parseAggregatedCount(TraceIt);
  assert(Count >= 1 && "Aggregated count should be >= 1!");
  return parseSample(TraceIt, Count);
}

bool PerfScriptReader::extractMMapEventForBinary(ProfiledBinary *Binary,
                                                 StringRef Line,
                                                 MMapEvent &MMap) {
  if (!Binary->isKernel() && !Line.contains(Binary->getName()) &&
      !ShowMmapEvents)
    return false;
  // Parse a MMap2 line like:
  //  PERF_RECORD_MMAP2 2113428/2113428: [0x7fd4efb57000(0x204000) @ 0
  //  08:04 19532229 3585508847]: r-xp /usr/lib64/libdl-2.17.so
  constexpr static const char *const MMap2Pattern =
      "PERF_RECORD_MMAP2 (-?[0-9]+)/[0-9]+: "
      "\\[(0x[a-f0-9]+)\\((0x[a-f0-9]+)\\) @ "
      "(0x[a-f0-9]+|0) .*\\]: ([-a-z]+) (.*)";
  // Parse a MMap line like
  // PERF_RECORD_MMAP -1/0: [0xffffffff81e00000(0x3e8fa000) @ \
  //  0xffffffff81e00000]: x [kernel.kallsyms]_text
  constexpr static const char *const MMapPattern =
      "PERF_RECORD_MMAP (-?[0-9]+)/[0-9]+: "
      "\\[(0x[a-f0-9]+)\\((0x[a-f0-9]+)\\) @ "
      "(0x[a-f0-9]+|0)\\]: ([-a-z]+) (.*)";
  // Field 0 - whole line
  // Field 1 - PID
  // Field 2 - base address
  // Field 3 - mmapped size
  // Field 4 - page offset
  // Field 5 - binary path
  enum EventIndex {
    WHOLE_LINE = 0,
    PID = 1,
    MMAPPED_ADDRESS = 2,
    MMAPPED_SIZE = 3,
    PAGE_OFFSET = 4,
    MEM_PROTECTION_FLAG = 5,
    BINARY_PATH = 6,
  };

  bool R = false;
  SmallVector<StringRef, 7> Fields;
  if (Line.contains("PERF_RECORD_MMAP2 ")) {
    Regex RegMmap2(MMap2Pattern);
    R = RegMmap2.match(Line, &Fields);
  } else if (Line.contains("PERF_RECORD_MMAP ")) {
    Regex RegMmap(MMapPattern);
    R = RegMmap.match(Line, &Fields);
  } else
    llvm_unreachable("unexpected MMAP event entry");

  if (!R) {
    std::string WarningMsg = "Cannot parse mmap event: " + Line.str() + " \n";
    WithColor::warning() << WarningMsg;
    return false;
  }
  long long MMapPID = 0;
  getAsSignedInteger(Fields[PID], 10, MMapPID);
  MMap.PID = MMapPID;
  Fields[MMAPPED_ADDRESS].getAsInteger(0, MMap.Address);
  Fields[MMAPPED_SIZE].getAsInteger(0, MMap.Size);
  Fields[PAGE_OFFSET].getAsInteger(0, MMap.Offset);
  MMap.MemProtectionFlag = Fields[MEM_PROTECTION_FLAG];
  MMap.BinaryPath = Fields[BINARY_PATH];
  if (ShowMmapEvents) {
    outs() << "Mmap: Binary " << MMap.BinaryPath << " loaded at "
           << format("0x%" PRIx64 ":", MMap.Address) << " \n";
  }

  StringRef BinaryName = filename(MMap.BinaryPath, Binary->isCOFF());
  if (Binary->isKernel()) {
    return Binary->isKernelImageName(BinaryName);
  }
  return Binary->getName() == BinaryName;
}

Error PerfScriptReader::parseMMapEvent(TraceStream &TraceIt) {
  MMapEvent MMap;
  if (extractMMapEventForBinary(Binary, TraceIt.getCurrentLine(), MMap))
    if (Error E = updateBinaryAddress(MMap))
      return E;
  TraceIt.advance();
  return Error::success();
}

Error PerfScriptReader::parseEventOrSample(TraceStream &TraceIt) {
  if (isMMapEvent(TraceIt.getCurrentLine()))
    return parseMMapEvent(TraceIt);
  return parseSample(TraceIt);
}

Error PerfScriptReader::parseAndAggregateTrace() {
  NamedRegionTimer T("parseTrace", "Parse and aggregate trace", TimerGroupName,
                     TimerGroupDesc, TimeProfGen);
  // Trace line iterator
  auto TraceOrErr = TraceStream::create(PerfTraceFile);
  if (!TraceOrErr)
    return TraceOrErr.takeError();
  TraceStream &TraceIt = *TraceOrErr;
  while (!TraceIt.isAtEoF())
    if (Error E = parseEventOrSample(TraceIt))
      return E;
  return Error::success();
}

// A LBR sample is like:
// 40062f 0x5c6313f/0x5c63170/P/-/-/0  0x5c630e7/0x5c63130/P/-/-/0 ...
// A heuristic for fast detection by checking whether a
// leading "  0x" or " buildid:0x" and the '/' exist.
bool PerfScriptReader::isLBRSample(StringRef Line, bool CheckLineStart) {
  // Skip the leading instruction pointer
  SmallVector<StringRef, 32> Records;
  if (!CheckLineStart)
    Line = Line.trim();
  // Line might start with IP or only contain brstack. Check first two records
  // and fail if no record exists.
  Line.split(Records, " ", 2, CheckLineStart);
  for (StringRef Record : Records)
    if ((Record.starts_with("0x") || Record.contains(":0x")) &&
        Record.contains('/'))
      return true;
  return false;
}

bool PerfScriptReader::isMMapEvent(StringRef Line) {
  // Short cut to avoid string find is possible.
  if (Line.empty() || Line.size() < 50)
    return false;

  if (std::isdigit(Line[0]))
    return false;

  // PERF_RECORD_MMAP2 or PERF_RECORD_MMAP does not appear at the beginning of
  // the line for ` perf script  --show-mmap-events  -i ...`
  return Line.contains("PERF_RECORD_MMAP");
}

// The raw hybird sample is like
// e.g.
// 	          4005dc    # call stack leaf
//	          400634
//	          400684    # call stack root
// 0x4005c8/0x4005dc/P/-/-/0   0x40062f/0x4005b0/P/-/-/0 ...
//          ... 0x4005c8/0x4005dc/P/-/-/0    # LBR Entries
// Determine the perfscript contains hybrid samples(call stack + LBRs) by
// checking whether there is a non-empty call stack immediately followed by
// a LBR sample
Expected<PerfContent>
PerfScriptReader::checkPerfScriptType(StringRef FileName) {
  auto TraceOrErr = TraceStream::create(FileName);
  if (!TraceOrErr)
    return TraceOrErr.takeError();
  TraceStream &TraceIt = *TraceOrErr;
  uint64_t FrameAddr = 0;
  while (!TraceIt.isAtEoF()) {
    // Skip the aggregated count
    if (!TraceIt.getCurrentLine().getAsInteger(10, FrameAddr))
      TraceIt.advance();

    // Detect sample with call stack
    int32_t Count = 0;
    StringRef FrameBuildID;
    while (!TraceIt.isAtEoF() &&
           !isLBRSample(TraceIt.getCurrentLine(), false) &&
           !parseAddress(TraceIt.getCurrentLine().ltrim(), FrameAddr, false,
                         FrameBuildID)) {
      Count++;
      TraceIt.advance();
    }
    if (!TraceIt.isAtEoF()) {
      if (isLBRSample(TraceIt.getCurrentLine(), false)) {
        if (Count > 0)
          return PerfContent::LBRStack;
        else
          return PerfContent::LBR;
      }
      TraceIt.advance();
    }
  }

  return makeProfgenError("Invalid perf script input!");
}

Error HybridPerfReader::generateUnsymbolizedProfile() {
  ProfileIsCS = !IgnoreStackSamples;
  if (ProfileIsCS)
    return unwindSamples();
  return PerfScriptReader::generateUnsymbolizedProfile();
}

void PerfScriptReader::warnTruncatedStack() {
  if (ShowDetailedWarning) {
    for (auto Address : InvalidReturnAddresses) {
      WithColor::warning()
          << "Truncated stack sample due to invalid return address at "
          << format("0x%" PRIx64, Address)
          << ", likely caused by frame pointer omission\n";
    }
  }
  emitWarningSummary(
      InvalidReturnAddresses.size(), AggregatedSamples.size(),
      "of truncated stack samples due to invalid return address, "
      "likely caused by frame pointer omission.");
}

void PerfScriptReader::warnInvalidRange() {
  DenseMap<std::pair<uint64_t, uint64_t>, uint64_t> Ranges;

  for (const auto &Item : AggregatedSamples) {
    const PerfSample *Sample = Item.first.getPtr();
    uint64_t Count = Item.second;
    uint64_t EndAddress = 0;
    for (const LBREntry &LBR : Sample->LBRStack) {
      uint64_t SourceAddress = LBR.Source;
      uint64_t StartAddress = LBR.Target;
      if (EndAddress != 0)
        Ranges[{StartAddress, EndAddress}] += Count;
      EndAddress = SourceAddress;
    }
  }

  if (Ranges.empty()) {
    WithColor::warning() << "No samples in perf script!\n";
    return;
  }

  auto WarnInvalidRange = [&](uint64_t StartAddress, uint64_t EndAddress,
                              StringRef Msg) {
    if (!ShowDetailedWarning)
      return;
    WithColor::warning() << "[" << format("%8" PRIx64, StartAddress) << ","
                         << format("%8" PRIx64, EndAddress) << "]: " << Msg
                         << "\n";
  };

  const char *EndNotBoundaryMsg = "Range is not on instruction boundary, "
                                  "likely due to profile and binary mismatch.";
  const char *DanglingRangeMsg = "Range does not belong to any functions, "
                                 "likely from PLT, .init or .fini section.";
  const char *RangeCrossFuncMsg =
      "Fall through range should not cross function boundaries, likely due to "
      "profile and binary mismatch.";
  const char *BogusRangeMsg = "Range start is after or too far from range end.";

  uint64_t TotalRangeNum = 0;
  uint64_t InstNotBoundary = 0;
  uint64_t UnmatchedRange = 0;
  uint64_t RecoveredRange = 0;
  uint64_t RangeCrossFunc = 0;
  uint64_t BogusRange = 0;

  for (auto &I : Ranges) {
    uint64_t StartAddress = I.first.first;
    uint64_t EndAddress = I.first.second;
    TotalRangeNum += I.second;

    if (!Binary->addressIsCode(StartAddress) &&
        !Binary->addressIsCode(EndAddress))
      continue;

    if (!Binary->addressIsCode(StartAddress) ||
        !Binary->addressIsTransfer(EndAddress)) {
      InstNotBoundary += I.second;
      WarnInvalidRange(StartAddress, EndAddress, EndNotBoundaryMsg);
    }

    auto *FRange = Binary->findFuncRange(StartAddress);
    if (!FRange) {
      UnmatchedRange += I.second;
      WarnInvalidRange(StartAddress, EndAddress, DanglingRangeMsg);
      continue;
    }

    if (FRange->Func->NameStatus != DwarfNameStatus::Matched)
      RecoveredRange += I.second;

    if (EndAddress >= FRange->EndAddress) {
      RangeCrossFunc += I.second;
      WarnInvalidRange(StartAddress, EndAddress, RangeCrossFuncMsg);
    }

    if (Binary->addressIsCode(StartAddress) &&
        Binary->addressIsCode(EndAddress) &&
        !isValidFallThroughRange(StartAddress, EndAddress, Binary)) {
      BogusRange += I.second;
      WarnInvalidRange(StartAddress, EndAddress, BogusRangeMsg);
    }
  }

  emitWarningSummary(
      InstNotBoundary, TotalRangeNum,
      "of samples are from ranges that are not on instruction boundary.");
  emitWarningSummary(
      UnmatchedRange, TotalRangeNum,
      "of samples are from ranges that do not belong to any functions.");
  emitWarningSummary(RecoveredRange, TotalRangeNum,
                     "of samples are from ranges that belong to functions "
                     "recovered from symbol table.");
  emitWarningSummary(
      RangeCrossFunc, TotalRangeNum,
      "of samples are from ranges that do cross function boundaries.");
  emitWarningSummary(
      BogusRange, TotalRangeNum,
      "of samples are from ranges that have range start after or too far from "
      "range end acrossing the unconditinal jmp.");
}

void PerfScriptReader::checkLBREntry(uint64_t Source, StringRef SourceBuildID,
                                     bool SourceIsCode, uint64_t Target,
                                     StringRef TargetBuildID,
                                     bool TargetIsCode) {
  StringRef BinaryBuildID = getFilterBuildID(Binary);
  // An address with the binary's build ID is the binary's. Without build IDs,
  // only code addresses are known to be the binary's. .plt is not disassembled,
  // so its addresses can't be checked.
  auto InBinary = [&](uint64_t Address, StringRef BuildID, bool IsCode) {
    return BuildID == BinaryBuildID && (!BinaryBuildID.empty() || IsCode) &&
           !Binary->addressInPLT(Address);
  };
  bool SourceInBinary = InBinary(Source, SourceBuildID, SourceIsCode);
  bool TargetInBinary = InBinary(Target, TargetBuildID, TargetIsCode);
  if (!SourceInBinary && !TargetInBinary)
    return;
  TotalSamples++;

  // Validate Branch sources are Call/Branch/Indirect Branch
  if (SourceInBinary && !Binary->addressIsTransfer(Source))
    MismatchedBranches++;

  if (!TargetInBinary)
    return;

  // Validate Indirect Branch targets landed in code. This may over estimate
  // the vaid targets only because there's no good way to determine jump
  // table targets
  if (SourceInBinary && Binary->addressIsIndirectBranch(Source)) {
    if (!TargetIsCode)
      MismatchedIndirectTargets++;
  } else if (!TargetIsCode || (!Binary->addressIsBranchTarget(Target) &&
                               !Binary->findFuncRangeForStartAddr(Target)))
    MismatchedTargets++;
}

void PerfScriptReader::warnIfBranchTargetMismatch() {
  emitWarningSummary(MismatchedBranches, TotalSamples,
                     "of branch samples do not match the binary.");
  emitWarningSummary(MismatchedTargets, TotalSamples,
                     "of branch targets do not match the binary.");
  emitWarningSummary(MismatchedIndirectTargets, TotalSamples,
                     "of indirect branch targets do not match the binary.");
}

Error PerfScriptReader::parsePerfTraces() {
  // Parse perf traces and do aggregation.
  if (Error E = parseAndAggregateTrace())
    return E;
  warnIfBranchTargetMismatch();
  if (Binary->isKernel() && !Binary->getIsLoadedByMMap()) {
    return makeProfgenError(
        "Kernel is requested, but no kernel is found in mmap events.");
  }

  emitWarningSummary(NumLeafExternalFrame, NumTotalSample,
                     "of samples have leaf external frame in call stack.");
  emitWarningSummary(NumLeadingOutgoingLBR, NumTotalSample,
                     "of samples have leading external LBR.");

  // Generate unsymbolized profile.
  warnTruncatedStack();
  warnInvalidRange();
  if (Error E = generateUnsymbolizedProfile())
    return E;
  AggregatedSamples.clear();

  if (SkipSymbolization)
    return writeUnsymbolizedProfile(OutputFilename);
  return Error::success();
}

SmallVector<CleanupInstaller, 2> PerfScriptReader::TempFileCleanups;

void ETMReader::recordInstructionRange(uint64_t Start, uint64_t End,
                                       uint64_t Count) {
  assert(!Counters.empty() && "Counters should not be empty!");
  auto &Counter = Counters.begin()->second;
  Counter.recordRangeCount(Start, End, Count);
}

void ETMReader::recordDataAddress(uint64_t Address, uint64_t Count) {
  assert(!Counters.empty() && "Counters should not be empty!");
  auto &Counter = Counters.begin()->second;
  Counter.recordDataAccessCount(Address, Count);
}

class ETMCallback : public ETMDecoder::Callback {
  ETMReader *Reader;

public:
  ETMCallback(ETMReader *R) : Reader(R) {}
  void processInstructionRange(uint64_t Start, uint64_t End) override {
    Reader->recordInstructionRange(Start, End, 1);
  }
  void processDataAddress(uint64_t Address) override {
    Reader->recordDataAddress(Address, 1);
  }
};

Error ETMReader::parseETMTraces() {
  auto BufferOrErr = MemoryBuffer::getFile(TraceFile);
  if (std::error_code EC = BufferOrErr.getError())
    return makeProfgenError("Could not open ETM trace file: " + EC.message());

  ArrayRef<uint8_t> Data(
      reinterpret_cast<const uint8_t *>((*BufferOrErr)->getBufferStart()),
      (*BufferOrErr)->getBufferSize());

  // There is no context for ETM instruction traces.
  // Initialize the SampleCounters map with a single empty context key
  // to aggregate all instruction hits into a global bucket.
  auto Key = std::make_shared<StringBasedCtxKey>();
  Counters.try_emplace(Hashable<ContextKey>(Key));

  auto DecoderOrErr = ETMDecoder::create(
      Binary->getBinary(), Binary->getTriple(), ETMTraceID, ITMTraceID);

  if (!DecoderOrErr)
    return DecoderOrErr.takeError();
  auto Decoder = std::move(*DecoderOrErr);

  ETMCallback CB(this);
  return Decoder->processTrace(Data, CB);
}

} // end namespace sampleprof
} // end namespace llvm
