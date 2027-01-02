//===-- ProfiledBinary.h - Binary decoder -----------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TOOLS_LLVM_PROFGEN_PROFILEDBINARY_H
#define LLVM_TOOLS_LLVM_PROFGEN_PROFILEDBINARY_H

#include "CallContext.h"
#include "ErrorHandling.h"
#include "llvm/ADT/AddressRanges.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/DebugInfo/DWARF/DWARFContext.h"
#include "llvm/DebugInfo/Symbolize/Symbolize.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCDisassembler/MCDisassembler.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCInstPrinter.h"
#include "llvm/MC/MCInstrAnalysis.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCObjectFileInfo.h"
#include "llvm/MC/MCPseudoProbe.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/MCTargetOptions.h"
#include "llvm/Object/BuildID.h"
#include "llvm/Object/ELFObjectFile.h"
#include "llvm/ProfileData/SampleProf.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Path.h"
#include "llvm/Transforms/IPO/SampleContextTracker.h"
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace llvm {
namespace cl {
class LibraryOptionsContext;
} // namespace cl

namespace sampleprof {

class ProfiledBinary;

struct InstructionPointer {
  const ProfiledBinary *Binary;
  // Address of the executable segment of the binary.
  uint64_t Address;
  // Index to the sorted code address array of the binary.
  uint64_t Index = 0;
  InstructionPointer(const ProfiledBinary *Binary, uint64_t Address,
                     bool RoundToNext = false);
  bool advance();
  bool backward();
  void update(uint64_t Addr);
};

// The special frame addresses.
enum SpecialFrameAddr {
  // Dummy root of frame trie.
  DummyRoot = 0,
  // Represent all the addresses outside of current binary.
  // This's also used to indicate the call stack should be truncated since this
  // isn't a real call context the compiler will see.
  ExternalAddr = 1,
};

using RangesTy = std::vector<std::pair<uint64_t, uint64_t>>;

enum DwarfNameStatus {
  // Dwarf name matches with the symbol table (or symbol table just doesn't have
  // this entry)
  Matched = 0,
  // Dwarf name is missing, but we fixed it with the name from symbol table
  Missing = 1,
  // Symbol table has different names on this. Log these GUIDs in
  // AlternativeFunctionGUIDs
  Mismatch = 2,
};

struct BinaryFunction {
  StringRef FuncName;
  // End of range is an exclusive bound.
  RangesTy Ranges;
  DwarfNameStatus NameStatus = DwarfNameStatus::Matched;

  uint64_t getFuncSize() {
    uint64_t Sum = 0;
    for (auto &R : Ranges) {
      Sum += R.second - R.first;
    }
    return Sum;
  }
};

// Info about function range. A function can be split into multiple
// non-continuous ranges, each range corresponds to one FuncRange.
struct FuncRange {
  uint64_t StartAddress;
  // EndAddress is an exclusive bound.
  uint64_t EndAddress;
  // Function the range belongs to
  BinaryFunction *Func;
  // Whether the start address is the real entry of the function.
  bool IsFuncEntry = false;

  StringRef getFuncName() { return Func->FuncName; }
};

/// Symbolized inline frame stack for a single instruction address.
struct FrameLocationStack {
  SampleContextFrameVector Frames;
  /// True if Frames is non-empty and Frames.back() has a valid line location.
  /// Earlier frames are always valid.
  bool HasValidLeafLoc = false;
};

// PrologEpilog address tracker, used to filter out broken stack samples
// Currently we use a heuristic size (two) to infer prolog and epilog
// based on the start address and return address. In the future,
// we will switch to Dwarf CFI based tracker
struct PrologEpilogTracker {
  // A set of prolog and epilog addresses. Used by virtual unwinding.
  DenseSet<uint64_t> PrologEpilogSet;
  ProfiledBinary *Binary;
  PrologEpilogTracker(ProfiledBinary *Bin) : Binary(Bin){};

  // Take the two addresses from the start of function as prolog
  void
  inferPrologAddresses(std::map<uint64_t, FuncRange> &FuncStartAddressMap) {
    for (auto I : FuncStartAddressMap) {
      PrologEpilogSet.insert(I.first);
      InstructionPointer IP(Binary, I.first);
      if (!IP.advance())
        continue;
      PrologEpilogSet.insert(IP.Address);
    }
  }

  // Take the last two addresses before the return address as epilog
  void inferEpilogAddresses(DenseSet<uint64_t> &RetAddrs) {
    for (auto Addr : RetAddrs) {
      PrologEpilogSet.insert(Addr);
      InstructionPointer IP(Binary, Addr);
      if (!IP.backward())
        continue;
      PrologEpilogSet.insert(IP.Address);
    }
  }
};

// Track function byte size under different context (outlined version as well as
// various inlined versions). It also provides query support to get function
// size with the best matching context, which is used to help pre-inliner use
// accurate post-optimization size to make decisions.
// TODO: If an inlinee is completely optimized away, ideally we should have zero
// for its context size, currently we would misss such context since it doesn't
// have instructions. To fix this, we need to mark all inlinee with entry probe
// but without instructions as having zero size.
class BinarySizeContextTracker {
public:
  // Add instruction with given size to a context
  void addInstructionForContext(const SampleContextFrameVector &Context,
                                uint32_t InstrSize);

  // Get function size with a specific context. When there's no exact match
  // for the given context, try to retrieve the size of that function from
  // closest matching context.
  uint32_t getFuncSizeForContext(const ContextTrieNode *Context);

  // For inlinees that are full optimized away, we can establish zero size using
  // their remaining probes.
  void trackInlineesOptimizedAway(MCPseudoProbeDecoder &ProbeDecoder);

  using ProbeFrameStack = SmallVector<std::pair<StringRef, uint32_t>>;
  void
  trackInlineesOptimizedAway(MCPseudoProbeDecoder &ProbeDecoder,
                             const MCDecodedPseudoProbeInlineTree &ProbeNode,
                             ProbeFrameStack &Context);

  void dump() { RootContext.dumpTree(); }

private:
  // Root node for context trie tree, node that this is a reverse context trie
  // with callee as parent and caller as child. This way we can traverse from
  // root to find the best/longest matching context if an exact match does not
  // exist. It gives us the best possible estimate for function's post-inline,
  // post-optimization byte size.
  ContextTrieNode RootContext;
};

using AddressRange = std::pair<uint64_t, uint64_t>;

// The parsed MMap event
struct MMapEvent {
  int64_t PID = 0;
  uint64_t Address = 0;
  uint64_t Size = 0;
  uint64_t Offset = 0;
  StringRef MemProtectionFlag;
  StringRef BinaryPath;
};

class ProfiledBinary {
  const cl::LibraryOptionsContext &LibraryOptions;
  // The executable binary file.
  object::OwningBinary<object::Binary> OBinary;
  // Absolute path of the executable binary.
  std::string Path;
  // Path of the debug info binary.
  std::string DebugBinaryPath;
  // Path of the pseudo probe binary, either Path or DebugBinaryPath if present.
  StringRef PseudoProbeBinPath;
  // The target triple.
  Triple TheTriple;
  // Path of symbolizer path which should be pointed to binary with debug info.
  StringRef SymbolizerPath;
  // Options used to configure the symbolizer
  symbolize::LLVMSymbolizer::Options SymbolizerOpts;
  // The runtime base address used to canonicalize sampled addresses.
  uint64_t BaseAddress = 0;
  // The preferred base address derived from the first loadable segment.
  uint64_t FirstLoadableAddress = 0;
  // The preferred load address of each executable segment.
  std::vector<uint64_t> PreferredTextSegmentAddresses;
  // The file offset of each executable segment.
  std::vector<uint64_t> TextSegmentOffsets;

  // Mutiple MC component info
  MCTargetOptions MCOptions;
  std::unique_ptr<const MCRegisterInfo> MRI;
  std::unique_ptr<const MCAsmInfo> AsmInfo;
  std::unique_ptr<const MCSubtargetInfo> STI;
  std::unique_ptr<const MCInstrInfo> MII;
  std::unique_ptr<MCContext> Ctx;
  std::unique_ptr<MCObjectFileInfo> MOFI;
  std::unique_ptr<MCDisassembler> DisAsm;
  std::unique_ptr<const MCInstrAnalysis> MIA;
  std::unique_ptr<MCInstPrinter> IPrinter;
  // Executable text sections represented as sorted, non-overlapping preferred
  // virtual address intervals [Start, End). Used to validate function ranges.
  RangesTy TextSections;
  // Address range of .plt, which is not disassembled.
  llvm::AddressRange PLTRange;

  // A map of mapping function name to BinaryFunction info.
  StringMap<BinaryFunction> BinaryFunctions;

  // Lookup BinaryFunctions using the function name's MD5 hash. Needed if the
  // profile is using MD5.
  DenseMap<uint64_t, BinaryFunction *> HashBinaryFunctions;

  // A list of binary functions that have samples.
  SmallPtrSet<const BinaryFunction *, 0> ProfiledFunctions;

  // GUID to symbol start address map
  DenseMap<uint64_t, uint64_t> SymbolStartAddrs;

  // Binary function to GUID mapping that stores the alternative names in symbol
  // table, despite the original name from DWARF info
  std::unordered_multimap<const BinaryFunction *, uint64_t>
      AlternativeFunctionGUIDs;

  // Mapping of profiled binary function to its pseudo probe name
  DenseMap<const BinaryFunction *, StringRef> PseudoProbeNames;

  // These maps are for temporary use of warning diagnosis.
  DenseSet<int64_t> AddrsWithMultipleSymbols;
  DenseSet<std::pair<uint64_t, uint64_t>> AddrsWithInvalidInstruction;

  // Start address to symbol GUID map
  std::unordered_multimap<uint64_t, uint64_t> StartAddrToSymMap;

  // An ordered map of mapping function's start address to function range
  // relevant info. Currently to determine if the offset of ELF/COFF is the
  // start of a real function, we leverage the function range info from DWARF.
  std::map<uint64_t, FuncRange> StartAddrToFuncRangeMap;

  // Address to context location map. Used to expand the context.
  // getCachedFrameLocationStack returns pointers to the mapped values while
  // later queries insert, so the values' addresses must be stable: keep
  // std::unordered_map.
  std::unordered_map<uint64_t, FrameLocationStack> AddressToLocStackMap;

  // Address to instruction size map. Also used for quick Address lookup.
  DenseMap<uint64_t, uint64_t> AddressToInstSizeMap;

  // An array of Addresses of all instructions sorted in increasing order. The
  // sorting is needed to fast advance to the next forward/backward instruction.
  std::vector<uint64_t> CodeAddressVec;
  // A set of call instruction addresses. Used by virtual unwinding.
  DenseSet<uint64_t> CallAddressSet;
  // A set of return instruction addresses. Used by virtual unwinding.
  DenseSet<uint64_t> RetAddressSet;
  // An ordered set of unconditional branch instruction addresses.
  std::set<uint64_t> UncondBranchAddrSet;
  // A set of branch instruction addresses.
  DenseSet<uint64_t> BranchAddressSet;
  // A set of indirect branch instruction addresses.
  DenseSet<uint64_t> IndirectBranchAddressSet;
  // A set of potential tail call instruction addresses. Populated only when
  // missing frame inference and pseudo probes are enabled.
  DenseSet<uint64_t> TailCallAddressSet;
  // A set of branch target addresses (destinations of branches/calls).
  DenseSet<uint64_t> BranchTargetAddressSet;

  // Estimate and track function prolog and epilog ranges.
  PrologEpilogTracker ProEpilogTracker;

  // Track function sizes under different context
  BinarySizeContextTracker FuncSizeTracker;

  // The symbolizer used to get inline context for an instruction.
  std::unique_ptr<symbolize::LLVMSymbolizer> Symbolizer;

  // String table owning function name strings created from the symbolizer.
  StringSet<> NameStrings;

  // MMap events for PT_LOAD segments without 'x' memory protection flag.
  std::map<uint64_t, MMapEvent, std::greater<uint64_t>> NonTextMMapEvents;

  // Deduplicated address ranges mapped for the profiled binary.
  llvm::AddressRanges MMapRanges;

  // Records the file offset, file size and virtual address of program headers.
  struct PhdrInfo {
    uint64_t FileOffset;
    uint64_t FileSz;
    uint64_t VirtualAddr;
  };

  // Program header information for non-text PT_LOAD segments.
  SmallVector<PhdrInfo> NonTextPhdrInfo;

  // A collection of functions to print disassembly for.
  StringSet<> DisassembleFunctionSet;

  // Pseudo probe decoder
  MCPseudoProbeDecoder ProbeDecoder;

  // Function name to probe frame map for top-level outlined functions. Filled
  // by decodePseudoProbe for CS profiles when context-size tracking is on.
  StringMap<MCDecodedPseudoProbeInlineTree *> TopLevelProbeFrameMap;

  // Indirect call probes by (function GUID, probe index), from the decoded
  // functions. Filled by decodePseudoProbe for CS profiles when pre-inliner
  // ICP checks are on.
  DenseSet<std::pair<uint64_t, uint32_t>> IndirectCallProbes;

  bool UseFSDiscriminator = false;

  // Whether we need to symbolize all instructions to get function context size.
  bool TrackFuncContextSize = false;

  // Whether this is a kernel image;
  bool IsKernel = false;

  // Indicate if the base loading address is parsed from the mmap event or uses
  // the preferred address
  bool IsLoadedByMMap = false;
  // Use to avoid redundant warning.
  bool MissingMMapWarned = false;

  bool IsCOFF = false;

  // Whether the binary has a PT_INTERP program header (PIE executables do,
  // true shared libraries don't). Used to distinguish PIE from .so since
  // both are ET_DYN.
  bool HasInterp = false;

  // Build ID used to filter perfscript addresses in [buildid:]addr format.
  // For shared libraries, set to the binary's build ID.
  // For main executables, kept empty (addresses have no buildid prefix).
  std::string FilterBuildID;

  Error setPreferredTextSegmentAddresses(const object::ObjectFile *O);

  // LLVMSymbolizer's symbolize{Code, Data} interfaces requires a section index
  // for each address to be symbolized. This is a helper function to
  // construct a SectionedAddress object with the given address and section
  // index. The section index is set to UndefSection by default.
  static object::SectionedAddress getSectionedAddress(
      uint64_t Address,
      uint64_t SectionIndex = object::SectionedAddress::UndefSection) {
    return object::SectionedAddress{Address, SectionIndex};
  }

  template <class ELFT>
  Error setPreferredTextSegmentAddresses(const object::ELFFile<ELFT> &Obj,
                                         StringRef FileName);
  Error setPreferredTextSegmentAddresses(const object::COFFObjectFile *Obj,
                                         StringRef FileName);

  // Collect preferred virtual address intervals of executable text sections
  // from the executable binary.
  void collectTextSections(const object::ObjectFile *Obj);

  // Return true if [Start, End) is a non-empty address range fully contained
  // in an executable text section.
  bool isValidTextRange(uint64_t Start, uint64_t End) const;

  // Return true if pseudo probe in Obj is usable.
  Expected<bool> checkPseudoProbe(const object::ObjectFile *Obj,
                                  StringRef ObjPath);

  Error decodePseudoProbe(const object::ObjectFile *Obj, bool ProfileIsCS);

  void checkUseFSDiscriminator(
      const object::ObjectFile *Obj,
      std::map<object::SectionRef, SectionSymbolsTy> &AllSymbols);

  // Set up disassembler and related components.
  Error setUpDisassembler(const object::ObjectFile *Obj);
  symbolize::LLVMSymbolizer::Options getSymbolizerOpts() const;

  // Load debug info of subprograms from DWARF section.
  Error loadSymbolsFromDWARF(object::ObjectFile &Obj);

  // Load debug info from DWARF unit.
  Error loadSymbolsFromDWARFUnit(DWARFUnit &CompilationUnit);

  // Create symbol to its start address mapping.
  Error populateSymbolAddressList(const object::ObjectFile *O);

  // Load functions from its symbol table (when DWARF info is missing).
  Error loadSymbolsFromSymtab(const object::ObjectFile *O);

  // A function may be spilt into multiple non-continuous address ranges. We use
  // this to set whether start a function range is the real entry of the
  // function and also set false to the non-function label.
  void setIsFuncEntry(FuncRange *FRange, StringRef RangeSymName);

  // Warn if no entry range exists in the function.
  void warnNoFuncEntry();

  /// Dissassemble the text section and build various address maps.
  Error disassemble(const object::ObjectFile *O);

  /// Helper function to dissassemble the symbol and extract info for unwinding
  Error dissassembleSymbol(std::size_t SI, ArrayRef<uint8_t> Bytes,
                           SectionSymbolsTy &Symbols,
                           const object::SectionRef &Section);
  /// Symbolize a given instruction pointer and return a full call context.
  Expected<FrameLocationStack> symbolize(const InstructionPointer &IP,
                                         bool UseCanonicalFnName = false,
                                         bool UseProbeDiscriminator = false);

public:
  ProfiledBinary(const cl::LibraryOptionsContext &LibraryOptions,
                 const StringRef ExeBinPath, const StringRef DebugBinPath);
  ~ProfiledBinary();

  /// Decode the interesting parts of the binary and build internal data
  /// structures. On high level, the parts of interest are:
  ///   1. Text sections, including the main code section and the PLT
  ///   entries that will be used to handle cross-module call transitions.
  ///   2. The .debug_line section, used by Dwarf-based profile generation.
  ///   3. Pseudo probe related sections, used by probe-based profile
  ///   generation.
  Error load(StringRef TripleStr = "");

  /// Symbolize a data address and return the DIGlobal info.
  Expected<DIGlobal> symbolizeData(uint64_t Address);

  /// Symbolize an address and return the symbol name. The returned StringRef is
  /// owned by this ProfiledBinary object.
  Expected<StringRef> symbolizeDataAddress(uint64_t Address);

  Error decodePseudoProbe(bool ProfileIsCS);

  const cl::LibraryOptionsContext &getLibraryOptions() const {
    return LibraryOptions;
  }
  StringRef getPath() const { return Path; }
  StringRef getName() const { return llvm::sys::path::filename(Path); }
  const Triple &getTriple() const { return TheTriple; }
  const object::Binary &getBinary() const { return *OBinary.getBinary(); }
  uint64_t getBaseAddress() const { return BaseAddress; }
  void setBaseAddress(uint64_t Address) { BaseAddress = Address; }

  bool isCOFF() const { return IsCOFF; }

  // Return the build ID used for filtering perfscript addresses.
  StringRef getFilterBuildID() const { return FilterBuildID; }

  // Translate a runtime address to its preferred virtual address.
  uint64_t canonicalizeVirtualAddress(uint64_t Address) {
    return Address - BaseAddress + getPreferredBaseAddress();
  }
  // Return the preferred base used to canonicalize sampled addresses.
  uint64_t getPreferredBaseAddress() const {
    if (IsCOFF)
      return PreferredTextSegmentAddresses[0];
    return PreferredTextSegmentAddresses[0] - TextSegmentOffsets[0];
  }
  // Return the preferred base address derived from the first loadable segment.
  uint64_t getFirstLoadableAddress() const { return FirstLoadableAddress; }
  // Return the file offset for the first executable segment.
  uint64_t getTextSegmentOffset() const { return TextSegmentOffsets[0]; }
  const std::vector<uint64_t> &getPreferredTextSegmentAddresses() const {
    return PreferredTextSegmentAddresses;
  }
  const std::vector<uint64_t> &getTextSegmentOffsets() const {
    return TextSegmentOffsets;
  }

  uint64_t getInstSize(uint64_t Address) const {
    auto I = AddressToInstSizeMap.find(Address);
    if (I == AddressToInstSizeMap.end())
      return 0;
    return I->second;
  }

  bool addressIsCode(uint64_t Address) const {
    return AddressToInstSizeMap.find(Address) != AddressToInstSizeMap.end();
  }

  bool addressInPLT(uint64_t Address) const {
    return PLTRange.contains(Address);
  }

  bool addressIsCall(uint64_t Address) const {
    return CallAddressSet.count(Address);
  }
  bool addressIsReturn(uint64_t Address) const {
    return RetAddressSet.count(Address);
  }
  bool addressInPrologEpilog(uint64_t Address) const {
    return ProEpilogTracker.PrologEpilogSet.count(Address);
  }

  bool addressIsBranchTarget(uint64_t Address) const {
    return BranchTargetAddressSet.count(Address);
  }
  bool addressIsIndirectBranch(uint64_t Address) const {
    return IndirectBranchAddressSet.count(Address);
  }
  bool addressIsTailCall(uint64_t Address) const {
    return TailCallAddressSet.count(Address);
  }
  bool addressIsTransfer(uint64_t Address) {
    return BranchAddressSet.count(Address) || RetAddressSet.count(Address) ||
           CallAddressSet.count(Address);
  }

  bool rangeCrossUncondBranch(uint64_t Start, uint64_t End) {
    if (Start >= End)
      return false;
    auto R = UncondBranchAddrSet.lower_bound(Start);
    return R != UncondBranchAddrSet.end() && *R < End;
  }

  uint64_t getAddressforIndex(uint64_t Index) const {
    return CodeAddressVec[Index];
  }

  size_t getCodeAddrVecSize() const { return CodeAddressVec.size(); }

  bool usePseudoProbes() const { return !PseudoProbeBinPath.empty(); }
  bool useFSDiscriminator() const { return UseFSDiscriminator; }
  bool isKernel() const { return IsKernel; }

  static bool isKernelImageName(StringRef BinaryName) {
    return BinaryName == "[kernel.kallsyms]" ||
           BinaryName == "[kernel.kallsyms]_stext" ||
           BinaryName == "[kernel.kallsyms]_text";
  }

  // Get the index in CodeAddressVec for the address
  // As we might get an address which is not the code
  // here it would round to the next valid code address by
  // using lower bound operation
  uint32_t getIndexForAddr(uint64_t Address) const {
    auto Low = llvm::lower_bound(CodeAddressVec, Address);
    return Low - CodeAddressVec.begin();
  }

  uint64_t getCallAddrFromFrameAddr(uint64_t FrameAddr) const {
    if (FrameAddr == ExternalAddr)
      return ExternalAddr;
    auto I = getIndexForAddr(FrameAddr);
    FrameAddr = I ? getAddressforIndex(I - 1) : 0;
    if (FrameAddr && addressIsCall(FrameAddr))
      return FrameAddr;
    return 0;
  }

  FuncRange *findFuncRangeForStartAddr(uint64_t Address) {
    auto I = StartAddrToFuncRangeMap.find(Address);
    if (I == StartAddrToFuncRangeMap.end())
      return nullptr;
    return &I->second;
  }

  // Binary search the function range which includes the input address.
  FuncRange *findFuncRange(uint64_t Address) {
    auto I = StartAddrToFuncRangeMap.upper_bound(Address);
    if (I == StartAddrToFuncRangeMap.begin())
      return nullptr;
    I--;

    if (Address >= I->second.EndAddress)
      return nullptr;

    return &I->second;
  }

  // Get all ranges of one function.
  RangesTy getRanges(uint64_t Address) {
    auto *FRange = findFuncRange(Address);
    // Ignore the range which falls into plt section or system lib.
    if (!FRange)
      return RangesTy();

    return FRange->Func->Ranges;
  }

  const StringMap<BinaryFunction> &getAllBinaryFunctions() {
    return BinaryFunctions;
  }

  SmallPtrSetImpl<const BinaryFunction *> &getProfiledFunctions() {
    return ProfiledFunctions;
  }

  void setProfiledFunctions(SmallPtrSetImpl<const BinaryFunction *> &Funcs) {
    ProfiledFunctions.clear();
    ProfiledFunctions.insert_range(Funcs);
  }

  BinaryFunction *getBinaryFunction(FunctionId FName) {
    if (FName.isStringRef()) {
      auto I = BinaryFunctions.find(FName.stringRef());
      if (I == BinaryFunctions.end())
        return nullptr;
      return &I->second;
    }
    auto I = HashBinaryFunctions.find(FName.getHashCode());
    if (I == HashBinaryFunctions.end())
      return nullptr;
    return I->second;
  }

  uint32_t getFuncSizeForContext(const ContextTrieNode *ContextNode) {
    return FuncSizeTracker.getFuncSizeForContext(ContextNode);
  }

  // Load the symbols from debug table and populate into symbol list.
  void populateSymbolListFromDWARF(ProfileSymbolList &SymbolList);

  Expected<FrameLocationStack>
  getFrameLocationStack(uint64_t Address, bool UseProbeDiscriminator = false) {
    InstructionPointer IP(this, Address);
    return symbolize(IP, SymbolizerOpts.UseSymbolTable, UseProbeDiscriminator);
  }

  Expected<const FrameLocationStack *>
  getCachedFrameLocationStack(uint64_t Address,
                              bool UseProbeDiscriminator = false) {
    auto It = AddressToLocStackMap.find(Address);
    if (It != AddressToLocStackMap.end())
      return &It->second;
    auto StackOrErr = getFrameLocationStack(Address, UseProbeDiscriminator);
    if (!StackOrErr)
      return StackOrErr.takeError();
    auto [InsertedIt, _] =
        AddressToLocStackMap.emplace(Address, std::move(*StackOrErr));
    return &InsertedIt->second;
  }

  Expected<std::optional<SampleContextFrame>>
  getInlineLeafFrameLoc(uint64_t Address) {
    auto StackOrErr = getCachedFrameLocationStack(Address);
    if (!StackOrErr)
      return StackOrErr.takeError();
    const FrameLocationStack &Stack = **StackOrErr;
    if (!Stack.HasValidLeafLoc)
      return std::nullopt;
    assert(!Stack.Frames.empty() &&
           "Valid leaf location requires non-empty frame stack");
    return Stack.Frames.back();
  }

  void flushSymbolizer() { Symbolizer.reset(); }

  // Compare two addresses' inline context
  Expected<bool> inlineContextEqual(uint64_t Add1, uint64_t Add2);

  // Get the full context of the current stack with inline context filled in.
  // It will search the disassembling info stored in AddressToLocStackMap. This
  // is used as the key of function sample map
  Expected<SampleContextFrameVector>
  getExpandedContext(const SmallVectorImpl<uint64_t> &Stack,
                     bool &WasLeafInlined);
  // Go through instructions among the given range and record its size for the
  // inline context.
  Error computeInlinedContextSizeForRange(uint64_t StartAddress,
                                          uint64_t EndAddress);

  Error computeInlinedContextSizeForFunc(const BinaryFunction *Func);

  void loadSymbolsFromPseudoProbe();

  StringRef findPseudoProbeName(const BinaryFunction *Func);

  const MCDecodedPseudoProbe *getCallProbeForAddr(uint64_t Address) const {
    return ProbeDecoder.getCallProbeForAddr(Address);
  }

  void getInlineContextForProbe(const MCDecodedPseudoProbe *Probe,
                                SampleContextFrameVector &InlineContextStack,
                                bool IncludeLeaf = false) const {
    SmallVector<MCPseudoProbeFrameLocation, 16> ProbeInlineContext;
    ProbeDecoder.getInlineContextForProbe(Probe, ProbeInlineContext,
                                          IncludeLeaf);
    for (uint32_t I = 0; I < ProbeInlineContext.size(); I++) {
      auto &Callsite = ProbeInlineContext[I];
      // Clear the current context for an unknown probe.
      if (Callsite.second == 0 && I != ProbeInlineContext.size() - 1) {
        InlineContextStack.clear();
        continue;
      }
      InlineContextStack.emplace_back(FunctionId(Callsite.first),
                                      LineLocation(Callsite.second, 0));
    }
  }
  const AddressProbesMap &getAddress2ProbesMap() const {
    return ProbeDecoder.getAddress2ProbesMap();
  }
  const MCPseudoProbeFuncDesc *getFuncDescForGUID(uint64_t GUID) {
    return ProbeDecoder.getFuncDescForGUID(GUID);
  }

  // Returns whether a decoded copy of function \p GUID has an indirect call
  // probe with index \p Index. The probe itself need not have samples.
  bool isIndirectCallProbe(uint64_t GUID, uint32_t Index) const {
    return IndirectCallProbes.contains({GUID, Index});
  }

  const MCPseudoProbeFuncDesc *
  getInlinerDescForProbe(const MCDecodedPseudoProbe *Probe) {
    return ProbeDecoder.getInlinerDescForProbe(Probe);
  }

  bool isNonOverlappingAddressInterval(std::pair<uint64_t, uint64_t> LHS,
                                       std::pair<uint64_t, uint64_t> RHS) {
    if (LHS.second <= RHS.first || RHS.second <= LHS.first)
      return true;
    return false;
  }

  Error addMMapNonTextEvent(MMapEvent Event) {
    // Given the mmap events of the profiled binary, the virtual address
    // intervals of mmaps most often doesn't overlap with each other. The
    // implementation validates so, and runtime data address is mapped to
    // a mmap event using look-up. With this implementation, data addresses
    // from dynamic shared libraries (not the profiled binary) are not mapped or
    // symbolized. To map runtime address to binary address in case of
    // overlapping mmap events, the implementation could store all the mmap
    // events in a vector and in the order they are added and reverse iterate
    // the vector to find the mmap events. We opt'ed for the non-overlapping
    // implementation for simplicity.
    for (const auto &ExistingMMap : NonTextMMapEvents) {
      if (isNonOverlappingAddressInterval(
              {ExistingMMap.second.Address,
               ExistingMMap.second.Address + ExistingMMap.second.Size},
              {Event.Address, Event.Address + Event.Size})) {
        continue;
      }
      return createStringError(
          inconvertibleErrorCode(),
          "Non-text mmap event overlaps with existing event at address: %lx",
          Event.Address);
    }
    NonTextMMapEvents[Event.Address] = Event;
    return Error::success();
  }

  // Record a half-open MMAP range while coalescing duplicate and overlapping
  // events.
  void addMMapRange(uint64_t Address, uint64_t Size) {
    uint64_t End = Address + Size;
    // Ignore malformed events whose range cannot be represented.
    if (End < Address)
      return;
    MMapRanges.insert(llvm::AddressRange(Address, End));
  }

  // Check if a given virtual address is covered by any of the mmap ranges for
  // the profiled binary.
  bool isVaddrMMapped(uint64_t VAddr) const {
    return MMapRanges.contains(VAddr);
  }

  // Given a non-text runtime address, canonicalize it to the virtual address in
  // the binary.
  // TODO: Consider unifying the canonicalization of text and non-text addresses
  // in the ProfiledBinary class.
  uint64_t CanonicalizeNonTextAddress(uint64_t Address);

  bool getTrackFuncContextSize() { return TrackFuncContextSize; }

  bool getIsLoadedByMMap() { return IsLoadedByMMap; }

  void setIsLoadedByMMap(bool Value) { IsLoadedByMMap = Value; }

  bool getMissingMMapWarned() { return MissingMMapWarned; }

  void setMissingMMapWarned(bool Value) { MissingMMapWarned = Value; }
};

} // end namespace sampleprof
} // end namespace llvm

#endif
