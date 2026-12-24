//===-- ProfiledBinary.cpp - Binary decoder ---------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ProfiledBinary.h"
#include "ErrorHandling.h"
#include "MissingFrameInferrer.h"
#include "Options.h"
#include "ProfileGenerator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/BinaryFormat/Magic.h"
#include "llvm/DebugInfo/PDB/IPDBSession.h"
#include "llvm/DebugInfo/PDB/PDB.h"
#include "llvm/DebugInfo/PDB/PDBSymbolFunc.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Object/COFF.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Format.h"
#include "llvm/TargetParser/Triple.h"
#include <algorithm>
#include <optional>
#include <utility>

#define DEBUG_TYPE "load-binary"

namespace llvm {

using namespace object;

cl::opt<bool> ShowDisassemblyOnly("show-disassembly-only",
                                  cl::desc("Print disassembled code."),
                                  cl::cat(ProfGenCategory));

cl::opt<bool> ShowSourceLocations("show-source-locations",
                                  cl::desc("Print source locations."),
                                  cl::cat(ProfGenCategory));

cl::opt<bool> LoadFunctionFromSymbol(
    "load-function-from-symbol", cl::init(true),
    cl::desc("Gather additional binary function info from symbols (e.g. "
             "symtab) in case dwarf info is incomplete."),
    cl::cat(ProfGenCategory));

static cl::opt<bool>
    ShowCanonicalFnName("show-canonical-fname",
                        cl::desc("Print canonical function name."),
                        cl::cat(ProfGenCategory));

static cl::opt<bool> ShowPseudoProbe(
    "show-pseudo-probe",
    cl::desc("Print pseudo probe section and disassembled info."),
    cl::cat(ProfGenCategory));

static cl::opt<bool> UseDwarfCorrelation(
    "use-dwarf-correlation",
    cl::desc("Use dwarf for profile correlation even when binary contains "
             "pseudo probe."),
    cl::cat(ProfGenCategory));

static cl::opt<std::string>
    DWPPath("dwp", cl::init(""),
            cl::desc("Path of .dwp file. When not specified, it will be "
                     "<binary>.dwp in the same directory as the main binary."),
            cl::cat(ProfGenCategory));

static cl::list<std::string> DisassembleFunctions(
    "disassemble-functions", cl::CommaSeparated,
    cl::desc("List of functions to print disassembly for. Accept mangled "
             "names only. Only work with show-disassembly-only"),
    cl::cat(ProfGenCategory));

static cl::opt<bool>
    KernelBinary("kernel",
                 cl::desc("Generate the profile for Linux kernel binary."),
                 cl::cat(ProfGenCategory));

static cl::opt<bool>
    WarnNotSymbolized("warn-not-symbolized", cl::init(false),
                      cl::desc("Generate warnings for unsymbolized addresses"),
                      cl::cat(ProfGenCategory));

namespace sampleprof {

// Internal suffixes which are not reflected in the source code.
static constexpr StringRef CanonicalSuffixes[] = {
    // Internal suffixes from CoroSplit pass
    ".cleanup", ".destroy", ".resume",
    // Internal suffixes from Bolt
    ".cold", ".warm",
    // Compiler/LTO internal
    ".llvm.", ".part.", ".isra.", ".constprop.", ".lto_priv."};
static const StringRef CoroSuffixes[] = {".cleanup", ".destroy", ".resume"};

static const Target *getTarget(const ObjectFile *Obj, Triple &ObjectTriple) {
  std::string Error;
  std::string ArchName;
  const Target *TheTarget =
      TargetRegistry::lookupTarget(ArchName, ObjectTriple, Error);
  if (!TheTarget)
    exitWithError(Error, Obj->getFileName());
  return TheTarget;
}

void BinarySizeContextTracker::addInstructionForContext(
    const SampleContextFrameVector &Context, uint32_t InstrSize) {
  ContextTrieNode *CurNode = &RootContext;
  bool IsLeaf = true;
  for (const auto &Callsite : reverse(Context)) {
    FunctionId CallerName = Callsite.Func;
    LineLocation CallsiteLoc = IsLeaf ? LineLocation(0, 0) : Callsite.Location;
    CurNode = CurNode->getOrCreateChildContext(CallsiteLoc, CallerName);
    IsLeaf = false;
  }

  CurNode->addFunctionSize(InstrSize);
}

uint32_t
BinarySizeContextTracker::getFuncSizeForContext(const ContextTrieNode *Node) {
  ContextTrieNode *CurrNode = &RootContext;
  ContextTrieNode *PrevNode = nullptr;

  std::optional<uint32_t> Size;

  // Start from top-level context-less function, traverse down the reverse
  // context trie to find the best/longest match for given context, then
  // retrieve the size.
  LineLocation CallSiteLoc(0, 0);
  while (CurrNode && Node->getParentContext() != nullptr) {
    PrevNode = CurrNode;
    CurrNode = CurrNode->getChildContext(CallSiteLoc, Node->getFuncName());
    if (CurrNode && CurrNode->getFunctionSize())
      Size = *CurrNode->getFunctionSize();
    CallSiteLoc = Node->getCallSiteLoc();
    Node = Node->getParentContext();
  }

  // If we traversed all nodes along the path of the context and haven't
  // found a size yet, pivot to look for size from sibling nodes, i.e size
  // of inlinee under different context.
  if (!Size) {
    if (!CurrNode)
      CurrNode = PrevNode;
    while (!Size && CurrNode && !CurrNode->getAllChildContext().empty()) {
      CurrNode = &CurrNode->getAllChildContext().begin()->second;
      if (CurrNode->getFunctionSize())
        Size = *CurrNode->getFunctionSize();
    }
  }

  assert(Size && "We should at least find one context size.");
  return *Size;
}

void BinarySizeContextTracker::trackInlineesOptimizedAway(
    MCPseudoProbeDecoder &ProbeDecoder) {
  ProbeFrameStack ProbeContext;
  for (const auto &Child : ProbeDecoder.getDummyInlineRoot().getChildren())
    trackInlineesOptimizedAway(ProbeDecoder, Child, ProbeContext);
}

void BinarySizeContextTracker::trackInlineesOptimizedAway(
    MCPseudoProbeDecoder &ProbeDecoder,
    const MCDecodedPseudoProbeInlineTree &ProbeNode,
    ProbeFrameStack &ProbeContext) {
  StringRef FuncName =
      ProbeDecoder.getFuncDescForGUID(ProbeNode.Guid)->FuncName;
  ProbeContext.emplace_back(FuncName, 0);

  // This ProbeContext has a probe, so it has code before inlining and
  // optimization. Make sure we mark its size as known.
  if (!ProbeNode.getProbes().empty()) {
    ContextTrieNode *SizeContext = &RootContext;
    for (auto &ProbeFrame : reverse(ProbeContext)) {
      StringRef CallerName = ProbeFrame.first;
      LineLocation CallsiteLoc(ProbeFrame.second, 0);
      SizeContext = SizeContext->getOrCreateChildContext(
          CallsiteLoc, FunctionId(CallerName));
    }
    // Add 0 size to make known.
    SizeContext->addFunctionSize(0);
  }

  // DFS down the probe inline tree
  for (const auto &ChildNode : ProbeNode.getChildren()) {
    InlineSite Location = ChildNode.getInlineSite();
    ProbeContext.back().second = std::get<1>(Location);
    trackInlineesOptimizedAway(ProbeDecoder, ChildNode, ProbeContext);
  }

  ProbeContext.pop_back();
}

ProfiledBinary::ProfiledBinary(const cl::LibraryOptionsContext &LibraryOptions,
                               const StringRef ExeBinPath,
                               const StringRef DebugBinPath,
                               bool EnableRangeEndAnalysis)
    : LibraryOptions(LibraryOptions), Path(ExeBinPath),
      DebugBinaryPath(DebugBinPath), SymbolizerOpts(getSymbolizerOpts()),
      ProEpilogTracker(this),
      Symbolizer(std::make_unique<symbolize::LLVMSymbolizer>(SymbolizerOpts)),
      EnableRangeEndAnalysis(EnableRangeEndAnalysis),
      TrackFuncContextSize(EnableCSPreInliner && UseContextCostForPreInliner) {
  // Point to executable binary if debug info binary is not specified.
  SymbolizerPath = DebugBinPath.empty() ? ExeBinPath : DebugBinPath;
  if (InferMissingFrames)
    MissingContextInferrer = std::make_unique<MissingFrameInferrer>(this);
}

ProfiledBinary::~ProfiledBinary() = default;

void ProfiledBinary::warnNoFuncEntry() {
  uint64_t NoFuncEntryNum = 0;
  for (auto &F : BinaryFunctions) {
    if (F.second.Ranges.empty())
      continue;
    bool hasFuncEntry = false;
    for (auto &R : F.second.Ranges) {
      if (FuncRange *FR = findFuncRangeForStartAddr(R.first)) {
        if (FR->IsFuncEntry) {
          hasFuncEntry = true;
          break;
        }
      }
    }

    if (!hasFuncEntry) {
      NoFuncEntryNum++;
      if (ShowDetailedWarning)
        WithColor::warning()
            << "Failed to determine function entry for " << F.first()
            << " due to inconsistent name from symbol table and dwarf info.\n";
    }
  }
  emitWarningSummary(NoFuncEntryNum, BinaryFunctions.size(),
                     "of functions failed to determine function entry due to "
                     "inconsistent name from symbol table and dwarf info.");
}

void ProfiledBinary::load(StringRef TripleStr) {
  // Attempt to open the binary.
  OBinary = unwrapOrError(createBinary(Path), Path);
  Binary &ExeBinary = *OBinary.getBinary();

  IsCOFF = isa<COFFObjectFile>(&ExeBinary);
  if (!isa<ELFObjectFileBase>(&ExeBinary) && !IsCOFF)
    exitWithError("not a valid ELF/COFF image", Path);

  auto *Obj = cast<ObjectFile>(&ExeBinary);
  if (!TripleStr.empty())
    TheTriple = Triple(TripleStr);
  else
    TheTriple = Obj->makeTriple();

  LLVM_DEBUG(dbgs() << "Loading " << Path << "\n");

  // Mark the binary as a kernel image;
  IsKernel = KernelBinary;

  // Find the preferred load address for text sections.
  setPreferredTextSegmentAddresses(Obj);

  // For shared libraries, read build ID to filter perfscript addresses
  // in [buildid:]addr format. Main executables (including PIE) use empty
  // FilterBuildID since their addresses have no buildid prefix.
  // Both PIE executables and shared libraries are ET_DYN, but only PIE
  // executables have a PT_INTERP program header.
  file_magic Magic;
  if (auto EC = identify_magic(Path, Magic);
      !EC && Magic == file_magic::elf_shared_object && !HasInterp) {
    auto BID = object::getBuildID(Obj);
    if (!BID.empty())
      FilterBuildID = llvm::toHex(BID, /*LowerCase=*/true);
  }

  // Load debug info of subprograms from DWARF section.
  // If path of debug info binary is specified, use the debug info from it,
  // otherwise use the debug info from the executable binary.
  OwningBinary<Binary> DebugBinary;
  ObjectFile *PseudoProbeObj = nullptr;
  if (!DebugBinaryPath.empty()) {
    DebugBinary = unwrapOrError(createBinary(DebugBinaryPath), DebugBinaryPath);
    ObjectFile *DebugObj = cast<ObjectFile>(DebugBinary.getBinary());
    loadSymbolsFromDWARF(*DebugObj);
    if (checkPseudoProbe(DebugObj, DebugBinaryPath))
      PseudoProbeObj = DebugObj;
  } else {
    loadSymbolsFromDWARF(*Obj);
  }

  // Prefer loading pseudo probe from binary.
  if (checkPseudoProbe(Obj, Path))
    PseudoProbeObj = Obj;

  DisassembleFunctionSet.insert_range(DisassembleFunctions);

  if (usePseudoProbes())
    populateSymbolAddressList(Obj);

  if (ShowDisassemblyOnly && PseudoProbeObj)
    decodePseudoProbe(PseudoProbeObj);

  if (LoadFunctionFromSymbol && usePseudoProbes())
    loadSymbolsFromSymtab(Obj);

  // Disassemble the text sections.
  disassemble(Obj);

  // Use function start and return address to infer prolog and epilog
  ProEpilogTracker.inferPrologAddresses(StartAddrToFuncRangeMap);
  ProEpilogTracker.inferEpilogAddresses(RetAddressSet);

  warnNoFuncEntry();

  // TODO: decode other sections.
}

bool ProfiledBinary::inlineContextEqual(uint64_t Address1, uint64_t Address2) {
  const SampleContextFrameVector &Context1 =
      getCachedFrameLocationStack(Address1).Frames;
  const SampleContextFrameVector &Context2 =
      getCachedFrameLocationStack(Address2).Frames;
  if (Context1.size() != Context2.size())
    return false;
  if (Context1.empty())
    return false;
  // Ignore the location within the leaf frame since it is not part of the
  // calling context, but still require matching leaf function names.
  if (Context1.back().Func != Context2.back().Func)
    return false;
  return std::equal(Context1.begin(), Context1.begin() + Context1.size() - 1,
                    Context2.begin(), Context2.begin() + Context2.size() - 1);
}

SampleContextFrameVector
ProfiledBinary::getExpandedContext(const SmallVectorImpl<uint64_t> &Stack,
                                   bool &WasLeafInlined) {
  SampleContextFrameVector ContextVec;
  if (Stack.empty())
    return ContextVec;
  // Process from frame root to leaf
  for (size_t I = 0, E = Stack.size(); I != E; ++I) {
    const FrameLocationStack &ExpandedContext =
        getCachedFrameLocationStack(Stack[I]);
    // An instruction without a valid debug line will be ignored by sample
    // processing
    if (ExpandedContext.Frames.empty())
      return SampleContextFrameVector();
    // Truncate the caller prefix at an invalid non-leaf callsite location.
    if (I + 1 < E && !ExpandedContext.HasValidLeafLoc) {
      ContextVec.clear();
      continue;
    }
    // Set WasLeafInlined to the size of inlined frame count for the last
    // address which is leaf
    WasLeafInlined = (ExpandedContext.Frames.size() > 1);
    ContextVec.append(ExpandedContext.Frames);
  }

  // Replace with decoded base discriminator
  for (auto &Frame : ContextVec) {
    Frame.Location.Discriminator = ProfileGeneratorBase::getBaseDiscriminator(
        Frame.Location.Discriminator, UseFSDiscriminator);
  }

  assert(ContextVec.size() && "Context length should be at least 1");

  // Compress the context string except for the leaf frame
  auto LeafFrame = ContextVec.back();
  LeafFrame.Location = LineLocation(0, 0);
  ContextVec.pop_back();
  CSProfileGenerator::compressRecursionContext(ContextVec);
  CSProfileGenerator::trimContext(ContextVec);
  ContextVec.push_back(LeafFrame);
  return ContextVec;
}

template <class ELFT>
void ProfiledBinary::setPreferredTextSegmentAddresses(const ELFFile<ELFT> &Obj,
                                                      StringRef FileName) {
  const auto &PhdrRange = unwrapOrError(Obj.program_headers(), FileName);
  bool SeenFirstLoadableSegment = false;
  for (const typename ELFT::Phdr &Phdr : PhdrRange) {
    if (Phdr.p_type == ELF::PT_INTERP)
      HasInterp = true;
    if (Phdr.p_type == ELF::PT_LOAD) {
      if (!SeenFirstLoadableSegment) {
        // Derive the preferred address corresponding to file offset zero
        // without assuming a page size.
        FirstLoadableAddress = Phdr.p_vaddr - Phdr.p_offset;
        SeenFirstLoadableSegment = true;
      }
      if (Phdr.p_flags & ELF::PF_X) {
        PreferredTextSegmentAddresses.push_back(Phdr.p_vaddr);
        TextSegmentOffsets.push_back(Phdr.p_offset);
      } else {
        PhdrInfo Info;
        Info.FileOffset = Phdr.p_offset;
        Info.FileSz = Phdr.p_filesz;
        Info.VirtualAddr = Phdr.p_vaddr;
        NonTextPhdrInfo.push_back(Info);
      }
    }
  }

  if (PreferredTextSegmentAddresses.empty())
    exitWithError("no executable segment found", FileName);
}

uint64_t ProfiledBinary::CanonicalizeNonTextAddress(uint64_t Address) {
  uint64_t FileOffset = 0;
  auto MMapIter = NonTextMMapEvents.lower_bound(Address);
  if (MMapIter == NonTextMMapEvents.end())
    return Address; // No non-text mmap event found, return the address as is.

  const auto &MMapEvent = MMapIter->second;

  // If the address is within the non-text mmap event, calculate its file
  // offset in the binary.
  if (MMapEvent.Address <= Address &&
      Address < MMapEvent.Address + MMapEvent.Size)
    FileOffset = Address - MMapEvent.Address + MMapEvent.Offset;

  // If the address is not within the non-text mmap event, return the address
  // as is.
  if (FileOffset == 0)
    return Address;

  for (const auto &PhdrInfo : NonTextPhdrInfo) {
    // Find the program section that contains the file offset and map the
    // file offset to the virtual address.
    if (PhdrInfo.FileOffset <= FileOffset &&
        FileOffset < PhdrInfo.FileOffset + PhdrInfo.FileSz)
      return PhdrInfo.VirtualAddr + (FileOffset - PhdrInfo.FileOffset);
  }

  return Address;
}

void ProfiledBinary::setPreferredTextSegmentAddresses(const COFFObjectFile *Obj,
                                                      StringRef FileName) {
  uint64_t ImageBase = Obj->getImageBase();
  if (!ImageBase)
    exitWithError("Not a COFF image", FileName);

  PreferredTextSegmentAddresses.push_back(ImageBase);
  FirstLoadableAddress = ImageBase;

  for (SectionRef Section : Obj->sections()) {
    const coff_section *Sec = Obj->getCOFFSection(Section);
    if (Sec->Characteristics & COFF::IMAGE_SCN_CNT_CODE)
      TextSegmentOffsets.push_back(Sec->VirtualAddress);
  }
}

void ProfiledBinary::setPreferredTextSegmentAddresses(const ObjectFile *Obj) {
  if (const auto *ELFObj = dyn_cast<ELF32LEObjectFile>(Obj))
    setPreferredTextSegmentAddresses(ELFObj->getELFFile(), Obj->getFileName());
  else if (const auto *ELFObj = dyn_cast<ELF32BEObjectFile>(Obj))
    setPreferredTextSegmentAddresses(ELFObj->getELFFile(), Obj->getFileName());
  else if (const auto *ELFObj = dyn_cast<ELF64LEObjectFile>(Obj))
    setPreferredTextSegmentAddresses(ELFObj->getELFFile(), Obj->getFileName());
  else if (const auto *ELFObj = dyn_cast<ELF64BEObjectFile>(Obj))
    setPreferredTextSegmentAddresses(ELFObj->getELFFile(), Obj->getFileName());
  else if (const auto *COFFObj = dyn_cast<COFFObjectFile>(Obj))
    setPreferredTextSegmentAddresses(COFFObj, Obj->getFileName());
  else
    llvm_unreachable("invalid object format");
}

bool ProfiledBinary::checkPseudoProbe(const ObjectFile *Obj,
                                      StringRef ObjPath) {
  if (UseDwarfCorrelation)
    return false;

  bool HasProbeDescSection = false;
  bool HasPseudoProbeSection = false;

  StringRef FileName = Obj->getFileName();
  for (section_iterator SI = Obj->section_begin(), SE = Obj->section_end();
       SI != SE; ++SI) {
    const SectionRef &Section = *SI;
    StringRef SectionName = unwrapOrError(Section.getName(), FileName);
    if (SectionName == ".pseudo_probe_desc") {
      HasProbeDescSection = true;
    } else if (SectionName == ".pseudo_probe") {
      HasPseudoProbeSection = true;
    }
  }

  if (HasProbeDescSection && HasPseudoProbeSection) {
    PseudoProbeBinPath = ObjPath;
    return true;
  }

  return false;
}

void ProfiledBinary::decodePseudoProbe(const ObjectFile *Obj) {
  if (!usePseudoProbes())
    return;

  LLVM_DEBUG(dbgs() << "Decoding pseudo probe in " << Obj->getFileName()
                    << "\n");

  MCPseudoProbeDecoder::Uint64Set GuidFilter;
  MCPseudoProbeDecoder::Uint64Map FuncStartAddresses;
  if (ShowDisassemblyOnly) {
    if (DisassembleFunctionSet.empty()) {
      FuncStartAddresses = SymbolStartAddrs;
    } else {
      for (auto &F : DisassembleFunctionSet) {
        auto GUID = Function::getGUIDAssumingExternalLinkage(F.first());
        if (auto StartAddr = SymbolStartAddrs.lookup(GUID)) {
          FuncStartAddresses[GUID] = StartAddr;
          if (FuncRange *Range = findFuncRangeForStartAddr(StartAddr))
            GuidFilter.insert(
                Function::getGUIDAssumingExternalLinkage(Range->getFuncName()));
          else
            GuidFilter.insert(GUID);
        }
      }
    }
  } else {
    for (auto *F : ProfiledFunctions) {
      GuidFilter.insert(Function::getGUIDAssumingExternalLinkage(F->FuncName));
      // DWARF name might be broken when a DWARF32 .debug_str.dwo section
      // execeeds 4GB. We expect symbol table to contain the correct function
      // names which matches the pseudo probe. Adding back all the GUIDs if
      // possible.
      auto AltGUIDs = AlternativeFunctionGUIDs.equal_range(F);
      for (const auto &[_, Func] : make_range(AltGUIDs))
        GuidFilter.insert(Func);
      for (auto &Range : F->Ranges) {
        auto GUIDs = StartAddrToSymMap.equal_range(Range.first);
        for (const auto &[StartAddr, Func] : make_range(GUIDs))
          FuncStartAddresses[Func] = StartAddr;
      }
    }
  }

  StringRef FileName = Obj->getFileName();
  for (section_iterator SI = Obj->section_begin(), SE = Obj->section_end();
       SI != SE; ++SI) {
    const SectionRef &Section = *SI;
    StringRef SectionName = unwrapOrError(Section.getName(), FileName);

    if (SectionName == ".pseudo_probe_desc") {
      StringRef Contents = unwrapOrError(Section.getContents(), FileName);
      if (!ProbeDecoder.buildGUID2FuncDescMap(
              reinterpret_cast<const uint8_t *>(Contents.data()),
              Contents.size(), /*IsMMapped=*/false, ShowDetailedWarning))
        exitWithError(
            "Pseudo Probe decoder fail in .pseudo_probe_desc section");
    } else if (SectionName == ".pseudo_probe") {
      StringRef Contents = unwrapOrError(Section.getContents(), FileName);
      if (!ProbeDecoder.buildAddress2ProbeMap(
              reinterpret_cast<const uint8_t *>(Contents.data()),
              Contents.size(), GuidFilter, FuncStartAddresses))
        exitWithError("Pseudo Probe decoder fail in .pseudo_probe section");
    }
  }

  // Selected functions have all their probes decoded, including call probes
  // with no samples. Limit ICP classification to this existing decoded data.
  if (EnableCSPreInliner && CSPreinlHonorICPLimits)
    for (const MCDecodedPseudoProbe &Probe :
         ProbeDecoder.getAddress2ProbesMap())
      if (Probe.isIndirectCall())
        IndirectCallProbes.insert({Probe.getGuid(), Probe.getIndex()});

  // Build TopLevelProbeFrameMap to track size for optimized inlinees when probe
  // is available
  if (TrackFuncContextSize) {
    for (auto &Child : ProbeDecoder.getDummyInlineRoot().getChildren()) {
      auto *Frame = &Child;
      StringRef FuncName =
          ProbeDecoder.getFuncDescForGUID(Frame->Guid)->FuncName;
      TopLevelProbeFrameMap[FuncName] = Frame;
    }
  }

  if (ShowPseudoProbe)
    ProbeDecoder.printGUID2FuncDescMap(outs());
}

void ProfiledBinary::decodePseudoProbe() {
  OwningBinary<Binary> OBinary =
      unwrapOrError(createBinary(PseudoProbeBinPath), PseudoProbeBinPath);
  auto *Obj = cast<ObjectFile>(OBinary.getBinary());
  decodePseudoProbe(Obj);
}

void ProfiledBinary::setIsFuncEntry(FuncRange *FuncRange,
                                    StringRef RangeSymName) {
  // Skip external function symbol.
  if (!FuncRange)
    return;

  // Set IsFuncEntry to ture if there is only one range in the function or the
  // RangeSymName from ELF is equal to its DWARF-based function name.
  if (FuncRange->Func->Ranges.size() == 1 ||
      (!FuncRange->IsFuncEntry &&
       (FuncRange->getFuncName() == RangeSymName ||
        FuncRange->Func->NameStatus != DwarfNameStatus::Matched)))
    FuncRange->IsFuncEntry = true;
}

// Return the sorted MC opcode names for additional range ends on this target.
static ArrayRef<StringRef> getRangeStopNames(const Triple &ObjectTriple) {
  // TODO: Replace these tables with queries to a new or extended MC interface
  // for classifying control-flow effects.

  // Keep both tables sorted by instruction name for binary search.
  static constexpr StringRef AArch64Stops[] = {
      "CFLTEQWi", "CFLTEQWr", "CFLTEQXi", "CFLTEQXr", "CFLTGEWr", "CFLTGEXr",
      "CFLTGTWi", "CFLTGTWr", "CFLTGTXi", "CFLTGTXr", "CFLTHIWi", "CFLTHIWr",
      "CFLTHIXi", "CFLTHIXr", "CFLTHSWr", "CFLTHSXr", "CFLTLOWi", "CFLTLOXi",
      "CFLTLTWi", "CFLTLTXi", "CFLTNEWi", "CFLTNEWr", "CFLTNEXi", "CFLTNEXr",
      "DCPS1",    "DCPS2",    "DCPS3",    "FLTcc",    "HLT",      "HVC",
      "SMC",      "SVC",      "TENTER",   "TEXIT",    "TFLTNZ",   "TFLTZ"};
  static constexpr StringRef X86Stops[] = {
      "BOUNDS16rm", "BOUNDS32rm", "ENCLU",    "ERETS",   "ERETU",     "GETSEC",
      "HLT",        "INT",        "INT3",     "INTO",    "JMPABS64i", "RSM",
      "SEAMCALL",   "SEAMRET",    "SKINIT",   "SYSCALL", "SYSENTER",  "SYSEXIT",
      "SYSEXIT64",  "SYSRET",     "SYSRET64", "TDCALL",  "UIRET",     "VMCALL",
      "VMLAUNCH",   "VMMCALL",    "VMRESUME", "VMRUN32", "VMRUN64",   "XABORT"};
  if (ObjectTriple.isAArch64())
    return AArch64Stops;
  if (ObjectTriple.isX86())
    return X86Stops;
  return {};
}

bool ProfiledBinary::dissassembleSymbol(std::size_t SI, ArrayRef<uint8_t> Bytes,
                                        SectionSymbolsTy &Symbols,
                                        const SectionRef &Section) {
  std::size_t SE = Symbols.size();
  uint64_t SectionAddress = Section.getAddress();
  uint64_t SectSize = Section.getSize();
  uint64_t SectionEnd =
      SectionAddress + std::min<uint64_t>(SectSize, Bytes.size());
  uint64_t StartAddress = Symbols[SI].Addr;
  // Linker-script symbols (e.g., _etext or page-dir markers in arm64 vmlinux)
  // can be associated with a text section while having addresses outside its
  // bounds. Skip out-of-bounds symbols and clamp the disassembly range to the
  // section end.
  if (StartAddress < SectionAddress || StartAddress >= SectionEnd)
    return true;
  uint64_t NextStartAddress =
      (SI + 1 < SE) ? std::min(Symbols[SI + 1].Addr, SectionEnd) : SectionEnd;
  FuncRange *FRange = findFuncRange(StartAddress);
  setIsFuncEntry(FRange, FunctionSamples::getCanonicalFnName(Symbols[SI].Name));
  StringRef SymbolName =
      ShowCanonicalFnName
          ? FunctionSamples::getCanonicalFnName(Symbols[SI].Name)
          : Symbols[SI].Name;
  bool ShowDisassembly =
      ShowDisassemblyOnly && (DisassembleFunctionSet.empty() ||
                              DisassembleFunctionSet.count(SymbolName));
  if (ShowDisassembly)
    outs() << '<' << SymbolName << ">:\n";

  uint64_t Address = StartAddress;
  // Size of a consecutive invalid instruction range starting from Address -1
  // backwards.
  uint64_t InvalidInstLength = 0;
  // Reuse function coverage as stop addresses advance through this symbol.
  const FuncRange *StopRange = FRange;

  while (Address < NextStartAddress) {
    MCInst Inst;
    uint64_t Size;
    // Disassemble an instruction.
    bool Disassembled = DisAsm->getInstruction(
        Inst, Size, Bytes.slice(Address - SectionAddress), Address, nulls());
    if (Size == 0)
      Size = 1;

    if (ShowDisassembly) {
      if (ShowPseudoProbe) {
        ProbeDecoder.printProbeForAddress(outs(), Address);
      }
      outs() << format("%8" PRIx64 ":", Address);
      size_t Start = outs().tell();
      if (Disassembled)
        IPrinter->printInst(&Inst, Address + Size, "", *STI, outs());
      else
        outs() << "\t<unknown>";
      if (ShowSourceLocations) {
        unsigned Cur = outs().tell() - Start;
        if (Cur < 40)
          outs().indent(40 - Cur);
        InstructionPointer IP(this, Address);
        FrameLocationStack LocStack =
            symbolize(IP, ShowCanonicalFnName, ShowPseudoProbe);
        outs() << getReversedLocWithContext(LocStack.Frames,
                                            LocStack.HasValidLeafLoc);
      }
      outs() << "\n";
    }

    if (Disassembled) {
      const MCInstrDesc &MCDesc = MII->get(Inst.getOpcode());

      // Record instruction size.
      AddressToInstSizeMap[Address] = Size;

      // Populate address maps.
      CodeAddressVec.push_back(Address);
      if (MCDesc.isCall()) {
        CallAddressSet.insert(Address);
        UncondBranchAddrSet.insert(Address);
        // Record the instruction after call as the branch target of a ret
        BranchTargetAddressSet.insert(Address + Size);
      } else if (MCDesc.isReturn()) {
        RetAddressSet.insert(Address);
        UncondBranchAddrSet.insert(Address);
      } else if (MCDesc.isBranch()) {
        if (MCDesc.isUnconditionalBranch())
          UncondBranchAddrSet.insert(Address);
        BranchAddressSet.insert(Address);
      } else if (EnableRangeEndAnalysis) {
        bool IsRangeStop = MCDesc.isTrap() || MCDesc.isBarrier();
        if (!IsRangeStop && MCDesc.hasUnmodeledSideEffects()) {
          // Transfers such as SVC have unmodeled side effects but lack
          // branch/call/return flags. Use hasUnmodeledSideEffects() to limit
          // name lookups.
          StringRef Name = MII->getName(Inst.getOpcode());
          IsRangeStop = llvm::binary_search(RangeStopNames, Name);
        }

        if (IsRangeStop) {
          if (!StopRange || Address >= StopRange->EndAddress)
            StopRange = findCoveringRange(Address);
          if (StopRange)
            RangeStopAddressSet.insert(Address);
        }
      }

      if (MCDesc.isIndirectBranch()) {
        IndirectBranchAddressSet.insert(Address);
      }

      // Record branch target addresses for branches and calls.
      if (MCDesc.isCall() || MCDesc.isBranch()) {
        uint64_t Target = 0;
        if (MIA->evaluateBranch(Inst, Address, Size, Target))
          BranchTargetAddressSet.insert(Target);
      }

      // Record potential call targets for tail frame inference later-on.
      if (InferMissingFrames && FRange) {
        uint64_t Target = 0;
        [[maybe_unused]] bool Err =
            MIA->evaluateBranch(Inst, Address, Size, Target);
        if (MCDesc.isCall()) {
          // Indirect call targets are unknown at this point. Recording the
          // unknown target (zero) for further LBR-based refinement.
          MissingContextInferrer->CallEdges[Address].insert(Target);
        } else if (MCDesc.isUnconditionalBranch()) {
          assert(Err &&
                 "target should be known for unconditional direct branch");
          // Any inter-function unconditional jump is considered tail call at
          // this point. This is not 100% accurate and could further be
          // optimized based on some source annotation.
          FuncRange *ToFRange = findFuncRange(Target);
          if (ToFRange && ToFRange->Func != FRange->Func)
            MissingContextInferrer->TailCallEdges[Address].insert(Target);
          LLVM_DEBUG({
            dbgs() << "Direct Tail call: " << format("%8" PRIx64 ":", Address);
            IPrinter->printInst(&Inst, Address + Size, "", *STI.get(), dbgs());
            dbgs() << "\n";
          });
        } else if (MCDesc.isIndirectBranch() && MCDesc.isBarrier()) {
          // This is an indirect branch but not necessarily an indirect tail
          // call. The isBarrier check is to filter out conditional branch.
          // Similar with indirect call targets, recording the unknown target
          // (zero) for further LBR-based refinement.
          MissingContextInferrer->TailCallEdges[Address].insert(Target);
          LLVM_DEBUG({
            dbgs() << "Indirect Tail call: "
                   << format("%8" PRIx64 ":", Address);
            IPrinter->printInst(&Inst, Address + Size, "", *STI.get(), dbgs());
            dbgs() << "\n";
          });
        }
      }

      if (InvalidInstLength) {
        AddrsWithInvalidInstruction.insert(
            {Address - InvalidInstLength, Address - 1});
        InvalidInstLength = 0;
      }
    } else {
      InvalidInstLength += Size;
    }

    Address += Size;
  }

  if (InvalidInstLength)
    AddrsWithInvalidInstruction.insert(
        {Address - InvalidInstLength, Address - 1});

  if (ShowDisassembly)
    outs() << "\n";

  return true;
}

void ProfiledBinary::setUpDisassembler(const ObjectFile *Obj) {
  Triple ObjectTriple = Obj->makeTriple();
  const Target *TheTarget = getTarget(Obj, ObjectTriple);
  StringRef FileName = Obj->getFileName();

  // Match stop opcodes to the architecture of the MC decoder.
  // TODO: Remove the AArch64/X86 restriction once MC provides the required
  // control transfer classification.
  if (EnableRangeEndAnalysis) {
    RangeStopNames = getRangeStopNames(ObjectTriple);
    EnableRangeEndAnalysis = !RangeStopNames.empty();
  }

  MRI.reset(TheTarget->createMCRegInfo(TheTriple));
  if (!MRI)
    exitWithError("no register info for target " + TheTriple.str(), FileName);

  MCOptions.LibraryOptions = &LibraryOptions;
  AsmInfo.reset(TheTarget->createMCAsmInfo(*MRI, TheTriple, MCOptions));
  if (!AsmInfo)
    exitWithError("no assembly info for target " + TheTriple.str(), FileName);

  Expected<SubtargetFeatures> Features = Obj->getFeatures();
  if (!Features)
    exitWithError(Features.takeError(), FileName);
  // AArch64 object files do not generally carry complete ISA feature metadata,
  // so the subtarget would default to the baseline (Armv8.0-A) feature set.
  // That disassembler cannot decode feature-gated instructions (LSE atomics,
  // RCPC loads, SVE, ...) that are pervasive in modern AArch64 binaries; they
  // would be miscounted as "invalid instructions" and, worse, their addresses
  // would be absent from the code/branch maps used for sample attribution.
  // Enable all instructions so the disassembler recognizes whatever the
  // compiler emitted, matching llvm-objdump's default for AArch64.
  if (TheTriple.isAArch64())
    Features->AddFeature("+all");
  STI.reset(
      TheTarget->createMCSubtargetInfo(TheTriple, "", Features->getString()));
  if (!STI)
    exitWithError("no subtarget info for target " + TheTriple.str(), FileName);

  MII.reset(TheTarget->createMCInstrInfo());
  if (!MII)
    exitWithError("no instruction info for target " + TheTriple.str(),
                  FileName);

  Ctx = std::make_unique<MCContext>(TheTriple, *AsmInfo, *MRI, *STI);
  MOFI.reset(TheTarget->createMCObjectFileInfo(*Ctx, /*PIC=*/false));
  Ctx->setObjectFileInfo(MOFI.get());
  DisAsm.reset(TheTarget->createMCDisassembler(*STI, *Ctx));
  if (!DisAsm)
    exitWithError("no disassembler for target " + TheTriple.str(), FileName);

  MIA.reset(TheTarget->createMCInstrAnalysis(MII.get()));

  int AsmPrinterVariant = AsmInfo->getAssemblerDialect();
  IPrinter.reset(TheTarget->createMCInstPrinter(TheTriple, AsmPrinterVariant,
                                                *AsmInfo, *MII, *MRI));
  IPrinter->setPrintBranchImmAsAddress(true);
}

void ProfiledBinary::disassemble(const ObjectFile *Obj) {
  // Set up disassembler and related components.
  setUpDisassembler(Obj);

  // Create a mapping from virtual address to symbol name. The symbols in text
  // sections are the candidates to dissassemble.
  std::map<SectionRef, SectionSymbolsTy> AllSymbols;
  StringRef FileName = Obj->getFileName();
  for (const SymbolRef &Symbol : Obj->symbols()) {
    const uint64_t Addr = unwrapOrError(Symbol.getAddress(), FileName);
    const StringRef Name = unwrapOrError(Symbol.getName(), FileName);
    section_iterator SecI = unwrapOrError(Symbol.getSection(), FileName);
    if (SecI != Obj->section_end())
      AllSymbols[*SecI].push_back(SymbolInfoTy(Addr, Name, ELF::STT_NOTYPE));
  }

  // Sort all the symbols. Use a stable sort to stabilize the output.
  for (std::pair<const SectionRef, SectionSymbolsTy> &SecSyms : AllSymbols)
    stable_sort(SecSyms.second);

  assert((DisassembleFunctionSet.empty() || ShowDisassemblyOnly) &&
         "Functions to disassemble should be only specified together with "
         "--show-disassembly-only");

  if (ShowDisassemblyOnly)
    outs() << "\nDisassembly of " << FileName << ":\n";

  // Dissassemble a text section.
  for (section_iterator SI = Obj->section_begin(), SE = Obj->section_end();
       SI != SE; ++SI) {
    const SectionRef &Section = *SI;
    if (!Section.isText())
      continue;

    uint64_t ImageLoadAddr = getPreferredBaseAddress();
    uint64_t SectionAddress = Section.getAddress() - ImageLoadAddr;
    uint64_t SectSize = Section.getSize();
    if (!SectSize)
      continue;

    // Register the text section.
    TextSections.insert({SectionAddress, SectSize});

    StringRef SectionName = unwrapOrError(Section.getName(), FileName);

    if (ShowDisassemblyOnly) {
      outs() << "\nDisassembly of section " << SectionName;
      outs() << " [" << format("0x%" PRIx64, Section.getAddress()) << ", "
             << format("0x%" PRIx64, Section.getAddress() + SectSize)
             << "]:\n\n";
    }

    if (isa<ELFObjectFileBase>(Obj) && SectionName == ".plt")
      continue;

    // Get the section data.
    ArrayRef<uint8_t> Bytes =
        arrayRefFromStringRef(unwrapOrError(Section.getContents(), FileName));

    // Get the list of all the symbols in this section.
    SectionSymbolsTy &Symbols = AllSymbols[Section];

    // Disassemble symbol by symbol.
    for (std::size_t SI = 0, SE = Symbols.size(); SI != SE; ++SI) {
      if (!dissassembleSymbol(SI, Bytes, Symbols, Section))
        exitWithError("disassembling error", FileName);
    }
  }

  // Binary search and sequential traversal through CodeAddressVec require
  // increasing addresses. Instructions are collected in section-header order,
  // which an object file need not keep sorted, so establish the invariant once
  // after decoding every text section.
  if (!llvm::is_sorted(CodeAddressVec))
    llvm::sort(CodeAddressVec);

  if (!AddrsWithInvalidInstruction.empty()) {
    if (ShowDetailedWarning) {
      for (auto &Addr : AddrsWithInvalidInstruction) {
        WithColor::warning()
            << "Invalid instructions at " << format("%8" PRIx64, Addr.first)
            << " - " << format("%8" PRIx64, Addr.second) << "\n";
      }
    }
    WithColor::warning() << "Found " << AddrsWithInvalidInstruction.size()
                         << " invalid instructions\n";
    AddrsWithInvalidInstruction.clear();
  }

  // Dissassemble rodata section to check if FS discriminator symbol exists.
  checkUseFSDiscriminator(Obj, AllSymbols);
}

void ProfiledBinary::checkUseFSDiscriminator(
    const ObjectFile *Obj, std::map<SectionRef, SectionSymbolsTy> &AllSymbols) {
  const char *FSDiscriminatorVar = "__llvm_fs_discriminator__";
  for (section_iterator SI = Obj->section_begin(), SE = Obj->section_end();
       SI != SE; ++SI) {
    const SectionRef &Section = *SI;
    if (!Section.isData() || Section.getSize() == 0)
      continue;
    SectionSymbolsTy &Symbols = AllSymbols[Section];

    for (std::size_t SI = 0, SE = Symbols.size(); SI != SE; ++SI) {
      if (Symbols[SI].Name == FSDiscriminatorVar) {
        UseFSDiscriminator = true;
        return;
      }
    }
  }
}

void ProfiledBinary::populateSymbolAddressList(const ObjectFile *Obj) {
  // Create a mapping from virtual address to symbol GUID and the other way
  // around.
  StringRef FileName = Obj->getFileName();
  for (const SymbolRef &Symbol : Obj->symbols()) {
    const uint64_t Addr = unwrapOrError(Symbol.getAddress(), FileName);
    const StringRef Name = unwrapOrError(Symbol.getName(), FileName);
    uint64_t GUID = Function::getGUIDAssumingExternalLinkage(Name);
    SymbolStartAddrs[GUID] = Addr;
    StartAddrToSymMap.emplace(Addr, GUID);
  }
}

void ProfiledBinary::loadSymbolsFromSymtab(const ObjectFile *Obj) {
  // Load binary functions from symbol table when Debug info is incomplete.
  StringRef FileName = Obj->getFileName();

  // COFF symtab does not have size field. Try to load size from PDB instead.
  std::unique_ptr<pdb::IPDBSession> PDBSession;
  if (auto *COFFObj = dyn_cast<COFFObjectFile>(Obj)) {
    if (auto E = pdb::loadDataForEXE(pdb::PDB_ReaderType::Native, FileName,
                                     PDBSession)) {
      StringRef PdbPath;
      const codeview::DebugInfo *PdbInfo;
      if (auto Err = COFFObj->getDebugPDBInfo(PdbInfo, PdbPath))
        consumeError(std::move(Err));

      auto Style = PdbPath.starts_with("/") ? sys::path::Style::posix
                                            : sys::path::Style::windows;
      WithColor::warning() << "Cannot load PDB file "
                           << sys::path::filename(PdbPath, Style) << " for "
                           << FileName << ": " << E << "\n";
      consumeError(std::move(E));
    } else {
      PDBSession->setLoadAddress(FirstLoadableAddress);
    }
  }

  for (const SymbolRef &Symbol : Obj->symbols()) {
    const SymbolRef::Type Type = unwrapOrError(Symbol.getType(), FileName);
    const uint64_t StartAddr = unwrapOrError(Symbol.getAddress(), FileName);
    const StringRef Name = unwrapOrError(Symbol.getName(), FileName);
    uint64_t Size = 0;
    if (isa<ELFObjectFileBase>(Obj)) {
      ELFSymbolRef ElfSymbol(Symbol);
      Size = ElfSymbol.getSize();
    } else if (PDBSession) {
      if (std::unique_ptr<pdb::PDBSymbol> Sym = PDBSession->findSymbolByAddress(
              StartAddr, pdb::PDB_SymType::Function)) {
        auto FuncSym = cast<pdb::PDBSymbolFunc>(std::move(Sym));
        if (StartAddr == FuncSym->getVirtualAddress())
          Size = FuncSym->getLength();
      }
    }

    if (Size == 0 || Type != SymbolRef::ST_Function)
      continue;

    const uint64_t EndAddr = StartAddr + Size;
    const StringRef SymName =
        FunctionSamples::getCanonicalFnName(Name, CanonicalSuffixes);
    assert(StartAddr < EndAddr && StartAddr >= getPreferredBaseAddress() &&
           "Function range is invalid.");

    auto Range = findFuncRange(StartAddr);
    if (!Range) {
      assert(findFuncRange(EndAddr - 1) == nullptr &&
             "Function range overlaps with existing functions.");
      // Function from symbol table not found previously in DWARF, store ranges.
      auto Ret = BinaryFunctions.try_emplace(SymName);
      auto &Func = Ret.first->second;
      if (Ret.second) {
        Func.FuncName = Ret.first->first();
        HashBinaryFunctions[Function::getGUIDAssumingExternalLinkage(SymName)] =
            &Func;
      }

      Func.NameStatus = DwarfNameStatus::Missing;
      Func.Ranges.emplace_back(StartAddr, EndAddr);

      auto R = StartAddrToFuncRangeMap.emplace(StartAddr, FuncRange());
      FuncRange &FRange = R.first->second;

      FRange.Func = &Func;
      FRange.StartAddress = StartAddr;
      FRange.EndAddress = EndAddr;

    } else if (SymName != Range->getFuncName()) {
      // Function range already found from DWARF or symtab, but the symbol name
      // from symbol table is inconsistent with the existing name associated
      // with the range. Log this discrepancy and the alternative function GUID.
      if (ShowDetailedWarning)
        WithColor::warning()
            << "Conflicting name for symbol " << Name << " with range ("
            << format("%8" PRIx64, StartAddr) << ", "
            << format("%8" PRIx64, EndAddr) << ")"
            << ", but the existing symbol " << Range->getFuncName()
            << " indicates an overlapping range ("
            << format("%8" PRIx64, Range->StartAddress) << ", "
            << format("%8" PRIx64, Range->EndAddress) << ")\n";

      assert(StartAddr == Range->StartAddress && EndAddr == Range->EndAddress &&
             "Mismatched function range");

      Range->Func->NameStatus = DwarfNameStatus::Mismatch;
      AlternativeFunctionGUIDs.emplace(
          Range->Func, Function::getGUIDAssumingExternalLinkage(SymName));

    } else if (StartAddr != Range->StartAddress &&
               EndAddr != Range->EndAddress) {
      // Function already found in DWARF or symtab, but the address range from
      // symbol table conflicts/overlaps with the existing one.
      WithColor::warning() << "Conflicting range for symbol " << Name
                           << " with range (" << format("%8" PRIx64, StartAddr)
                           << ", " << format("%8" PRIx64, EndAddr) << ")"
                           << ", but the existing symbol "
                           << Range->getFuncName()
                           << " indicates another range ("
                           << format("%8" PRIx64, Range->StartAddress) << ", "
                           << format("%8" PRIx64, Range->EndAddress) << ")\n";
    }
  }
}

void ProfiledBinary::loadSymbolsFromDWARFUnit(DWARFUnit &CompilationUnit) {
  for (const auto &DieInfo : CompilationUnit.dies()) {
    llvm::DWARFDie Die(&CompilationUnit, &DieInfo);

    if (!Die.isSubprogramDIE())
      continue;
    auto Name = Die.getName(llvm::DINameKind::LinkageName);
    if (!Name)
      Name = Die.getName(llvm::DINameKind::ShortName);
    if (!Name)
      continue;

    auto CanonName = FunctionSamples::getCanonicalCoroFnName(Name);
    auto RangesOrError = Die.getAddressRanges();
    if (!RangesOrError)
      exitWithError(RangesOrError.takeError(),
                    CompilationUnit.getContext().getDWARFObj().getFileName());
    const DWARFAddressRangesVector &Ranges = RangesOrError.get();

    if (Ranges.empty())
      continue;

    // Different DWARF symbols can have same function name, search or create
    // BinaryFunction indexed by the name.
    auto Ret = BinaryFunctions.try_emplace(CanonName);
    auto &Func = Ret.first->second;
    if (Ret.second)
      Func.FuncName = Ret.first->first();

    for (const auto &Range : Ranges) {
      uint64_t StartAddress = Range.LowPC;
      uint64_t EndAddress = Range.HighPC;

      if (EndAddress <= StartAddress ||
          StartAddress < getPreferredBaseAddress())
        continue;

      // We may want to know all ranges for one function. Here group the
      // ranges and store them into BinaryFunction.
      Func.Ranges.emplace_back(StartAddress, EndAddress);

      auto R = StartAddrToFuncRangeMap.emplace(StartAddress, FuncRange());
      if (R.second) {
        FuncRange &FRange = R.first->second;
        FRange.Func = &Func;
        FRange.StartAddress = StartAddress;
        FRange.EndAddress = EndAddress;
      } else {
        AddrsWithMultipleSymbols.insert(StartAddress);
        if (ShowDetailedWarning)
          WithColor::warning()
              << "Duplicated symbol start address at "
              << format("%8" PRIx64, StartAddress) << " "
              << R.first->second.getFuncName() << " and " << Name << "\n";
      }
    }
  }
}

void ProfiledBinary::loadSymbolsFromDWARF(ObjectFile &Obj) {
  auto ErrorHandler = [&](Error Err) {
    exitWithError(std::move(Err), Obj.getFileName());
  };
  auto DebugContext = llvm::DWARFContext::create(
      Obj, DWARFContext::ProcessDebugRelocations::Process, nullptr, DWPPath,
      ErrorHandler);

  for (const auto &CompilationUnit : DebugContext->compile_units())
    loadSymbolsFromDWARFUnit(*CompilationUnit);

  // Handles DWO sections that can either be in .o, .dwo or .dwp files.
  uint32_t NumOfDWOMissing = 0;
  for (const auto &CompilationUnit : DebugContext->compile_units()) {
    DWARFUnit *const DwarfUnit = CompilationUnit.get();
    if (DwarfUnit->getDWOId()) {
      DWARFUnit *DWOCU = DwarfUnit->getNonSkeletonUnitDIE(false).getDwarfUnit();
      if (!DWOCU->isDWOUnit()) {
        NumOfDWOMissing++;
        if (ShowDetailedWarning) {
          std::string DWOName = dwarf::toString(
              DwarfUnit->getUnitDIE().find(
                  {dwarf::DW_AT_dwo_name, dwarf::DW_AT_GNU_dwo_name}),
              "");
          WithColor::warning() << "DWO debug information for " << DWOName
                               << " was not loaded.\n";
        }
        continue;
      }
      loadSymbolsFromDWARFUnit(*DWOCU);
    }
  }

  if (NumOfDWOMissing)
    WithColor::warning()
        << " DWO debug information was not loaded for " << NumOfDWOMissing
        << " modules. Please check the .o, .dwo or .dwp path.\n";
  if (BinaryFunctions.empty())
    WithColor::warning() << "Loading of DWARF info completed, but no binary "
                            "functions have been retrieved.\n";
  // Populate the hash binary function map for MD5 function name lookup. This
  // is done after BinaryFunctions are finalized.
  for (auto &BinaryFunction : BinaryFunctions) {
    HashBinaryFunctions[MD5Hash(BinaryFunction.first())] =
        &BinaryFunction.second;
  }

  if (!AddrsWithMultipleSymbols.empty()) {
    WithColor::warning() << "Found " << AddrsWithMultipleSymbols.size()
                         << " start addresses with multiple symbols\n";
    AddrsWithMultipleSymbols.clear();
  }
}

void ProfiledBinary::populateSymbolListFromDWARF(
    ProfileSymbolList &SymbolList) {
  for (auto &I : StartAddrToFuncRangeMap)
    SymbolList.add(I.second.getFuncName());
}

symbolize::LLVMSymbolizer::Options ProfiledBinary::getSymbolizerOpts() const {
  symbolize::LLVMSymbolizer::Options SymbolizerOpts;
  SymbolizerOpts.PrintFunctions =
      DILineInfoSpecifier::FunctionNameKind::LinkageName;
  SymbolizerOpts.Demangle = false;
  SymbolizerOpts.DefaultArch = TheTriple.getArchName().str();
  SymbolizerOpts.UseSymbolTable = false;
  SymbolizerOpts.RelativeAddresses = false;
  SymbolizerOpts.DWPName = DWPPath;
  return SymbolizerOpts;
}

FrameLocationStack ProfiledBinary::symbolize(const InstructionPointer &IP,
                                             bool UseCanonicalFnName,
                                             bool UseProbeDiscriminator) {
  assert(this == IP.Binary &&
         "Binary should only symbolize its own instruction");
  DIInliningInfo InlineStack =
      unwrapOrError(Symbolizer->symbolizeInlinedCode(
                        SymbolizerPath.str(), getSectionedAddress(IP.Address)),
                    SymbolizerPath);

  FrameLocationStack CallStack;
  for (int32_t I = InlineStack.getNumberOfFrames() - 1; I >= 0; I--) {
    const auto &CallerFrame = InlineStack.getFrame(I);
    if (CallerFrame.FunctionName.empty() ||
        (CallerFrame.FunctionName == "<invalid>"))
      break;

    StringRef FunctionName(CallerFrame.FunctionName);
    if (UseCanonicalFnName)
      FunctionName =
          FunctionSamples::getCanonicalFnName(FunctionName, CanonicalSuffixes);
    else
      FunctionName =
          FunctionSamples::getCanonicalFnName(FunctionName, CoroSuffixes);

    auto It = NameStrings.insert(FunctionName);
    FunctionId FuncId(It.first->getKey());

    if (UseProbeDiscriminator) {
      uint32_t LineOffset = PseudoProbeDwarfDiscriminator::extractProbeIndex(
          CallerFrame.Discriminator);
      CallStack.Frames.emplace_back(FuncId, LineLocation(LineOffset, 0));
      CallStack.HasValidLeafLoc = true;
      continue;
    }

    // Line == 0 or StartLine == 0 has no valid relative line offset. Keep the
    // frame so enclosing functions still account for total samples and byte
    // sizes, and stop descending into inlined callees.
    if (CallerFrame.Line == 0 || CallerFrame.StartLine == 0) {
      CallStack.Frames.emplace_back(FuncId, LineLocation(0, 0));
      CallStack.HasValidLeafLoc = false;
      break;
    }

    uint32_t LineOffset = (CallerFrame.Line - CallerFrame.StartLine) & 0xffff;
    CallStack.Frames.emplace_back(
        FuncId, LineLocation(LineOffset, CallerFrame.Discriminator));
    CallStack.HasValidLeafLoc = true;
  }

  if (WarnNotSymbolized && CallStack.Frames.empty()) {
    uint64_t VAddr = IP.Address + BaseAddress - getPreferredBaseAddress();
    if (isVaddrMMapped(VAddr))
      WithColor::warning() << "Failed to symbolize address "
                           << format("%8" PRIx64, IP.Address)
                           << " (vaddr=" << format("%8" PRIx64, VAddr) << ")\n";
  }

  return CallStack;
}

DIGlobal ProfiledBinary::symbolizeData(uint64_t Address) {
  return unwrapOrError(Symbolizer->symbolizeData(SymbolizerPath.str(),
                                                 getSectionedAddress(Address)),
                       SymbolizerPath);
}

StringRef ProfiledBinary::symbolizeDataAddress(uint64_t Address) {
  DIGlobal DataDIGlobal = symbolizeData(Address);
  return NameStrings.insert(DataDIGlobal.Name).first->getKey();
}

void ProfiledBinary::computeInlinedContextSizeForRange(uint64_t RangeBegin,
                                                       uint64_t RangeEnd) {
  InstructionPointer IP(this, RangeBegin, true);

  if (IP.Address != RangeBegin)
    WithColor::warning() << "Invalid start instruction at "
                         << format("%8" PRIx64, RangeBegin) << "\n";

  if (IP.Address >= RangeEnd)
    return;

  do {
    const FrameLocationStack SymbolizedCallStack =
        getFrameLocationStack(IP.Address, usePseudoProbes());
    uint64_t Size = AddressToInstSizeMap[IP.Address];
    // Record instruction size for the corresponding context
    FuncSizeTracker.addInstructionForContext(SymbolizedCallStack.Frames, Size);

  } while (IP.advance() && IP.Address < RangeEnd);
}

void ProfiledBinary::computeInlinedContextSizeForFunc(
    const BinaryFunction *Func) {
  // Note that a function can be spilt into multiple ranges, so compute for all
  // ranges of the function.
  for (const auto &Range : Func->Ranges)
    computeInlinedContextSizeForRange(Range.first, Range.second);

  // Track optimized-away inlinee for probed binary. A function inlined and then
  // optimized away should still have their probes left over in places.
  if (usePseudoProbes()) {
    auto I = TopLevelProbeFrameMap.find(Func->FuncName);
    if (I != TopLevelProbeFrameMap.end()) {
      BinarySizeContextTracker::ProbeFrameStack ProbeContext;
      FuncSizeTracker.trackInlineesOptimizedAway(ProbeDecoder, *I->second,
                                                 ProbeContext);
    }
  }
}

void ProfiledBinary::loadSymbolsFromPseudoProbe() {
  if (!usePseudoProbes())
    return;

  const AddressProbesMap &Address2ProbesMap = getAddress2ProbesMap();
  for (auto *Func : ProfiledFunctions) {
    if (Func->NameStatus != DwarfNameStatus::Mismatch)
      continue;
    for (auto &[StartAddr, EndAddr] : Func->Ranges) {
      auto Range = findFuncRangeForStartAddr(StartAddr);
      if (!Range->IsFuncEntry)
        continue;
      const auto &Probe = Address2ProbesMap.find(StartAddr, EndAddr);
      if (Probe.begin() != Probe.end()) {
        const MCDecodedPseudoProbeInlineTree *InlineTreeNode =
            Probe.begin()->get().getInlineTreeNode();
        while (!InlineTreeNode->isTopLevelFunc())
          InlineTreeNode = static_cast<MCDecodedPseudoProbeInlineTree *>(
              InlineTreeNode->Parent);

        assert(llvm::any_of(InlineTreeNode->getProbes(),
                            [Start = StartAddr, End = EndAddr](const auto &P) {
                              return P.getAddress() >= Start &&
                                     P.getAddress() < End;
                            }) &&
               "Top level pseudo probe does not match function range");

        const auto *ProbeDesc = getFuncDescForGUID(InlineTreeNode->Guid);
        auto Ret = PseudoProbeNames.try_emplace(Func, ProbeDesc->FuncName);
        if (!Ret.second && Ret.first->second != ProbeDesc->FuncName &&
            ShowDetailedWarning)
          WithColor::warning()
              << "Mismatched pseudo probe names in function " << Func->FuncName
              << " at range: (" << format("%8" PRIx64, StartAddr) << ", "
              << format("%8" PRIx64, EndAddr) << "). "
              << "The previously found pseudo probe name is "
              << Ret.first->second << " but it conflicts with name "
              << ProbeDesc->FuncName
              << " This likely indicates a DWARF error that produces "
                 "conflicting symbols at the same starting address.\n";
      }
    }
  }
}

StringRef ProfiledBinary::findPseudoProbeName(const BinaryFunction *Func) {
  auto ProbeName = PseudoProbeNames.find(Func);
  if (ProbeName == PseudoProbeNames.end())
    return StringRef();
  return ProbeName->second;
}

void ProfiledBinary::inferMissingFrames(
    const SmallVectorImpl<uint64_t> &Context,
    SmallVectorImpl<uint64_t> &NewContext) {
  MissingContextInferrer->inferMissingFrames(Context, NewContext);
}

const FuncRange *ProfiledBinary::getFarthestRange(const FuncRange &Range) {
  if (!EnclosingFuncRanges) {
    EnclosingFuncRanges.emplace();
    const FuncRange *Farthest = nullptr;
    for (const auto &[Start, Candidate] : StartAddrToFuncRangeMap) {
      if (!Farthest || Candidate.EndAddress >= Farthest->EndAddress)
        Farthest = &Candidate;
      else
        EnclosingFuncRanges->try_emplace(&Candidate, Farthest);
    }
  }

  if (const FuncRange *Enclosing = EnclosingFuncRanges->lookup(&Range))
    return Enclosing;
  return &Range;
}

const FuncRange *
ProfiledBinary::findCoveringRange(uint64_t Address,
                                  FuncRangeIterator *Following) {
  auto I = StartAddrToFuncRangeMap.upper_bound(Address);
  if (I == StartAddrToFuncRangeMap.begin())
    return nullptr;

  const FuncRange &Closest = std::prev(I)->second;
  if (!Following && Address < Closest.EndAddress)
    return &Closest;

  const FuncRange *Range = getFarthestRange(Closest);
  if (Address >= Range->EndAddress)
    return nullptr;
  if (Following)
    *Following = I;
  return Range;
}

bool ProfiledBinary::isCoveredByFunction(uint64_t Address,
                                         FuncRangeIterator Following,
                                         const BinaryFunction *Func) {
  do {
    const FuncRange &Range = (--Following)->second;
    if (Address < Range.EndAddress) {
      if (Range.Func == Func)
        return true;
    } else if (Address >= getFarthestRange(Range)->EndAddress) {
      // All earlier ranges end before or at Address.
      break;
    }
  } while (Following != StartAddrToFuncRangeMap.begin());
  return false;
}

uint64_t ProfiledBinary::findRangeEnd(uint64_t Address,
                                      std::optional<uint64_t> StartIndex,
                                      std::optional<uint64_t> *EndIndex) {
  assert(EnableRangeEndAnalysis && "static range-end analysis was not enabled");

  std::map<uint64_t, uint64_t>::iterator Cached;
  bool HasCached = false;
  if (RangeStartByEnd) {
    Cached = RangeStartByEnd->lower_bound(Address);
    HasCached = Cached != RangeStartByEnd->end();
    if (HasCached && Cached->second <= Address)
      return Cached->first;
  }

  FuncRangeIterator FollowingRange;
  const FuncRange *CurrentRange = findCoveringRange(Address, &FollowingRange);
  if (!CurrentRange)
    return Address;

  // getIndexForAddr can truncate indices that do not fit in 32 bits.
  constexpr uint64_t MaxIndexedInstructions = uint64_t{UINT32_MAX} + 1;
  bool CanReuseIndex =
      StartIndex && CodeAddressVec.size() <= MaxIndexedInstructions;
  assert((!CanReuseIndex || *StartIndex < CodeAddressVec.size()) &&
         "expected an index in the code address table");
  auto I = CanReuseIndex ? CodeAddressVec.begin() + *StartIndex
                         : llvm::lower_bound(CodeAddressVec, Address);
  assert(I != CodeAddressVec.end() && *I == Address &&
         "expected the address of a decoded instruction");
  const FuncRangeIterator RangesEnd = StartAddrToFuncRangeMap.end();
  for (;; ++I) {
    uint64_t Current = *I;
    // Once the walk reaches a cached start, it shares that range's end.
    if (HasCached && Current == Cached->second) {
      // For a singleton, the iterator already points to the end.
      if (CanReuseIndex && EndIndex && Current == Cached->first)
        *EndIndex = I - CodeAddressVec.begin();
      Cached->second = Address;
      return Cached->first;
    }
    if (addressIsTransfer(Current) || RangeStopAddressSet.count(Current))
      break;

    auto Next = std::next(I);
    if (Next == CodeAddressVec.end() || *Next - Current != getInstSize(Current))
      break;

    if (*Next < CurrentRange->EndAddress)
      continue;

    // A range that starts at or before Current can cover both instructions.
    if (FollowingRange != RangesEnd && FollowingRange->first <= Current) {
      do {
        ++FollowingRange;
      } while (FollowingRange != RangesEnd && FollowingRange->first <= Current);
      CurrentRange = getFarthestRange(std::prev(FollowingRange)->second);
      if (*Next < CurrentRange->EndAddress)
        continue;
    }

    if (FollowingRange == RangesEnd || FollowingRange->first > *Next)
      break;

    // Consider the farthest-ending new range. Break ties by later start.
    const FuncRangeIterator FirstNextRange = FollowingRange;
    const FuncRange *NextRange = &FollowingRange->second;
    ++FollowingRange;
    while (FollowingRange != RangesEnd && FollowingRange->first <= *Next) {
      const FuncRange &Range = FollowingRange->second;
      if (Range.EndAddress >= NextRange->EndAddress)
        NextRange = &Range;
      ++FollowingRange;
    }
    // No range covers both instructions. Require a non-entry fragment of a
    // function covering Current.
    if (*Next >= NextRange->EndAddress || NextRange->IsFuncEntry ||
        (NextRange->Func != CurrentRange->Func &&
         !isCoveredByFunction(Current, FirstNextRange, NextRange->Func)))
      break;

    CurrentRange = NextRange;
  }

  if (!RangeStartByEnd)
    Cached = RangeStartByEnd.emplace().end();
  RangeStartByEnd->emplace_hint(Cached, *I, Address);
  if (CanReuseIndex && EndIndex && *I != Address)
    *EndIndex = I - CodeAddressVec.begin();
  return *I;
}

InstructionPointer::InstructionPointer(const ProfiledBinary *Binary,
                                       uint64_t Address, bool RoundToNext)
    : Binary(Binary), Address(Address) {
  Index = Binary->getIndexForAddr(Address);
  if (RoundToNext) {
    // we might get address which is not the code
    // it should round to the next valid address
    if (Index >= Binary->getCodeAddrVecSize())
      this->Address = UINT64_MAX;
    else
      this->Address = Binary->getAddressforIndex(Index);
  }
}

bool InstructionPointer::advance() {
  Index++;
  if (Index >= Binary->getCodeAddrVecSize()) {
    Address = UINT64_MAX;
    return false;
  }
  Address = Binary->getAddressforIndex(Index);
  return true;
}

bool InstructionPointer::backward() {
  if (Index == 0) {
    Address = 0;
    return false;
  }
  Index--;
  Address = Binary->getAddressforIndex(Index);
  return true;
}

void InstructionPointer::update(uint64_t Addr) {
  Address = Addr;
  Index = Binary->getIndexForAddr(Address);
}

} // end namespace sampleprof
} // end namespace llvm
