//===- IR/OpenMPIRBuilder.h - OpenMP encoding builder for LLVM IR - C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the OpenMPIRBuilder class and helpers used as a convenient
// way to create LLVM instructions for OpenMP directives.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_FRONTEND_OPENMP_OMPIRBUILDER_H
#define LLVM_FRONTEND_OPENMP_OMPIRBUILDER_H

#include "llvm/ADT/APSInt.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Frontend/Atomic/Atomic.h"
#include "llvm/Frontend/OpenMP/OMPConstants.h"
#include "llvm/Frontend/OpenMP/OMPGridValues.h"
#include "llvm/IR/CallingConv.h"
#include "llvm/IR/DebugLoc.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/ValueMap.h"
#include "llvm/Support/Allocator.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/VirtualFileSystemFwd.h"
#include "llvm/TargetParser/AtomicScope.h"
#include "llvm/TargetParser/Triple.h"
#include <forward_list>
#include <functional>
#include <map>
#include <optional>

namespace llvm {
class CanonicalLoopInfo;
class CodeExtractor;
class ScanInfo;
struct TargetRegionEntryInfo;
class OffloadEntriesInfoManager;
class OpenMPIRBuilder;
class Loop;
class LoopAnalysis;
class LoopInfo;

/// Move the instruction after an InsertPoint to the beginning of another
/// BasicBlock.
///
/// The instructions after \p IP are moved to the beginning of \p New which must
/// not have any PHINodes. If \p CreateBranch is true, a branch instruction to
/// \p New will be added such that there is no semantic change. Otherwise, the
/// \p IP insert block remains degenerate and it is up to the caller to insert a
/// terminator. \p DL is used as the debug location for the branch instruction
/// if one is created.
LLVM_ABI void spliceBB(IRBuilderBase::InsertPoint IP, BasicBlock *New,
                       bool CreateBranch, DebugLoc DL);

/// Splice a BasicBlock at an IRBuilder's current insertion point. Its new
/// insert location will stick to after the instruction before the insertion
/// point (instead of moving with the instruction the InsertPoint stores
/// internally).
LLVM_ABI void spliceBB(IRBuilder<> &Builder, BasicBlock *New,
                       bool CreateBranch);

/// Split a BasicBlock at an InsertPoint, even if the block is degenerate
/// (missing the terminator).
///
/// llvm::SplitBasicBlock and BasicBlock::splitBasicBlock require a well-formed
/// BasicBlock. \p Name is used for the new successor block. If \p CreateBranch
/// is true, a branch to the new successor will new created such that
/// semantically there is no change; otherwise the block of the insertion point
/// remains degenerate and it is the caller's responsibility to insert a
/// terminator. \p DL is used as the debug location for the branch instruction
/// if one is created. Returns the new successor block.
LLVM_ABI BasicBlock *splitBB(IRBuilderBase::InsertPoint IP, bool CreateBranch,
                             DebugLoc DL, llvm::Twine Name = {});

/// Split a BasicBlock at \p Builder's insertion point, even if the block is
/// degenerate (missing the terminator).  Its new insert location will stick to
/// after the instruction before the insertion point (instead of moving with the
/// instruction the InsertPoint stores internally).
LLVM_ABI BasicBlock *splitBB(IRBuilderBase &Builder, bool CreateBranch,
                             llvm::Twine Name = {});

/// Split a BasicBlock at \p Builder's insertion point, even if the block is
/// degenerate (missing the terminator).  Its new insert location will stick to
/// after the instruction before the insertion point (instead of moving with the
/// instruction the InsertPoint stores internally).
LLVM_ABI BasicBlock *splitBB(IRBuilder<> &Builder, bool CreateBranch,
                             llvm::Twine Name);

/// Like splitBB, but reuses the current block's name for the new name.
LLVM_ABI BasicBlock *splitBBWithSuffix(IRBuilderBase &Builder,
                                       bool CreateBranch,
                                       llvm::Twine Suffix = ".split");

/// Captures attributes that affect generating LLVM-IR using the
/// OpenMPIRBuilder and related classes. Note that not all attributes are
/// required for all classes or functions. In some use cases the configuration
/// is not necessary at all, because because the only functions that are called
/// are ones that are not dependent on the configuration.
class OpenMPIRBuilderConfig {
public:
  /// Representation of a collapsed iteration space.
  enum class CollapseIVMapping {
    /// Decode source indices from the logical index using division and
    /// remainder in each iteration.
    DivMod,
    /// Retain the physical nest and decode each assigned range once.
    Virtual,
  };

  /// Mapping used for collapsed loops.
  CollapseIVMapping CollapseMapping = CollapseIVMapping::DivMod;

  /// Flag to define whether to generate code for the role of the OpenMP host
  /// (if set to false) or device (if set to true) in an offloading context. It
  /// is set when the -fopenmp-is-target-device compiler frontend option is
  /// specified.
  std::optional<bool> IsTargetDevice;

  /// Flag for specifying if the compilation is done for an accelerator. It is
  /// set according to the architecture of the target triple and currently only
  /// true when targeting AMDGPU or NVPTX. Today, these targets can only perform
  /// the role of an OpenMP target device, so `IsTargetDevice` must also be true
  /// if `IsGPU` is true. This restriction might be lifted if an accelerator-
  /// like target with the ability to work as the OpenMP host is added, or if
  /// the capabilities of the currently supported GPU architectures are
  /// expanded.
  std::optional<bool> IsGPU;

  /// Flag for specifying if LLVMUsed information should be emitted.
  std::optional<bool> EmitLLVMUsedMetaInfo;

  /// Flag for specifying if offloading is mandatory.
  std::optional<bool> OpenMPOffloadMandatory;

  /// First separator used between the initial two parts of a name.
  std::optional<StringRef> FirstSeparator;
  /// Separator used between all of the rest consecutive parts of s name.
  std::optional<StringRef> Separator;

  /// Flag for specifying whether the no-signed-wrap (nsw) flag should be added
  /// to loop induction variable arithmetic. Set when the frontend guarantees
  /// that signed integer overflow is undefined (with -fno-wrapv).
  std::optional<bool> NoSignedWrap;

  // Grid Value for the GPU target.
  std::optional<omp::GV> GridValue;

  /// When compilation is being done for the OpenMP host (i.e. `IsTargetDevice =
  /// false`), this contains the list of offloading triples associated, if any.
  SmallVector<Triple> TargetTriples;

  // Default address space for the target.
  unsigned DefaultTargetAS = 0;

  CallingConv::ID RuntimeCC = llvm::CallingConv::C;

  LLVM_ABI OpenMPIRBuilderConfig();
  LLVM_ABI OpenMPIRBuilderConfig(bool IsTargetDevice, bool IsGPU,
                                 bool OpenMPOffloadMandatory,
                                 bool HasRequiresReverseOffload,
                                 bool HasRequiresUnifiedAddress,
                                 bool HasRequiresUnifiedSharedMemory,
                                 bool HasRequiresDynamicAllocators);

  // Getters functions that assert if the required values are not present.
  bool isTargetDevice() const {
    assert(IsTargetDevice.has_value() && "IsTargetDevice is not set");
    return *IsTargetDevice;
  }

  bool isGPU() const {
    assert(IsGPU.has_value() && "IsGPU is not set");
    return *IsGPU;
  }

  bool openMPOffloadMandatory() const {
    assert(OpenMPOffloadMandatory.has_value() &&
           "OpenMPOffloadMandatory is not set");
    return *OpenMPOffloadMandatory;
  }

  omp::GV getGridValue() const {
    assert(GridValue.has_value() && "GridValue is not set");
    return *GridValue;
  }

  unsigned getDefaultTargetAS() const { return DefaultTargetAS; }

  bool hasNoSignedWrap() const { return NoSignedWrap.value_or(false); }
  void setNoSignedWrap(bool Value) { NoSignedWrap = Value; }

  CallingConv::ID getRuntimeCC() const { return RuntimeCC; }

  bool hasRequiresFlags() const { return RequiresFlags; }
  LLVM_ABI bool hasRequiresReverseOffload() const;
  LLVM_ABI bool hasRequiresUnifiedAddress() const;
  LLVM_ABI bool hasRequiresUnifiedSharedMemory() const;
  LLVM_ABI bool hasRequiresDynamicAllocators() const;

  /// Returns requires directive clauses as flags compatible with those expected
  /// by libomptarget.
  LLVM_ABI int64_t getRequiresFlags() const;

  // Returns the FirstSeparator if set, otherwise use the default separator
  // depending on isGPU
  StringRef firstSeparator() const {
    if (FirstSeparator.has_value())
      return *FirstSeparator;
    if (isGPU())
      return "_";
    return ".";
  }

  // Returns the Separator if set, otherwise use the default separator depending
  // on isGPU
  StringRef separator() const {
    if (Separator.has_value())
      return *Separator;
    if (isGPU())
      return "$";
    return ".";
  }

  void setIsTargetDevice(bool Value) { IsTargetDevice = Value; }
  void setIsGPU(bool Value) { IsGPU = Value; }
  void setEmitLLVMUsed(bool Value = true) { EmitLLVMUsedMetaInfo = Value; }
  void setOpenMPOffloadMandatory(bool Value) { OpenMPOffloadMandatory = Value; }
  void setFirstSeparator(StringRef FS) { FirstSeparator = FS; }
  void setSeparator(StringRef S) { Separator = S; }
  void setGridValue(omp::GV G) { GridValue = G; }
  void setDefaultTargetAS(unsigned AS) { DefaultTargetAS = AS; }
  void setRuntimeCC(CallingConv::ID CC) { RuntimeCC = CC; }

  LLVM_ABI void setHasRequiresReverseOffload(bool Value);
  LLVM_ABI void setHasRequiresUnifiedAddress(bool Value);
  LLVM_ABI void setHasRequiresUnifiedSharedMemory(bool Value);
  LLVM_ABI void setHasRequiresDynamicAllocators(bool Value);

private:
  /// Flags for specifying which requires directive clauses are present.
  int64_t RequiresFlags;
};

/// Data structure to contain the information needed to uniquely identify
/// a target entry.
struct TargetRegionEntryInfo {
  /// The prefix used for kernel names.
  static constexpr const char *KernelNamePrefix = "__omp_offloading_";

  std::string ParentName;
  unsigned DeviceID;
  unsigned FileID;
  unsigned Line;
  unsigned Count;

  TargetRegionEntryInfo() : DeviceID(0), FileID(0), Line(0), Count(0) {}
  TargetRegionEntryInfo(StringRef ParentName, unsigned DeviceID,
                        unsigned FileID, unsigned Line, unsigned Count = 0)
      : ParentName(ParentName), DeviceID(DeviceID), FileID(FileID), Line(Line),
        Count(Count) {}

  LLVM_ABI static void
  getTargetRegionEntryFnName(SmallVectorImpl<char> &Name, StringRef ParentName,
                             unsigned DeviceID, unsigned FileID, unsigned Line,
                             unsigned Count);

  bool operator<(const TargetRegionEntryInfo &RHS) const {
    return std::make_tuple(ParentName, DeviceID, FileID, Line, Count) <
           std::make_tuple(RHS.ParentName, RHS.DeviceID, RHS.FileID, RHS.Line,
                           RHS.Count);
  }
};

/// Class that manages information about offload code regions and data
class OffloadEntriesInfoManager {
  /// Number of entries registered so far.
  OpenMPIRBuilder *OMPBuilder;
  unsigned OffloadingEntriesNum = 0;

public:
  /// Base class of the entries info.
  class OffloadEntryInfo {
  public:
    /// Kind of a given entry.
    enum OffloadingEntryInfoKinds : unsigned {
      /// Entry is a target region.
      OffloadingEntryInfoTargetRegion = 0,
      /// Entry is a declare target variable.
      OffloadingEntryInfoDeviceGlobalVar = 1,
      /// Invalid entry info.
      OffloadingEntryInfoInvalid = ~0u
    };

  protected:
    OffloadEntryInfo() = delete;
    explicit OffloadEntryInfo(OffloadingEntryInfoKinds Kind) : Kind(Kind) {}
    explicit OffloadEntryInfo(OffloadingEntryInfoKinds Kind, unsigned Order,
                              uint32_t Flags)
        : Flags(Flags), Order(Order), Kind(Kind) {}
    ~OffloadEntryInfo() = default;

  public:
    bool isValid() const { return Order != ~0u; }
    unsigned getOrder() const { return Order; }
    OffloadingEntryInfoKinds getKind() const { return Kind; }
    uint32_t getFlags() const { return Flags; }
    void setFlags(uint32_t NewFlags) { Flags = NewFlags; }
    Constant *getAddress() const { return cast_or_null<Constant>(Addr); }
    void setAddress(Constant *V) {
      assert(!Addr.pointsToAliveValue() && "Address has been set before!");
      Addr = V;
    }
    static bool classof(const OffloadEntryInfo *Info) { return true; }

  private:
    /// Address of the entity that has to be mapped for offloading.
    WeakTrackingVH Addr;

    /// Flags associated with the device global.
    uint32_t Flags = 0u;

    /// Order this entry was emitted.
    unsigned Order = ~0u;

    OffloadingEntryInfoKinds Kind = OffloadingEntryInfoInvalid;
  };

  /// Return true if a there are no entries defined.
  LLVM_ABI bool empty() const;
  /// Return number of entries defined so far.
  unsigned size() const { return OffloadingEntriesNum; }

  OffloadEntriesInfoManager(OpenMPIRBuilder *builder) : OMPBuilder(builder) {}

  //
  // Target region entries related.
  //

  /// Kind of the target registry entry.
  enum OMPTargetRegionEntryKind : uint32_t {
    /// Mark the entry as target region.
    OMPTargetRegionEntryTargetRegion = 0x0,
  };

  /// Target region entries info.
  class OffloadEntryInfoTargetRegion final : public OffloadEntryInfo {
    /// Address that can be used as the ID of the entry.
    Constant *ID = nullptr;

  public:
    OffloadEntryInfoTargetRegion()
        : OffloadEntryInfo(OffloadingEntryInfoTargetRegion) {}
    explicit OffloadEntryInfoTargetRegion(unsigned Order, Constant *Addr,
                                          Constant *ID,
                                          OMPTargetRegionEntryKind Flags)
        : OffloadEntryInfo(OffloadingEntryInfoTargetRegion, Order, Flags),
          ID(ID) {
      setAddress(Addr);
    }

    Constant *getID() const { return ID; }
    void setID(Constant *V) {
      assert(!ID && "ID has been set before!");
      ID = V;
    }
    static bool classof(const OffloadEntryInfo *Info) {
      return Info->getKind() == OffloadingEntryInfoTargetRegion;
    }
  };

  /// Initialize target region entry.
  /// This is ONLY needed for DEVICE compilation.
  LLVM_ABI void
  initializeTargetRegionEntryInfo(const TargetRegionEntryInfo &EntryInfo,
                                  unsigned Order);
  /// Register target region entry.
  LLVM_ABI void registerTargetRegionEntryInfo(TargetRegionEntryInfo EntryInfo,
                                              Constant *Addr, Constant *ID,
                                              OMPTargetRegionEntryKind Flags);
  /// Return true if a target region entry with the provided information
  /// exists.
  LLVM_ABI bool hasTargetRegionEntryInfo(TargetRegionEntryInfo EntryInfo,
                                         bool IgnoreAddressId = false) const;

  // Return the Name based on \a EntryInfo using the next available Count.
  LLVM_ABI void
  getTargetRegionEntryFnName(SmallVectorImpl<char> &Name,
                             const TargetRegionEntryInfo &EntryInfo);

  /// brief Applies action \a Action on all registered entries.
  typedef function_ref<void(const TargetRegionEntryInfo &EntryInfo,
                            const OffloadEntryInfoTargetRegion &)>
      OffloadTargetRegionEntryInfoActTy;
  LLVM_ABI void
  actOnTargetRegionEntriesInfo(const OffloadTargetRegionEntryInfoActTy &Action);

  //
  // Device global variable entries related.
  //

  /// Kind of the global variable entry..
  enum OMPTargetGlobalVarEntryKind : uint32_t {
    /// Mark the entry as a to declare target.
    OMPTargetGlobalVarEntryTo = 0x0,
    /// Mark the entry as a to declare target link.
    OMPTargetGlobalVarEntryLink = 0x1,
    /// Mark the entry as a declare target enter.
    OMPTargetGlobalVarEntryEnter = 0x2,
    /// Mark the entry as having no declare target entry kind.
    OMPTargetGlobalVarEntryNone = 0x3,
    /// Mark the entry as a declare target indirect global.
    OMPTargetGlobalVarEntryIndirect = 0x8,
    /// Mark the entry as a register requires global.
    OMPTargetGlobalRegisterRequires = 0x10,
    /// Mark the entry as a declare target indirect vtable.
    OMPTargetGlobalVarEntryIndirectVTable = 0x20,
  };

  /// Kind of device clause for declare target variables
  /// and functions
  /// NOTE: Currently not used as a part of a variable entry
  /// used for Flang and Clang to interface with the variable
  /// related registration functions
  enum OMPTargetDeviceClauseKind : uint32_t {
    /// The target is marked for all devices
    OMPTargetDeviceClauseAny = 0x0,
    /// The target is marked for non-host devices
    OMPTargetDeviceClauseNoHost = 0x1,
    /// The target is marked for host devices
    OMPTargetDeviceClauseHost = 0x2,
    /// The target is marked as having no clause
    OMPTargetDeviceClauseNone = 0x3
  };

  /// Device global variable entries info.
  class OffloadEntryInfoDeviceGlobalVar final : public OffloadEntryInfo {
    /// Type of the global variable.
    int64_t VarSize = 0;
    GlobalValue::LinkageTypes Linkage = GlobalValue::ExternalLinkage;
    const std::string VarName;

  public:
    OffloadEntryInfoDeviceGlobalVar()
        : OffloadEntryInfo(OffloadingEntryInfoDeviceGlobalVar) {}
    explicit OffloadEntryInfoDeviceGlobalVar(unsigned Order,
                                             OMPTargetGlobalVarEntryKind Flags)
        : OffloadEntryInfo(OffloadingEntryInfoDeviceGlobalVar, Order, Flags) {}
    explicit OffloadEntryInfoDeviceGlobalVar(unsigned Order, Constant *Addr,
                                             int64_t VarSize,
                                             OMPTargetGlobalVarEntryKind Flags,
                                             GlobalValue::LinkageTypes Linkage,
                                             const std::string &VarName)
        : OffloadEntryInfo(OffloadingEntryInfoDeviceGlobalVar, Order, Flags),
          VarSize(VarSize), Linkage(Linkage), VarName(VarName) {
      setAddress(Addr);
    }

    int64_t getVarSize() const { return VarSize; }
    StringRef getVarName() const { return VarName; }
    void setVarSize(int64_t Size) { VarSize = Size; }
    GlobalValue::LinkageTypes getLinkage() const { return Linkage; }
    void setLinkage(GlobalValue::LinkageTypes LT) { Linkage = LT; }
    static bool classof(const OffloadEntryInfo *Info) {
      return Info->getKind() == OffloadingEntryInfoDeviceGlobalVar;
    }
  };

  /// Initialize device global variable entry.
  /// This is ONLY used for DEVICE compilation.
  LLVM_ABI void initializeDeviceGlobalVarEntryInfo(
      StringRef Name, OMPTargetGlobalVarEntryKind Flags, unsigned Order);

  /// Register device global variable entry.
  LLVM_ABI void registerDeviceGlobalVarEntryInfo(
      StringRef VarName, Constant *Addr, int64_t VarSize,
      OMPTargetGlobalVarEntryKind Flags, GlobalValue::LinkageTypes Linkage);
  /// Checks if the variable with the given name has been registered already.
  bool hasDeviceGlobalVarEntryInfo(StringRef VarName) const {
    return OffloadEntriesDeviceGlobalVar.count(VarName) > 0;
  }
  /// Applies action \a Action on all registered entries.
  typedef function_ref<void(StringRef, const OffloadEntryInfoDeviceGlobalVar &)>
      OffloadDeviceGlobalVarEntryInfoActTy;
  LLVM_ABI void actOnDeviceGlobalVarEntriesInfo(
      const OffloadDeviceGlobalVarEntryInfoActTy &Action);

private:
  /// Return the count of entries at a particular source location.
  unsigned
  getTargetRegionEntryInfoCount(const TargetRegionEntryInfo &EntryInfo) const;

  /// Update the count of entries at a particular source location.
  void
  incrementTargetRegionEntryInfoCount(const TargetRegionEntryInfo &EntryInfo);

  static TargetRegionEntryInfo
  getTargetRegionEntryCountKey(const TargetRegionEntryInfo &EntryInfo) {
    return TargetRegionEntryInfo(EntryInfo.ParentName, EntryInfo.DeviceID,
                                 EntryInfo.FileID, EntryInfo.Line, 0);
  }

  // Count of entries at a location.
  std::map<TargetRegionEntryInfo, unsigned> OffloadEntriesTargetRegionCount;

  // Storage for target region entries kind.
  typedef std::map<TargetRegionEntryInfo, OffloadEntryInfoTargetRegion>
      OffloadEntriesTargetRegionTy;
  OffloadEntriesTargetRegionTy OffloadEntriesTargetRegion;
  /// Storage for device global variable entries kind. The storage is to be
  /// indexed by mangled name.
  typedef StringMap<OffloadEntryInfoDeviceGlobalVar>
      OffloadEntriesDeviceGlobalVarTy;
  OffloadEntriesDeviceGlobalVarTy OffloadEntriesDeviceGlobalVar;
};

namespace omp {
/// Hints attached to atomicrmw instructions emitted for atomic constructs.
struct AtomicControl {
  /// The atomic may flush denormals.
  bool IgnoreDenormalMode = false;
  /// X may be in fine-grained memory.
  bool FineGrainedMemory = true;
  /// X may be in remote memory.
  bool RemoteMemory = true;
};
} // namespace omp

/// An interface to create LLVM-IR for OpenMP directives.
///
/// Each OpenMP directive has a corresponding public generator method.
class OpenMPIRBuilder {
public:
  /// Create a new OpenMPIRBuilder operating on the given module \p M. This will
  /// not have an effect on \p M (see initialize)
  OpenMPIRBuilder(Module &M)
      : M(M), Builder(M), OffloadInfoManager(this), T(M.getTargetTriple()),
        IsFinalized(false) {
    Builder.disableGEPCanonicalization();
  }
  LLVM_ABI ~OpenMPIRBuilder();

  class AtomicInfo : public llvm::AtomicInfo {
    llvm::Value *AtomicVar;

  public:
    AtomicInfo(IRBuilder<> *Builder, llvm::Type *Ty, uint64_t AtomicSizeInBits,
               uint64_t ValueSizeInBits, llvm::Align AtomicAlign,
               llvm::Align ValueAlign, bool UseLibcall,
               IRBuilderBase::InsertPoint AllocaIP, llvm::Value *AtomicVar)
        : llvm::AtomicInfo(Builder, Ty, AtomicSizeInBits, ValueSizeInBits,
                           AtomicAlign, ValueAlign, UseLibcall, AllocaIP),
          AtomicVar(AtomicVar) {}

    llvm::Value *getAtomicPointer() const override { return AtomicVar; }
    void decorateWithTBAA(llvm::Instruction *I) override {}
    llvm::AllocaInst *CreateAlloca(llvm::Type *Ty,
                                   const llvm::Twine &Name) const override {
      llvm::AllocaInst *allocaInst = Builder->CreateAlloca(Ty);
      allocaInst->setName(Name);
      return allocaInst;
    }
  };
  /// Initialize the internal state, this will put structures types and
  /// potentially other helpers into the underlying module. Must be called
  /// before any other method and only once! This internal state includes types
  /// used in the OpenMPIRBuilder generated from OMPKinds.def.
  LLVM_ABI void initialize();

  void setConfig(OpenMPIRBuilderConfig C) { Config = C; }

  /// Finalize the underlying module, e.g., by outlining regions.
  /// \param Fn                    The function to be finalized. If not used,
  ///                              all functions are finalized.
  LLVM_ABI void finalize(Function *Fn = nullptr);

  /// Check whether the finalize function has already run
  /// \return true if the finalize function has already run
  LLVM_ABI bool isFinalized();

  /// Add attributes known for \p FnID to \p Fn.
  LLVM_ABI void addAttributes(omp::RuntimeFunction FnID, Function &Fn);

  /// Type used throughout for insertion points.
  using InsertPointTy = IRBuilder<>::InsertPoint;

  /// Type used to represent an insertion point or an error value.
  using InsertPointOrErrorTy = Expected<InsertPointTy>;

  /// Get the create a name using the platform specific separators.
  /// \param Parts parts of the final name that needs separation
  /// The created name has a first separator between the first and second part
  /// and a second separator between all other parts.
  /// E.g. with FirstSeparator "$" and Separator "." and
  /// parts: "p1", "p2", "p3", "p4"
  /// The resulting name is "p1$p2.p3.p4"
  /// The separators are retrieved from the OpenMPIRBuilderConfig.
  LLVM_ABI std::string
  createPlatformSpecificName(ArrayRef<StringRef> Parts) const;

  /// Callback type for variable finalization (think destructors).
  ///
  /// \param CodeGenIP is the insertion point at which the finalization code
  ///                  should be placed.
  ///
  /// A finalize callback knows about all objects that need finalization, e.g.
  /// destruction, when the scope of the currently generated construct is left
  /// at the time, and location, the callback is invoked.
  using FinalizeCallbackTy = std::function<Error(InsertPointTy CodeGenIP)>;

  struct FinalizationInfo {
    FinalizationInfo(FinalizeCallbackTy FiniCB, omp::Directive DK,
                     bool IsCancellable)
        : DK(DK), IsCancellable(IsCancellable), FiniCB(std::move(FiniCB)) {}
    /// The directive kind of the innermost directive that has an associated
    /// region which might require finalization when it is left.
    const omp::Directive DK;

    /// Flag to indicate if the directive is cancellable.
    const bool IsCancellable;

    /// The basic block to which control should be transferred to
    /// implement the FiniCB. Memoized to avoid generating finalization
    /// multiple times.
    LLVM_ABI Expected<BasicBlock *> getFiniBB(IRBuilderBase &Builder);

    /// For cases where there is an unavoidable existing finalization block
    /// (e.g. loop finialization after omp sections). The existing finalization
    /// block must not contain any non-finalization code.
    LLVM_ABI Error mergeFiniBB(IRBuilderBase &Builder,
                               BasicBlock *ExistingFiniBB);

  private:
    /// Access via getFiniBB.
    BasicBlock *FiniBB = nullptr;

    /// The finalization callback provided by the last in-flight invocation of
    /// createXXXX for the directive of kind DK.
    FinalizeCallbackTy FiniCB;
  };

  /// Push a finalization callback on the finalization stack.
  ///
  /// NOTE: Temporary solution until Clang CG is gone.
  void pushFinalizationCB(const FinalizationInfo &FI) {
    FinalizationStack.push_back(FI);
  }

  /// Pop the last finalization callback from the finalization stack.
  ///
  /// NOTE: Temporary solution until Clang CG is gone.
  void popFinalizationCB() { FinalizationStack.pop_back(); }

  /// Callback type for body (=inner region) code generation
  ///
  /// The callback takes code locations as arguments, each describing a
  /// location where additional instructions can be inserted.
  ///
  /// The CodeGenIP may be in the middle of a basic block or point to the end of
  /// it. The basic block may have a terminator or be degenerate. The callback
  /// function may just insert instructions at that position, but also split the
  /// block (without the Before argument of BasicBlock::splitBasicBlock such
  /// that the identify of the split predecessor block is preserved) and insert
  /// additional control flow, including branches that do not lead back to what
  /// follows the CodeGenIP. Note that since the callback is allowed to split
  /// the block, callers must assume that InsertPoints to positions in the
  /// BasicBlock after CodeGenIP including CodeGenIP itself are invalidated. If
  /// such InsertPoints need to be preserved, it can split the block itself
  /// before calling the callback.
  ///
  /// AllocaIP and CodeGenIP must not point to the same position.
  ///
  /// \param AllocaIP   is the insertion point at which new allocations should
  ///                   be placed. The BasicBlock it is pointing to must not be
  ///                   split.
  /// \param CodeGenIP  is the insertion point at which the body code should be
  ///                   placed.
  /// \param DeallocBlocks is the list of insertion blocks where explicit
  ///                      deallocations, if needed, should be placed.
  /// \return an error, if any were triggered during execution.
  using BodyGenCallbackTy =
      function_ref<Error(InsertPointTy AllocaIP, InsertPointTy CodeGenIP,
                         ArrayRef<BasicBlock *> DeallocBlocks)>;

  /// Callback type for task duplication function code generation. This is the
  /// task duplication function passed to __kmpc_taskloop. It is expected that
  /// this function will set up (first)private variables in the duplicated task
  /// which have non-trivial (copy-)constructors. Insertion points are handled
  /// the same way as for BodyGenCallbackTy.
  ///
  /// \ref createTaskloop lays out the task's auxiliary data structure as:
  /// `{ lower bound, upper bound, step, data... }`. DestPtr and SrcPtr point
  /// to this data.
  ///
  /// It is acceptable for the callback to be set to nullptr. In that case no
  /// function will be generated and nullptr will be passed as the task
  /// duplication function to __kmpc_taskloop.
  ///
  /// \param AllocaIP is the insertion point at which new alloca instructions
  ///                 should be placed. The BasicBlock it is pointing to must
  ///                 not be split.
  /// \param CodeGenIP is the insertion point at which the body code should be
  ///                  placed.
  /// \param DestPtr This is a pointer to data inside the newly duplicated
  ///                task's auxiliary data structure (allocated after the task
  ///                descriptor.)
  /// \param SrcPtr This is a pointer to data inside the original task's
  ///               auxiliary data structure (allocated after the task
  ///               descriptor.)
  ///
  /// \return The insertion point immediately after the generated code, or an
  /// error if any occured.
  using TaskDupCallbackTy = function_ref<Expected<InsertPointTy>(
      InsertPointTy AllocaIP, InsertPointTy CodeGenIP, Value *DestPtr,
      Value *SrcPtr)>;

  // This is created primarily for sections construct as llvm::function_ref
  // (BodyGenCallbackTy) is not storable (as described in the comments of
  // function_ref class - function_ref contains non-ownable reference
  // to the callable.
  ///
  /// \return an error, if any were triggered during execution.
  using StorableBodyGenCallbackTy =
      std::function<Error(InsertPointTy AllocaIP, InsertPointTy CodeGenIP,
                          ArrayRef<BasicBlock *> DeallocBlocks)>;

  /// Callback type for loop body code generation.
  ///
  /// \param CodeGenIP is the insertion point where the loop's body code must be
  ///                  placed. This will be a dedicated BasicBlock with a
  ///                  conditional branch from the loop condition check and
  ///                  terminated with an unconditional branch to the loop
  ///                  latch.
  /// \param IndVar    is the induction variable usable at the insertion point.
  ///
  /// \return an error, if any were triggered during execution.
  using LoopBodyGenCallbackTy =
      function_ref<Error(InsertPointTy CodeGenIP, Value *IndVar)>;

  /// Callback type for variable privatization (think copy & default
  /// constructor).
  ///
  /// \param AllocaIP is the insertion point at which new alloca instructions
  ///                 should be placed.
  /// \param CodeGenIP is the insertion point at which the privatization code
  ///                  should be placed.
  /// \param Original The value being copied/created, should not be used in the
  ///                 generated IR.
  /// \param Inner The equivalent of \p Original that should be used in the
  ///              generated IR; this is equal to \p Original if the value is
  ///              a pointer and can thus be passed directly, otherwise it is
  ///              an equivalent but different value.
  /// \param ReplVal The replacement value, thus a copy or new created version
  ///                of \p Inner.
  ///
  /// \returns The new insertion point where code generation continues and
  ///          \p ReplVal the replacement value.
  using PrivatizeCallbackTy = function_ref<InsertPointOrErrorTy(
      InsertPointTy AllocaIP, InsertPointTy CodeGenIP, Value &Original,
      Value &Inner, Value *&ReplVal)>;

  /// Description of a LLVM-IR insertion point (IP) and a debug/source location
  /// (filename, line, column, ...).
  struct LocationDescription {
    LocationDescription(const IRBuilderBase &IRB)
        : IP(IRB.saveIP()), DL(IRB.getCurrentDebugLocation()) {}
    LocationDescription(const InsertPointTy &IP, const DebugLoc &DL)
        : IP(IP), DL(DL) {}
    InsertPointTy IP;
    DebugLoc DL;
  };

  /// Emitter methods for OpenMP directives.
  ///
  ///{

  /// Generator for '#omp barrier'
  ///
  /// \param Loc The location where the barrier directive was encountered.
  /// \param Kind The kind of directive that caused the barrier.
  /// \param ForceSimpleCall Flag to force a simple (=non-cancellation) barrier.
  /// \param CheckCancelFlag Flag to indicate a cancel barrier return value
  ///                        should be checked and acted upon.
  /// \param ThreadID Optional parameter to pass in any existing ThreadID value.
  ///
  /// \returns The insertion point after the barrier.
  LLVM_ABI InsertPointOrErrorTy createBarrier(const LocationDescription &Loc,
                                              omp::Directive Kind,
                                              bool ForceSimpleCall = false,
                                              bool CheckCancelFlag = true);

  /// Generator for '#omp cancel'
  ///
  /// \param Loc The location where the directive was encountered.
  /// \param IfCondition The evaluated 'if' clause expression, if any.
  /// \param CanceledDirective The kind of directive that is cancled.
  ///
  /// \returns The insertion point after the barrier.
  LLVM_ABI InsertPointOrErrorTy createCancel(const LocationDescription &Loc,
                                             Value *IfCondition,
                                             omp::Directive CanceledDirective);

  /// Generator for '#omp cancellation point'
  ///
  /// \param Loc The location where the directive was encountered.
  /// \param CanceledDirective The kind of directive that is cancled.
  ///
  /// \returns The insertion point after the barrier.
  LLVM_ABI InsertPointOrErrorTy createCancellationPoint(
      const LocationDescription &Loc, omp::Directive CanceledDirective);

  /// Creates a ScanInfo object, allocates and returns the pointer.
  LLVM_ABI Expected<ScanInfo *> scanInfoInitialize();

  /// Generator for '#omp parallel'
  ///
  /// \param Loc The insert and source location description.
  /// \param AllocaIP The insertion point to be used for allocations.
  /// \param DeallocBlocks The insertion blocks to be used for explicit
  /// deallocations, if needed.
  /// \param BodyGenCB Callback that will generate the region code.
  /// \param PrivCB Callback to copy a given variable (think copy constructor).
  /// \param FiniCB Callback to finalize variable copies.
  /// \param IfCondition The evaluated 'if' clause expression, if any.
  /// \param NumThreads The evaluated 'num_threads' clause expression, if any.
  /// \param ProcBind The value of the 'proc_bind' clause (see ProcBindKind).
  /// \param IsCancellable Flag to indicate a cancellable parallel region.
  ///
  /// \returns The insertion position *after* the parallel.
  LLVM_ABI InsertPointOrErrorTy createParallel(
      const LocationDescription &Loc, InsertPointTy AllocaIP,
      ArrayRef<BasicBlock *> DeallocBlocks, BodyGenCallbackTy BodyGenCB,
      PrivatizeCallbackTy PrivCB, FinalizeCallbackTy FiniCB, Value *IfCondition,
      Value *NumThreads, omp::ProcBindKind ProcBind, bool IsCancellable);

  /// Generator for the control flow structure of an OpenMP canonical loop.
  ///
  /// This generator operates on the logical iteration space of the loop, i.e.
  /// the caller only has to provide a loop trip count of the loop as defined by
  /// base language semantics. The trip count is interpreted as an unsigned
  /// integer. The induction variable passed to \p BodyGenCB will be of the same
  /// type and run from 0 to \p TripCount - 1. It is up to the callback to
  /// convert the logical iteration variable to the loop counter variable in the
  /// loop body.
  ///
  /// \param Loc       The insert and source location description. The insert
  ///                  location can be between two instructions or the end of a
  ///                  degenerate block (e.g. a BB under construction).
  /// \param BodyGenCB Callback that will generate the loop body code.
  /// \param TripCount Number of iterations the loop body is executed.
  /// \param Name      Base name used to derive BB and instruction names.
  ///
  /// \returns An object representing the created control flow structure which
  ///          can be used for loop-associated directives.
  LLVM_ABI Expected<CanonicalLoopInfo *>
  createCanonicalLoop(const LocationDescription &Loc,
                      LoopBodyGenCallbackTy BodyGenCB, Value *TripCount,
                      const Twine &Name = "loop");

  /// Generator for the control flow structure of an OpenMP canonical loops if
  /// the parent directive has an `inscan` modifier specified.
  /// If the `inscan` modifier is specified, the region of the parent is
  /// expected to have a `scan` directive. Based on the clauses in
  /// scan directive, the body of the loop is split into two loops: Input loop
  /// and Scan Loop. Input loop contains the code generated for input phase of
  /// scan and Scan loop contains the code generated for scan phase of scan.
  /// From the bodyGen callback of these loops, `createScan` would be called
  /// when a scan directive is encountered from the loop body. `createScan`
  /// based on whether 1. inclusive or exclusive scan is specified and, 2. input
  /// loop or scan loop is generated, lowers the body of the for loop
  /// accordingly.
  ///
  /// \param Loc       The insert and source location description.
  /// \param BodyGenCB Callback that will generate the loop body code.
  /// \param Start     Value of the loop counter for the first iterations.
  /// \param Stop      Loop counter values past this will stop the loop.
  /// \param Step      Loop counter increment after each iteration; negative
  ///                  means counting down.
  /// \param IsSigned  Whether Start, Stop and Step are signed integers.
  /// \param InclusiveStop Whether \p Stop itself is a valid value for the loop
  ///                      counter.
  /// \param ComputeIP Insertion point for instructions computing the trip
  ///                  count. Can be used to ensure the trip count is available
  ///                  at the outermost loop of a loop nest. If not set,
  ///                  defaults to the preheader of the generated loop.
  /// \param Name      Base name used to derive BB and instruction names.
  /// \param ScanRedInfo Pointer to the ScanInfo objected created using
  ///                  `ScanInfoInitialize`.
  ///
  /// \returns A vector containing Loop Info of Input Loop and Scan Loop.
  LLVM_ABI Expected<SmallVector<llvm::CanonicalLoopInfo *>>
  createCanonicalScanLoops(const LocationDescription &Loc,
                           LoopBodyGenCallbackTy BodyGenCB, Value *Start,
                           Value *Stop, Value *Step, bool IsSigned,
                           bool InclusiveStop, InsertPointTy ComputeIP,
                           const Twine &Name, ScanInfo *ScanRedInfo);

  /// Calculate the trip count of a canonical loop.
  ///
  /// This allows specifying user-defined loop counter values using increment,
  /// upper- and lower bounds. To disambiguate the terminology when counting
  /// downwards, instead of lower bounds we use \p Start for the loop counter
  /// value in the first body iteration.
  ///
  /// Consider the following limitations:
  ///
  ///  * A loop counter space over all integer values of its bit-width cannot be
  ///    represented. E.g using uint8_t, its loop trip count of 256 cannot be
  ///    stored into an 8 bit integer):
  ///
  ///      DO I = 0, 255, 1
  ///
  ///  * Unsigned wrapping is only supported when wrapping only "once"; E.g.
  ///    effectively counting downwards:
  ///
  ///      for (uint8_t i = 100u; i > 0; i += 127u)
  ///
  ///
  /// TODO: May need to add additional parameters to represent:
  ///
  ///  * Allow representing downcounting with unsigned integers.
  ///
  ///  * Sign of the step and the comparison operator might disagree:
  ///
  ///      for (int i = 0; i < 42; i -= 1u)
  ///
  /// \param Loc       The insert and source location description.
  /// \param Start     Value of the loop counter for the first iterations.
  /// \param Stop      Loop counter values past this will stop the loop.
  /// \param Step      Loop counter increment after each iteration; negative
  ///                  means counting down.
  /// \param IsSigned  Whether Start, Stop and Step are signed integers.
  /// \param InclusiveStop Whether \p Stop itself is a valid value for the loop
  ///                      counter.
  /// \param Name      Base name used to derive instruction names.
  ///
  /// \returns The value holding the calculated trip count.
  LLVM_ABI Value *calculateCanonicalLoopTripCount(
      const LocationDescription &Loc, Value *Start, Value *Stop, Value *Step,
      bool IsSigned, bool InclusiveStop, const Twine &Name = "loop");

  /// Generator for the control flow structure of an OpenMP canonical loop.
  ///
  /// Instead of a logical iteration space, this allows specifying user-defined
  /// loop counter values using increment, upper- and lower bounds. To
  /// disambiguate the terminology when counting downwards, instead of lower
  /// bounds we use \p Start for the loop counter value in the first body
  ///
  /// It calls \see calculateCanonicalLoopTripCount for trip count calculations,
  /// so limitations of that method apply here as well.
  ///
  /// \param Loc       The insert and source location description.
  /// \param BodyGenCB Callback that will generate the loop body code.
  /// \param Start     Value of the loop counter for the first iterations.
  /// \param Stop      Loop counter values past this will stop the loop.
  /// \param Step      Loop counter increment after each iteration; negative
  ///                  means counting down.
  /// \param IsSigned  Whether Start, Stop and Step are signed integers.
  /// \param InclusiveStop Whether \p Stop itself is a valid value for the loop
  ///                      counter.
  /// \param ComputeIP Insertion point for instructions computing the trip
  ///                  count. Can be used to ensure the trip count is available
  ///                  at the outermost loop of a loop nest. If not set,
  ///                  defaults to the preheader of the generated loop.
  /// \param Name      Base name used to derive BB and instruction names.
  /// \param InScan    Whether loop has a scan reduction specified.
  /// \param ScanRedInfo  Pointer to the ScanInfo objected created using
  ///                  `ScanInfoInitialize`.
  ///
  /// \returns An object representing the created control flow structure which
  ///          can be used for loop-associated directives.
  LLVM_ABI Expected<CanonicalLoopInfo *> createCanonicalLoop(
      const LocationDescription &Loc, LoopBodyGenCallbackTy BodyGenCB,
      Value *Start, Value *Stop, Value *Step, bool IsSigned, bool InclusiveStop,
      InsertPointTy ComputeIP = {}, const Twine &Name = "loop",
      bool InScan = false, ScanInfo *ScanRedInfo = nullptr);

  /// Strategy used to derive the original induction variables after collapse.
  using CollapseIVMapping = OpenMPIRBuilderConfig::CollapseIVMapping;

  /// Collapse a loop nest using Config.CollapseMapping.
  /// Two mappings are supported: DivMod and Virtual.
  ///
  /// The DivMod mapping works as follows.
  ///
  /// Merges loops of a loop nest into a single CanonicalLoopNest representation
  /// that has the same number of innermost loop iterations as the origin loop
  /// nest. The induction variables of the input loops are derived from the
  /// collapsed loop's induction variable. This is intended to be used to
  /// implement OpenMP's collapse clause. Before applying a directive,
  /// collapseLoops normalizes a loop nest to contain only a single loop and the
  /// directive's implementation does not need to handle multiple loops itself.
  /// This does not remove the need to handle all loop nest handling by
  /// directives, such as the ordered(<n>) clause or the simd schedule-clause
  /// modifier of the worksharing-loop directive.
  ///
  /// Example:
  /// \code
  ///   for (int i = 0; i < 7; ++i) // Canonical loop "i"
  ///     for (int j = 0; j < 9; ++j) // Canonical loop "j"
  ///       body(i, j);
  /// \endcode
  ///
  /// After collapsing with Loops={i,j}, the loop is changed to
  /// \code
  ///   for (int ij = 0; ij < 63; ++ij) {
  ///     int i = ij / 9;
  ///     int j = ij % 9;
  ///     body(i, j);
  ///   }
  /// \endcode
  ///
  /// In the current implementation, the following limitations apply:
  ///
  ///  * All input loops have an induction variable of the same type.
  ///
  ///  * The collapsed loop will have the same trip count integer type as the
  ///    input loops. Therefore it is possible that the collapsed loop cannot
  ///    represent all iterations of the input loops. For instance, assuming a
  ///    32 bit integer type, and two input loops both iterating 2^16 times, the
  ///    theoretical trip count of the collapsed loop would be 2^32 iteration,
  ///    which cannot be represented in an 32-bit integer. Behavior is undefined
  ///    in this case.
  ///
  ///  * The trip counts of every input loop must be available at \p ComputeIP.
  ///    Non-rectangular loops are not yet supported.
  ///
  ///  * At each nest level, code between a surrounding loop and its nested loop
  ///    is hoisted into the loop body, and such code will be executed more
  ///    often than before collapsing (or not at all if any inner loop iteration
  ///    has a trip count of 0). This is permitted by the OpenMP specification.
  ///
  /// The Virtual mapping retains the nest. Threads receive ranges of one
  /// unsigned logical index spanning inner-loop invocations. For [b,b+n),
  /// decode the start once and use a remaining-iteration budget:
  ///
  ///     if (n != 0) {
  ///       unsigned remaining = n + b % 9;
  ///       for (unsigned i = b / 9, start = b % 9; i < 7; ++i, start = 0) {
  ///         for (unsigned j = start; j < min(remaining, 9u); ++j)
  ///           body(i, j);
  ///         if (remaining <= 9) break;
  ///         remaining -= 9;
  ///       }
  ///     }
  ///
  /// Virtual shares DivMod's type and trip-count limits. Intervening code stays
  /// at its level, once per range touching that row; empty ranges skip it.
  /// Two loops and direct body-to-preheader/after-to-latch edges
  /// are required. Controls must retain form and be unobserved after the nest.
  /// Only host static worksharing without chunk or ordered is supported.
  /// SIMD, transforms of the result and logical body/IV access are unsupported.
  /// MLIR falls back to DivMod; API callers must choose a supported mapping.
  ///
  /// \param DL        Debug location for instructions added for collapsing,
  ///                  such as instructions to compute/derive the input loop's
  ///                  induction variables.
  /// \param Loops     Loops in the loop nest to collapse. Loops are specified
  ///                  from outermost-to-innermost and every control flow of a
  ///                  loop's body must pass through its directly nested loop.
  /// \param ComputeIP Where additional instruction that compute the collapsed
  ///                  trip count. If not set, defaults to before the generated
  ///                  loop.
  ///
  /// \returns The CanonicalLoopInfo object representing the collapsed loop.
  LLVM_ABI CanonicalLoopInfo *collapseLoops(DebugLoc DL,
                                            ArrayRef<CanonicalLoopInfo *> Loops,
                                            InsertPointTy ComputeIP);

  /// Get the default alignment value for given target
  ///
  /// \param TargetTriple   Target triple
  /// \param Features       StringMap which describes extra CPU features
  LLVM_ABI static unsigned
  getOpenMPDefaultSimdAlign(const Triple &TargetTriple,
                            const StringMap<bool> &Features);

  /// Retrieve (or create if non-existent) the address of a declare
  /// target variable, used in conjunction with registerTargetGlobalVariable
  /// to create declare target global variables.
  ///
  /// \param CaptureClause - enumerator corresponding to the OpenMP capture
  /// clause used in conjunction with the variable being registered (link,
  /// to, enter).
  /// \param DeviceClause - enumerator corresponding to the OpenMP capture
  /// clause used in conjunction with the variable being registered (nohost,
  /// host, any)
  /// \param IsDeclaration - boolean stating if the variable being registered
  /// is a declaration-only and not a definition
  /// \param IsExternallyVisible - boolean stating if the variable is externally
  /// visible
  /// \param EntryInfo - Unique entry information for the value generated
  /// using getTargetEntryUniqueInfo, used to name generated pointer references
  /// to the declare target variable
  /// \param MangledName - the mangled name of the variable being registered
  /// \param GeneratedRefs - references generated by invocations of
  /// registerTargetGlobalVariable invoked from getAddrOfDeclareTargetVar,
  /// these are required by Clang for book keeping.
  /// \param OpenMPSIMD - if OpenMP SIMD mode is currently enabled
  /// \param TargetTriple - The OpenMP device target triple we are compiling
  /// for
  /// \param LlvmPtrTy - The type of the variable we are generating or
  /// retrieving an address for
  /// \param GlobalInitializer - a lambda function which creates a constant
  /// used for initializing a pointer reference to the variable in certain
  /// cases. If a nullptr is passed, it will default to utilising the original
  /// variable to initialize the pointer reference.
  /// \param VariableLinkage - a lambda function which returns the variables
  /// linkage type, if unspecified and a nullptr is given, it will instead
  /// utilise the linkage stored on the existing global variable in the
  /// LLVMModule.
  LLVM_ABI Constant *getAddrOfDeclareTargetVar(
      OffloadEntriesInfoManager::OMPTargetGlobalVarEntryKind CaptureClause,
      OffloadEntriesInfoManager::OMPTargetDeviceClauseKind DeviceClause,
      bool IsDeclaration, bool IsExternallyVisible,
      TargetRegionEntryInfo EntryInfo, StringRef MangledName,
      std::vector<GlobalVariable *> &GeneratedRefs, bool OpenMPSIMD,
      std::vector<Triple> TargetTriple, Type *LlvmPtrTy,
      std::function<Constant *()> GlobalInitializer,
      std::function<GlobalValue::LinkageTypes()> VariableLinkage);

  /// Registers a target variable for device or host.
  ///
  /// \param CaptureClause - enumerator corresponding to the OpenMP capture
  /// clause used in conjunction with the variable being registered (link,
  /// to, enter).
  /// \param DeviceClause - enumerator corresponding to the OpenMP capture
  /// clause used in conjunction with the variable being registered (nohost,
  /// host, any)
  /// \param IsDeclaration - boolean stating if the variable being registered
  /// is a declaration-only and not a definition
  /// \param IsExternallyVisible - boolean stating if the variable is externally
  /// visible
  /// \param EntryInfo - Unique entry information for the value generated
  /// using getTargetEntryUniqueInfo, used to name generated pointer references
  /// to the declare target variable
  /// \param MangledName - the mangled name of the variable being registered
  /// \param GeneratedRefs - references generated by invocations of
  /// registerTargetGlobalVariable these are required by Clang for book
  /// keeping.
  /// \param OpenMPSIMD - if OpenMP SIMD mode is currently enabled
  /// \param TargetTriple - The OpenMP device target triple we are compiling
  /// for
  /// \param GlobalInitializer - a lambda function which creates a constant
  /// used for initializing a pointer reference to the variable in certain
  /// cases. If a nullptr is passed, it will default to utilising the original
  /// variable to initialize the pointer reference.
  /// \param VariableLinkage - a lambda function which returns the variables
  /// linkage type, if unspecified and a nullptr is given, it will instead
  /// utilise the linkage stored on the existing global variable in the
  /// LLVMModule.
  /// \param LlvmPtrTy - The type of the variable we are generating or
  /// retrieving an address for
  /// \param Addr - the original llvm value (addr) of the variable to be
  /// registered
  LLVM_ABI void registerTargetGlobalVariable(
      OffloadEntriesInfoManager::OMPTargetGlobalVarEntryKind CaptureClause,
      OffloadEntriesInfoManager::OMPTargetDeviceClauseKind DeviceClause,
      bool IsDeclaration, bool IsExternallyVisible,
      TargetRegionEntryInfo EntryInfo, StringRef MangledName,
      std::vector<GlobalVariable *> &GeneratedRefs, bool OpenMPSIMD,
      std::vector<Triple> TargetTriple,
      std::function<Constant *()> GlobalInitializer,
      std::function<GlobalValue::LinkageTypes()> VariableLinkage,
      Type *LlvmPtrTy, Constant *Addr);

  /// Register a module-scope replacement of a declare target global variable.
  /// During lowering new globals are generated for certain combinations of
  /// declare target input, and these new globals require substitution with
  /// the originals. This replacement occurs during finalization where uses
  /// of \p Original are rewritten to reference \p Replacement. This is
  /// predominantly required for lowering through the LLVM-IR + OpenMP
  /// dialect infrastructure where the lowering pattern to LLVM-IR prevents
  /// immediate use rewrites.
  ///
  /// This infrastructure is utilised for the device pass only currently,
  /// and host passes will skip the finalization process even if replacements
  /// are registered.
  ///
  /// \param Original - The original global variable that will be replaced.
  /// \param Replacement - The replacement reference pointer generated by the
  /// declare target infrastructure (declare target link or unified shared
  /// memory globals).
  LLVM_ABI void
  registerDeclareTargetGlobalReplacement(GlobalValue *Original,
                                         GlobalValue *Replacement);

  /// Get the offset of the OMP_MAP_MEMBER_OF field.
  LLVM_ABI unsigned getFlagMemberOffset();

  /// Get OMP_MAP_MEMBER_OF flag with extra bits reserved based on
  /// the position given.
  /// \param Position - A value indicating the position of the parent
  /// of the member in the kernel argument structure, often retrieved
  /// by the parents position in the combined information vectors used
  /// to generate the structure itself. Multiple children (member's of)
  /// with the same parent will use the same returned member flag.
  LLVM_ABI omp::OpenMPOffloadMappingFlags getMemberOfFlag(unsigned Position);

  /// Given an initial flag set, this function modifies it to contain
  /// the passed in MemberOfFlag generated from the getMemberOfFlag
  /// function. The results are dependent on the existing flag bits
  /// set in the original flag set.
  /// \param Flags - The original set of flags to be modified with the
  /// passed in MemberOfFlag.
  /// \param MemberOfFlag - A modified OMP_MAP_MEMBER_OF flag, adjusted
  /// slightly based on the getMemberOfFlag which adjusts the flag bits
  /// based on the members position in its parent.
  LLVM_ABI void
  setCorrectMemberOfFlag(omp::OpenMPOffloadMappingFlags &Flags,
                         omp::OpenMPOffloadMappingFlags MemberOfFlag);

private:
  /// Attach unroll metadata only to supported logical iteration loops.
  void addUnrollMetadata(CanonicalLoopInfo *Loop,
                         ArrayRef<Metadata *> Properties);
  /// Input loop blocks, induction variables, and inner comparison used to
  /// build the Virtual row executor. Collected before modifying the CFG.
  struct VirtualRowPlan;
  /// Collect the input loop blocks, induction variables, and inner comparison.
  /// Require direct nesting; reject an indirectbr terminator in the innermost
  /// after block. Report a fatal error before changing IR.
  VirtualRowPlan planVirtualRowLoop(ArrayRef<CanonicalLoopInfo *> Loops);
  /// Generate IR for Count logical iterations starting at Begin, keeping the
  /// original loops. Decode Begin once in Entry, limit the final inner-loop
  /// execution, and exit the nest when the assigned range is complete.
  void createVirtualRowExecutor(CanonicalLoopInfo *Result,
                                const VirtualRowPlan &Plan,
                                ArrayRef<Value *> TripCounts, Value *Begin,
                                Value *Count, BasicBlock *Entry);
  /// Create a Virtual CanonicalLoopInfo using the outer loop's control blocks.
  /// Initialize Begin/Count for the full nest and skip empty ranges. Build the
  /// executor, then invalidate the input CanonicalLoopInfo objects.
  CanonicalLoopInfo *
  createVirtualCollapsedLoop(DebugLoc DL, ArrayRef<CanonicalLoopInfo *> Loops,
                             const VirtualRowPlan &Plan,
                             ArrayRef<Value *> TripCounts,
                             Value *CollapsedTripCount);
  /// Update the Begin and Count copies with the scheduler's range.
  /// Use the scheduler's values unchanged, without validation or clipping.
  void bindCollapsedRange(CanonicalLoopInfo *Loop, Value *Begin, Value *Count);

  /// Modifies the canonical loop to be a statically-scheduled workshare loop
  /// which is executed on the device
  ///
  /// This takes a \p CLI representing a canonical loop, such as the one
  /// created by \see createCanonicalLoop and emits additional instructions to
  /// turn it into a workshare loop. In particular, it calls to an OpenMP
  /// runtime function in the preheader to call OpenMP device rtl function
  /// which handles worksharing of loop body interations.
  ///
  /// \param DL       Debug location for instructions added for the
  ///                 workshare-loop construct itself.
  /// \param CLI      A descriptor of the canonical loop to workshare.
  /// \param AllocaIP An insertion point for Alloca instructions usable in the
  ///                 preheader of the loop.
  /// \param LoopType Information about type of loop worksharing.
  ///                 It corresponds to type of loop workshare OpenMP pragma.
  /// \param NeedsBarrier Indicates whether a barrier must be inserted after
  ///                     the loop.
  /// \param NoLoop   If true, no-loop code is generated.
  /// \param NeedsLastIter  If true, the last iteration variable is emitted.
  ///
  /// \returns Point where to insert code after the workshare construct.
  InsertPointOrErrorTy
  applyWorkshareLoopTarget(DebugLoc DL, CanonicalLoopInfo *CLI,
                           InsertPointTy AllocaIP,
                           omp::WorksharingLoopType LoopType, bool NeedsBarrier,
                           bool NoLoop, bool NeedsLastIter);

  /// Modifies the canonical loop to be a statically-scheduled workshare loop.
  ///
  /// This takes a \p LoopInfo representing a canonical loop, such as the one
  /// created by \p createCanonicalLoop and emits additional instructions to
  /// turn it into a workshare loop. In particular, it calls to an OpenMP
  /// runtime function in the preheader to obtain the loop bounds to be used in
  /// the current thread, updates the relevant instructions in the canonical
  /// loop and calls to an OpenMP runtime finalization function after the loop.
  ///
  /// \param DL       Debug location for instructions added for the
  ///                 workshare-loop construct itself.
  /// \param CLI      A descriptor of the canonical loop to workshare.
  /// \param AllocaIP An insertion point for Alloca instructions usable in the
  ///                 preheader of the loop.
  /// \param NeedsBarrier Indicates whether a barrier must be inserted after
  ///                     the loop.
  /// \param LoopType Type of workshare loop.
  /// \param HasDistSchedule Defines if the clause being lowered is
  /// dist_schedule as this is handled slightly differently
  /// \param DistScheduleSchedType Defines the Schedule Type for the Distribute
  /// loop. Defaults to None if no Distribute loop is present.
  ///
  /// \returns Point where to insert code after the workshare construct.
  InsertPointOrErrorTy applyStaticWorkshareLoop(
      DebugLoc DL, CanonicalLoopInfo *CLI, InsertPointTy AllocaIP,
      omp::WorksharingLoopType LoopType, bool NeedsBarrier,
      bool HasDistSchedule = false,
      omp::OMPScheduleType DistScheduleSchedType = omp::OMPScheduleType::None);

  /// Modifies the canonical loop a statically-scheduled workshare loop with a
  /// user-specified chunk size.
  ///
  /// \param DL           Debug location for instructions added for the
  ///                     workshare-loop construct itself.
  /// \param CLI          A descriptor of the canonical loop to workshare.
  /// \param AllocaIP     An insertion point for Alloca instructions usable in
  ///                     the preheader of the loop.
  /// \param NeedsBarrier Indicates whether a barrier must be inserted after the
  ///                     loop.
  /// \param ChunkSize    The user-specified chunk size.
  /// \param SchedType    Optional type of scheduling to be passed to the init
  /// function.
  /// \param DistScheduleChunkSize    The size of dist_shcedule chunk considered
  /// as a unit when
  ///                 scheduling. If \p nullptr, defaults to 1.
  /// \param DistScheduleSchedType Defines the Schedule Type for the Distribute
  /// loop. Defaults to None if no Distribute loop is present.
  ///
  /// \returns Point where to insert code after the workshare construct.
  InsertPointOrErrorTy applyStaticChunkedWorkshareLoop(
      DebugLoc DL, CanonicalLoopInfo *CLI, InsertPointTy AllocaIP,
      bool NeedsBarrier, Value *ChunkSize,
      omp::OMPScheduleType SchedType =
          omp::OMPScheduleType::UnorderedStaticChunked,
      Value *DistScheduleChunkSize = nullptr,
      omp::OMPScheduleType DistScheduleSchedType = omp::OMPScheduleType::None);

  /// Modifies the canonical loop to be a dynamically-scheduled workshare loop.
  ///
  /// This takes a \p LoopInfo representing a canonical loop, such as the one
  /// created by \p createCanonicalLoop and emits additional instructions to
  /// turn it into a workshare loop. In particular, it calls to an OpenMP
  /// runtime function in the preheader to obtain, and then in each iteration
  /// to update the loop counter.
  ///
  /// \param DL       Debug location for instructions added for the
  ///                 workshare-loop construct itself.
  /// \param CLI      A descriptor of the canonical loop to workshare.
  /// \param AllocaIP An insertion point for Alloca instructions usable in the
  ///                 preheader of the loop.
  /// \param SchedType Type of scheduling to be passed to the init function.
  /// \param NeedsBarrier Indicates whether a barrier must be insterted after
  ///                     the loop.
  /// \param Chunk    The size of loop chunk considered as a unit when
  ///                 scheduling. If \p nullptr, defaults to 1.
  ///
  /// \returns Point where to insert code after the workshare construct.
  InsertPointOrErrorTy applyDynamicWorkshareLoop(DebugLoc DL,
                                                 CanonicalLoopInfo *CLI,
                                                 InsertPointTy AllocaIP,
                                                 omp::OMPScheduleType SchedType,
                                                 bool NeedsBarrier,
                                                 Value *Chunk = nullptr);

  /// Create alternative version of the loop to support if clause
  ///
  /// OpenMP if clause can require to generate second loop. This loop
  /// will be executed when if clause condition is not met. createIfVersion
  /// adds branch instruction to the copied loop if \p  ifCond is not met.
  ///
  /// \param Loop       Original loop which should be versioned.
  /// \param IfCond     Value which corresponds to if clause condition
  /// \param VMap       Value to value map to define relation between
  ///                   original and copied loop values and loop blocks.
  /// \param NamePrefix Optional name prefix for if.then if.else blocks.
  void createIfVersion(CanonicalLoopInfo *Loop, Value *IfCond,
                       ValueMap<const Value *, WeakTrackingVH> &VMap,
                       LoopAnalysis &LIA, LoopInfo &LI, llvm::Loop *L,
                       const Twine &NamePrefix = "");

  /// Creates a task duplication function to be passed to kmpc_taskloop.
  ///
  /// The OpenMP runtime defines this function as taking the destination
  /// kmp_task_t, source kmp_task_t, and a lastprivate flag. This function is
  /// called on the source and destination tasks after the source task has been
  /// duplicated to create the destination task. At this point the destination
  /// task has been otherwise set up from the runtime's perspective, but this
  /// function is needed to fix up any data for the duplicated task e.g. private
  /// variables with non-trivial constructors.
  ///
  /// \param PrivatesTy    The type of the privates structure for the task.
  /// \param PrivatesIndex The index inside the privates structure containing
  ///                      the data for the callback.
  /// \param DupCB         The callback to generate the duplication code. See
  ///                      documentation for \ref TaskDupCallbackTy. This can be
  ///                      nullptr.
  Expected<Value *> createTaskDuplicationFunction(Type *PrivatesTy,
                                                  int32_t PrivatesIndex,
                                                  TaskDupCallbackTy DupCB);

public:
  /// Modifies the canonical loop to be a workshare loop.
  ///
  /// This takes a \p LoopInfo representing a canonical loop, such as the one
  /// created by \p createCanonicalLoop and emits additional instructions to
  /// turn it into a workshare loop. In particular, it calls to an OpenMP
  /// runtime function in the preheader to obtain the loop bounds to be used in
  /// the current thread, updates the relevant instructions in the canonical
  /// loop and calls to an OpenMP runtime finalization function after the loop.
  ///
  /// The concrete transformation is done by applyStaticWorkshareLoop,
  /// applyStaticChunkedWorkshareLoop, or applyDynamicWorkshareLoop, depending
  /// on the value of \p SchedKind and \p ChunkSize.
  ///
  /// \param DL       Debug location for instructions added for the
  ///                 workshare-loop construct itself.
  /// \param CLI      A descriptor of the canonical loop to workshare.
  /// \param AllocaIP An insertion point for Alloca instructions usable in the
  ///                 preheader of the loop.
  /// \param NeedsBarrier Indicates whether a barrier must be insterted after
  ///                     the loop.
  /// \param SchedKind Scheduling algorithm to use.
  /// \param ChunkSize The chunk size for the inner loop.
  /// \param HasSimdModifier Whether the simd modifier is present in the
  ///                        schedule clause.
  /// \param HasMonotonicModifier Whether the monotonic modifier is present in
  ///                             the schedule clause.
  /// \param HasNonmonotonicModifier Whether the nonmonotonic modifier is
  ///                                present in the schedule clause.
  /// \param HasOrderedClause Whether the (parameterless) ordered clause is
  ///                         present.
  /// \param LoopType Information about type of loop worksharing.
  ///                 It corresponds to type of loop workshare OpenMP pragma.
  /// \param NoLoop If true, no-loop code is generated.
  /// \param HasDistSchedule Defines if the clause being lowered is
  /// dist_schedule as this is handled slightly differently
  /// \param DistScheduleChunkSize The chunk size for dist_schedule loop
  /// \param NeedsLastIter  If true, the last iteration variable is emitted.
  ///
  /// \returns Point where to insert code after the workshare construct.
  LLVM_ABI InsertPointOrErrorTy applyWorkshareLoop(
      DebugLoc DL, CanonicalLoopInfo *CLI, InsertPointTy AllocaIP,
      bool NeedsBarrier,
      llvm::omp::ScheduleKind SchedKind = llvm::omp::OMP_SCHEDULE_Default,
      Value *ChunkSize = nullptr, bool HasSimdModifier = false,
      bool HasMonotonicModifier = false, bool HasNonmonotonicModifier = false,
      bool HasOrderedClause = false,
      omp::WorksharingLoopType LoopType =
          omp::WorksharingLoopType::ForStaticLoop,
      bool NoLoop = false, bool HasDistSchedule = false,
      Value *DistScheduleChunkSize = nullptr, bool NeedsLastIter = false);

  /// Tile a loop nest.
  ///
  /// Tiles the loops of \p Loops by the tile sizes in \p TileSizes. Loops in
  /// \p/ Loops must be perfectly nested, from outermost to innermost loop
  /// (i.e. Loops.front() is the outermost loop). The trip count llvm::Value
  /// of every loop and every tile sizes must be usable in the outermost
  /// loop's preheader. This implies that the loop nest is rectangular.
  ///
  /// Example:
  /// \code
  ///   for (int i = 0; i < 15; ++i) // Canonical loop "i"
  ///     for (int j = 0; j < 14; ++j) // Canonical loop "j"
  ///         body(i, j);
  /// \endcode
  ///
  /// After tiling with Loops={i,j} and TileSizes={5,7}, the loop is changed to
  /// \code
  ///   for (int i1 = 0; i1 < 3; ++i1)
  ///     for (int j1 = 0; j1 < 2; ++j1)
  ///       for (int i2 = 0; i2 < 5; ++i2)
  ///         for (int j2 = 0; j2 < 7; ++j2)
  ///           body(i1*3+i2, j1*3+j2);
  /// \endcode
  ///
  /// The returned vector are the loops {i1,j1,i2,j2}. The loops i1 and j1 are
  /// referred to the floor, and the loops i2 and j2 are the tiles. Tiling also
  /// handles non-constant trip counts, non-constant tile sizes and trip counts
  /// that are not multiples of the tile size. In the latter case the tile loop
  /// of the last floor-loop iteration will have fewer iterations than specified
  /// as its tile size.
  ///
  ///
  /// @param DL        Debug location for instructions added by tiling, for
  ///                  instance the floor- and tile trip count computation.
  /// @param Loops     Loops to tile. The CanonicalLoopInfo objects are
  ///                  invalidated by this method, i.e. should not used after
  ///                  tiling.
  /// @param TileSizes For each loop in \p Loops, the tile size for that
  ///                  dimensions.
  ///
  /// \returns A list of generated loops. Contains twice as many loops as the
  ///          input loop nest; the first half are the floor loops and the
  ///          second half are the tile loops.
  LLVM_ABI std::vector<CanonicalLoopInfo *>
  tileLoops(DebugLoc DL, ArrayRef<CanonicalLoopInfo *> Loops,
            ArrayRef<Value *> TileSizes);

  /// Fuse a sequence of loops.
  ///
  /// Fuses the loops of \p Loops.
  /// The merging of the loops is done in the following structure:
  ///
  /// Example:
  /// \code
  ///   for (int i = lb0; i < ub0; i += st0) // trip count is calculated as:
  ///     body(i)                            // tc0 = (ub0 - lb0 + st0) / st0
  ///   for (int j = lb1; j < ub1; j += st1)
  ///     body(j);
  ///
  ///   ...
  ///
  ///   for (int k = lbk; j < ubk; j += stk)
  ///     body(k);
  /// \endcode
  ///
  /// After fusing the loops a single loop is left:
  /// \code
  /// for (fuse.index = 0; fuse.index < max(tc0, tc1, ... tck); ++fuse.index) {
  ///    if (fuse.index < tc0){
  ///      iv0 = lb0 + st0 * fuse.index;
  ///      original.index0 = iv0
  ///      body(0);
  ///    }
  ///    if (fuse.index < tc1){
  ///      iv1 = lb1 + st1 * fuse.index;
  ///      original.index1 = iv1
  ///      body(1);
  ///    }
  ///
  ///    ...
  ///
  ///    if (fuse.index < tck){
  ///      ivk = lbk + stk * fuse.index;
  ///      original.indexk = ivk
  ///      body(k);
  ///    }
  /// }
  /// \endcode
  ///
  ///
  /// @param DL        Debug location for instructions added by fusion.
  ///
  /// @param Loops     Loops to fuse. The CanonicalLoopInfo objects are
  ///                  invalidated by this method, i.e. should not used after
  ///                  fusion.
  ///
  /// \returns A single loop generated by the loop fusion
  LLVM_ABI CanonicalLoopInfo *fuseLoops(DebugLoc DL,
                                        ArrayRef<CanonicalLoopInfo *> Loops);

  /// Fully unroll a loop.
  ///
  /// Instead of unrolling the loop immediately (and duplicating its body
  /// instructions), it is deferred to LLVM's LoopUnrollPass by adding loop
  /// metadata.
  ///
  /// \param DL   Debug location for instructions added by unrolling.
  /// \param Loop The loop to unroll. The loop will be invalidated.
  LLVM_ABI void unrollLoopFull(DebugLoc DL, CanonicalLoopInfo *Loop);

  /// Fully or partially unroll a loop. How the loop is unrolled is determined
  /// using LLVM's LoopUnrollPass.
  ///
  /// \param DL   Debug location for instructions added by unrolling.
  /// \param Loop The loop to unroll. The loop will be invalidated.
  LLVM_ABI void unrollLoopHeuristic(DebugLoc DL, CanonicalLoopInfo *Loop);

  /// Partially unroll a loop.
  ///
  /// The CanonicalLoopInfo of the unrolled loop for use with chained
  /// loop-associated directive can be requested using \p UnrolledCLI. Not
  /// needing the CanonicalLoopInfo allows more efficient code generation by
  /// deferring the actual unrolling to the LoopUnrollPass using loop metadata.
  /// A loop-associated directive applied to the unrolled loop needs to know the
  /// new trip count, so if the CanonicalLoopInfo is requested with \p Factor ==
  /// 0, omp::DefaultPartialUnrollFactor is used.
  ///
  /// \param DL          Debug location for instructions added by unrolling.
  /// \param Loop        The loop to unroll. The loop will be invalidated.
  /// \param Factor      The factor to unroll the loop by. A factor of 0
  ///                    leaves the choice of unroll-factor to the
  ///                    implementation.
  /// \param UnrolledCLI If non-null, receives the CanonicalLoopInfo of the
  ///                    partially unrolled loop. Otherwise, uses loop metadata
  ///                    to defer unrolling to the LoopUnrollPass.
  LLVM_ABI void unrollLoopPartial(DebugLoc DL, CanonicalLoopInfo *Loop,
                                  int32_t Factor,
                                  CanonicalLoopInfo **UnrolledCLI);

  /// Add metadata to simd-ize a loop. If IfCond is not nullptr, the loop
  /// is cloned. The metadata which prevents vectorization is added to
  /// to the cloned loop. The cloned loop is executed when ifCond is evaluated
  /// to false.
  ///
  /// \param Loop        The loop to simd-ize.
  /// \param AlignedVars The map which containts pairs of the pointer
  ///                    and its corresponding alignment.
  /// \param IfCond      The value which corresponds to the if clause
  ///                    condition.
  /// \param Order       The enum to map order clause.
  /// \param Simdlen     The Simdlen length to apply to the simd loop.
  /// \param Safelen     The Safelen length to apply to the simd loop.
  LLVM_ABI void applySimd(CanonicalLoopInfo *Loop,
                          MapVector<Value *, Value *> AlignedVars,
                          Value *IfCond, omp::OrderKind Order,
                          ConstantInt *Simdlen, ConstantInt *Safelen);

  /// Generator for '#omp flush'
  ///
  /// \param Loc The location where the flush directive was encountered
  /// \param AO The memory ordering of the flush. NotAtomic is a flush with a
  /// list, which is treated as seq_cst.
  /// \param Scope The memory scope of the flush.
  LLVM_ABI void
  createFlush(const LocationDescription &Loc,
              AtomicOrdering AO = AtomicOrdering::SequentiallyConsistent,
              AtomicScope Scope = AtomicScope::Device);

  /// Generate a call to the runtime to emit the diagnostic of an OpenMP
  /// `error` directive with `at(execution)`.
  ///
  /// \param Loc The location where the error directive was encountered; it is
  ///        used to build the `ident_t` passed to the runtime.
  /// \param IsFatal Selects `severity(fatal)` (true) or `severity(warning)`
  ///        (false).
  /// \param Message The message string (an `i8*`) to display, or null when no
  ///        `message` clause is present.
  LLVM_ABI void createError(const LocationDescription &Loc, bool IsFatal,
                            Value *Message);

  /// Generator for '#omp taskyield'
  ///
  /// \param Loc The location where the taskyield directive was encountered.
  LLVM_ABI void createTaskyield(const LocationDescription &Loc);

  /// A struct to pack the relevant information for an OpenMP depend clause.
  struct DependData {
    omp::RTLDependenceKindTy DepKind = omp::RTLDependenceKindTy::DepUnknown;
    Type *DepValueType;
    Value *DepVal;
    explicit DependData() = default;
    DependData(omp::RTLDependenceKindTy DepKind, Type *DepValueType,
               Value *DepVal)
        : DepKind(DepKind), DepValueType(DepValueType), DepVal(DepVal) {}
  };

  /// A struct to pack static and dynamic dependency information for a task.
  ///
  /// For fixed-count (non-iterator) dependencies, callers populate \p Deps
  /// and the builder allocates and fills the kmp_depend_info array internally.
  /// For iterator-based dependencies, the caller pre-builds the array and
  /// sets \p NumDeps and \p DepArray directly.
  struct DependenciesInfo {
    SmallVector<DependData> Deps; // vector of dependencies
    Value *NumDeps; // number of kmp_depend_info entries (used by iterator path)
    Value *DepArray; // kmp_depend_info array (used by iterator path)

    DependenciesInfo() : Deps(), NumDeps(nullptr), DepArray(nullptr) {}
    DependenciesInfo(SmallVector<DependData> D)
        : Deps(std::move(D)), NumDeps(nullptr), DepArray(nullptr) {}

    bool empty() const { return Deps.empty() && DepArray == nullptr; }
  };

  /// Store one kmp_depend_info entry at the given \p Entry pointer.
  LLVM_ABI void emitTaskDependency(IRBuilderBase &Builder, Value *Entry,
                                   const DependData &Dep);

  /// Generator for '#omp taskwait'
  ///
  /// \param Loc The location where the taskwait directive was encountered.
  /// \param Dependencies dependencies as specified by the 'depend' clause.
  /// \param IsNowait True when a 'nowait' clause is present
  LLVM_ABI void createTaskwait(const LocationDescription &Loc,
                               DependenciesInfo Dependencies = {},
                               bool IsNowait = false);

  ///  Return the LLVM struct type matching runtime `kmp_task_affinity_info_t`.
  /// `{ kmp_intptr_t base_addr; size_t len; flags (bitfield storage as i32) }`
  LLVM_ABI llvm::StructType *getKmpTaskAffinityInfoTy();

  /// A struct to pack the relevant information for an OpenMP affinity clause.
  struct AffinityData {
    Value *Count; // number of kmp_task_affinity_info_t entries
    Value *Info;  // kmp_task_affinity_info_t
  };

  /// Generator for `#omp taskloop`
  ///
  /// \param Loc The location where the taskloop construct was encountered.
  /// \param AllocaIP The insertion point to be used for alloca instructions.
  /// \param DeallocBlocks The list of insertion blocks where explicit
  ///                      deallocations, if needed, should be placed.
  /// \param BodyGenCB Callback that will generate the region code.
  /// \param LoopInfo Callback that return the CLI
  /// \param LBVal Lowerbound value of loop
  /// \param UBVal Upperbound value of loop
  /// \param StepVal Step value of loop
  /// \param Untied True if the task is untied, false if the task is tied.
  /// \param IfCond i1 value. If it evaluates to `false`, an undeferred
  ///               task is generated, and the encountering thread must
  ///               suspend the current task region, for which execution
  ///               cannot be resumed until execution of the structured
  ///               block that is associated with the generated task is
  ///               completed.
  /// \param GrainSize Value of the GrainSize/Num of Tasks if present
  /// \param NoGroup False if NoGroup is defined, true if not
  /// \param Sched If Grainsize is defined, Sched is 1. Num Tasks, Shed is 2.
  /// Otherwise Sched is 0
  /// \param Final i1 value which is `true` if the task is final, `false` if the
  ///              task is not final.
  /// \param Mergeable If the given task is `mergeable`
  /// \param Priority `priority-value' specifies the execution order of the
  ///                 tasks that is generated by the construct
  /// \param NumOfCollapseLoops Defines the number of loops that are being
  /// collapsed. The default value is 1, as thats the value when collapse is not
  /// used.
  /// \param DupCB The callback to generate the duplication code. See
  /// documentation for \ref TaskDupCallbackTy. This can be nullptr.
  /// \param TaskContextStructPtrVal If non-null, a pointer to  to be placed
  ///                                immediately after the {lower bound, upper
  ///                                bound, step} values in the task data.
  /// \param FreeAgent If `true`, the generated tasks are eligible to be
  ///                  executed by a free-agent thread (threadset(omp_pool)).
  LLVM_ABI InsertPointOrErrorTy createTaskloop(
      const LocationDescription &Loc, InsertPointTy AllocaIP,
      ArrayRef<BasicBlock *> DeallocBlocks, BodyGenCallbackTy BodyGenCB,
      llvm::function_ref<llvm::Expected<llvm::CanonicalLoopInfo *>()> LoopInfo,
      Value *LBVal, Value *UBVal, Value *StepVal, bool Untied = false,
      Value *IfCond = nullptr, Value *GrainSize = nullptr, bool NoGroup = false,
      int Sched = 0, Value *Final = nullptr, bool Mergeable = false,
      Value *Priority = nullptr, uint64_t NumOfCollapseLoops = 1,
      TaskDupCallbackTy DupCB = nullptr,
      Value *TaskContextStructPtrVal = nullptr, bool FreeAgent = false);

  /// Generator for `#omp task`
  ///
  /// \param Loc The location where the task construct was encountered.
  /// \param AllocaIP The insertion point to be used for allocations.
  /// \param DeallocBlocks The insertion blocks to be used for explicit
  ///                      deallocations, if needed.
  /// \param BodyGenCB Callback that will generate the region code.
  /// \param Tied True if the task is tied, false if the task is untied.
  /// \param Final i1 value which is `true` if the task is final, `false` if the
  ///              task is not final.
  /// \param IfCondition i1 value. If it evaluates to `false`, an undeferred
  ///                    task is generated, and the encountering thread must
  ///                    suspend the current task region, for which execution
  ///                    cannot be resumed until execution of the structured
  ///                    block that is associated with the generated task is
  ///                    completed.
  /// \param Dependencies Dependencies info holding either a vector of
  ///        DependData objects or a pre-built dependency array.
  /// \param Affinities AffinityData object holding information of accumulated
  ///        affinities as specified by the 'affinity' clause.
  /// \param EventHandle If present, signifies the event handle as part of
  ///			 the detach clause
  /// \param Mergeable	 If the given task is `mergeable`
  /// \param priority `priority-value' specifies the execution order of the
  ///                 tasks that is generated by the construct
  /// \param FreeAgent If `true`, the task is eligible to be executed by a
  ///                  free-agent thread (threadset(omp_pool)).
  LLVM_ABI InsertPointOrErrorTy createTask(
      const LocationDescription &Loc, InsertPointTy AllocaIP,
      ArrayRef<BasicBlock *> DeallocBlocks, BodyGenCallbackTy BodyGenCB,
      bool Tied = true, Value *Final = nullptr, Value *IfCondition = nullptr,
      const DependenciesInfo &Dependencies = {},
      const AffinityData &Affinities = {}, bool Mergeable = false,
      Value *EventHandle = nullptr, Value *Priority = nullptr,
      bool FreeAgent = false);

  /// Generator for the taskgroup construct
  ///
  /// \param Loc The location where the taskgroup construct was encountered.
  /// \param AllocaIP The insertion point to be used for allocations.
  /// \param DeallocBlocks The insertion blocks to be used for explicit
  ///                      deallocation instructions, if needed.
  /// \param BodyGenCB Callback that will generate the region code.
  LLVM_ABI InsertPointOrErrorTy createTaskgroup(
      const LocationDescription &Loc, InsertPointTy AllocaIP,
      ArrayRef<BasicBlock *> DeallocBlocks, BodyGenCallbackTy BodyGenCB);

  using FileIdentifierInfoCallbackTy =
      std::function<std::tuple<std::string, uint64_t>()>;

  /// Creates a unique info for a target entry when provided a filename and
  /// line number from.
  ///
  /// \param CallBack A callback function which should return filename the entry
  /// resides in as well as the line number for the target entry
  /// \param ParentName The name of the parent the target entry resides in, if
  /// any.
  LLVM_ABI static TargetRegionEntryInfo
  getTargetEntryUniqueInfo(FileIdentifierInfoCallbackTy CallBack,
                           vfs::FileSystem &VFS, StringRef ParentName = "");

  /// Enum class for the RedctionGen CallBack type to be used.
  enum class ReductionGenCBKind { Clang, MLIR };

  /// ReductionGen CallBack for Clang
  ///
  /// \param CodeGenIP InsertPoint for CodeGen.
  /// \param Index Index of the ReductionInfo to generate code for.
  /// \param LHSPtr Optionally used by Clang to return the LHSPtr it used for
  /// codegen, used for fixup later.
  /// \param RHSPtr Optionally used by Clang to
  /// return the RHSPtr it used for codegen, used for fixup later.
  /// \param CurFn Optionally used by Clang to pass in the Current Function as
  /// Clang context may be old.
  using ReductionGenClangCBTy =
      std::function<InsertPointTy(InsertPointTy CodeGenIP, unsigned Index,
                                  Value **LHS, Value **RHS, Function *CurFn)>;

  /// ReductionGen CallBack for MLIR
  ///
  /// \param CodeGenIP InsertPoint for CodeGen.
  /// \param LHS Pass in the LHS Value to be used for CodeGen.
  /// \param RHS Pass in the RHS Value to be used for CodeGen.
  using ReductionGenCBTy = std::function<InsertPointOrErrorTy(
      InsertPointTy CodeGenIP, Value *LHS, Value *RHS, Value *&Res)>;

  /// Functions used to generate atomic reductions. Such functions take two
  /// Values representing pointers to LHS and RHS of the reduction, as well as
  /// the element type of these pointers. They are expected to atomically
  /// update the LHS to the reduced value.
  using ReductionGenAtomicCBTy = std::function<InsertPointOrErrorTy(
      InsertPointTy, Type *, Value *, Value *)>;

  using ReductionGenDataPtrPtrCBTy = std::function<InsertPointOrErrorTy(
      InsertPointTy, Value *ByRefVal, Value *&Res)>;

  /// Enum class for reduction evaluation types scalar, complex and aggregate.
  enum class EvalKind { Scalar, Complex, Aggregate };

  /// Information about an OpenMP reduction.
  struct ReductionInfo {
    ReductionInfo(Type *ElementType, Value *Variable, Value *PrivateVariable,
                  EvalKind EvaluationKind, ReductionGenCBTy ReductionGen,
                  ReductionGenClangCBTy ReductionGenClang,
                  ReductionGenAtomicCBTy AtomicReductionGen,
                  ReductionGenDataPtrPtrCBTy DataPtrPtrGen,
                  Type *ByRefAllocatedType = nullptr,
                  Type *ByRefElementType = nullptr)
        : ElementType(ElementType), Variable(Variable),
          PrivateVariable(PrivateVariable), EvaluationKind(EvaluationKind),
          ReductionGen(ReductionGen), ReductionGenClang(ReductionGenClang),
          AtomicReductionGen(AtomicReductionGen), DataPtrPtrGen(DataPtrPtrGen),
          ByRefAllocatedType(ByRefAllocatedType),
          ByRefElementType(ByRefElementType) {}

    ReductionInfo(Value *PrivateVariable)
        : ElementType(nullptr), Variable(nullptr),
          PrivateVariable(PrivateVariable), EvaluationKind(EvalKind::Scalar),
          ReductionGen(), ReductionGenClang(), AtomicReductionGen(),
          DataPtrPtrGen() {}

    /// Reduction element type, must match pointee type of variable. For by-ref
    /// reductions, this would be just an opaque `ptr`.
    Type *ElementType;

    /// Reduction variable of pointer type.
    Value *Variable;

    /// Thread-private partial reduction variable.
    Value *PrivateVariable;

    /// Reduction evaluation kind - scalar, complex or aggregate.
    EvalKind EvaluationKind;

    /// Callback for generating the reduction body. The IR produced by this will
    /// be used to combine two values in a thread-safe context, e.g., under
    /// lock or within the same thread, and therefore need not be atomic.
    ReductionGenCBTy ReductionGen;

    /// Clang callback for generating the reduction body. The IR produced by
    /// this will be used to combine two values in a thread-safe context, e.g.,
    /// under lock or within the same thread, and therefore need not be atomic.
    ReductionGenClangCBTy ReductionGenClang;

    /// Callback for generating the atomic reduction body, may be null. The IR
    /// produced by this will be used to atomically combine two values during
    /// reduction. If null, the implementation will use the non-atomic version
    /// along with the appropriate synchronization mechanisms.
    ReductionGenAtomicCBTy AtomicReductionGen;

    ReductionGenDataPtrPtrCBTy DataPtrPtrGen;

    /// For by-ref reductions, we need to keep track of 2 extra types that are
    /// potentially different:
    /// * The allocated type is the type of the storage allocated by the
    /// reduction op's `alloc` region. For example, for allocatables and arrays,
    /// this type would be the descriptor/box struct.
    Type *ByRefAllocatedType;

    /// * The by-ref element type is the type of the actual storage needed for
    /// the data of the allocatable or array. For example, an float allocatable
    /// of would need some float storage to store intermediate reduction
    /// results.
    Type *ByRefElementType;
  };

  enum class CopyAction : unsigned {
    // RemoteLaneToThread: Copy over a Reduce list from a remote lane in
    // the warp using shuffle instructions.
    RemoteLaneToThread,
    // ThreadCopy: Make a copy of a Reduce list on the thread's stack.
    ThreadCopy,
  };

  struct CopyOptionsTy {
    Value *RemoteLaneOffset = nullptr;
    Value *ScratchpadIndex = nullptr;
    Value *ScratchpadWidth = nullptr;
  };

  /// Supporting functions for Reductions CodeGen.
private:
  /// Get the id of the current thread on the GPU.
  Value *getGPUThreadID();

  /// Get the GPU warp size.
  Value *getGPUWarpSize();

  /// Get the id of the warp in the block.
  /// We assume that the warp size is 32, which is always the case
  /// on the NVPTX device, to generate more efficient code.
  Value *getNVPTXWarpID();

  /// Get the id of the current lane in the Warp.
  /// We assume that the warp size is 32, which is always the case
  /// on the NVPTX device, to generate more efficient code.
  Value *getNVPTXLaneID();

  /// Cast value to the specified type.
  Value *castValueToType(InsertPointTy AllocaIP, Value *From, Type *ToType);

  /// This function creates calls to one of two shuffle functions to copy
  /// variables between lanes in a warp. The returned value has \p ElementType,
  /// even though the shuffle runtime functions operate on 32- or 64-bit values.
  Value *createRuntimeShuffleFunction(InsertPointTy AllocaIP, Value *Element,
                                      Type *ElementType, Value *Offset);

  /// Function to shuffle over the value from the remote lane.
  void shuffleAndStore(InsertPointTy AllocaIP, Value *SrcAddr, Value *DstAddr,
                       Type *ElementType, Value *Offset, Type *ReductionArrayTy,
                       bool IsByRefElem);

  /// Emit instructions to copy a Reduce list, which contains partially
  /// aggregated values, in the specified direction.
  Error emitReductionListCopy(
      InsertPointTy AllocaIP, CopyAction Action, Type *ReductionArrayTy,
      ArrayRef<ReductionInfo> ReductionInfos, Value *SrcBase, Value *DestBase,
      ArrayRef<bool> IsByRef,
      CopyOptionsTy CopyOptions = {nullptr, nullptr, nullptr});

  /// Emit a helper that reduces data across two OpenMP threads (lanes)
  /// in the same warp.  It uses shuffle instructions to copy over data from
  /// a remote lane's stack.  The reduction algorithm performed is specified
  /// by the fourth parameter.
  ///
  /// Algorithm Versions.
  /// Full Warp Reduce (argument value 0):
  ///   This algorithm assumes that all 32 lanes are active and gathers
  ///   data from these 32 lanes, producing a single resultant value.
  /// Contiguous Partial Warp Reduce (argument value 1):
  ///   This algorithm assumes that only a *contiguous* subset of lanes
  ///   are active.  This happens for the last warp in a parallel region
  ///   when the user specified num_threads is not an integer multiple of
  ///   32.  This contiguous subset always starts with the zeroth lane.
  /// Partial Warp Reduce (argument value 2):
  ///   This algorithm gathers data from any number of lanes at any position.
  /// All reduced values are stored in the lowest possible lane.  The set
  /// of problems every algorithm addresses is a super set of those
  /// addressable by algorithms with a lower version number.  Overhead
  /// increases as algorithm version increases.
  ///
  /// Terminology
  /// Reduce element:
  ///   Reduce element refers to the individual data field with primitive
  ///   data types to be combined and reduced across threads.
  /// Reduce list:
  ///   Reduce list refers to a collection of local, thread-private
  ///   reduce elements.
  /// Remote Reduce list:
  ///   Remote Reduce list refers to a collection of remote (relative to
  ///   the current thread) reduce elements.
  ///
  /// We distinguish between three states of threads that are important to
  /// the implementation of this function.
  /// Alive threads:
  ///   Threads in a warp executing the SIMT instruction, as distinguished from
  ///   threads that are inactive due to divergent control flow.
  /// Active threads:
  ///   The minimal set of threads that has to be alive upon entry to this
  ///   function.  The computation is correct iff active threads are alive.
  ///   Some threads are alive but they are not active because they do not
  ///   contribute to the computation in any useful manner.  Turning them off
  ///   may introduce control flow overheads without any tangible benefits.
  /// Effective threads:
  ///   In order to comply with the argument requirements of the shuffle
  ///   function, we must keep all lanes holding data alive.  But at most
  ///   half of them perform value aggregation; we refer to this half of
  ///   threads as effective. The other half is simply handing off their
  ///   data.
  ///
  /// Procedure
  /// Value shuffle:
  ///   In this step active threads transfer data from higher lane positions
  ///   in the warp to lower lane positions, creating Remote Reduce list.
  /// Value aggregation:
  ///   In this step, effective threads combine their thread local Reduce list
  ///   with Remote Reduce list and store the result in the thread local
  ///   Reduce list.
  /// Value copy:
  ///   In this step, we deal with the assumption made by algorithm 2
  ///   (i.e. contiguity assumption).  When we have an odd number of lanes
  ///   active, say 2k+1, only k threads will be effective and therefore k
  ///   new values will be produced.  However, the Reduce list owned by the
  ///   (2k+1)th thread is ignored in the value aggregation.  Therefore
  ///   we copy the Reduce list from the (2k+1)th lane to (k+1)th lane so
  ///   that the contiguity assumption still holds.
  ///
  /// \param ReductionInfos Array type containing the ReductionOps.
  /// \param ReduceFn The reduction function.
  /// \param FuncAttrs Optional param to specify any function attributes that
  ///                  need to be copied to the new function.
  /// \param IsByRef For each reduction clause, whether the reduction is by-ref
  ///                  or not.
  ///
  /// \return The ShuffleAndReduce function.
  Expected<Function *> emitShuffleAndReduceFunction(
      ArrayRef<OpenMPIRBuilder::ReductionInfo> ReductionInfos,
      Function *ReduceFn, AttributeList FuncAttrs, ArrayRef<bool> IsByRef);

  /// Helper function for CreateCanonicalScanLoops to create InputLoop
  /// in the firstGen and Scan Loop in the SecondGen
  /// \param InputLoopGen Callback for generating the loop for input phase
  /// \param ScanLoopGen  Callback for generating the loop for scan phase
  /// \param ScanRedInfo  Pointer to the ScanInfo objected created using
  ///                     `ScanInfoInitialize`.
  ///
  /// \return error if any produced, else return success.
  Error emitScanBasedDirectiveIR(
      llvm::function_ref<Error()> InputLoopGen,
      llvm::function_ref<Error(LocationDescription Loc)> ScanLoopGen,
      ScanInfo *ScanRedInfo);

  /// Creates the basic blocks required for scan reduction.
  /// \param ScanRedInfo Pointer to the ScanInfo objected created using
  ///                    `ScanInfoInitialize`.
  void createScanBBs(ScanInfo *ScanRedInfo);

  /// Dynamically allocates the buffer needed for scan reduction.
  /// \param AllocaIP    The IP where possibly-shared pointer of buffer needs to
  ///                    be declared.
  /// \param ScanVars    Scan Variables.
  /// \param ScanRedInfo Pointer to the ScanInfo objected created using
  ///                    `ScanInfoInitialize`.
  ///
  /// \return error if any produced, else return success.
  Error emitScanBasedDirectiveDeclsIR(InsertPointTy AllocaIP,
                                      ArrayRef<llvm::Value *> ScanVars,
                                      ArrayRef<llvm::Type *> ScanVarsType,
                                      ScanInfo *ScanRedInfo);

  /// Copies the result back to the reduction variable.
  /// \param ReductionInfos Array type containing the ReductionOps.
  /// \param ScanRedInfo    Pointer to the ScanInfo objected created using
  ///                       `ScanInfoInitialize`.
  /// \param NoWait         Whether the enclosing worksharing construct has a
  ///                       `nowait` clause. The barrier that keeps the shared
  ///                       scan buffer alive until every thread has finished
  ///                       reading it is always emitted; only the
  ///                       end-of-construct barrier after the masked region is
  ///                       skipped when \p NoWait is set.
  ///
  /// \return error if any produced, else return success.
  Error emitScanBasedDirectiveFinalsIR(
      ArrayRef<llvm::OpenMPIRBuilder::ReductionInfo> ReductionInfos,
      ScanInfo *ScanInfo, bool NoWait = false);

  /// This function emits a helper that gathers Reduce lists from the first
  /// lane of every active warp to lanes in the first warp.
  ///
  /// void inter_warp_copy_func(void* reduce_data, num_warps)
  ///   shared smem[warp_size];
  ///   For all data entries D in reduce_data:
  ///     sync
  ///     If (I am the first lane in each warp)
  ///       Copy my local D to smem[warp_id]
  ///     sync
  ///     if (I am the first warp)
  ///       Copy smem[thread_id] to my local D
  ///
  /// \param Loc The insert and source location description.
  /// \param ReductionInfos Array type containing the ReductionOps.
  /// \param FuncAttrs Optional param to specify any function attributes that
  ///                  need to be copied to the new function.
  /// \param IsByRef For each reduction clause, whether the reduction is by-ref
  ///                  or not.
  ///
  /// \return The InterWarpCopy function.
  Expected<Function *>
  emitInterWarpCopyFunction(const LocationDescription &Loc,
                            ArrayRef<ReductionInfo> ReductionInfos,
                            AttributeList FuncAttrs, ArrayRef<bool> IsByRef);

  /// This function emits a helper that copies all the reduction variables from
  /// the team into the provided global buffer for the reduction variables.
  ///
  /// void list_to_global_copy_func(void *buffer, int Idx, void *reduce_data)
  ///   For all data entries D in reduce_data:
  ///     Copy local D to buffer.D[Idx]
  ///
  /// \param ReductionInfos Array type containing the ReductionOps.
  /// \param ReductionsBufferTy The StructTy for the reductions buffer.
  /// \param FuncAttrs Optional param to specify any function attributes that
  ///                  need to be copied to the new function.
  ///
  /// \return The ListToGlobalCopy function.
  Expected<Function *>
  emitListToGlobalCopyFunction(ArrayRef<ReductionInfo> ReductionInfos,
                               Type *ReductionsBufferTy,
                               AttributeList FuncAttrs, ArrayRef<bool> IsByRef);

  /// This function emits a helper that copies all the reduction variables from
  /// the team into the provided global buffer for the reduction variables.
  ///
  /// void list_to_global_copy_func(void *buffer, int Idx, void *reduce_data)
  ///   For all data entries D in reduce_data:
  ///     Copy buffer.D[Idx] to local D;
  ///
  /// \param ReductionInfos Array type containing the ReductionOps.
  /// \param ReductionsBufferTy The StructTy for the reductions buffer.
  /// \param FuncAttrs Optional param to specify any function attributes that
  ///                  need to be copied to the new function.
  ///
  /// \return The GlobalToList function.
  Expected<Function *>
  emitGlobalToListCopyFunction(ArrayRef<ReductionInfo> ReductionInfos,
                               Type *ReductionsBufferTy,
                               AttributeList FuncAttrs, ArrayRef<bool> IsByRef);

  /// This function emits a helper that reduces all the reduction variables from
  /// the team into the provided global buffer for the reduction variables.
  ///
  /// void list_to_global_reduce_func(void *buffer, int Idx, void *reduce_data)
  ///  void *GlobPtrs[];
  ///  GlobPtrs[0] = (void*)&buffer.D0[Idx];
  ///  ...
  ///  GlobPtrs[N] = (void*)&buffer.DN[Idx];
  ///  reduce_function(GlobPtrs, reduce_data);
  ///
  /// \param ReductionInfos Array type containing the ReductionOps.
  /// \param ReduceFn The reduction function.
  /// \param ReductionsBufferTy The StructTy for the reductions buffer.
  /// \param FuncAttrs Optional param to specify any function attributes that
  ///                  need to be copied to the new function.
  ///
  /// \return The ListToGlobalReduce function.
  Expected<Function *>
  emitListToGlobalReduceFunction(ArrayRef<ReductionInfo> ReductionInfos,
                                 Function *ReduceFn, Type *ReductionsBufferTy,
                                 AttributeList FuncAttrs,
                                 ArrayRef<bool> IsByRef);

  /// This function emits a helper that reduces all the reduction variables from
  /// the team into the provided global buffer for the reduction variables.
  ///
  /// void global_to_list_reduce_func(void *buffer, int Idx, void *reduce_data)
  ///  void *GlobPtrs[];
  ///  GlobPtrs[0] = (void*)&buffer.D0[Idx];
  ///  ...
  ///  GlobPtrs[N] = (void*)&buffer.DN[Idx];
  ///  reduce_function(reduce_data, GlobPtrs);
  ///
  /// \param ReductionInfos Array type containing the ReductionOps.
  /// \param ReduceFn The reduction function.
  /// \param ReductionsBufferTy The StructTy for the reductions buffer.
  /// \param FuncAttrs Optional param to specify any function attributes that
  ///                  need to be copied to the new function.
  ///
  /// \return The GlobalToListReduce function.
  Expected<Function *>
  emitGlobalToListReduceFunction(ArrayRef<ReductionInfo> ReductionInfos,
                                 Function *ReduceFn, Type *ReductionsBufferTy,
                                 AttributeList FuncAttrs,
                                 ArrayRef<bool> IsByRef);

  /// Get the function name of a reduction function.
  std::string getReductionFuncName(StringRef Name) const;

  /// Generate a Fortran descriptor for array reductions
  ///
  /// \param DescriptorAddr Address of the descriptor to initialize
  /// \param DataPtr Pointer to the actual data the descriptor should reference
  /// \param SrcDescriptorAddr Address of the descriptor to copy metadata from
  /// \param DescriptorType Type of the descriptor structure
  /// \param DataPtrPtrGen Callback to get the base_ptr field in the descriptor
  ///
  /// \return Error if DataPtrPtrGen fails, otherwise success.
  InsertPointOrErrorTy generateReductionDescriptor(
      Value *DescriptorAddr, Value *DataPtr, Value *SrcDescriptorAddr,
      Type *DescriptorType,
      function_ref<InsertPointOrErrorTy(InsertPointTy, Value *, Value *&)>
          DataPtrPtrGen);

  /// Allocate a by-ref reduction descriptor, copy \p SrcDescriptorAddr into it,
  /// and update its data pointer to reference \p DataPtr.
  ///
  /// \param AllocaIP Insertion point for the descriptor allocation.
  /// \param RI Reduction info containing descriptor type and access callback.
  /// \param DataPtr Pointer to the actual data the descriptor should reference.
  /// \param SrcDescriptorAddr Address of the descriptor to copy metadata from.
  /// \param DescriptorPtrTy Pointer type expected by the descriptor consumer.
  ///
  /// \return The new descriptor address, or an Error if descriptor generation
  ///         fails.
  Expected<Value *> createReductionDescriptorCopy(
      InsertPointTy AllocaIP, const ReductionInfo &RI, Value *DataPtr,
      Value *SrcDescriptorAddr, Type *DescriptorPtrTy,
      const Twine &Name = ".omp.reduction.byref_descriptor");

  /// Emits reduction function.
  /// \param ReducerName Name of the function calling the reduction.
  /// \param ReductionInfos Array type containing the ReductionOps.
  /// \param ReductionGenCBKind Optional param to specify Clang or MLIR
  ///                           CodeGenCB kind.
  /// \param FuncAttrs Optional param to specify any function attributes that
  ///                  need to be copied to the new function.
  ///
  /// \return The reduction function.
  Expected<Function *> createReductionFunction(
      StringRef ReducerName, ArrayRef<ReductionInfo> ReductionInfos,
      ArrayRef<bool> IsByRef,
      ReductionGenCBKind ReductionGenCBKind = ReductionGenCBKind::MLIR,
      AttributeList FuncAttrs = {});

  /// Rewrites uses of registered declare target globals to their
  /// replacements if we are processing a device module.
  void applyDeclareTargetGlobalReplacements();

public:
  ///
  /// Design of OpenMP reductions on the GPU
  ///
  /// Consider a typical OpenMP program with one or more reduction
  /// clauses:
  ///
  /// float foo;
  /// double bar;
  /// #pragma omp target teams distribute parallel for \
  ///             reduction(+:foo) reduction(*:bar)
  /// for (int i = 0; i < N; i++) {
  ///   foo += A[i]; bar *= B[i];
  /// }
  ///
  /// where 'foo' and 'bar' are reduced across all OpenMP threads in
  /// all teams.  In our OpenMP implementation on the NVPTX device an
  /// OpenMP team is mapped to a CUDA threadblock and OpenMP threads
  /// within a team are mapped to CUDA threads within a threadblock.
  /// Our goal is to efficiently aggregate values across all OpenMP
  /// threads such that:
  ///
  ///   - the compiler and runtime are logically concise, and
  ///   - the reduction is performed efficiently in a hierarchical
  ///     manner as follows: within OpenMP threads in the same warp,
  ///     across warps in a threadblock, and finally across teams on
  ///     the NVPTX device.
  ///
  /// Introduction to Decoupling
  ///
  /// We would like to decouple the compiler and the runtime so that the
  /// latter is ignorant of the reduction variables (number, data types)
  /// and the reduction operators.  This allows a simpler interface
  /// and implementation while still attaining good performance.
  ///
  /// Pseudocode for the aforementioned OpenMP program generated by the
  /// compiler is as follows:
  ///
  /// 1. Create private copies of reduction variables on each OpenMP
  ///    thread: 'foo_private', 'bar_private'
  /// 2. Each OpenMP thread reduces the chunk of 'A' and 'B' assigned
  ///    to it and writes the result in 'foo_private' and 'bar_private'
  ///    respectively.
  /// 3. Call the OpenMP runtime on the GPU to reduce within a team
  ///    and store the result on the team master:
  ///
  ///     __kmpc_nvptx_parallel_reduce_nowait_v2(...,
  ///        reduceData, shuffleReduceFn, interWarpCpyFn)
  ///
  ///     where:
  ///       struct ReduceData {
  ///         double *foo;
  ///         double *bar;
  ///       } reduceData
  ///       reduceData.foo = &foo_private
  ///       reduceData.bar = &bar_private
  ///
  ///     'shuffleReduceFn' and 'interWarpCpyFn' are pointers to two
  ///     auxiliary functions generated by the compiler that operate on
  ///     variables of type 'ReduceData'.  They aid the runtime perform
  ///     algorithmic steps in a data agnostic manner.
  ///
  ///     'shuffleReduceFn' is a pointer to a function that reduces data
  ///     of type 'ReduceData' across two OpenMP threads (lanes) in the
  ///     same warp.  It takes the following arguments as input:
  ///
  ///     a. variable of type 'ReduceData' on the calling lane,
  ///     b. its lane_id,
  ///     c. an offset relative to the current lane_id to generate a
  ///        remote_lane_id.  The remote lane contains the second
  ///        variable of type 'ReduceData' that is to be reduced.
  ///     d. an algorithm version parameter determining which reduction
  ///        algorithm to use.
  ///
  ///     'shuffleReduceFn' retrieves data from the remote lane using
  ///     efficient GPU shuffle intrinsics and reduces, using the
  ///     algorithm specified by the 4th parameter, the two operands
  ///     element-wise.  The result is written to the first operand.
  ///
  ///     Different reduction algorithms are implemented in different
  ///     runtime functions, all calling 'shuffleReduceFn' to perform
  ///     the essential reduction step.  Therefore, based on the 4th
  ///     parameter, this function behaves slightly differently to
  ///     cooperate with the runtime to ensure correctness under
  ///     different circumstances.
  ///
  ///     'InterWarpCpyFn' is a pointer to a function that transfers
  ///     reduced variables across warps.  It tunnels, through CUDA
  ///     shared memory, the thread-private data of type 'ReduceData'
  ///     from lane 0 of each warp to a lane in the first warp.
  /// 4. Call the OpenMP runtime on the GPU to reduce across teams.
  ///    The last team writes the global reduced value to memory.
  ///
  ///     ret = __kmpc_gpu_teams_reduce_nowait(...,
  ///             reduceData, shuffleReduceFn, interWarpCpyFn,
  ///             scratchpadCopyFn, loadAndReduceFn)
  ///
  ///     'scratchpadCopyFn' is a helper that stores reduced
  ///     data from the team master to a scratchpad array in
  ///     global memory.
  ///
  ///     'loadAndReduceFn' is a helper that loads data from
  ///     the scratchpad array and reduces it with the input
  ///     operand.
  ///
  ///     These compiler generated functions hide address
  ///     calculation and alignment information from the runtime.
  /// 5. if ret == 1:
  ///     The team master of the last team stores the reduced
  ///     result to the globals in memory.
  ///     foo += reduceData.foo; bar *= reduceData.bar
  ///
  ///
  /// Warp Reduction Algorithms
  ///
  /// On the warp level, we have three algorithms implemented in the
  /// OpenMP runtime depending on the number of active lanes:
  ///
  /// Full Warp Reduction
  ///
  /// The reduce algorithm within a warp where all lanes are active
  /// is implemented in the runtime as follows:
  ///
  /// full_warp_reduce(void *reduce_data,
  ///                  kmp_ShuffleReductFctPtr ShuffleReduceFn) {
  ///   for (int offset = WARPSIZE/2; offset > 0; offset /= 2)
  ///     ShuffleReduceFn(reduce_data, 0, offset, 0);
  /// }
  ///
  /// The algorithm completes in log(2, WARPSIZE) steps.
  ///
  /// 'ShuffleReduceFn' is used here with lane_id set to 0 because it is
  /// not used therefore we save instructions by not retrieving lane_id
  /// from the corresponding special registers.  The 4th parameter, which
  /// represents the version of the algorithm being used, is set to 0 to
  /// signify full warp reduction.
  ///
  /// In this version, 'ShuffleReduceFn' behaves, per element, as follows:
  ///
  /// #reduce_elem refers to an element in the local lane's data structure
  /// #remote_elem is retrieved from a remote lane
  /// remote_elem = shuffle_down(reduce_elem, offset, WARPSIZE);
  /// reduce_elem = reduce_elem REDUCE_OP remote_elem;
  ///
  /// Contiguous Partial Warp Reduction
  ///
  /// This reduce algorithm is used within a warp where only the first
  /// 'n' (n <= WARPSIZE) lanes are active.  It is typically used when the
  /// number of OpenMP threads in a parallel region is not a multiple of
  /// WARPSIZE.  The algorithm is implemented in the runtime as follows:
  ///
  /// void
  /// contiguous_partial_reduce(void *reduce_data,
  ///                           kmp_ShuffleReductFctPtr ShuffleReduceFn,
  ///                           int size, int lane_id) {
  ///   int curr_size;
  ///   int offset;
  ///   curr_size = size;
  ///   mask = curr_size/2;
  ///   while (offset>0) {
  ///     ShuffleReduceFn(reduce_data, lane_id, offset, 1);
  ///     curr_size = (curr_size+1)/2;
  ///     offset = curr_size/2;
  ///   }
  /// }
  ///
  /// In this version, 'ShuffleReduceFn' behaves, per element, as follows:
  ///
  /// remote_elem = shuffle_down(reduce_elem, offset, WARPSIZE);
  /// if (lane_id < offset)
  ///     reduce_elem = reduce_elem REDUCE_OP remote_elem
  /// else
  ///     reduce_elem = remote_elem
  ///
  /// This algorithm assumes that the data to be reduced are located in a
  /// contiguous subset of lanes starting from the first.  When there is
  /// an odd number of active lanes, the data in the last lane is not
  /// aggregated with any other lane's dat but is instead copied over.
  ///
  /// Dispersed Partial Warp Reduction
  ///
  /// This algorithm is used within a warp when any discontiguous subset of
  /// lanes are active.  It is used to implement the reduction operation
  /// across lanes in an OpenMP simd region or in a nested parallel region.
  ///
  /// void
  /// dispersed_partial_reduce(void *reduce_data,
  ///                          kmp_ShuffleReductFctPtr ShuffleReduceFn) {
  ///   int size, remote_id;
  ///   int logical_lane_id = number_of_active_lanes_before_me() * 2;
  ///   do {
  ///       remote_id = next_active_lane_id_right_after_me();
  ///       # the above function returns 0 of no active lane
  ///       # is present right after the current lane.
  ///       size = number_of_active_lanes_in_this_warp();
  ///       logical_lane_id /= 2;
  ///       ShuffleReduceFn(reduce_data, logical_lane_id,
  ///                       remote_id-1-threadIdx.x, 2);
  ///   } while (logical_lane_id % 2 == 0 && size > 1);
  /// }
  ///
  /// There is no assumption made about the initial state of the reduction.
  /// Any number of lanes (>=1) could be active at any position.  The reduction
  /// result is returned in the first active lane.
  ///
  /// In this version, 'ShuffleReduceFn' behaves, per element, as follows:
  ///
  /// remote_elem = shuffle_down(reduce_elem, offset, WARPSIZE);
  /// if (lane_id % 2 == 0 && offset > 0)
  ///     reduce_elem = reduce_elem REDUCE_OP remote_elem
  /// else
  ///     reduce_elem = remote_elem
  ///
  ///
  /// Intra-Team Reduction
  ///
  /// This function, as implemented in the runtime call
  /// '__kmpc_nvptx_parallel_reduce_nowait_v2', aggregates data across OpenMP
  /// threads in a team.  It first reduces within a warp using the
  /// aforementioned algorithms.  We then proceed to gather all such
  /// reduced values at the first warp.
  ///
  /// The runtime makes use of the function 'InterWarpCpyFn', which copies
  /// data from each of the "warp master" (zeroth lane of each warp, where
  /// warp-reduced data is held) to the zeroth warp.  This step reduces (in
  /// a mathematical sense) the problem of reduction across warp masters in
  /// a block to the problem of warp reduction.
  ///
  ///
  /// Inter-Team Reduction
  ///
  /// Once a team has reduced its data to a single value, it is stored in
  /// a global scratchpad array.  Since each team has a distinct slot, this
  /// can be done without locking.
  ///
  /// The last team to write to the scratchpad array proceeds to reduce the
  /// scratchpad array.  One or more workers in the last team use the helper
  /// 'loadAndReduceDataFn' to load and reduce values from the array, i.e.,
  /// the k'th worker reduces every k'th element.
  ///
  /// Finally, a call is made to '__kmpc_nvptx_parallel_reduce_nowait_v2' to
  /// reduce across workers and compute a globally reduced value.
  ///
  /// \param Loc                The location where the reduction was
  ///                           encountered. Must be within the associate
  ///                           directive and after the last local access to the
  ///                           reduction variables.
  /// \param AllocaIP           An insertion point suitable for allocas usable
  ///                           in reductions.
  /// \param CodeGenIP          An insertion point suitable for code
  ///                           generation.
  /// \param ReductionInfos     A list of info on each reduction
  ///                           variable.
  /// \param IsNoWait           Optional flag set if the reduction is
  ///                           marked as nowait.
  /// \param IsByRef For each reduction clause, whether the reduction is by-ref.
  /// \param IsTeamsReduction   Optional flag set if it is a teams
  ///                           reduction.
  /// \param IsSPMD             Optional flag set when the surrounding kernel
  ///                           is compiled in SPMD execution mode (every
  ///                           reduction private is then known to be a
  ///                           per-thread scratch alloca).  When false, the
  ///                           teams-reduction call site emits per-thread
  ///                           scratch and copies the team-local value in so
  ///                           the runtime's cross-team work cannot race on
  ///                           team-shared LDS storage produced by Generic
  ///                           globalization (Generic-SPMD case after
  ///                           OpenMPOpt SPMD-ization).
  /// \param GridValue          Optional GPU grid value.
  /// used for teams reduction.
  /// \param SrcLocInfo         Source location information global.
  LLVM_ABI InsertPointOrErrorTy createReductionsGPU(
      const LocationDescription &Loc, InsertPointTy AllocaIP,
      InsertPointTy CodeGenIP, ArrayRef<ReductionInfo> ReductionInfos,
      ArrayRef<bool> IsByRef, bool IsNoWait = false,
      bool IsTeamsReduction = false, bool IsSPMD = false,
      ReductionGenCBKind ReductionGenCBKind = ReductionGenCBKind::MLIR,
      std::optional<omp::GV> GridValue = {}, Value *SrcLocInfo = nullptr);

  // TODO: provide atomic and non-atomic reduction generators for reduction
  // operators defined by the OpenMP specification.

  /// Generator for '#omp reduction'.
  ///
  /// Emits the IR instructing the runtime to perform the specific kind of
  /// reductions. Expects reduction variables to have been privatized and
  /// initialized to reduction-neutral values separately. Emits the calls to
  /// runtime functions as well as the reduction function and the basic blocks
  /// performing the reduction atomically and non-atomically.
  ///
  /// The code emitted for the following:
  ///
  /// \code
  ///   type var_1;
  ///   type var_2;
  ///   #pragma omp <directive> reduction(reduction-op:var_1,var_2)
  ///   /* body */;
  /// \endcode
  ///
  /// corresponds to the following sketch.
  ///
  /// \code
  /// void _outlined_par() {
  ///   // N is the number of different reductions.
  ///   void *red_array[] = {privatized_var_1, privatized_var_2, ...};
  ///   switch(__kmpc_reduce(..., N, /*size of data in red array*/, red_array,
  ///                        _omp_reduction_func,
  ///                        _gomp_critical_user.reduction.var)) {
  ///   case 1: {
  ///     var_1 = var_1 <reduction-op> privatized_var_1;
  ///     var_2 = var_2 <reduction-op> privatized_var_2;
  ///     // ...
  ///    __kmpc_end_reduce(...);
  ///     break;
  ///   }
  ///   case 2: {
  ///     _Atomic<ReductionOp>(var_1, privatized_var_1);
  ///     _Atomic<ReductionOp>(var_2, privatized_var_2);
  ///     // ...
  ///     break;
  ///   }
  ///   default: break;
  ///   }
  /// }
  ///
  /// void _omp_reduction_func(void **lhs, void **rhs) {
  ///   *(type *)lhs[0] = *(type *)lhs[0] <reduction-op> *(type *)rhs[0];
  ///   *(type *)lhs[1] = *(type *)lhs[1] <reduction-op> *(type *)rhs[1];
  ///   // ...
  /// }
  /// \endcode
  ///
  /// \param Loc                The location where the reduction was
  ///                           encountered. Must be within the associate
  ///                           directive and after the last local access to the
  ///                           reduction variables.
  /// \param AllocaIP           An insertion point suitable for allocas usable
  ///                           in reductions.
  /// \param ReductionInfos     A list of info on each reduction variable.
  /// \param IsNoWait           A flag set if the reduction is marked as nowait.
  /// \param IsByRef            A flag set if the reduction is using reference
  /// or direct value.
  /// \param IsTeamsReduction   Optional flag set if it is a teams
  ///                           reduction.
  LLVM_ABI InsertPointOrErrorTy createReductions(
      const LocationDescription &Loc, InsertPointTy AllocaIP,
      ArrayRef<ReductionInfo> ReductionInfos, ArrayRef<bool> IsByRef,
      bool IsNoWait = false, bool IsTeamsReduction = false);

  ///}

  /// Emit the host runtime lookups that redirect the `in_reduction`
  /// list items of an `omp.target` region to their per-task reduction-private
  /// storage.
  ///
  /// This owns the complete runtime-generation path for target `in_reduction`.
  /// It computes the executing thread's gtid once for the whole target body (so
  /// a target with several in_reduction items does not emit a redundant
  /// `__kmpc_global_thread_num` per item), then for each item emits
  /// `__kmpc_task_reduction_get_th_data(gtid, /*descriptor=*/null, origPtr)`
  /// with the address-space normalization required by the runtime entry point.
  /// The NULL descriptor makes the runtime walk the enclosing taskgroups to
  /// find the matching `task_reduction` registration for the item. The lookups
  /// are emitted at \p Loc, which must be inside the target task body.
  ///
  /// The front-end-specific work (matching each `in_reduction` item to its
  /// mapped storage and binding the generated private pointer back to the
  /// right value) stays with the caller: each generated private pointer is
  /// handed back through \p MapPrivateCB.
  ///
  /// \param Loc          Insertion point for the target body.
  /// \param OrigPtrs     Per item, the mapped original pointer used as the
  ///                     runtime `orig` argument.
  /// \param ResultPtrTys Per item, the type the returned private pointer must
  ///                     have (for address-space normalization). Must have the
  ///                     same length as \p OrigPtrs.
  /// \param MapPrivateCB Called once per item, in list order, with the item
  ///                     index and the generated per-task private pointer.
  /// \returns The insertion point after the emitted lookups.
  LLVM_ABI InsertPointTy createTargetInReduction(
      const LocationDescription &Loc, ArrayRef<Value *> OrigPtrs,
      ArrayRef<Type *> ResultPtrTys,
      function_ref<void(unsigned, Value *)> MapPrivateCB);

  /// Return the insertion point used by the underlying IRBuilder.
  InsertPointTy getInsertionPoint() { return Builder.saveIP(); }

  /// Update the internal location to \p Loc.
  bool updateToLocation(const LocationDescription &Loc) {
    Builder.restoreIP(Loc.IP);
    Builder.SetCurrentDebugLocation(Loc.DL);
    return Loc.IP.isValid();
  }

  /// Return the function declaration for the runtime function with \p FnID.
  LLVM_ABI FunctionCallee getOrCreateRuntimeFunction(Module &M,
                                                     omp::RuntimeFunction FnID);

  LLVM_ABI Function *getOrCreateRuntimeFunctionPtr(omp::RuntimeFunction FnID);

  LLVM_ABI CallInst *createRuntimeFunctionCall(FunctionCallee Callee,
                                               ArrayRef<Value *> Args,
                                               const Twine &Name = "");

  /// Return the (LLVM-IR) string describing the source location \p LocStr.
  LLVM_ABI Constant *getOrCreateSrcLocStr(StringRef LocStr,
                                          uint32_t &SrcLocStrSize);

  /// Return the (LLVM-IR) string describing the default source location.
  LLVM_ABI Constant *getOrCreateDefaultSrcLocStr(uint32_t &SrcLocStrSize);

  /// Return the (LLVM-IR) string describing the source location identified by
  /// the arguments.
  LLVM_ABI Constant *getOrCreateSrcLocStr(StringRef FunctionName,
                                          StringRef FileName, unsigned Line,
                                          unsigned Column,
                                          uint32_t &SrcLocStrSize);

  /// Return the (LLVM-IR) string describing the DebugLoc \p DL. Use \p F as
  /// fallback if \p DL does not specify the function name.
  LLVM_ABI Constant *getOrCreateSrcLocStr(DebugLoc DL, uint32_t &SrcLocStrSize,
                                          const Function *F = nullptr);

  /// Return the (LLVM-IR) string describing the source location \p Loc.
  LLVM_ABI Constant *getOrCreateSrcLocStr(const LocationDescription &Loc,
                                          uint32_t &SrcLocStrSize);

  /// Return an ident_t* encoding the source location \p SrcLocStr and \p Flags.
  /// TODO: Create a enum class for the Reserve2Flags
  LLVM_ABI Constant *getOrCreateIdent(Constant *SrcLocStr,
                                      uint32_t SrcLocStrSize,
                                      omp::IdentFlag Flags = omp::IdentFlag(0),
                                      unsigned Reserve2Flags = 0);

  /// Create a hidden global flag \p Name in the module with initial value \p
  /// Value.
  LLVM_ABI GlobalValue *createGlobalFlag(unsigned Value, StringRef Name);

  /// Emit the llvm.used metadata.
  LLVM_ABI void emitUsed(StringRef Name, ArrayRef<llvm::WeakTrackingVH> List);

  /// Emit the kernel execution mode.
  LLVM_ABI GlobalVariable *
  emitKernelExecutionMode(StringRef KernelName, omp::OMPTgtExecModeFlags Mode);

  /// Generate control flow and cleanup for cancellation.
  ///
  /// \param CancelFlag Flag indicating if the cancellation is performed.
  /// \param CanceledDirective The kind of directive that is cancled.
  /// \param ExitCB Extra code to be generated in the exit block.
  ///
  /// \return an error, if any were triggered during execution.
  LLVM_ABI Error emitCancelationCheckImpl(Value *CancelFlag,
                                          omp::Directive CanceledDirective);

  /// Generate a target region entry call.
  ///
  /// \param Loc The location at which the request originated and is fulfilled.
  /// \param AllocaIP The insertion point to be used for alloca instructions.
  /// \param Return Return value of the created function returned by reference.
  /// \param DeviceID Identifier for the device via the 'device' clause.
  /// \param NumTeams Numer of teams for the region via the 'num_teams' clause
  ///                 or 0 if unspecified and -1 if there is no 'teams' clause.
  /// \param NumThreads Number of threads via the 'thread_limit' clause.
  /// \param HostPtr Pointer to the host-side pointer of the target kernel.
  /// \param KernelArgs Array of arguments to the kernel.
  LLVM_ABI InsertPointTy emitTargetKernel(const LocationDescription &Loc,
                                          InsertPointTy AllocaIP,
                                          Value *&Return, Value *Ident,
                                          Value *DeviceID, Value *NumTeams,
                                          Value *NumThreads, Value *HostPtr,
                                          ArrayRef<Value *> KernelArgs);

  /// Generate a flush: a fence on a GPU, and a runtime call otherwise.
  ///
  /// \param Loc The location at which the request originated and is fulfilled.
  /// \param AO The memory ordering of the flush. NotAtomic is a flush with a
  /// list, which is treated as seq_cst.
  /// \param Scope The memory scope of the flush.
  LLVM_ABI void
  emitFlush(const LocationDescription &Loc,
            AtomicOrdering AO = AtomicOrdering::SequentiallyConsistent,
            AtomicScope Scope = AtomicScope::Device);

  /// The finalization stack made up of finalize callbacks currently in-flight,
  /// wrapped into FinalizationInfo objects that reference also the finalization
  /// target block and the kind of cancellable directive.
  SmallVector<FinalizationInfo, 8> FinalizationStack;

  /// Return true if the last entry in the finalization stack is of kind \p DK
  /// and cancellable.
  bool isLastFinalizationInfoCancellable(omp::Directive DK) {
    return !FinalizationStack.empty() &&
           FinalizationStack.back().IsCancellable &&
           FinalizationStack.back().DK == DK;
  }

  /// Generate a taskwait runtime call.
  ///
  /// \param Loc The location at which the request originated and is fulfilled.
  LLVM_ABI void emitTaskwaitImpl(const LocationDescription &Loc);

  /// Generate a taskyield runtime call.
  ///
  /// \param Loc The location at which the request originated and is fulfilled.
  LLVM_ABI void emitTaskyieldImpl(const LocationDescription &Loc);

  /// Return the current thread ID.
  ///
  /// \param Ident The ident (ident_t*) describing the query origin.
  LLVM_ABI Value *getOrCreateThreadID(Value *Ident);

  /// The OpenMPIRBuilder Configuration
  OpenMPIRBuilderConfig Config;

  /// The underlying LLVM-IR module
  Module &M;

  /// The LLVM-IR Builder used to create IR.
  IRBuilder<> Builder;

  /// Map to remember source location strings
  StringMap<Constant *> SrcLocStrMap;

  /// Map to remember existing ident_t*.
  DenseMap<std::pair<Constant *, uint64_t>, Constant *> IdentMap;

  /// Info manager to keep track of target regions.
  OffloadEntriesInfoManager OffloadInfoManager;

  /// The target triple of the underlying module.
  const Triple T;

  /// Helper that contains information about regions we need to outline
  /// during finalization.
  struct LLVM_ABI OutlineInfo {
    using PostOutlineCBTy = std::function<void(Function &)>;
    PostOutlineCBTy PostOutlineCB;
    BasicBlock *EntryBB, *ExitBB, *OuterAllocBB;
    SmallVector<BasicBlock *> OuterDeallocBBs;
    SmallVector<Value *, 2> ExcludeArgsFromAggregate;
    SetVector<Value *> Inputs, Outputs;
    // TODO: this should be safe to enable by default
    bool FixUpNonEntryAllocas = false;

    virtual ~OutlineInfo() = default;

    /// Collect all blocks in between EntryBB and ExitBB in both the given
    /// vector and set.
    void collectBlocks(SmallPtrSetImpl<BasicBlock *> &BlockSet,
                       SmallVectorImpl<BasicBlock *> &BlockVector);

    /// Create a CodeExtractor instance based on the information stored in this
    /// structure, the list of collected blocks from a previous call to
    /// \c collectBlocks and a flag stating whether arguments must be passed in
    /// address space 0.
    virtual std::unique_ptr<CodeExtractor>
    createCodeExtractor(ArrayRef<BasicBlock *> Blocks,
                        bool ArgsInZeroAddressSpace, Twine Suffix = Twine(""));

    /// Return the function that contains the region to be outlined.
    Function *getFunction() const { return EntryBB->getParent(); }
  };

  /// Collection of regions that need to be outlined during finalization.
  SmallVector<std::unique_ptr<OutlineInfo>, 16> OutlineInfos;

  /// A collection of candidate target functions that's constant allocas will
  /// attempt to be raised on a call of finalize after all currently enqueued
  /// outline info's have been processed.
  SmallVector<llvm::Function *, 16> ConstantAllocaRaiseCandidates;

  /// Describes a declare target global variable replacement to be applied
  /// during finalization.
  struct DeclareTargetGlobalReplacement {
    GlobalValue *Original;
    GlobalValue *Replacement;
  };

  /// Collection of declare target globals to rewrite uses of during
  /// device module finalizaiton.
  SmallVector<DeclareTargetGlobalReplacement, 8>
      DeclareTargetGlobalReplacements;

  /// Collection of owned canonical loop objects that eventually need to be
  /// free'd.
  std::forward_list<CanonicalLoopInfo> LoopInfos;

  /// Collection of owned ScanInfo objects that eventually need to be free'd.
  std::forward_list<ScanInfo> ScanInfos;

  /// Add a new region that will be outlined later.
  void addOutlineInfo(std::unique_ptr<OutlineInfo> &&OI) {
    OutlineInfos.emplace_back(std::move(OI));
  }

  /// Return true if \p Fn has a region registered for outlining that has not
  /// been processed yet.
  bool hasPendingOutlines(const Function *Fn) const {
    return any_of(OutlineInfos, [Fn](const std::unique_ptr<OutlineInfo> &OI) {
      return OI->getFunction() == Fn;
    });
  }

  /// An ordered map of auto-generated variables to their unique names.
  /// It stores variables with the following names: 1) ".gomp_critical_user_" +
  /// <critical_section_name> + ".var" for "omp critical" directives; 2)
  /// <mangled_name_for_global_var> + ".cache." for cache for threadprivate
  /// variables.
  StringMap<GlobalVariable *, BumpPtrAllocator> InternalVars;

  /// Computes the size of type in bytes.
  LLVM_ABI Value *getSizeInBytes(Value *BasePtr);

  // Emit a branch from the current block to the Target block only if
  // the current block has a terminator.
  LLVM_ABI void emitBranch(BasicBlock *Target);

  // If BB has no use then delete it and return. Else place BB after the current
  // block, if possible, or else at the end of the function. Also add a branch
  // from current block to BB if current block does not have a terminator.
  LLVM_ABI void emitBlock(BasicBlock *BB, Function *CurFn,
                          bool IsFinished = false);

  /// Emits code for OpenMP 'if' clause using specified \a BodyGenCallbackTy
  /// Here is the logic:
  /// if (Cond) {
  ///   ThenGen();
  /// } else {
  ///   ElseGen();
  /// }
  ///
  /// \return an error, if any were triggered during execution.
  LLVM_ABI Error emitIfClause(Value *Cond, BodyGenCallbackTy ThenGen,
                              BodyGenCallbackTy ElseGen,
                              InsertPointTy AllocaIP = {},
                              ArrayRef<BasicBlock *> DeallocBlocks = {});

  /// Create the global variable holding the offload mappings information.
  LLVM_ABI GlobalVariable *
  createOffloadMaptypes(SmallVectorImpl<uint64_t> &Mappings,
                        std::string VarName);

  /// Create the global variable holding the offload names information.
  LLVM_ABI GlobalVariable *
  createOffloadMapnames(SmallVectorImpl<llvm::Constant *> &Names,
                        std::string VarName);

  struct MapperAllocas {
    AllocaInst *ArgsBase = nullptr;
    AllocaInst *Args = nullptr;
    AllocaInst *ArgSizes = nullptr;
  };

  /// Create the allocas instruction used in call to mapper functions.
  LLVM_ABI void createMapperAllocas(const LocationDescription &Loc,
                                    InsertPointTy AllocaIP,
                                    unsigned NumOperands,
                                    struct MapperAllocas &MapperAllocas);

  /// Create the call for the target mapper function.
  /// \param Loc The source location description.
  /// \param MapperFunc Function to be called.
  /// \param SrcLocInfo Source location information global.
  /// \param MaptypesArg The argument types.
  /// \param MapnamesArg The argument names.
  /// \param MapperAllocas The AllocaInst used for the call.
  /// \param DeviceID Device ID for the call.
  /// \param NumOperands Number of operands in the call.
  LLVM_ABI void emitMapperCall(const LocationDescription &Loc,
                               Function *MapperFunc, Value *SrcLocInfo,
                               Value *MaptypesArg, Value *MapnamesArg,
                               struct MapperAllocas &MapperAllocas,
                               int64_t DeviceID, unsigned NumOperands);

  /// Container for the arguments used to pass data to the runtime library.
  struct TargetDataRTArgs {
    /// The array of base pointer passed to the runtime library.
    Value *BasePointersArray = nullptr;
    /// The array of section pointers passed to the runtime library.
    Value *PointersArray = nullptr;
    /// The array of sizes passed to the runtime library.
    Value *SizesArray = nullptr;
    /// The array of map types passed to the runtime library for the beginning
    /// of the region or for the entire region if there are no separate map
    /// types for the region end.
    Value *MapTypesArray = nullptr;
    /// The array of map types passed to the runtime library for the end of the
    /// region, or nullptr if there are no separate map types for the region
    /// end.
    Value *MapTypesArrayEnd = nullptr;
    /// The array of user-defined mappers passed to the runtime library.
    Value *MappersArray = nullptr;
    /// The array of original declaration names of mapped pointers sent to the
    /// runtime library for debugging
    Value *MapNamesArray = nullptr;

    struct NonContiguousDescriptor {
      /// The entry in PointersArray that refers to this descriptor.
      unsigned MapIndex;
      AllocaInst *Storage;
    };
    /// Descriptors referenced by PointersArray need their own task-private
    /// copies when the runtime call is deferred.
    SmallVector<NonContiguousDescriptor, 2> NonContiguousDescriptors;

    explicit TargetDataRTArgs() = default;
    explicit TargetDataRTArgs(Value *BasePointersArray, Value *PointersArray,
                              Value *SizesArray, Value *MapTypesArray,
                              Value *MapTypesArrayEnd, Value *MappersArray,
                              Value *MapNamesArray)
        : BasePointersArray(BasePointersArray), PointersArray(PointersArray),
          SizesArray(SizesArray), MapTypesArray(MapTypesArray),
          MapTypesArrayEnd(MapTypesArrayEnd), MappersArray(MappersArray),
          MapNamesArray(MapNamesArray) {}
  };

  /// Container to pass the default attributes with which a kernel must be
  /// launched, used to set kernel attributes and populate associated static
  /// structures.
  ///
  /// For max values, < 0 means unset, == 0 means set but unknown at compile
  /// time. The number of max values will be 1 except for the case where
  /// ompx_bare is set.
  struct TargetKernelDefaultAttrs {
    omp::OMPTgtExecModeFlags ExecFlags =
        omp::OMPTgtExecModeFlags::OMP_TGT_EXEC_MODE_GENERIC;
    SmallVector<int32_t, 3> MaxTeams = {-1};
    SmallVector<int32_t, 3> MinTeams = {1};
    SmallVector<int32_t, 3> MaxThreads = {-1};
    SmallVector<int32_t, 3> MinThreads = {1};
    int32_t ReductionDataSize = 0;
  };

  /// Container to pass LLVM IR runtime values or constants related to the
  /// number of teams and threads with which the kernel must be launched, as
  /// well as the trip count of the loop, if it is an SPMD or Generic-SPMD
  /// kernel. These must be defined in the host prior to the call to the kernel
  /// launch OpenMP RTL function.
  struct TargetKernelRuntimeAttrs {
    SmallVector<Value *, 3> MaxTeams = {nullptr};
    SmallVector<Value *, 3> MinTeams = {nullptr};
    SmallVector<Value *, 3> TargetThreadLimit = {nullptr};
    SmallVector<Value *, 3> TeamsThreadLimit = {nullptr};

    /// 'parallel' construct 'num_threads' clause value, if present and it is an
    /// SPMD kernel.
    SmallVector<Value *> MaxThreads = {nullptr};

    /// Total number of iterations of the SPMD or Generic-SPMD kernel or null if
    /// it is a generic kernel.
    Value *LoopTripCount = nullptr;

    /// Device ID value used in the kernel launch.
    Value *DeviceID = nullptr;
  };

  /// Data structure that contains the needed information to construct the
  /// kernel args vector.
  struct TargetKernelArgs {
    /// Number of arguments passed to the runtime library.
    unsigned NumTargetItems = 0;
    /// Arguments passed to the runtime library
    TargetDataRTArgs RTArgs;
    /// The number of iterations
    Value *NumIterations = nullptr;
    /// The number of teams.
    ArrayRef<Value *> NumTeams;
    /// The number of threads.
    ArrayRef<Value *> NumThreads;
    /// The size of the dynamic shared memory.
    Value *DynCGroupMem = nullptr;
    /// True if the kernel has 'no wait' clause.
    bool HasNoWait = false;
    /// True if the kernel strictly requires the number of blocks and threads
    /// above to run.
    bool StrictBlocks = false;
    bool StrictThreads = false;
    /// The fallback mechanism for the shared memory.
    omp::OMPDynGroupprivateFallbackType DynCGroupMemFallback =
        omp::OMPDynGroupprivateFallbackType::Abort;

    // Constructors for TargetKernelArgs.
    TargetKernelArgs() = default;
    TargetKernelArgs(unsigned NumTargetItems, TargetDataRTArgs RTArgs,
                     Value *NumIterations, ArrayRef<Value *> NumTeams,
                     ArrayRef<Value *> NumThreads, Value *DynCGroupMem,
                     bool HasNoWait, bool StrictBlocks, bool StrictThreads,
                     omp::OMPDynGroupprivateFallbackType DynCGroupMemFallback)
        : NumTargetItems(NumTargetItems), RTArgs(RTArgs),
          NumIterations(NumIterations), NumTeams(NumTeams),
          NumThreads(NumThreads), DynCGroupMem(DynCGroupMem),
          HasNoWait(HasNoWait), StrictBlocks(StrictBlocks),
          StrictThreads(StrictThreads),
          DynCGroupMemFallback(DynCGroupMemFallback) {}
  };

  /// Create the kernel args vector used by emitTargetKernel. This function
  /// creates various constant values that are used in the resulting args
  /// vector.
  LLVM_ABI static void getKernelArgsVector(TargetKernelArgs &KernelArgs,
                                           IRBuilderBase &Builder,
                                           SmallVector<Value *> &ArgsVector);

  /// Struct that keeps the information that should be kept throughout
  /// a 'target data' region.
  class TargetDataInfo {
    /// Set to true if device pointer information have to be obtained.
    bool RequiresDevicePointerInfo = false;
    /// Set to true if Clang emits separate runtime calls for the beginning and
    /// end of the region.  These calls might have separate map type arrays.
    bool SeparateBeginEndCalls = false;

  public:
    TargetDataRTArgs RTArgs;

    SmallMapVector<const Value *, std::pair<Value *, Value *>, 4>
        DevicePtrInfoMap;

    /// Indicate whether any user-defined mapper exists.
    bool HasMapper = false;
    /// The total number of pointers passed to the runtime library.
    unsigned NumberOfPtrs = 0u;

    bool EmitDebug = false;

    /// Whether the `target ... data` directive has a `nowait` clause.
    bool HasNoWait = false;

    explicit TargetDataInfo() = default;
    explicit TargetDataInfo(bool RequiresDevicePointerInfo,
                            bool SeparateBeginEndCalls)
        : RequiresDevicePointerInfo(RequiresDevicePointerInfo),
          SeparateBeginEndCalls(SeparateBeginEndCalls) {}
    /// Clear information about the data arrays.
    void clearArrayInfo() {
      RTArgs = TargetDataRTArgs();
      HasMapper = false;
      NumberOfPtrs = 0u;
    }
    /// Return true if the current target data information has valid arrays.
    bool isValid() {
      return RTArgs.BasePointersArray && RTArgs.PointersArray &&
             RTArgs.SizesArray && RTArgs.MapTypesArray &&
             (!HasMapper || RTArgs.MappersArray) && NumberOfPtrs;
    }
    bool requiresDevicePointerInfo() { return RequiresDevicePointerInfo; }
    bool separateBeginEndCalls() { return SeparateBeginEndCalls; }
  };

  enum class DeviceInfoTy { None, Pointer, Address };
  using MapValuesArrayTy = SmallVector<Value *, 4>;
  using MapDeviceInfoArrayTy = SmallVector<DeviceInfoTy, 4>;
  using MapFlagsArrayTy = SmallVector<omp::OpenMPOffloadMappingFlags, 4>;
  using MapNamesArrayTy = SmallVector<Constant *, 4>;
  using MapDimArrayTy = SmallVector<uint64_t, 4>;
  using MapNonContiguousArrayTy = SmallVector<MapValuesArrayTy, 4>;
  using MapHasAttachPtrArrayTy = SmallVector<bool, 4>;

  /// This structure contains combined information generated for mappable
  /// clauses, including base pointers, pointers, sizes, map types, user-defined
  /// mappers, and non-contiguous information.
  struct MapInfosTy {
    struct StructNonContiguousInfo {
      bool IsNonContiguous = false;
      MapDimArrayTy Dims;
      MapNonContiguousArrayTy Offsets;
      MapNonContiguousArrayTy Counts;
      MapNonContiguousArrayTy Strides;
    };
    MapValuesArrayTy BasePointers;
    MapValuesArrayTy Pointers;
    MapDeviceInfoArrayTy DevicePointers;
    MapValuesArrayTy Sizes;
    MapFlagsArrayTy Types;
    MapNamesArrayTy Names;
    /// True for entries that have an attach ptr, and thus an accompanying
    /// ATTACH entry linking that ptr to its ptee.
    ///
    /// This is a property of the storage block an entry describes, not of the
    /// map clause list item: it is true iff the entry's storage is the pointee
    /// storage reached through some attach ptr. So, for `int *p; map(p[1:10])`,
    /// which produces
    ///   &p[1], &p[1], 10*sizeof(int), TO|FROM   <- HasAttachPtr = true
    ///   &p,    &p[1], sizeof(void*),  ATTACH    <- HasAttachPtr = false
    /// it is set on the pointee entry only. It is never set on the ATTACH entry
    /// itself, nor on an entry that maps the pointer as an object in its own
    /// right (e.g. the `map(p)` entry for the pointer's own storage).
    ///
    /// It is set on every entry whose storage lies in a pointee block,
    /// including a combined struct entry for such a block and the individual
    /// member entries that are MEMBER_OF it. e.g. for
    /// `map(s2.s1p->x, s2.s1p->y)`:
    ///   &s2.s1p[0], &s2.s1p->x, sizeof(x..y), ALLOC        <- true
    ///   &s2.s1p[0], &s2.s1p->x, 4, MEMBER_OF(1)|TO|FROM    <- true
    ///   &s2.s1p[0], &s2.s1p->y, 4, MEMBER_OF(1)|TO|FROM    <- true
    ///   &s2.s1p,    &s2.s1p->x, sizeof(void*), ATTACH      <- false
    /// with s2.s1p as the attach ptr for all three.
    MapHasAttachPtrArrayTy HasAttachPtr;
    StructNonContiguousInfo NonContigInfo;

    /// Represents a group of mapper sub-components produced by an `iterator`
    /// modifier on a `declare mapper`'s map clause: the component count is
    /// only known at runtime, so these are pushed one at a time via
    /// __tgt_push_mapper_component from inside a generated loop, rather than
    /// being added to the arrays above. Only consumed by
    /// emitUserDefinedMapper; emitOffloadingArrays ignores this field.
    struct DynamicSegment {
      /// Runtime (i64) trip count for this segment.
      Value *Count = nullptr;
      /// Emits the code computing one iteration's (BasePointer, Pointer,
      /// Size) triple, given the loop's linear induction variable (0-based,
      /// i64). Owning (not function_ref): the callable is typically a
      /// lambda temporary assigned in after construction, which would
      /// otherwise dangle by the time this is invoked. Returns an Error if the
      /// entry could not be computed, e.g. on region conversion failure.
      std::function<Expected<SmallVector<Value *, 3>>(IRBuilderBase &, Value *)>
          GenEntry;
      /// Map type/HasAttachPtr, constant across the segment.
      omp::OpenMPOffloadMappingFlags Type =
          omp::OpenMPOffloadMappingFlags::OMP_MAP_NONE;
      bool HasAttachPtr = false;
      /// User-defined mapper to invoke for this segment's component, if the
      /// underlying map clause carries one (mirrors CustomMapperCB for the
      /// statically-known components above).
      Function *ChildMapperFn = nullptr;

      /// Pointee storage reached through a pointer (e.g. the data of a Fortran
      /// ALLOCATABLE component, whose descriptor is a statically-known
      /// component) lives in its own storage block, so its components cannot
      /// be MEMBER_OF the mapped variable. When PointeeParentBegin is set, a
      /// storage-only parent spanning [PointeeParentBegin, +PointeeParentSize)
      /// with base PointeeParentBase is pushed before the loop, if
      /// PointeeParentCond holds (typically "non-zero trip count"), and this
      /// segment's components are MEMBER_OF it (with ChildMapperFn, the child
      /// mapper's entries are instead entries of their own inside it): their
      /// Type must then carry no MEMBER_OF bits, the index being only known at
      /// runtime. The parent and the components are pointee storage, pushed
      /// with HasAttachPtr like the combined entry of a pointee block and its
      /// members in Clang (see emitUserDefinedMapper). Like that combined
      /// entry, the parent also carries the PRESENT and OMPX_HOLD bits of the
      /// segment's own Type; modifiers of the outer map are applied to it and
      /// to the components at runtime as for any pointee storage (see
      /// PropagatePresentToPointeeStorage). After the loop, if AttachPtr
      /// is set, an ATTACH entry (AttachPtr, PointeeParentBegin,
      /// AttachPtrSize) is pushed under the same condition so the runtime
      /// points the device copy of the pointer (or descriptor, for
      /// AttachPtrSize > sizeof(void*)) at the device pointee.
      Value *PointeeParentCond = nullptr;
      Value *PointeeParentBase = nullptr;
      Value *PointeeParentBegin = nullptr;
      Value *PointeeParentSize = nullptr;
      Value *AttachPtr = nullptr;
      Value *AttachPtrSize = nullptr;
    };
    SmallVector<DynamicSegment, 0> DynamicSegments;

    /// When set, the first statically-known component is a parent pushed only
    /// if this i1 condition holds at runtime: a parent synthesized only to
    /// group the DynamicSegments' components (via MEMBER_OF), spanning the
    /// range those components cover, typically under "some segment has a
    /// non-zero trip count"; or a partial parent of the variable whose members
    /// are all in ComponentConds, under "one of them is pushed, or a segment
    /// it groups has elements". Skipping it when no component would be grouped
    /// under it keeps the mapped variable from becoming device-present for an
    /// iterator that expands to nothing. Consumed by emitUserDefinedMapper
    /// only; not merged by append().
    Value *LeadingParentCond = nullptr;

    /// Statically-known components pushed only if their i1 condition holds
    /// at runtime, such as the pointer or descriptor of a DynamicSegment's
    /// pointee storage, mapped only together with that storage. Neither such
    /// a component nor a component after it may be the parent of another
    /// component. Consumed by emitUserDefinedMapper only; not merged by
    /// append().
    DenseMap<unsigned, Value *> ComponentConds;

    /// Append arrays in \a CurInfo.
    void append(MapInfosTy &CurInfo) {
      BasePointers.append(CurInfo.BasePointers.begin(),
                          CurInfo.BasePointers.end());
      Pointers.append(CurInfo.Pointers.begin(), CurInfo.Pointers.end());
      DevicePointers.append(CurInfo.DevicePointers.begin(),
                            CurInfo.DevicePointers.end());
      Sizes.append(CurInfo.Sizes.begin(), CurInfo.Sizes.end());
      Types.append(CurInfo.Types.begin(), CurInfo.Types.end());
      Names.append(CurInfo.Names.begin(), CurInfo.Names.end());
      HasAttachPtr.append(CurInfo.HasAttachPtr.begin(),
                          CurInfo.HasAttachPtr.end());
      NonContigInfo.Dims.append(CurInfo.NonContigInfo.Dims.begin(),
                                CurInfo.NonContigInfo.Dims.end());
      NonContigInfo.Offsets.append(CurInfo.NonContigInfo.Offsets.begin(),
                                   CurInfo.NonContigInfo.Offsets.end());
      NonContigInfo.Counts.append(CurInfo.NonContigInfo.Counts.begin(),
                                  CurInfo.NonContigInfo.Counts.end());
      NonContigInfo.Strides.append(CurInfo.NonContigInfo.Strides.begin(),
                                   CurInfo.NonContigInfo.Strides.end());
      DynamicSegments.append(CurInfo.DynamicSegments.begin(),
                             CurInfo.DynamicSegments.end());
    }
  };
  using MapInfosOrErrorTy = Expected<MapInfosTy &>;

  /// Callback function type for functions emitting the host fallback code that
  /// is executed when the kernel launch fails. It takes an insertion point as
  /// parameter where the code should be emitted. It returns an insertion point
  /// that points right after after the emitted code.
  using EmitFallbackCallbackTy =
      function_ref<InsertPointOrErrorTy(InsertPointTy)>;

  // Callback function type for emitting and fetching user defined custom
  // mappers.
  using CustomMapperCallbackTy =
      function_ref<Expected<Function *>(unsigned int)>;

  /// Generate a target region entry call and host fallback call.
  ///
  /// \param Loc The location at which the request originated and is fulfilled.
  /// \param OutlinedFnID The ooulined function ID.
  /// \param EmitTargetCallFallbackCB Call back function to generate host
  ///        fallback code.
  /// \param Args Data structure holding information about the kernel arguments.
  /// \param DeviceID Identifier for the device via the 'device' clause.
  /// \param RTLoc Source location identifier
  /// \param AllocaIP The insertion point to be used for alloca instructions.
  LLVM_ABI InsertPointOrErrorTy emitKernelLaunch(
      const LocationDescription &Loc, Value *OutlinedFnID,
      EmitFallbackCallbackTy EmitTargetCallFallbackCB, TargetKernelArgs &Args,
      Value *DeviceID, Value *RTLoc, InsertPointTy AllocaIP);

  /// Callback type for generating the bodies of device directives that require
  /// outer target tasks (e.g. in case of having `nowait` or `depend` clauses).
  ///
  /// \param DeviceID The ID of the device on which the target region will
  ///        execute.
  /// \param RTLoc Source location identifier
  /// \Param TargetTaskAllocaIP Insertion point for the alloca block of the
  ///        generated task.
  ///
  /// \return an error, if any were triggered during execution.
  using TargetTaskBodyCallbackTy =
      function_ref<Error(Value *DeviceID, Value *RTLoc,
                         IRBuilderBase::InsertPoint TargetTaskAllocaIP)>;

  /// Generate a target-task for the target construct
  ///
  /// \param TaskBodyCB Callback to generate the actual body of the target task.
  /// \param DeviceID Identifier for the device via the 'device' clause.
  /// \param RTLoc Source location identifier
  /// \param AllocaIP The insertion point to be used for alloca instructions.
  /// \param Dependencies Dependencies info as specified by the 'depend' clause.
  /// \param HasNoWait True if the target construct had 'nowait' on it, false
  ///        otherwise
  LLVM_ABI InsertPointOrErrorTy
  emitTargetTask(TargetTaskBodyCallbackTy TaskBodyCB, Value *DeviceID,
                 Value *RTLoc, OpenMPIRBuilder::InsertPointTy AllocaIP,
                 const DependenciesInfo &Dependencies,
                 const TargetDataRTArgs &RTArgs, bool HasNoWait);

  /// Emit the arguments to be passed to the runtime library based on the
  /// arrays of base pointers, pointers, sizes, map types, and mappers.  If
  /// ForEndCall, emit map types to be passed for the end of the region instead
  /// of the beginning.
  LLVM_ABI void emitOffloadingArraysArgument(
      IRBuilderBase &Builder, OpenMPIRBuilder::TargetDataRTArgs &RTArgs,
      OpenMPIRBuilder::TargetDataInfo &Info, bool ForEndCall = false);

  /// Emit an array of struct descriptors to be assigned to the offload args.
  LLVM_ABI void emitNonContiguousDescriptor(InsertPointTy AllocaIP,
                                            InsertPointTy CodeGenIP,
                                            MapInfosTy &CombinedInfo,
                                            TargetDataInfo &Info);

  /// Emit the arrays used to pass the captures and map information to the
  /// offloading runtime library. If there is no map or capture information,
  /// return nullptr by reference. Accepts a reference to a MapInfosTy object
  /// that contains information generated for mappable clauses,
  /// including base pointers, pointers, sizes, map types, user-defined mappers.
  LLVM_ABI Error emitOffloadingArrays(
      InsertPointTy AllocaIP, InsertPointTy CodeGenIP, MapInfosTy &CombinedInfo,
      TargetDataInfo &Info, CustomMapperCallbackTy CustomMapperCB,
      bool IsNonContiguous = false,
      function_ref<void(unsigned int, Value *)> DeviceAddrCB = nullptr);

  /// Allocates memory for and populates the arrays required for offloading
  /// (offload_{baseptrs|ptrs|mappers|sizes|maptypes|mapnames}). Then, it
  /// emits their base addresses as arguments to be passed to the runtime
  /// library. In essence, this function is a combination of
  /// emitOffloadingArrays and emitOffloadingArraysArgument and should arguably
  /// be preferred by clients of OpenMPIRBuilder.
  LLVM_ABI Error emitOffloadingArraysAndArgs(
      InsertPointTy AllocaIP, InsertPointTy CodeGenIP, TargetDataInfo &Info,
      TargetDataRTArgs &RTArgs, MapInfosTy &CombinedInfo,
      CustomMapperCallbackTy CustomMapperCB, bool IsNonContiguous = false,
      bool ForEndCall = false,
      function_ref<void(unsigned int, Value *)> DeviceAddrCB = nullptr);

  /// Creates offloading entry for the provided entry ID \a ID, address \a
  /// Addr, size \a Size, and flags \a Flags.
  LLVM_ABI void createOffloadEntry(Constant *ID, Constant *Addr, uint64_t Size,
                                   int32_t Flags, GlobalValue::LinkageTypes,
                                   StringRef Name = "");

  /// The kind of errors that can occur when emitting the offload entries and
  /// metadata.
  enum EmitMetadataErrorKind {
    EMIT_MD_TARGET_REGION_ERROR,
    EMIT_MD_DECLARE_TARGET_ERROR,
    EMIT_MD_GLOBAL_VAR_LINK_ERROR,
    EMIT_MD_GLOBAL_VAR_INDIRECT_ERROR
  };

  /// Callback function type
  using EmitMetadataErrorReportFunctionTy =
      std::function<void(EmitMetadataErrorKind, TargetRegionEntryInfo)>;

  // Emit the offloading entries and metadata so that the device codegen side
  // can easily figure out what to emit. The produced metadata looks like
  // this:
  //
  // !omp_offload.info = !{!1, ...}
  //
  // We only generate metadata for function that contain target regions.
  LLVM_ABI void createOffloadEntriesAndInfoMetadata(
      EmitMetadataErrorReportFunctionTy &ErrorReportFunction);

public:
  /// Generator for __kmpc_copyprivate
  ///
  /// \param Loc The source location description.
  /// \param BufSize Number of elements in the buffer.
  /// \param CpyBuf List of pointers to data to be copied.
  /// \param CpyFn function to call for copying data.
  /// \param DidIt flag variable; 1 for 'single' thread, 0 otherwise.
  ///
  /// \return The insertion position *after* the CopyPrivate call.

  LLVM_ABI InsertPointTy createCopyPrivate(const LocationDescription &Loc,
                                           llvm::Value *BufSize,
                                           llvm::Value *CpyBuf,
                                           llvm::Value *CpyFn,
                                           llvm::Value *DidIt);

  /// Generator for '#omp single'
  ///
  /// \param Loc The source location description.
  /// \param BodyGenCB Callback that will generate the region code.
  /// \param FiniCB Callback to finalize variable copies.
  /// \param IsNowait If false, a barrier is emitted.
  /// \param CPVars copyprivate variables.
  /// \param CPFuncs copy functions to use for each copyprivate variable.
  ///
  /// \returns The insertion position *after* the single call.
  LLVM_ABI InsertPointOrErrorTy
  createSingle(const LocationDescription &Loc, BodyGenCallbackTy BodyGenCB,
               FinalizeCallbackTy FiniCB, bool IsNowait,
               ArrayRef<llvm::Value *> CPVars = {},
               ArrayRef<llvm::Function *> CPFuncs = {});

  /// Generator for '#omp scope'
  ///
  /// \param Loc The source location description.
  /// \param BodyGenCB Callback that will generate the region code.
  /// \param FiniCB Callback to finalize variable copies.
  /// \param IsNowait If false, a barrier is emitted.
  ///
  /// \returns The insertion position *after* the scope.
  LLVM_ABI InsertPointOrErrorTy createScope(const LocationDescription &Loc,
                                            BodyGenCallbackTy BodyGenCB,
                                            FinalizeCallbackTy FiniCB,
                                            bool IsNowait);

  /// Generator for '#omp master'
  ///
  /// \param Loc The insert and source location description.
  /// \param BodyGenCB Callback that will generate the region code.
  /// \param FiniCB Callback to finalize variable copies.
  ///
  /// \returns The insertion position *after* the master.
  LLVM_ABI InsertPointOrErrorTy createMaster(const LocationDescription &Loc,
                                             BodyGenCallbackTy BodyGenCB,
                                             FinalizeCallbackTy FiniCB);

  /// Generator for '#omp masked'
  ///
  /// \param Loc The insert and source location description.
  /// \param BodyGenCB Callback that will generate the region code.
  /// \param FiniCB Callback to finialize variable copies.
  ///
  /// \returns The insertion position *after* the masked.
  LLVM_ABI InsertPointOrErrorTy createMasked(const LocationDescription &Loc,
                                             BodyGenCallbackTy BodyGenCB,
                                             FinalizeCallbackTy FiniCB,
                                             Value *Filter);

  /// This function performs the scan reduction of the values updated in
  /// the input phase. The reduction logic needs to be emitted between input
  /// and scan loop returned by `CreateCanonicalScanLoops`. The following
  /// is the code that is generated, `buffer` and `span` are expected to be
  /// populated before executing the generated code.
  /// \code{c}
  /// for (int k = 0; k != ceil(log2(span)); ++k) {
  ///   i=pow(2,k)
  ///   for (size cnt = last_iter; cnt >= i; --cnt)
  ///     buffer[cnt] op= buffer[cnt-i];
  /// }
  /// \endcode
  /// \param Loc The insert and source location description.
  /// \param ReductionInfos Array type containing the ReductionOps.
  /// \param ScanRedInfo    Pointer to the ScanInfo objected created using
  ///                       `ScanInfoInitialize`.
  /// \param NoWait         Whether the enclosing worksharing construct has a
  ///                       `nowait` clause. Only the end-of-construct barrier
  ///                       emitted after freeing the shared scan buffer is
  ///                       elided; barriers required for correctness are kept.
  ///
  /// \returns The insertion position *after* the masked.
  LLVM_ABI InsertPointOrErrorTy emitScanReduction(
      const LocationDescription &Loc,
      ArrayRef<llvm::OpenMPIRBuilder::ReductionInfo> ReductionInfos,
      ScanInfo *ScanRedInfo, bool NoWait = false);

  /// This directive split and directs the control flow to input phase
  ///  blocks or scan phase blocks based on 1. whether input loop or scan loop
  ///  is executed, 2. whether exclusive or inclusive scan is used.
  ///
  /// \param Loc The insert and source location description.
  /// \param AllocaIP    The IP where the temporary buffer for scan reduction
  //                     needs to be allocated.
  /// \param ScanVars    Scan Variables.
  /// \param IsInclusive Whether it is an inclusive or exclusive scan.
  /// \param ScanRedInfo Pointer to the ScanInfo objected created using
  ///                    `ScanInfoInitialize`.
  ///
  /// \returns The insertion position *after* the scan.
  LLVM_ABI InsertPointOrErrorTy createScan(const LocationDescription &Loc,
                                           InsertPointTy AllocaIP,
                                           ArrayRef<llvm::Value *> ScanVars,
                                           ArrayRef<llvm::Type *> ScanVarsType,
                                           bool IsInclusive,
                                           ScanInfo *ScanRedInfo);

  /// Generator for '#omp critical'
  ///
  /// \param Loc The insert and source location description.
  /// \param BodyGenCB Callback that will generate the region body code.
  /// \param FiniCB Callback to finalize variable copies.
  /// \param CriticalName name of the lock used by the critical directive
  /// \param HintInst Hint Instruction for hint clause associated with critical
  ///
  /// \returns The insertion position *after* the critical.
  LLVM_ABI InsertPointOrErrorTy createCritical(const LocationDescription &Loc,
                                               BodyGenCallbackTy BodyGenCB,
                                               FinalizeCallbackTy FiniCB,
                                               StringRef CriticalName,
                                               Value *HintInst);

  /// Generator for '#omp ordered depend (source | sink)'
  ///
  /// \param Loc The insert and source location description.
  /// \param AllocaIP The insertion point to be used for alloca instructions.
  /// \param NumLoops The number of loops in depend clause.
  /// \param StoreValues The value will be stored in vector address.
  /// \param Name The name of alloca instruction.
  /// \param IsDependSource If true, depend source; otherwise, depend sink.
  ///
  /// \return The insertion position *after* the ordered.
  LLVM_ABI InsertPointTy
  createOrderedDepend(const LocationDescription &Loc, InsertPointTy AllocaIP,
                      unsigned NumLoops, ArrayRef<llvm::Value *> StoreValues,
                      const Twine &Name, bool IsDependSource);

  /// Generator for '#omp ordered [threads | simd]'
  ///
  /// \param Loc The insert and source location description.
  /// \param BodyGenCB Callback that will generate the region code.
  /// \param FiniCB Callback to finalize variable copies.
  /// \param IsThreads If true, with threads clause or without clause;
  /// otherwise, with simd clause;
  ///
  /// \returns The insertion position *after* the ordered.
  LLVM_ABI InsertPointOrErrorTy createOrderedThreadsSimd(
      const LocationDescription &Loc, BodyGenCallbackTy BodyGenCB,
      FinalizeCallbackTy FiniCB, bool IsThreads);

  /// Generator for '#omp sections'
  ///
  /// \param Loc The insert and source location description.
  /// \param AllocaIP The insertion points to be used for alloca instructions.
  /// \param SectionCBs Callbacks that will generate body of each section.
  /// \param PrivCB Callback to copy a given variable (think copy constructor).
  /// \param FiniCB Callback to finalize variable copies.
  /// \param IsCancellable Flag to indicate a cancellable parallel region.
  /// \param IsNowait If true, barrier - to ensure all sections are executed
  /// before moving forward will not be generated.
  /// \returns The insertion position *after* the sections.
  LLVM_ABI InsertPointOrErrorTy
  createSections(const LocationDescription &Loc, InsertPointTy AllocaIP,
                 ArrayRef<StorableBodyGenCallbackTy> SectionCBs,
                 PrivatizeCallbackTy PrivCB, FinalizeCallbackTy FiniCB,
                 bool IsCancellable, bool IsNowait);

  /// Generator for '#omp section'
  ///
  /// \param Loc The insert and source location description.
  /// \param BodyGenCB Callback that will generate the region body code.
  /// \param FiniCB Callback to finalize variable copies.
  /// \returns The insertion position *after* the section.
  LLVM_ABI InsertPointOrErrorTy createSection(const LocationDescription &Loc,
                                              BodyGenCallbackTy BodyGenCB,
                                              FinalizeCallbackTy FiniCB);

  /// Generator for `#omp teams`
  ///
  /// \param Loc The location where the teams construct was encountered.
  /// \param BodyGenCB Callback that will generate the region code.
  /// \param NumTeamsLower Lower bound on number of teams. If this is nullptr,
  ///        it is as if lower bound is specified as equal to upperbound. If
  ///        this is non-null, then upperbound must also be non-null.
  /// \param NumTeamsUpper Upper bound on the number of teams.
  /// \param ThreadLimit on the number of threads that may participate in a
  ///        contention group created by each team.
  /// \param IfExpr is the integer argument value of the if condition on the
  ///        teams clause.
  LLVM_ABI InsertPointOrErrorTy createTeams(const LocationDescription &Loc,
                                            BodyGenCallbackTy BodyGenCB,
                                            Value *NumTeamsLower = nullptr,
                                            Value *NumTeamsUpper = nullptr,
                                            Value *ThreadLimit = nullptr,
                                            Value *IfExpr = nullptr);

  /// Generator for `#omp distribute`
  ///
  /// \param Loc The location where the distribute construct was encountered.
  /// \param AllocaIP The insertion point to be used for allocations.
  /// \param DeallocBlocks The insertion blocks to be used for explicit
  ///        deallocations, if needed.
  /// \param BodyGenCB Callback that will generate the region code.
  LLVM_ABI InsertPointOrErrorTy createDistribute(
      const LocationDescription &Loc, InsertPointTy AllocaIP,
      ArrayRef<BasicBlock *> DeallocBlocks, BodyGenCallbackTy BodyGenCB);

  /// Generate conditional branch and relevant BasicBlocks through which private
  /// threads copy the 'copyin' variables from Master copy to threadprivate
  /// copies.
  ///
  /// \param IP insertion block for copyin conditional
  /// \param MasterVarPtr a pointer to the master variable
  /// \param PrivateVarPtr a pointer to the threadprivate variable
  /// \param IntPtrTy Pointer size type
  /// \param BranchtoEnd Create a branch between the copyin.not.master blocks
  //				 and copy.in.end block
  ///
  /// \returns The insertion point where copying operation to be emitted.
  LLVM_ABI InsertPointTy createCopyinClauseBlocks(InsertPointTy IP,
                                                  Value *MasterAddr,
                                                  Value *PrivateAddr,
                                                  llvm::IntegerType *IntPtrTy,
                                                  bool BranchtoEnd = true);

  /// Create a runtime call for kmpc_alloc
  ///
  /// \param Loc The insert and source location description.
  /// \param Size Size of allocated memory space
  /// \param Allocator Allocator information instruction
  /// \param Name Name of call Instruction for OMP_alloc
  ///
  /// \returns CallInst to the OMP_Alloc call
  LLVM_ABI CallInst *createOMPAlloc(const LocationDescription &Loc, Value *Size,
                                    Value *Allocator, std::string Name = "");

  /// Create a runtime call for kmpc_align_alloc
  ///
  /// \param Loc The insert and source location description.
  /// \param Align Align value
  /// \param Size Size of allocated memory space
  /// \param Allocator Allocator information instruction
  /// \param Name Name of call Instruction for OMP_Align_Alloc
  ///
  /// \returns CallInst to the OMP_Align_Alloc call
  LLVM_ABI CallInst *createOMPAlignedAlloc(const LocationDescription &Loc,
                                           Value *Align, Value *Size,
                                           Value *Allocator,
                                           std::string Name = "");

  /// Create a runtime call for kmpc_free
  ///
  /// \param Loc The insert and source location description.
  /// \param Addr Address of memory space to be freed
  /// \param Allocator Allocator information instruction
  /// \param Name Name of call Instruction for OMP_Free
  ///
  /// \returns CallInst to the OMP_Free call
  LLVM_ABI CallInst *createOMPFree(const LocationDescription &Loc, Value *Addr,
                                   Value *Allocator, std::string Name = "");

  /// Create a runtime call for kmpc_alloc_shared.
  ///
  /// \param Loc The insert and source location description.
  /// \param Size Size of allocated memory space.
  /// \param Name Name of call Instruction.
  ///
  /// \returns CallInst to the kmpc_alloc_shared call.
  LLVM_ABI CallInst *createOMPAllocShared(const LocationDescription &Loc,
                                          Value *Size,
                                          const Twine &Name = Twine(""));

  /// Create a runtime call for kmpc_alloc_shared.
  ///
  /// \param Loc The insert and source location description.
  /// \param VarType Type of variable to be allocated.
  /// \param Name Name of call Instruction.
  ///
  /// \returns CallInst to the kmpc_alloc_shared call.
  LLVM_ABI CallInst *createOMPAllocShared(const LocationDescription &Loc,
                                          Type *VarType,
                                          const Twine &Name = Twine(""));

  /// Create a runtime call for kmpc_free_shared.
  ///
  /// \param Loc The insert and source location description.
  /// \param Addr Value obtained from the corresponding kmpc_alloc_shared call.
  /// \param Size Size of allocated memory space.
  /// \param Name Name of call Instruction.
  ///
  /// \returns CallInst to the kmpc_free_shared call.
  LLVM_ABI CallInst *createOMPFreeShared(const LocationDescription &Loc,
                                         Value *Addr, Value *Size,
                                         const Twine &Name = Twine(""));

  /// Create a runtime call for kmpc_free_shared.
  ///
  /// \param Loc The insert and source location description.
  /// \param Addr Value obtained from the corresponding kmpc_alloc_shared call.
  /// \param VarType Type of variable to be freed.
  /// \param Name Name of call Instruction.
  ///
  /// \returns CallInst to the kmpc_free_shared call.
  LLVM_ABI CallInst *createOMPFreeShared(const LocationDescription &Loc,
                                         Value *Addr, Type *VarType,
                                         const Twine &Name = Twine(""));

  /// Create a runtime call for kmpc_threadprivate_cached
  ///
  /// \param Loc The insert and source location description.
  /// \param Pointer pointer to data to be cached
  /// \param Size size of data to be cached
  /// \param Name Name of call Instruction for callinst
  ///
  /// \returns CallInst to the thread private cache call.
  LLVM_ABI CallInst *
  createCachedThreadPrivate(const LocationDescription &Loc,
                            llvm::Value *Pointer, llvm::ConstantInt *Size,
                            const llvm::Twine &Name = Twine(""));

  /// Create a runtime call for __tgt_interop_init
  ///
  /// \param Loc The insert and source location description.
  /// \param InteropVar variable to be allocated
  /// \param InteropType type of interop operation
  /// \param Device devide to which offloading will occur
  /// \param NumDependences  number of dependence variables
  /// \param DependenceAddress pointer to dependence variables
  /// \param HaveNowaitClause does nowait clause exist
  ///
  /// \returns CallInst to the __tgt_interop_init call
  LLVM_ABI CallInst *createOMPInteropInit(const LocationDescription &Loc,
                                          Value *InteropVar,
                                          omp::OMPInteropType InteropType,
                                          Value *Device, Value *NumDependences,
                                          Value *DependenceAddress,
                                          bool HaveNowaitClause);

  /// Create a runtime call for __tgt_interop_destroy
  ///
  /// \param Loc The insert and source location description.
  /// \param InteropVar variable to be allocated
  /// \param Device devide to which offloading will occur
  /// \param NumDependences  number of dependence variables
  /// \param DependenceAddress pointer to dependence variables
  /// \param HaveNowaitClause does nowait clause exist
  ///
  /// \returns CallInst to the __tgt_interop_destroy call
  LLVM_ABI CallInst *createOMPInteropDestroy(const LocationDescription &Loc,
                                             Value *InteropVar, Value *Device,
                                             Value *NumDependences,
                                             Value *DependenceAddress,
                                             bool HaveNowaitClause);

  /// Create a runtime call for __tgt_interop_use
  ///
  /// \param Loc The insert and source location description.
  /// \param InteropVar variable to be allocated
  /// \param Device devide to which offloading will occur
  /// \param NumDependences  number of dependence variables
  /// \param DependenceAddress pointer to dependence variables
  /// \param HaveNowaitClause does nowait clause exist
  ///
  /// \returns CallInst to the __tgt_interop_use call
  LLVM_ABI CallInst *createOMPInteropUse(const LocationDescription &Loc,
                                         Value *InteropVar, Value *Device,
                                         Value *NumDependences,
                                         Value *DependenceAddress,
                                         bool HaveNowaitClause);

  /// The `omp target` interface
  ///
  /// For more information about the usage of this interface,
  /// \see openmp/device/include/Interface.h
  ///
  ///{

  /// Create (or update) the '<kernel>_kernel_environment' global describing
  /// the launch configuration of the kernel at the current insertion point,
  ///
  /// \param Loc The insert and source location description.
  /// \param Attrs Structure containing the default attributes, including
  ///        numbers of threads and teams to launch the kernel with.
  ///
  /// \returns the (possibly address-space-cast) kernel environment constant,
  ///          or nullptr if \p Loc has no valid insertion point.
  LLVM_ABI Constant *emitKernelEnvironment(
      const LocationDescription &Loc,
      const llvm::OpenMPIRBuilder::TargetKernelDefaultAttrs &Attrs);

  /// Create a runtime call for kmpc_target_init
  ///
  /// \param Loc The insert and source location description.
  /// \param Attrs Structure containing the default attributes, including
  ///        numbers of threads and teams to launch the kernel with.
  LLVM_ABI InsertPointTy createTargetInit(
      const LocationDescription &Loc,
      const llvm::OpenMPIRBuilder::TargetKernelDefaultAttrs &Attrs);

  /// Create a runtime call for kmpc_target_deinit
  ///
  /// \param Loc The insert and source location description.
  /// \param TeamsReductionDataSize The maximal size of all the reduction data
  ///        for teams reduction.
  LLVM_ABI void createTargetDeinit(const LocationDescription &Loc,
                                   int32_t TeamsReductionDataSize = 0);

  ///}

  /// Helpers to read/write kernel annotations from the IR.
  ///
  ///{

  /// Read/write a bounds on threads for \p Kernel. Read will return 0 if none
  /// is set.
  LLVM_ABI static std::pair<int32_t, int32_t>
  readThreadBoundsForKernel(const Triple &T, Function &Kernel);
  LLVM_ABI static void writeThreadBoundsForKernel(const Triple &T,
                                                  Function &Kernel, int32_t LB,
                                                  int32_t UB);

  /// Read/write a bounds on teams for \p Kernel. Read will return 0 if none
  /// is set.
  LLVM_ABI static std::pair<int32_t, int32_t>
  readTeamBoundsForKernel(const Triple &T, Function &Kernel);
  LLVM_ABI static void writeTeamsForKernel(const Triple &T, Function &Kernel,
                                           int32_t LB, int32_t UB);
  ///}

private:
  // Sets the function attributes expected for the outlined function
  void setOutlinedTargetRegionFunctionAttributes(Function *OutlinedFn);

  // Creates the function ID/Address for the given outlined function.
  // In the case of an embedded device function the address of the function is
  // used, in the case of a non-offload function a constant is created.
  Constant *createOutlinedFunctionID(Function *OutlinedFn,
                                     StringRef EntryFnIDName);

  // Creates the region entry address for the outlined function
  Constant *createTargetRegionEntryAddr(Function *OutlinedFunction,
                                        StringRef EntryFnName);

public:
  /// Functions used to generate a function with the given name.
  using FunctionGenCallback =
      std::function<Expected<Function *>(StringRef FunctionName)>;

  /// Create a unique name for the entry function using the source location
  /// information of the current target region. The name will be something like:
  ///
  /// __omp_offloading_DD_FFFF_PP_lBB[_CC]
  ///
  /// where DD_FFFF is an ID unique to the file (device and file IDs), PP is the
  /// mangled name of the function that encloses the target region and BB is the
  /// line number of the target region. CC is a count added when more than one
  /// region is located at the same location.
  ///
  /// If this target outline function is not an offload entry, we don't need to
  /// register it. This may happen if it is guarded by an if clause that is
  /// false at compile time, or no target archs have been specified.
  ///
  /// The created target region ID is used by the runtime library to identify
  /// the current target region, so it only has to be unique and not
  /// necessarily point to anything. It could be the pointer to the outlined
  /// function that implements the target region, but we aren't using that so
  /// that the compiler doesn't need to keep that, and could therefore inline
  /// the host function if proven worthwhile during optimization. In the other
  /// hand, if emitting code for the device, the ID has to be the function
  /// address so that it can retrieved from the offloading entry and launched
  /// by the runtime library. We also mark the outlined function to have
  /// external linkage in case we are emitting code for the device, because
  /// these functions will be entry points to the device.
  ///
  /// \param InfoManager The info manager keeping track of the offload entries
  /// \param EntryInfo The entry information about the function
  /// \param GenerateFunctionCallback The callback function to generate the code
  /// \param OutlinedFunction Pointer to the outlined function
  /// \param EntryFnIDName Name of the ID o be created
  LLVM_ABI Error emitTargetRegionFunction(
      TargetRegionEntryInfo &EntryInfo,
      FunctionGenCallback &GenerateFunctionCallback, bool IsOffloadEntry,
      Function *&OutlinedFn, Constant *&OutlinedFnID);

  /// Registers the given function and sets up the attribtues of the function
  /// Returns the FunctionID.
  ///
  /// \param InfoManager The info manager keeping track of the offload entries
  /// \param EntryInfo The entry information about the function
  /// \param OutlinedFunction Pointer to the outlined function
  /// \param EntryFnName Name of the outlined function
  /// \param EntryFnIDName Name of the ID o be created
  LLVM_ABI Constant *
  registerTargetRegionFunction(TargetRegionEntryInfo &EntryInfo,
                               Function *OutlinedFunction,
                               StringRef EntryFnName, StringRef EntryFnIDName);

  /// Type of BodyGen to use for region codegen
  ///
  /// Priv: If device pointer privatization is required, emit the body of the
  /// region here. It will have to be duplicated: with and without
  /// privatization.
  /// DupNoPriv: If we need device pointer privatization, we need
  /// to emit the body of the region with no privatization in the 'else' branch
  /// of the conditional.
  /// NoPriv: If we don't require privatization of device
  /// pointers, we emit the body in between the runtime calls. This avoids
  /// duplicating the body code.
  enum BodyGenTy { Priv, DupNoPriv, NoPriv };

  /// Callback type for creating the map infos for the kernel parameters.
  /// \param CodeGenIP is the insertion point where code should be generated,
  ///        if any.
  using GenMapInfoCallbackTy =
      function_ref<MapInfosTy &(InsertPointTy CodeGenIP)>;

private:
  /// Emit the array initialization or deletion portion for user-defined mapper
  /// code generation. First, it evaluates whether an array section is mapped
  /// and whether the \a MapType instructs to delete this section. If \a IsInit
  /// is true, and \a MapType indicates to not delete this array, array
  /// initialization code is generated. If \a IsInit is false, and \a MapType
  /// indicates to delete this array, array deletion code is generated.
  void emitUDMapperArrayInitOrDel(Function *MapperFn, llvm::Value *MapperHandle,
                                  llvm::Value *Base, llvm::Value *Begin,
                                  llvm::Value *Size, llvm::Value *MapType,
                                  llvm::Value *MapName, TypeSize ElementSize,
                                  llvm::BasicBlock *ExitBB, bool IsInit);

public:
  /// Emit the user-defined mapper function. The code generation follows the
  /// pattern in the example below.
  /// \code
  /// void .omp_mapper.<type_name>.<mapper_id>.(void *rt_mapper_handle,
  ///                                           void *base, void *begin,
  ///                                           int64_t size, int64_t type,
  ///                                           void *name = nullptr) {
  ///   // Allocate space for an array section first or add a base/begin for
  ///   // pointer dereference.
  ///   if ((size > 1 || (base != begin && maptype.IsPtrAndObj)) &&
  ///       !maptype.IsDelete)
  ///     __tgt_push_mapper_component(rt_mapper_handle, base, begin,
  ///                                 size*sizeof(Ty), clearToFromMember(type));
  ///   // Map members.
  ///   for (unsigned i = 0; i < size; i++) {
  ///     // For each component specified by this mapper:
  ///     for (auto c : begin[i]->all_components) {
  ///       // Map-type-modifying bits (ALWAYS, DELETE, CLOSE) from the outer
  ///       // map clause are propagated to each component, except ATTACH
  ///       // entries (ATTACH|ALWAYS is reserved for attach(always), and other
  ///       // modifier bits have no meaning for ATTACH). PRESENT propagation is
  ///       // controlled independently for pointee and non-pointee storage.
  ///       present_bit = (!(c.isAttach() || c.isPtrAndObj()) &&
  ///                      (c.hasAttachPtr() ? PropagatePresentToPointeeStorage
  ///                                        :
  ///                                        PropagatePresentToNonPointeeStorage))
  ///                         ? PRESENT : 0;
  ///       imported_modifier_bits = type & (ALWAYS | DELETE | CLOSE |
  ///                                        present_bit);
  ///       effective_type = c.isAttach() ? c.arg_type
  ///                                     : c.arg_type | imported_modifier_bits;
  ///       if (c.hasMapper())
  ///         (*c.Mapper())(rt_mapper_handle, c.arg_base, c.arg_begin,
  ///                       c.arg_size, effective_type, c.arg_name);
  ///       else
  ///         __tgt_push_mapper_component(rt_mapper_handle, c.arg_base,
  ///                                     c.arg_begin, c.arg_size,
  ///                                     effective_type, c.arg_name);
  ///     }
  ///   }
  ///   // Delete the array section.
  ///   if (size > 1 && maptype.IsDelete)
  ///     __tgt_push_mapper_component(rt_mapper_handle, base, begin,
  ///                                 size*sizeof(Ty), clearToFromMember(type));
  /// }
  /// \endcode
  ///
  /// \param PrivAndGenMapInfoCB Callback that privatizes code and populates the
  /// MapInfos and returns.
  /// \param ElemTy DeclareMapper element type.
  /// \param FuncName Optional param to specify mapper function name.
  /// \param CustomMapperCB Optional callback to generate code related to
  /// custom mappers.
  /// \param PropagatePresentToPointeeStorage If true, the PRESENT map-type
  /// modifier from the outer clause is propagated to the pointee entries the
  /// mapper inserts, i.e. those with HasAttachPtr. Callers set this only for
  /// OpenMP >= 6.0; at earlier versions the present modifier is treated as not
  /// applying to the pointee.
  /// \param PropagatePresentToNonPointeeStorage If true, the PRESENT map-type
  /// modifier from the outer clause is propagated to eligible mapper entries
  /// describing non-pointee storage, i.e. those without HasAttachPtr.
  /// ATTACH and PTR_AND_OBJ entries are not eligible for PRESENT propagation.
  LLVM_ABI Expected<Function *> emitUserDefinedMapper(
      function_ref<MapInfosOrErrorTy(
          InsertPointTy CodeGenIP, llvm::Value *PtrPHI, llvm::Value *BeginArg)>
          PrivAndGenMapInfoCB,
      llvm::Type *ElemTy, StringRef FuncName,
      CustomMapperCallbackTy CustomMapperCB, bool PreserveMemberOfFlags = false,
      bool PropagatePresentToPointeeStorage = false,
      bool PropagatePresentToNonPointeeStorage = false);

  /// Generator for '#omp target data'
  ///
  /// \param Loc The location where the target data construct was encountered.
  /// \param AllocaIP The insertion points to be used for allocations.
  /// \param CodeGenIP The insertion point at which the target directive code
  /// should be placed.
  /// \param DeallocBlocks The insertion blocks at which explicit deallocations
  /// should be placed, if needed.
  /// \param IsBegin If true then emits begin mapper call otherwise emits
  /// end mapper call.
  /// \param DeviceID Stores the DeviceID from the device clause.
  /// \param IfCond Value which corresponds to the if clause condition.
  /// \param Info Stores all information realted to the Target Data directive.
  /// \param GenMapInfoCB Callback that populates the MapInfos and returns.
  /// \param CustomMapperCB Callback to generate code related to
  /// custom mappers.
  /// \param BodyGenCB Optional Callback to generate the region code.
  /// \param DeviceAddrCB Optional callback to generate code related to
  /// use_device_ptr and use_device_addr.
  LLVM_ABI InsertPointOrErrorTy createTargetData(
      const LocationDescription &Loc, InsertPointTy AllocaIP,
      InsertPointTy CodeGenIP, ArrayRef<BasicBlock *> DeallocBlocks,
      Value *DeviceID, Value *IfCond, TargetDataInfo &Info,
      GenMapInfoCallbackTy GenMapInfoCB, CustomMapperCallbackTy CustomMapperCB,
      omp::RuntimeFunction *MapperFunc = nullptr,
      function_ref<InsertPointOrErrorTy(InsertPointTy CodeGenIP,
                                        BodyGenTy BodyGenType)>
          BodyGenCB = nullptr,
      function_ref<void(unsigned int, Value *)> DeviceAddrCB = nullptr,
      Value *SrcLocInfo = nullptr);

  using TargetBodyGenCallbackTy = function_ref<InsertPointOrErrorTy(
      InsertPointTy AllocaIP, InsertPointTy CodeGenIP,
      ArrayRef<BasicBlock *> DeallocBlocks)>;

  using TargetGenArgAccessorsCallbackTy = function_ref<InsertPointOrErrorTy(
      Argument &Arg, Value *Input, Value *&RetVal, InsertPointTy AllocaIP,
      InsertPointTy CodeGenIP, ArrayRef<InsertPointTy> DeallocIPs)>;

  /// Generator for '#omp target'
  ///
  /// \param Loc where the target data construct was encountered.
  /// \param IsOffloadEntry whether it is an offload entry.
  /// \param CodeGenIP The insertion point where the call to the outlined
  ///        function should be emitted.
  /// \param DeallocBlocks The insertion points at which explicit deallocations
  ///        should be placed, if needed.
  /// \param Info Stores all information realted to the Target directive.
  /// \param EntryInfo The entry information about the function.
  /// \param DefaultAttrs Structure containing the default attributes, including
  ///        numbers of threads and teams to launch the kernel with.
  /// \param RuntimeAttrs Structure containing the runtime numbers of threads
  ///        and teams to launch the kernel with.
  /// \param IfCond value of the `if` clause.
  /// \param Inputs The input values to the region that will be passed.
  ///        as arguments to the outlined function.
  /// \param BodyGenCB Callback that will generate the region code.
  /// \param ArgAccessorFuncCB Callback that will generate accessors
  ///        instructions for passed in target arguments where neccessary
  /// \param CustomMapperCB Callback to generate code related to
  /// custom mappers.
  /// \param Dependencies A vector of DependData objects that carry
  ///        dependency information as passed in the depend clause
  /// \param HasNowait Whether the target construct has a `nowait` clause or
  ///        not.
  /// \param DynCGroupMem The size of the dynamic groupprivate memory for each
  /// cgroup.
  /// \param DynCGroupMem The fallback mechanism to execute if the requested
  /// cgroup memory cannot be provided.
  /// \param OutlinedFnLoc Location scoped to the DISubprogram that the caller
  ///        will attach to the outlined function. \p Loc is scoped to the
  ///        parent function, so it cannot be used for code emitted inside the
  ///        outlined function. If this is empty, such code is emitted without a
  ///        debug location.
  /// \param RTLocOverride Optional runtime source-location identifier to report
  ///        to the offload runtime for the kernel launch. When null, a default
  ///        source-location identifier is used.
  LLVM_ABI InsertPointOrErrorTy createTarget(
      const LocationDescription &Loc, bool IsOffloadEntry,
      OpenMPIRBuilder::InsertPointTy AllocaIP,
      OpenMPIRBuilder::InsertPointTy CodeGenIP,
      ArrayRef<BasicBlock *> DeallocBlocks, TargetDataInfo &Info,
      TargetRegionEntryInfo &EntryInfo,
      const TargetKernelDefaultAttrs &DefaultAttrs,
      const TargetKernelRuntimeAttrs &RuntimeAttrs, Value *IfCond,
      SmallVectorImpl<Value *> &Inputs, GenMapInfoCallbackTy GenMapInfoCB,
      TargetBodyGenCallbackTy BodyGenCB,
      TargetGenArgAccessorsCallbackTy ArgAccessorFuncCB,
      CustomMapperCallbackTy CustomMapperCB,
      const DependenciesInfo &Dependencies = {}, bool HasNowait = false,
      Value *DynCGroupMem = nullptr,
      omp::OMPDynGroupprivateFallbackType DynCGroupMemFallback =
          omp::OMPDynGroupprivateFallbackType::Abort,
      DebugLoc OutlinedFnLoc = {}, Value *RTLocOverride = nullptr);

  /// Returns __kmpc_for_static_init_* runtime function for the specified
  /// size \a IVSize and sign \a IVSigned. Will create a distribute call
  /// __kmpc_distribute_static_init* if \a IsGPUDistribute is set.
  LLVM_ABI FunctionCallee createForStaticInitFunction(unsigned IVSize,
                                                      bool IVSigned,
                                                      bool IsGPUDistribute);

  /// Returns __kmpc_dispatch_init_* runtime function for the specified
  /// size \a IVSize and sign \a IVSigned.
  LLVM_ABI FunctionCallee createDispatchInitFunction(unsigned IVSize,
                                                     bool IVSigned);

  /// Returns __kmpc_dispatch_next_* runtime function for the specified
  /// size \a IVSize and sign \a IVSigned.
  LLVM_ABI FunctionCallee createDispatchNextFunction(unsigned IVSize,
                                                     bool IVSigned);

  /// Returns __kmpc_dispatch_fini_* runtime function for the specified
  /// size \a IVSize and sign \a IVSigned.
  LLVM_ABI FunctionCallee createDispatchFiniFunction(unsigned IVSize,
                                                     bool IVSigned);

  /// Returns __kmpc_dispatch_deinit runtime function.
  LLVM_ABI FunctionCallee createDispatchDeinitFunction();

  /// Declarations for LLVM-IR types (simple, array, function and structure) are
  /// generated below. Their names are defined and used in OpenMPKinds.def. Here
  /// we provide the declarations, the initializeTypes function will provide the
  /// values.
  ///
  ///{
#define OMP_TYPE(VarName, InitValue) Type *VarName = nullptr;
#define OMP_ARRAY_TYPE(VarName, ElemTy, ArraySize)                             \
  ArrayType *VarName##Ty = nullptr;                                            \
  PointerType *VarName##PtrTy = nullptr;
#define OMP_FUNCTION_TYPE(VarName, IsVarArg, ReturnType, ...)                  \
  FunctionType *VarName = nullptr;                                             \
  PointerType *VarName##Ptr = nullptr;
#define OMP_STRUCT_TYPE(VarName, StrName, ...)                                 \
  StructType *VarName = nullptr;                                               \
  PointerType *VarName##Ptr = nullptr;
#include "llvm/Frontend/OpenMP/OMPKinds.def"

  ///}

private:
  /// Create all simple and struct types exposed by the runtime and remember
  /// the llvm::PointerTypes of them for easy access later.
  void initializeTypes(Module &M);

  /// Common interface for generating entry calls for OMP Directives.
  /// if the directive has a region/body, It will set the insertion
  /// point to the body
  ///
  /// \param OMPD Directive to generate entry blocks for
  /// \param EntryCall Call to the entry OMP Runtime Function
  /// \param ExitBB block where the region ends.
  /// \param Conditional indicate if the entry call result will be used
  ///        to evaluate a conditional of whether a thread will execute
  ///        body code or not.
  ///
  /// \return The insertion position in exit block
  InsertPointTy emitCommonDirectiveEntry(omp::Directive OMPD, Value *EntryCall,
                                         BasicBlock *ExitBB,
                                         bool Conditional = false);

  /// Common interface to finalize the region
  ///
  /// \param OMPD Directive to generate exiting code for
  /// \param FinIP Insertion point for emitting Finalization code and exit call.
  ///              This block must not contain any non-finalization code.
  /// \param ExitCall Call to the ending OMP Runtime Function
  /// \param HasFinalize indicate if the directive will require finalization
  ///         and has a finalization callback in the stack that
  ///        should be called.
  ///
  /// \return The insertion position in exit block
  InsertPointOrErrorTy emitCommonDirectiveExit(omp::Directive OMPD,
                                               InsertPointTy FinIP,
                                               Instruction *ExitCall,
                                               bool HasFinalize = true);

  /// Common Interface to generate OMP inlined regions
  ///
  /// \param OMPD Directive to generate inlined region for
  /// \param EntryCall Call to the entry OMP Runtime Function
  /// \param ExitCall Call to the ending OMP Runtime Function
  /// \param BodyGenCB Body code generation callback.
  /// \param FiniCB Finalization Callback. Will be called when finalizing region
  /// \param Conditional indicate if the entry call result will be used
  ///        to evaluate a conditional of whether a thread will execute
  ///        body code or not.
  /// \param HasFinalize indicate if the directive will require finalization
  ///        and has a finalization callback in the stack that
  ///        should be called.
  /// \param IsCancellable if HasFinalize is set to true, indicate if the
  ///        the directive should be cancellable.
  /// \return The insertion point after the region
  InsertPointOrErrorTy
  EmitOMPInlinedRegion(omp::Directive OMPD, Instruction *EntryCall,
                       Instruction *ExitCall, BodyGenCallbackTy BodyGenCB,
                       FinalizeCallbackTy FiniCB, bool Conditional = false,
                       bool HasFinalize = true, bool IsCancellable = false);

  /// Get the platform-specific name separator.
  /// \param Parts different parts of the final name that needs separation
  /// \param FirstSeparator First separator used between the initial two
  ///        parts of the name.
  /// \param Separator separator used between all of the rest consecutive
  ///        parts of the name
  static std::string getNameWithSeparators(ArrayRef<StringRef> Parts,
                                           StringRef FirstSeparator,
                                           StringRef Separator);

  /// Returns corresponding lock object for the specified critical region
  /// name. If the lock object does not exist it is created, otherwise the
  /// reference to the existing copy is returned.
  /// \param CriticalName Name of the critical region.
  ///
  Value *getOMPCriticalRegionLock(StringRef CriticalName);

  /// Callback type for Atomic Expression update
  /// ex:
  /// \code{.cpp}
  /// unsigned x = 0;
  /// #pragma omp atomic update
  /// x = Expr(x_old);  //Expr() is any legal operation
  /// \endcode
  ///
  /// \param XOld the value of the atomic memory address to use for update
  /// \param IRB reference to the IRBuilder to use
  ///
  /// \returns Value to update X to.
  using AtomicUpdateCallbackTy =
      const function_ref<Expected<Value *>(Value *XOld, IRBuilder<> &IRB)>;

private:
  /// Emit atomic update for constructs: X = X BinOp Expr ,or X = Expr BinOp X
  /// For complex Operations: X = UpdateOp(X) => CmpExch X, old_X, UpdateOp(X)
  /// Only Scalar data types.
  ///
  /// \param AllocaIP	  The insertion point to be used for alloca
  ///                   instructions.
  /// \param X			    The target atomic pointer to be updated
  /// \param XElemTy    The element type of the atomic pointer.
  /// \param Expr		    The value to update X with.
  /// \param AO			    Atomic ordering of the generated atomic
  ///                   instructions.
  /// \param RMWOp		  The binary operation used for update. If
  ///                   operation is not supported by atomicRMW,
  ///                   or belong to {FMaximumNum, FMinimumNum, UDecWrap,
  ///                   UIncWrap, USubCond, USubSat, BAD_BINOP}.
  ///                   Then a `cmpExch` based	atomic will be generated.
  /// \param UpdateOp 	Code generator for complex expressions that cannot be
  ///                   expressed through atomicrmw instruction.
  /// \param VolatileX	     true if \a X volatile?
  /// \param IsXBinopExpr true if \a X is Left H.S. in Right H.S. part of the
  ///                     update expression, false otherwise.
  ///                     (e.g. true for X = X BinOp Expr)
  /// \param AC          Hints for the generated atomicrmw instruction.
  ///
  /// \returns A pair of the old value of X before the update, and the value
  ///          used for the update.
  Expected<std::pair<Value *, Value *>>
  emitAtomicUpdate(InsertPointTy AllocaIP, Value *X, Type *XElemTy, Value *Expr,
                   AtomicOrdering AO, AtomicRMWInst::BinOp RMWOp,
                   AtomicUpdateCallbackTy &UpdateOp, bool VolatileX,
                   bool IsXBinopExpr, omp::AtomicControl AC);

  /// Emit the binary op. described by \p RMWOp, using \p Src1 and \p Src2 .
  ///
  /// \Return The instruction
  Value *emitRMWOpAsInstruction(Value *Src1, Value *Src2,
                                AtomicRMWInst::BinOp RMWOp);

  bool IsFinalized;

public:
  /// a struct to pack relevant information while generating atomic Ops
  struct AtomicOpValue {
    Value *Var = nullptr;
    Type *ElemTy = nullptr;
    bool IsSigned = false;
    bool IsVolatile = false;
  };

  /// Emit atomic Read for : V = X --- Only Scalar data types.
  ///
  /// \param Loc    The insert and source location description.
  /// \param X			The target pointer to be atomically read
  /// \param V			Memory address where to store atomically read
  /// 					    value
  /// \param AO			Atomic ordering of the generated atomic
  /// 					    instructions.
  /// \param AllocaIP           Insert point for allocas
  //
  /// \return Insertion point after generated atomic read IR.
  LLVM_ABI InsertPointTy createAtomicRead(const LocationDescription &Loc,
                                          AtomicOpValue &X, AtomicOpValue &V,
                                          AtomicOrdering AO,
                                          InsertPointTy AllocaIP);

  /// Emit atomic write for : X = Expr --- Only Scalar data types.
  ///
  /// \param Loc    The insert and source location description.
  /// \param X			The target pointer to be atomically written to
  /// \param Expr		The value to store.
  /// \param AO			Atomic ordering of the generated atomic
  ///               instructions.
  /// \param AllocaIP           Insert point for allocas
  ///
  /// \return Insertion point after generated atomic Write IR.
  LLVM_ABI InsertPointTy createAtomicWrite(const LocationDescription &Loc,
                                           AtomicOpValue &X, Value *Expr,
                                           AtomicOrdering AO,
                                           InsertPointTy AllocaIP);

  /// Emit atomic update for constructs: X = X BinOp Expr ,or X = Expr BinOp X
  /// For complex Operations: X = UpdateOp(X) => CmpExch X, old_X, UpdateOp(X)
  /// Only Scalar data types.
  ///
  /// \param Loc      The insert and source location description.
  /// \param AllocaIP The insertion point to be used for alloca instructions.
  /// \param X        The target atomic pointer to be updated
  /// \param Expr     The value to update X with.
  /// \param AO       Atomic ordering of the generated atomic instructions.
  /// \param RMWOp    The binary operation used for update. If operation
  ///                 is	not supported by atomicRMW, or belong to
  ///                 {FMaximumNum, FMinimumNum, UDecWrap, UIncWrap,
  ///                 USubCond, USubSat, BAD_BINOP}. Then a
  ///                 `cmpExch` based atomic will be generated.
  /// \param UpdateOp 	Code generator for complex expressions that cannot be
  ///                   expressed through atomicrmw instruction.
  /// \param IsXBinopExpr true if \a X is Left H.S. in Right H.S. part of the
  ///                     update expression, false otherwise.
  ///	                    (e.g. true for X = X BinOp Expr)
  /// \param AC       Hints for the generated atomicrmw instruction.
  ///
  /// \return Insertion point after generated atomic update IR.
  LLVM_ABI InsertPointOrErrorTy createAtomicUpdate(
      const LocationDescription &Loc, InsertPointTy AllocaIP, AtomicOpValue &X,
      Value *Expr, AtomicOrdering AO, AtomicRMWInst::BinOp RMWOp,
      AtomicUpdateCallbackTy &UpdateOp, bool IsXBinopExpr,
      omp::AtomicControl AC = {});

  /// Emit atomic update for constructs: --- Only Scalar data types
  /// V = X; X = X BinOp Expr ,
  /// X = X BinOp Expr; V = X,
  /// V = X; X = Expr BinOp X,
  /// X = Expr BinOp X; V = X,
  /// V = X; X = UpdateOp(X),
  /// X = UpdateOp(X); V = X,
  ///
  /// \param Loc        The insert and source location description.
  /// \param AllocaIP   The insertion point to be used for alloca instructions.
  /// \param X          The target atomic pointer to be updated
  /// \param V          Memory address where to store captured value
  /// \param Expr       The value to update X with.
  /// \param AO         Atomic ordering of the generated atomic instructions
  /// \param RMWOp      The binary operation used for update. If
  ///                   operation is not supported by atomicRMW, or belong to
  ///                   {FMaximumNum, FMinimumNum, UDecWrap, UIncWrap,
  ///                   USubCond, USubSat, BAD_BINOP}. Then a
  ///                   `cmpExch` based atomic will be generated.
  /// \param UpdateOp   Code generator for complex expressions that cannot be
  ///                   expressed through atomicrmw instruction.
  /// \param UpdateExpr true if X is an in place update of the form
  ///                   X = X BinOp Expr or X = Expr BinOp X
  /// \param IsXBinopExpr true if X is Left H.S. in Right H.S. part of the
  ///                     update expression, false otherwise.
  ///                     (e.g. true for X = X BinOp Expr)
  /// \param IsPostfixUpdate true if original value of 'x' must be stored in
  ///                        'v', not an updated one.
  /// \param AC         Hints for the generated atomicrmw instruction.
  ///
  /// \return Insertion point after generated atomic capture IR.
  LLVM_ABI InsertPointOrErrorTy createAtomicCapture(
      const LocationDescription &Loc, InsertPointTy AllocaIP, AtomicOpValue &X,
      AtomicOpValue &V, Value *Expr, AtomicOrdering AO,
      AtomicRMWInst::BinOp RMWOp, AtomicUpdateCallbackTy &UpdateOp,
      bool UpdateExpr, bool IsPostfixUpdate, bool IsXBinopExpr,
      omp::AtomicControl AC = {});

  /// Emit atomic compare for constructs: --- Only scalar data types
  /// cond-expr-stmt:
  /// x = x ordop expr ? expr : x;
  /// x = expr ordop x ? expr : x;
  /// x = x == e ? d : x;
  /// x = e == x ? d : x; (this one is not in the spec)
  /// cond-update-stmt:
  /// if (x ordop expr) { x = expr; }
  /// if (expr ordop x) { x = expr; }
  /// if (x == e) { x = d; }
  /// if (e == x) { x = d; } (this one is not in the spec)
  /// conditional-update-capture-atomic:
  /// v = x; cond-update-stmt; (IsPostfixUpdate=true, IsFailOnly=false)
  /// cond-update-stmt; v = x; (IsPostfixUpdate=false, IsFailOnly=false)
  /// if (x == e) { x = d; } else { v = x; } (IsPostfixUpdate=false,
  ///                                         IsFailOnly=true)
  /// r = x == e; if (r) { x = d; } (IsPostfixUpdate=false, IsFailOnly=false)
  /// r = x == e; if (r) { x = d; } else { v = x; } (IsPostfixUpdate=false,
  ///                                                IsFailOnly=true)
  ///
  /// \param Loc          The insert and source location description.
  /// \param X            The target atomic pointer to be updated.
  /// \param V            Memory address where to store captured value (for
  ///                     compare capture only).
  /// \param R            Memory address where to store comparison result
  ///                     (for compare capture with '==' only).
  /// \param E            The expected value ('e') for forms that use an
  ///                     equality comparison or an expression ('expr') for
  ///                     forms that use 'ordop' (logically an atomic maximum or
  ///                     minimum).
  /// \param D            The desired value for forms that use an equality
  ///                     comparison. If forms that use 'ordop', it should be
  ///                     \p nullptr.
  /// \param AO           Atomic ordering of the generated atomic instructions.
  /// \param Op           Atomic compare operation. It can only be ==, <, or >.
  /// \param IsXBinopExpr True if the conditional statement is in the form where
  ///                     x is on LHS. It only matters for < or >.
  /// \param IsPostfixUpdate  True if original value of 'x' must be stored in
  ///                         'v', not an updated one (for compare capture
  ///                         only).
  /// \param IsFailOnly   True if the original value of 'x' is stored to 'v'
  ///                     only when the comparison fails. This is only valid for
  ///                     the case the comparison is '=='.
  /// \param Failure      Atomic ordering of the cmpxchg on failure. Defaults to
  ///                     the strongest failure ordering valid for \p AO.
  /// \param IsWeak       True if the cmpxchg may fail spuriously.
  /// \param AC           Hints for the generated atomicrmw instruction.
  /// \param SSID         Synchronization scope of the generated atomic
  ///                     instructions.
  ///
  /// \return Insertion point after generated atomic capture IR.
  LLVM_ABI InsertPointTy createAtomicCompare(
      const LocationDescription &Loc, AtomicOpValue &X, AtomicOpValue &V,
      AtomicOpValue &R, Value *E, Value *D, AtomicOrdering AO,
      omp::OMPAtomicCompareOp Op, bool IsXBinopExpr, bool IsPostfixUpdate,
      bool IsFailOnly, bool IsWeak = false, omp::AtomicControl AC = {},
      SyncScope::ID SSID = SyncScope::System);
  LLVM_ABI InsertPointTy createAtomicCompare(
      const LocationDescription &Loc, AtomicOpValue &X, AtomicOpValue &V,
      AtomicOpValue &R, Value *E, Value *D, AtomicOrdering AO,
      omp::OMPAtomicCompareOp Op, bool IsXBinopExpr, bool IsPostfixUpdate,
      bool IsFailOnly, AtomicOrdering Failure, bool IsWeak = false,
      omp::AtomicControl AC = {}, SyncScope::ID SSID = SyncScope::System);

  /// Whether to emit special handling for IEEE 754 -0.0 == +0.0 in
  /// atomic compare operations on floating-point types.
  bool HandleFPNegZero = false;

  /// Set whether atomic compare should handle -0.0/+0.0 equivalence.
  /// Returns the previous value so callers can save and restore it.
  bool setHandleFPNegZero(bool FPNegZero) {
    bool Old = HandleFPNegZero;
    HandleFPNegZero = FPNegZero;
    return Old;
  }

  /// Create the control flow structure of a canonical OpenMP loop.
  ///
  /// The emitted loop will be disconnected, i.e. no edge to the loop's
  /// preheader and no terminator in the AfterBB. The OpenMPIRBuilder's
  /// IRBuilder location is not preserved.
  ///
  /// \param DL        DebugLoc used for the instructions in the skeleton.
  /// \param TripCount Value to be used for the trip count.
  /// \param F         Function in which to insert the BasicBlocks.
  /// \param PreInsertBefore  Where to insert BBs that execute before the body,
  ///                         typically the body itself.
  /// \param PostInsertBefore Where to insert BBs that execute after the body.
  /// \param Name      Base name used to derive BB
  ///                  and instruction names.
  /// \param IsCollapsed  Whether this is a collapsed loop.
  ///
  /// \returns The CanonicalLoopInfo that represents the emitted loop.
  LLVM_ABI CanonicalLoopInfo *
  createLoopSkeleton(DebugLoc DL, Value *TripCount, Function *F,
                     BasicBlock *PreInsertBefore, BasicBlock *PostInsertBefore,
                     const Twine &Name = {}, bool IsCollapsed = false);
  /// OMP Offload Info Metadata name string
  const std::string ompOffloadInfoName = "omp_offload.info";

  /// Loads all the offload entries information from the host IR
  /// metadata. This function is only meant to be used with device code
  /// generation.
  ///
  /// \param M         Module to load Metadata info from. Module passed maybe
  /// loaded from bitcode file, i.e, different from OpenMPIRBuilder::M module.
  LLVM_ABI void loadOffloadInfoMetadata(Module &M);

  /// Loads all the offload entries information from the host IR
  /// metadata read from the file passed in as the HostFilePath argument. This
  /// function is only meant to be used with device code generation.
  ///
  /// \param HostFilePath The path to the host IR file,
  /// used to load in offload metadata for the device, allowing host and device
  /// to maintain the same metadata mapping.
  LLVM_ABI void loadOffloadInfoMetadata(vfs::FileSystem &VFS,
                                        StringRef HostFilePath);

  /// Gets (if variable with the given name already exist) or creates
  /// internal global variable with the specified Name. The created variable has
  /// linkage CommonLinkage by default and is initialized by null value.
  /// \param Ty Type of the global variable. If it is exist already the type
  /// must be the same.
  /// \param Name Name of the variable.
  LLVM_ABI GlobalVariable *
  getOrCreateInternalVariable(Type *Ty, const StringRef &Name,
                              std::optional<unsigned> AddressSpace = {});

  using IteratorBodyGenTy = llvm::function_ref<llvm::Error(
      InsertPointTy BodyIP, llvm::Value *LinearIV)>;

  /// Create a canonical iterator loop at the current insertion point.
  ///
  /// This helper splits the current block and builds a canonical loop
  /// using createLoopSkeleton(). The resulting control flow looks like:
  ///
  ///   CurBB -> Preheader -> Header -> Body -> Latch -> After -> ContBB
  ///
  /// The body of the loop is produced by calling \p BodyGen with the insertion
  /// point for the loop body and the induction variable.
  /// Unlike createCanonicalLoop(), this function is intended for \p BodyGen
  /// that may perform region lowering (e.g., translating MLIR regions) and are
  /// not guaranteed to preserve the canonical skeleton's body terminator. In
  /// particular:
  ///
  ///  - The skeleton’s unconditional branch from the loop body is removed
  ///    before invoking \p BodyGen.
  ///  - \p BodyGen may freely emit instructions and introduce control flow
  ///    within the loop body.
  ///  - If the body leaves exactly one block without a terminator after
  ///    \p BodyGen returns, a branch to the latch is inserted there. Otherwise,
  ///    some block of the body must already branch to the latch.
  ///  - The body must not branch to blocks that existed before \p BodyGen ran,
  ///    other than the body block and the latch.
  ///
  /// \param Loc The location where the iterator modifier was encountered.
  /// \param TripCount Number of loop iterations.
  /// \param BodyGen Callback to generate the loop body.
  /// \param Name Base name used for creating the loop
  /// \returns The insertion position *after* the iterator loop
  LLVM_ABI InsertPointOrErrorTy createIteratorLoop(
      LocationDescription Loc, llvm::Value *TripCount,
      IteratorBodyGenTy BodyGen, llvm::StringRef Name = "iterator");

  /// Kind of parameter in a function with 'declare simd' directive.
  enum class DeclareSimdKindTy {
    Linear,
    LinearRef,
    LinearUVal,
    LinearVal,
    Uniform,
    Vector,
  };

  /// Attribute set of the `declare simd` parameter.
  struct DeclareSimdAttrTy {
    DeclareSimdKindTy Kind = DeclareSimdKindTy::Vector;
    llvm::APSInt StrideOrArg;
    llvm::APSInt Alignment;
    bool HasVarStride = false;
  };

  enum class DeclareSimdBranch {
    Undefined,
    Inbranch,
    Notinbranch,
  };

  /// Emit x86 vector-function ABI attributes for a `declare simd` function.
  ///
  /// Generates and attaches `_ZGV*` vector function ABI attributes to \p Fn
  /// following the x86 vector ABI used by OpenMP `declare simd`. For each
  /// supported ISA (SSE, AVX, AVX2, AVX512) and masking variant, this
  /// constructs the appropriate mangled vector-function name and adds it as a
  /// function attribute.
  ///
  /// \param Fn          The scalar function to which vector-function attributes
  ///                    are attached.
  /// \param NumElements Number of elements used to derive the vector length
  ///                    when
  ///                    \p VLENVal is not specified.
  /// \param VLENVal     User provided vector length.
  /// \param ParamAttrs  Array of attribute set of the `declare simd` parameter.
  /// \param Branch      `undefined`, `inbranch` or `notinbranch` clause.
  LLVM_ABI void emitX86DeclareSimdFunction(
      llvm::Function *Fn, unsigned NumElements, const llvm::APSInt &VLENVal,
      llvm::ArrayRef<DeclareSimdAttrTy> ParamAttrs, DeclareSimdBranch Branch);

  /// Emit AArch64 vector-function ABI attributes for a `declare simd` function.
  ///
  /// Generates and attaches `_ZGV*` vector function ABI attributes to \p Fn
  /// following the AArch64 vector-function ABI. The emitted names depend on the
  /// selected ISA, user-specified vector length, parameter attribute mangling,
  /// and the declare simd branch clause.
  ///
  /// \param Fn                  The scalar function to which vector-function
  ///                            attributes are attached.
  /// \param VLENVal             User provided vector length.
  /// \param ParamAttrs          Array of attribute set of the `declare simd`
  ///                            parameter.
  /// \param Branch              `undefined`, `inbranch` or `notinbranch`
  ///                            clause.
  /// \param ISA                 `'n'` for Advanced SIMD or `'s'` for SVE.
  /// \param NarrowestDataSize   Narrowest data size in bits used to infer the
  ///                            default vector length when \p VLENVal is
  ///                            absent.
  /// \param OutputBecomesInput  Whether result values are represented as input
  ///                            parameters in the emitted vector-function ABI
  ///                            name.
  LLVM_ABI void emitAArch64DeclareSimdFunction(
      llvm::Function *Fn, unsigned VLENVal,
      llvm::ArrayRef<DeclareSimdAttrTy> ParamAttrs, DeclareSimdBranch Branch,
      char ISA, unsigned NarrowestDataSize, bool OutputBecomesInput);
};

/// Class to represented the control flow structure of an OpenMP canonical loop.
///
/// The control-flow structure is standardized for easy consumption by
/// directives associated with loops. For instance, the worksharing-loop
/// construct may change this control flow such that each loop iteration is
/// executed on only one thread. The constraints of a canonical loop in brief
/// are:
///
///  * The number of loop iterations must have been computed before entering the
///    loop.
///
///  * Has an (unsigned) logical induction variable that starts at zero and
///    increments by one.
///
///  * The loop's CFG itself has no side-effects. The OpenMP specification
///    itself allows side-effects, but the order in which they happen, including
///    how often or whether at all, is unspecified. We expect that the frontend
///    will emit those side-effect instructions somewhere (e.g. before the loop)
///    such that the CanonicalLoopInfo itself can be side-effect free.
///
/// Keep in mind that CanonicalLoopInfo is meant to only describe a repeated
/// execution of a loop body that satifies these constraints. It does NOT
/// represent arbitrary SESE regions that happen to contain a loop. Do not use
/// CanonicalLoopInfo for such purposes.
///
/// The control flow can be described as follows:
///
///     Preheader
///        |
///  /-> Header
///  |     |
///  |    Cond---\
///  |     |     |
///  |    Body   |
///  |    | |    |
///  |   <...>   |
///  |    | |    |
///   \--Latch   |
///              |
///             Exit
///              |
///            After
///
/// The loop is thought to start at PreheaderIP (at the Preheader's terminator,
/// including) and end at AfterIP (at the After's first instruction, excluding).
/// That is, instructions in the Preheader and After blocks (except the
/// Preheader's terminator) are out of CanonicalLoopInfo's control and may have
/// side-effects. Typically, the Preheader is used to compute the loop's trip
/// count. The instructions from BodyIP (at the Body block's first instruction,
/// excluding) until the Latch are also considered outside CanonicalLoopInfo's
/// control and thus can have side-effects. The body block is the single entry
/// point into the loop body, which may contain arbitrary control flow as long
/// as all control paths eventually branch to the Latch block.
///
/// TODO: Consider adding another standardized BasicBlock between Body CFG and
/// Latch to guarantee that there is only a single edge to the latch. It would
/// make loop transformations easier to not needing to consider multiple
/// predecessors of the latch (See redirectAllPredecessorsTo) and would give us
/// an equivalant to PreheaderIP, AfterIP and BodyIP for inserting code that
/// executes after each body iteration.
///
/// There must be no loop-carried dependencies through llvm::Values. This is
/// equivalant to that the Latch has no PHINode and the Header's only PHINode is
/// for the induction variable.
///
/// All code in Header, Cond, Latch and Exit (plus the terminator of the
/// Preheader) are CanonicalLoopInfo's responsibility and their build-up checked
/// by assertOK(). They are expected to not be modified unless explicitly
/// modifying the CanonicalLoopInfo through a methods that applies a OpenMP
/// loop-associated construct such as applyWorkshareLoop, tileLoops, unrollLoop,
/// etc. These methods usually invalidate the CanonicalLoopInfo and re-use its
/// basic blocks. After invalidation, the CanonicalLoopInfo must not be used
/// anymore as its underlying control flow may not exist anymore.
/// Loop-transformation methods such as tileLoops, collapseLoops and unrollLoop
/// may also return a new CanonicalLoopInfo that can be passed to other
/// loop-associated construct implementing methods. These loop-transforming
/// methods may either create a new CanonicalLoopInfo usually using
/// createLoopSkeleton and invalidate the input CanonicalLoopInfo, or reuse and
/// modify one of the input CanonicalLoopInfo and return it as representing the
/// modified loop. What is done is an implementation detail of
/// transformation-implementing method and callers should always assume that the
/// CanonicalLoopInfo passed to it is invalidated and a new object is returned.
/// Without Virtual collapse, results have the same guarantees as the one
/// created by createCanonicalLoop, such that transforming methods do not have
/// to special case where the CanonicalLoopInfo originated from.
///
/// Generally, methods consuming CanonicalLoopInfo do not need an
/// OpenMPIRBuilder::InsertPointTy as argument, but use the locations of the
/// CanonicalLoopInfo to insert new or modify existing instructions. Unless
/// documented otherwise, methods consuming CanonicalLoopInfo do not invalidate
/// any InsertPoint that is outside CanonicalLoopInfo's control. Specifically,
/// any InsertPoint in the Preheader, After or Block can still be used after
/// calling such a method.
///
/// TODO: Provide mechanisms for exception handling and cancellation points.
///
/// Defined outside OpenMPIRBuilder because nested classes cannot be
/// forward-declared, e.g. to avoid having to include the entire OMPIRBuilder.h.
class CanonicalLoopInfo {
  friend class OpenMPIRBuilder;

private:
  /// State retained after Virtual collapse of a loop nest.
  struct VirtualCollapseInfo {
    /// Copy of the first normalized iteration; scheduling replaces operand
    /// zero.
    BinaryOperator *Begin = nullptr;
    /// Copy of the full count; scheduling replaces operand zero with its count.
    /// May wrap for idle scheduler assignments.
    BinaryOperator *Count = nullptr;
  };
  std::optional<VirtualCollapseInfo> VirtualCollapse;

  /// Report a fatal error for an unsupported operation on Virtual collapse.
  /// Must only be called for a loop with Virtual collapse state.
  [[noreturn]] LLVM_ABI void reportUnsupportedVirtualCollapse() const;
  /// Return the Virtual range initialization block containing the Begin and
  /// Count copies, or nullptr for ordinary canonical loops.
  BasicBlock *getVirtualCollapseInit() const;

  BasicBlock *Header = nullptr;
  BasicBlock *Cond = nullptr;
  BasicBlock *Latch = nullptr;
  BasicBlock *Exit = nullptr;

  // Hold the MLIR value for the `lastiter` of the canonical loop.
  Value *LastIter = nullptr;

  /// Add the control blocks of this loop to \p BBs.
  ///
  /// This does not include any block from the body, including the one returned
  /// by getBody().
  ///
  /// FIXME: This currently includes the Preheader and After blocks even though
  /// their content is (mostly) not under CanonicalLoopInfo's control.
  /// Re-evaluated whether this makes sense.
  void collectControlBlocks(SmallVectorImpl<BasicBlock *> &BBs);

  /// Sets the number of loop iterations to the given value. This value must be
  /// valid in the condition block (i.e., defined in the preheader) and is
  /// interpreted as an unsigned integer.
  void setTripCount(Value *TripCount);

  /// Replace all uses of the canonical induction variable in the loop body with
  /// a new one.
  ///
  /// The intended use case is to update the induction variable for an updated
  /// iteration space such that it can stay normalized in the 0...tripcount-1
  /// range.
  ///
  /// The \p Updater is called with the (presumable updated) current normalized
  /// induction variable and is expected to return the value that uses of the
  /// pre-updated induction values should use instead, typically dependent on
  /// the new induction variable. This is a lambda (instead of e.g. just passing
  /// the new value) to be able to distinguish the uses of the pre-updated
  /// induction variable and uses of the induction varible to compute the
  /// updated induction variable value.
  void mapIndVar(llvm::function_ref<Value *(Instruction *)> Updater);

public:
  /// Sets the last iteration variable for this loop.
  void setLastIter(Value *IterVar) { LastIter = std::move(IterVar); }

  /// Returns the last iteration variable for this loop.
  /// Certain use-cases (like translation of linear clause) may access
  /// this variable even after a loop transformation. Hence, do not guard
  /// this getter function by `isValid`. It is the responsibility of the
  /// callee to ensure this functionality is not invoked by a non-outlined
  /// CanonicalLoopInfo object (in which case, `setLastIter` will never be
  /// invoked and `LastIter` will be by default `nullptr`).
  Value *getLastIter() { return LastIter; }

  /// Returns whether this object currently represents the IR of a loop. If
  /// returning false, it may have been consumed by a loop transformation or not
  /// been initialized. Do not use in this case;
  bool isValid() const { return Header; }

  /// The preheader ensures that there is only a single edge entering the loop.
  /// Code that must be execute before any loop iteration can be emitted here,
  /// such as computing the loop trip count and begin lifetime markers. Code in
  /// the preheader is not considered part of the canonical loop.
  LLVM_ABI BasicBlock *getPreheader() const;

  /// The header is the entry for each iteration. In the canonical control flow,
  /// it only contains the PHINode for the induction variable.
  BasicBlock *getHeader() const {
    assert(isValid() && "Requires a valid canonical loop");
    return Header;
  }

  /// The condition block computes whether there is another loop iteration. If
  /// yes, branches to the body; otherwise to the exit block.
  BasicBlock *getCond() const {
    assert(isValid() && "Requires a valid canonical loop");
    return Cond;
  }

  /// The body block is the single entry for a loop iteration and not controlled
  /// by CanonicalLoopInfo. It can contain arbitrary control flow but must
  /// eventually branch to the \p Latch block.
  /// Virtual does not expose a logical loop body.
  BasicBlock *getBody() const {
    assert(isValid() && "Requires a valid canonical loop");
    if (VirtualCollapse)
      reportUnsupportedVirtualCollapse();
    return cast<CondBrInst>(Cond->getTerminator())->getSuccessor(0);
  }

  /// Reaching the latch indicates the end of the loop body code. In the
  /// canonical control flow, it only contains the increment of the induction
  /// variable.
  BasicBlock *getLatch() const {
    assert(isValid() && "Requires a valid canonical loop");
    return Latch;
  }

  /// Reaching the exit indicates no more iterations are being executed.
  BasicBlock *getExit() const {
    assert(isValid() && "Requires a valid canonical loop");
    return Exit;
  }

  /// The after block is intended for clean-up code such as lifetime end
  /// markers. It is separate from the exit block to ensure, analogous to the
  /// preheader, it having just a single entry edge and being free from PHI
  /// nodes should there be multiple loop exits (such as from break
  /// statements/cancellations).
  BasicBlock *getAfter() const {
    assert(isValid() && "Requires a valid canonical loop");
    return Exit->getSingleSuccessor();
  }

  /// Returns the llvm::Value containing the number of loop iterations. It must
  /// be valid in the preheader and always interpreted as an unsigned integer of
  /// any bit-width.
  Value *getTripCount() const {
    assert(isValid() && "Requires a valid canonical loop");
    if (VirtualCollapse)
      return VirtualCollapse->Count->getOperand(0);
    Instruction *CmpI = &Cond->front();
    assert(isa<CmpInst>(CmpI) && "First inst must compare IV with TripCount");
    return CmpI->getOperand(1);
  }

  /// Returns the instruction representing the current logical induction
  /// variable. Always unsigned, always starting at 0 with an increment of one.
  /// Virtual does not expose a logical induction variable.
  Instruction *getIndVar() const {
    assert(isValid() && "Requires a valid canonical loop");
    if (VirtualCollapse)
      reportUnsupportedVirtualCollapse();
    Instruction *IndVarPHI = &Header->front();
    assert(isa<PHINode>(IndVarPHI) && "First inst must be the IV PHI");
    return IndVarPHI;
  }

  /// Return the type of the induction variable (and the trip count).
  Type *getIndVarType() const {
    assert(isValid() && "Requires a valid canonical loop");
    return getTripCount()->getType();
  }

  /// Return the insertion point for user code before the loop.
  OpenMPIRBuilder::InsertPointTy getPreheaderIP() const {
    assert(isValid() && "Requires a valid canonical loop");
    BasicBlock *Preheader = getPreheader();
    return std::prev(Preheader->end());
  };

  /// Return the insertion point for user code in the body.
  OpenMPIRBuilder::InsertPointTy getBodyIP() const {
    assert(isValid() && "Requires a valid canonical loop");
    BasicBlock *Body = getBody();
    return Body->begin();
  };

  /// Return the insertion point for user code after the loop.
  OpenMPIRBuilder::InsertPointTy getAfterIP() const {
    assert(isValid() && "Requires a valid canonical loop");
    BasicBlock *After = getAfter();
    return After->begin();
  };

  Function *getFunction() const {
    assert(isValid() && "Requires a valid canonical loop");
    return Header->getParent();
  }

  /// Consistency self-check.
  LLVM_ABI void assertOK() const;

  /// Invalidate this loop. That is, the underlying IR does not fulfill the
  /// requirements of an OpenMP canonical loop anymore.
  LLVM_ABI void invalidate();
};

/// ScanInfo holds the information to assist in lowering of Scan reduction.
/// Before lowering, the body of the for loop specifying scan reduction is
/// expected to have the following structure
///
///     Loop Body Entry
///        |
///     Code before the scan directive
///        |
///     Scan Directive
///        |
///     Code after the scan directive
///        |
///     Loop Body Exit
/// When `createCanonicalScanLoops` is executed, the bodyGen callback of it
/// transforms the body to:
///
///     Loop Body Entry
///        |
///     OMPScanDispatch
///
///     OMPBeforeScanBlock
///        |
///     OMPScanLoopExit
///        |
///     Loop Body Exit
///
/// The insert point is updated to the first insert point of OMPBeforeScanBlock.
/// It dominates the control flow of code generated until
/// scan directive is encountered and OMPAfterScanBlock dominates the
/// control flow of code generated after scan is encountered. The successor
/// of OMPScanDispatch can be OMPBeforeScanBlock or OMPAfterScanBlock based
/// on 1.whether it is in Input phase or Scan Phase , 2. whether it is an
/// exclusive or inclusive scan. This jump is added when `createScan` is
/// executed. If input loop is being generated, if it is inclusive scan,
/// `OMPAfterScanBlock` succeeds `OMPScanDispatch` , if exclusive,
/// `OMPBeforeScanBlock` succeeds `OMPDispatch` and vice versa for scan loop. At
/// the end of the input loop, temporary buffer is populated and at the
/// beginning of the scan loop, temporary buffer is read. After scan directive
/// is encountered, insertion point is updated to `OMPAfterScanBlock` as it is
/// expected to dominate the code after the scan directive. Both Before and
/// After scan blocks are succeeded by `OMPScanLoopExit`.
/// Temporary buffer allocations are done in `ScanLoopInit` block before the
/// lowering of for-loop. The results are copied back to reduction variable in
/// `ScanLoopFinish` block.
class ScanInfo {
public:
  /// Dominates the body of the loop before scan directive
  llvm::BasicBlock *OMPBeforeScanBlock = nullptr;

  /// Dominates the body of the loop before scan directive
  llvm::BasicBlock *OMPAfterScanBlock = nullptr;

  /// Controls the flow to before or after scan blocks
  llvm::BasicBlock *OMPScanDispatch = nullptr;

  /// Exit block of loop body
  llvm::BasicBlock *OMPScanLoopExit = nullptr;

  /// Block before loop body where scan initializations are done
  llvm::BasicBlock *OMPScanInit = nullptr;

  /// Block after loop body where scan finalizations are done
  llvm::BasicBlock *OMPScanFinish = nullptr;

  /// If true, it indicates Input phase is lowered; else it indicates
  /// ScanPhase is lowered
  bool OMPFirstScanLoop = false;

  /// Maps the private reduction variable to the pointer of the temporary
  /// buffer
  llvm::SmallDenseMap<llvm::Value *, llvm::Value *> *ScanBuffPtrs;

  /// Keeps track of value of iteration variable for input/scan loop to be
  /// used for Scan directive lowering
  llvm::Value *IV = nullptr;

  /// Stores the span of canonical loop being lowered to be used for temporary
  /// buffer allocation or Finalization.
  llvm::Value *Span = nullptr;

  ScanInfo() {
    ScanBuffPtrs = new llvm::SmallDenseMap<llvm::Value *, llvm::Value *>();
  }
  ScanInfo(ScanInfo &) = delete;
  ScanInfo &operator=(const ScanInfo &) = delete;

  ~ScanInfo() { delete (ScanBuffPtrs); }
};

} // end namespace llvm

#endif // LLVM_FRONTEND_OPENMP_OMPIRBUILDER_H
