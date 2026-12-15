//===- tools/dsymutil/DwarfLinkerForBinary.h --------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TOOLS_DSYMUTIL_DWARFLINKER_H
#define LLVM_TOOLS_DSYMUTIL_DWARFLINKER_H

#include "BinaryHolder.h"
#include "DebugMap.h"
#include "LinkUtils.h"
#include "MachOUtils.h"
#include "RelocationMap.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/DWARFLinker/DWARFFile.h"
#include "llvm/DebugInfo/DWARF/DWARFContext.h"
#include "llvm/Remarks/RemarkFormat.h"
#include "llvm/Remarks/RemarkLinker.h"
#include <mutex>
#include <optional>

namespace llvm {
class ThreadPoolInterface;
using namespace dwarf_linker;

namespace dsymutil {

/// DwarfLinkerForBinaryRelocationMap contains the logic to handle the
/// relocations and to store them inside an associated RelocationMap.
class DwarfLinkerForBinaryRelocationMap {
public:
  void init(DWARFContext &Context);

  bool isInitialized() { return !Units.empty(); }

  /// \returns the number of relocations added to \p RM.
  size_t addValidRelocs(RelocationMap &RM);

  /// Save \p InRelocs, moved by \p LinkedOffset into \p OutSection, for the
  /// unit at \p UnitOffset in the input.
  void updateAndSaveValidRelocs(RelocSectionKind OutSection,
                                const std::vector<ValidReloc> &InRelocs,
                                uint64_t UnitOffset, int64_t LinkedOffset);

  /// Record where the output of the unit at \p UnitOffset in the input starts
  /// in .debug_info and .debug_addr, for the relocations saved relative to it.
  void setUnitOffsets(uint64_t UnitOffset, uint64_t DebugInfoOffset,
                      uint64_t DebugAddrOffset);

  void setNumInputRelocs(size_t Num) { NumInputRelocs = Num; }
  size_t getNumInputRelocs() const { return NumInputRelocs; }

  DwarfLinkerForBinaryRelocationMap() = default;

private:
  struct UnitRelocs {
    std::vector<ValidReloc> DebugInfo;
    std::vector<ValidReloc> DebugAddr;
    /// Where the unit starts in each output section, if its relocations are
    /// relative to it.
    std::optional<std::pair<uint64_t, uint64_t>> Offsets;
  };

  /// Map compilation unit offset to the valid relocations to store.
  DenseMap<uint64_t, UnitRelocs> Units;

  size_t NumInputRelocs = 0;
};

struct ObjectWithRelocMap {
  ObjectWithRelocMap(
      std::unique_ptr<DWARFFile> Object,
      std::shared_ptr<DwarfLinkerForBinaryRelocationMap> OutRelocs)
      : Object(std::move(Object)), OutRelocs(OutRelocs) {}
  std::unique_ptr<DWARFFile> Object;
  std::shared_ptr<DwarfLinkerForBinaryRelocationMap> OutRelocs;
};

/// The core of the Dsymutil Dwarf linking logic.
///
/// The link of the dwarf information from the object files will be
/// driven by DWARFLinker. DwarfLinkerForBinary reads DebugMap objects
/// and pass information to the DWARFLinker. DWARFLinker
/// optimizes DWARF taking into account valid relocations.
/// Finally, optimized DWARF is passed to DwarfLinkerForBinary through
/// DWARFEmitter interface.
class DwarfLinkerForBinary {
public:
  DwarfLinkerForBinary(raw_fd_ostream &OutFile, BinaryHolder &BinHolder,
                       LinkOptions Options, std::mutex &ErrorHandlerMutex,
                       ThreadPoolInterface *ThreadPool = nullptr)
      : OutFile(OutFile), BinHolder(BinHolder), Options(std::move(Options)),
        ErrorHandlerMutex(ErrorHandlerMutex), ThreadPool(ThreadPool) {}

  /// Link the contents of the DebugMap.
  bool link(const DebugMap &);

  void reportWarning(Twine Warning, Twine Context = {},
                     const DWARFDie *DIE = nullptr) const;
  void reportError(Twine Error, Twine Context = {},
                   const DWARFDie *DIE = nullptr) const;

  /// Returns true if input verification is enabled and verification errors were
  /// found.
  bool InputVerificationFailed() const { return HasVerificationErrors; }

  /// Flags passed to DwarfLinker::lookForDIEsToKeep
  enum TraversalFlags {
    TF_Keep = 1 << 0,            ///< Mark the traversed DIEs as kept.
    TF_InFunctionScope = 1 << 1, ///< Current scope is a function scope.
    TF_DependencyWalk = 1 << 2,  ///< Walking the dependencies of a kept DIE.
    TF_ParentWalk = 1 << 3,      ///< Walking up the parents of a kept DIE.
    TF_ODR = 1 << 4,             ///< Use the ODR while keeping dependents.
    TF_SkipPC = 1 << 5,          ///< Skip all location attributes.
  };

private:

  /// Keeps track of relocations.
  class AddressManager : public dwarf_linker::AddressesMap {

    const DwarfLinkerForBinary &Linker;

    /// The valid relocations for the current DebugMapObject.
    /// These vectors are sorted by relocation offset.
    /// {
    std::vector<ValidReloc> ValidDebugInfoRelocs;
    std::vector<ValidReloc> ValidDebugAddrRelocs;
    /// }

    StringRef SrcFileName;

    uint8_t DebugMapObjectType;

    std::shared_ptr<DwarfLinkerForBinaryRelocationMap> DwarfLinkerRelocMap;

    std::optional<std::string> LibInstallName;

    /// Address ranges for symbols with sizes (used for assembly file support).
    RangesTy AddressRanges;

    /// Sorted linked start addresses of the symbols with a known size.
    std::vector<uint64_t> LinkedSymbolStarts;

    /// Returns the relocations from \p Relocs lying between \p StartPos and
    /// \p EndPos. Warns about one starting there and running past \p EndPos.
    std::vector<ValidReloc>
    getRelocations(const std::vector<ValidReloc> &Relocs, uint64_t StartPos,
                   uint64_t EndPos);

    /// Resolve specified relocation \p Reloc.
    ///
    /// \returns resolved value.
    uint64_t relocate(const ValidReloc &Reloc) const;

    /// \returns value for the specified \p Reloc.
    int64_t getRelocValue(const ValidReloc &Reloc);

    /// Print contents of debug map entry for the specified \p Reloc.
    void printReloc(const ValidReloc &Reloc);

  public:
    AddressManager(DwarfLinkerForBinary &Linker, const object::ObjectFile &Obj,
                   const DebugMapObject &DMO,
                   std::shared_ptr<DwarfLinkerForBinaryRelocationMap> DLBRM)
        : Linker(Linker), SrcFileName(DMO.getObjectFilename()),
          DebugMapObjectType(MachO::N_OSO), DwarfLinkerRelocMap(DLBRM) {
      if (DMO.getRelocationMap().has_value()) {
        DebugMapObjectType = MachO::N_LIB;
        LibInstallName.emplace(DMO.getInstallName().value());
        const RelocationMap &RM = DMO.getRelocationMap().value();
        auto AddRelocs =
            [&](iterator_range<RelocationMap::const_iterator> Relocs,
                std::vector<ValidReloc> &ValidRelocs) {
              for (const auto &Reloc : Relocs) {
                if (!Reloc.hasSupportedSize()) {
                  Linker.reportWarning("ignoring relocation at offset 0x" +
                                           Twine::utohexstr(Reloc.Offset) +
                                           ", whose size is not 4 or 8 bytes",
                                       SrcFileName);
                  continue;
                }
                // The binary address in the relocation map is the symbol's
                // address in the library, which is its object address here.
                // Use it to tell apart symbols with the same name.
                const auto *DebugMapEntry = DMO.lookupSymbol(
                    Reloc.SymbolName, Reloc.SymbolMapping.BinaryAddress);
                if (!DebugMapEntry)
                  continue;
                std::optional<uint64_t> ObjAddress;
                ObjAddress.emplace(
                    DebugMapEntry->getValue().ObjectAddress.value());
                ValidRelocs.emplace_back(
                    Reloc.Offset, Reloc.Size, Reloc.Addend, Reloc.SymbolName,
                    SymbolMapping(ObjAddress,
                                  DebugMapEntry->getValue().BinaryAddress,
                                  DebugMapEntry->getValue().Size));
              }
              // The lookups walk the relocations by offset.
              llvm::sort(ValidRelocs);
            };
        AddRelocs(RM.debugInfoRelocations(), ValidDebugInfoRelocs);
        AddRelocs(RM.debugAddrRelocations(), ValidDebugAddrRelocs);
      } else {
        findValidRelocsInDebugSections(Obj, DMO);
      }
      DwarfLinkerRelocMap->setNumInputRelocs(ValidDebugInfoRelocs.size() +
                                             ValidDebugAddrRelocs.size());
      // Only a sized symbol has a known extent. The ranges stand in for the
      // high_pc that assembly files lack.
      for (const auto &Entry : DMO.symbols()) {
        const auto &Mapping = Entry.getValue();
        if (!Mapping.Size)
          continue;
        LinkedSymbolStarts.push_back(Mapping.BinaryAddress);
        if (Mapping.ObjectAddress)
          AddressRanges.insert(
              {*Mapping.ObjectAddress, *Mapping.ObjectAddress + Mapping.Size},
              int64_t(Mapping.BinaryAddress) - *Mapping.ObjectAddress);
      }
      llvm::sort(LinkedSymbolStarts);
      LinkedSymbolStarts.erase(llvm::unique(LinkedSymbolStarts),
                               LinkedSymbolStarts.end());
    }
    ~AddressManager() override { clear(); }

    bool hasValidRelocs() override {
      return !ValidDebugInfoRelocs.empty() || !ValidDebugAddrRelocs.empty();
    }

    /// \defgroup FindValidRelocations Translate debug map into a list
    /// of relevant relocations
    ///
    /// @{
    bool findValidRelocsInDebugSections(const object::ObjectFile &Obj,
                                        const DebugMapObject &DMO);

    bool findValidRelocs(const object::SectionRef &Section,
                         const object::ObjectFile &Obj,
                         const DebugMapObject &DMO,
                         std::vector<ValidReloc> &ValidRelocs);

    void findValidRelocsMachO(const object::SectionRef &Section,
                              const object::MachOObjectFile &Obj,
                              const DebugMapObject &DMO,
                              std::vector<ValidReloc> &ValidRelocs);
    /// @}

    /// Checks that there is a relocation in the \p Relocs array against a
    /// debug map entry between \p StartOffset and \p NextOffset.
    /// Print debug output if \p Verbose is set.
    ///
    /// \returns relocation value if relocation exist, otherwise std::nullopt.
    std::optional<int64_t>
    hasValidRelocationAt(const std::vector<ValidReloc> &Relocs,
                         uint64_t StartOffset, uint64_t EndOffset,
                         bool Verbose);

    std::optional<int64_t> getExprOpAddressRelocAdjustment(
        DWARFUnit &U, const DWARFExpression::Operation &Op,
        uint64_t StartOffset, uint64_t EndOffset, bool Verbose) override;

    std::optional<int64_t> getSubprogramRelocAdjustment(const DWARFDie &DIE,
                                                        bool Verbose) override;

    std::optional<StringRef> getLibraryInstallName() override;

    bool applyValidRelocs(MutableArrayRef<char> Data, uint64_t BaseOffset,
                          bool IsLittleEndian) override;

    bool needToSaveValidRelocs() override { return true; }

    bool updateAndSaveValidRelocs(RelocSectionKind InSection,
                                  RelocSectionKind OutSection,
                                  uint64_t OriginalUnitOffset,
                                  int64_t LinkedOffset, uint64_t StartOffset,
                                  uint64_t EndOffset) override;

    void clear() override {
      ValidDebugInfoRelocs.clear();
      ValidDebugAddrRelocs.clear();
      AddressRanges.clear();
      LinkedSymbolStarts.clear();
    }

    std::optional<SymbolRange>
    getSymbolRangeForAddress(uint64_t Addr) override {
      if (auto Range = AddressRanges.getRangeThatContains(Addr))
        return SymbolRange(Range->Range.start(), Range->Range.end());
      return std::nullopt;
    }

    std::optional<uint64_t>
    getNextLinkedSymbolStart(uint64_t LinkedAddr) override {
      auto It = llvm::lower_bound(LinkedSymbolStarts, LinkedAddr);
      if (It == LinkedSymbolStarts.end())
        return std::nullopt;
      return *It;
    }
  };

private:
  /// \defgroup Helpers Various helper methods.
  ///
  /// @{
  template <typename OutStreamer>
  bool createStreamer(const Triple &TheTriple,
                      typename OutStreamer::OutputFileType FileType,
                      std::unique_ptr<OutStreamer> &Streamer,
                      raw_fd_ostream &OutFile);

  /// Attempt to load a debug object from disk.
  ErrorOr<const object::ObjectFile &> loadObject(const DebugMapObject &Obj,
                                                 const Triple &triple);
  ErrorOr<std::unique_ptr<dwarf_linker::DWARFFile>>
  loadObject(const DebugMapObject &Obj, const DebugMap &DebugMap,
             remarks::RemarkLinker &RL,
             std::shared_ptr<DwarfLinkerForBinaryRelocationMap> DLBRM);
  Expected<std::unique_ptr<dwarf_linker::DWARFFile>>
  loadObjectFromCAS(const DebugMapObject &Obj, StringRef FileName,
                    const DebugMap &DebugMap, remarks::RemarkLinker &RL,
                    std::shared_ptr<DwarfLinkerForBinaryRelocationMap> DLBRM);

  void collectRelocationsToApplyToSwiftReflectionSections(
      const object::SectionRef &Section, StringRef &Contents,
      const llvm::object::MachOObjectFile *MO,
      const std::vector<uint64_t> &SectionToOffsetInDwarf,
      const llvm::dsymutil::DebugMapObject *Obj,
      std::vector<MachOUtils::DwarfRelocationApplicationInfo>
          &RelocationsToApply) const;

  /// Find the compilation-prefix-map.json closest to \p ObjectPath, which
  /// describes how the compiler remapped paths in the object's debug info.
  std::shared_ptr<PrefixMapper> findCompilationPrefixMap(StringRef ObjectPath);

  Error copySwiftInterfaces(StringRef Architecture) const;

  Error copyEmbeddedResources() const;

  void copySwiftReflectionMetadata(
      const llvm::dsymutil::DebugMapObject *Obj,
      classic::DwarfStreamer *Streamer,
      std::vector<uint64_t> &SectionToOffsetInDwarf,
      std::vector<MachOUtils::DwarfRelocationApplicationInfo>
          &RelocationsToApply);

  template <typename Linker>
  bool linkImpl(const DebugMap &Map,
                typename Linker::OutputFileType ObjectType);

  Error emitRelocations(const DebugMap &DM,
                        std::vector<ObjectWithRelocMap> &ObjectsForLinking);

  raw_fd_ostream &OutFile;
  BinaryHolder &BinHolder;
  LinkOptions Options;
  std::mutex &ErrorHandlerMutex;
  ThreadPoolInterface *ThreadPool;

  std::vector<std::string> EmptyWarnings;

  /// A list of all .swiftinterface files referenced by the debug
  /// info, mapping Module name to path on disk. The entries need to
  /// be uniqued and sorted and there are only few entries expected
  /// per compile unit, which is why this is a std::map.
  std::map<std::string, std::string> ParseableSwiftInterfaces;

  /// The compilation prefix map of the objects in each directory, or nullptr
  /// if there is none.
  StringMap<std::shared_ptr<PrefixMapper>> CompilationPrefixMaps;

  bool ModuleCacheHintDisplayed = false;
  bool ArchiveHintDisplayed = false;
  bool HasVerificationErrors = false;
};

} // end namespace dsymutil
} // end namespace llvm

#endif // LLVM_TOOLS_DSYMUTIL_DWARFLINKER_H
