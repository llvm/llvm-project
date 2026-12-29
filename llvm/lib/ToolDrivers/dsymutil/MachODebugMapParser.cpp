//===- tools/dsymutil/MachODebugMapParser.cpp - Parse STABS debug maps ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "BinaryHolder.h"
#include "DebugMap.h"
#include "LinkDiagnostics.h"
#include "MachOUtils.h"
#include "RelocationMap.h"
#include "dsymutil.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/DebugInfo/DWARF/DWARFCompileUnit.h"
#include "llvm/DebugInfo/DWARF/DWARFContext.h"
#include "llvm/Object/MachO.h"
#include "llvm/Support/Chrono.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"
#include <optional>
#include <utility>
#include <vector>

namespace {
using namespace llvm;
using namespace llvm::dsymutil;
using namespace llvm::object;

class MachODebugMapParser {
public:
  MachODebugMapParser(
      BinaryHolder &BinHolder, StringRef BinaryPath,
      ArrayRef<std::string> Archs, ArrayRef<std::string> DSYMSearchPaths,
      StringRef PathPrefix = "", StringRef VariantSuffix = "",
      bool Verbose = false,
      const std::optional<StringSet<>> &ObjectFilter = std::nullopt,
      ObjectFilterType ObjectFilterType = ObjectFilterType::Allow)
      : BinaryPath(std::string(BinaryPath)), Archs(Archs),
        DSYMSearchPaths(DSYMSearchPaths), PathPrefix(std::string(PathPrefix)),
        VariantSuffix(std::string(VariantSuffix)), BinHolder(BinHolder),
        CurrentDebugMapObject(nullptr), SkipDebugMapObject(false),
        ObjectFilter(ObjectFilter), ObjectFilterType(ObjectFilterType) {}

  /// Parses and returns the DebugMaps of the input binary. The binary contains
  /// multiple maps in case it is a universal binary.
  /// \returns an error in case the provided BinaryPath doesn't exist
  /// or isn't of a supported type.
  ErrorOr<std::vector<std::unique_ptr<DebugMap>>> parse();

  /// Walk the symbol table and dump it.
  bool dumpStab();

  using OSO = std::pair<llvm::StringRef, uint64_t>;

private:
  std::string BinaryPath;
  SmallVector<StringRef, 1> Archs;
  SmallVector<StringRef, 1> DSYMSearchPaths;
  std::string PathPrefix;
  std::string VariantSuffix;

  /// Owns the MemoryBuffer for the main binary.
  BinaryHolder &BinHolder;
  /// Map of the binary symbol addresses.
  StringMap<uint64_t> MainBinarySymbolAddresses;
  /// The entries of MainBinarySymbolAddresses sorted by address, to find all
  /// the names of an address.
  std::vector<std::pair<uint64_t, StringRef>> MainBinarySymbolNames;
  StringRef MainBinaryStrings;
  /// The constructed DebugMap.
  std::unique_ptr<DebugMap> Result;
  /// List of common symbols that need to be added to the debug map.
  std::vector<std::string> CommonSymbols;

  /// Map of the currently processed object file symbol addresses.
  StringMap<std::optional<uint64_t>> CurrentObjectAddresses;

  /// Lazily computed map of symbols aliased to the processed object file.
  StringMap<std::optional<uint64_t>> CurrentObjectAliasMap;

  /// If CurrentObjectAliasMap has been computed for a given address.
  SmallSet<uint64_t, 4> SeenAliasValues;

  /// Element of the debug map corresponding to the current object file.
  DebugMapObject *CurrentDebugMapObject;

  /// Whether we need to skip the current debug map object.
  bool SkipDebugMapObject;

  /// Optional set of object paths to filter on.
  const std::optional<StringSet<>> &ObjectFilter;

  /// Whether ObjectFilter is an allow list or a disallow list.
  enum ObjectFilterType ObjectFilterType;

  /// Holds function info while function scope processing.
  const char *CurrentFunctionName;
  uint64_t CurrentFunctionAddress;

  /// The address that an N_LIBADDR entry gives the next symbol in the library
  /// of the current N_LIB entry.
  std::optional<uint64_t> CurrentLibAddress;

  /// Maps the libraries described by N_LIB entries to the debug map objects
  /// of their dSYMs, or to null if no usable dSYM was found.
  StringMap<DebugMapObject *> LibDebugMapObjects;

  /// The source file of the current object file, from its N_SO entries.
  SmallString<128> CurrentSourceFile;

  /// The names that multiple symbols of the current library have.
  StringSet<> CurrentLibHomonyms;

  using NameToAddresses = StringMap<SmallVector<uint64_t, 1>>;
  /// For each source file of the current library, the addresses in the
  /// library of its symbols with a name in CurrentLibHomonyms. Computed
  /// lazily.
  std::optional<StringMap<NameToAddresses>> CurrentLibSourceAddresses;

  std::unique_ptr<DebugMap> parseOneBinary(const MachOObjectFile &MainBinary,
                                           StringRef BinaryPath);
  void handleStabDebugMap(
      const MachOObjectFile &MainBinary,
      std::function<void(uint32_t, uint8_t, uint8_t, uint16_t, uint64_t)> F);

  /// Open the object file at \p Path for the architecture of the main binary.
  Expected<const MachOObjectFile &>
  getObjectFile(StringRef Path, sys::TimePoint<std::chrono::seconds> Timestamp);
  void
  switchToNewDebugMapObject(StringRef Filename,
                            sys::TimePoint<std::chrono::seconds> Timestamp);
  void
  switchToNewLibDebugMapObject(StringRef Filename,
                               sys::TimePoint<std::chrono::seconds> Timestamp);
  enum class LibDWARF { Missing, Unusable, Loaded };
  /// Make the DWARF file \p DWARFName of the dSYM at \p DSYMPath the debug map
  /// object of the library \p Filename, if both it and its relocation map are
  /// usable.
  LibDWARF loadLibDebugMapObject(StringRef Filename,
                                 sys::TimePoint<std::chrono::seconds> Timestamp,
                                 StringRef DSYMPath, StringRef DWARFName);
  void resetParserState();
  uint64_t getMainBinarySymbolAddress(StringRef Name);
  std::vector<StringRef> getMainBinarySymbolNames(uint64_t Value);
  void loadMainBinarySymbols(const MachOObjectFile &MainBinary);
  void loadCurrentObjectFileSymbols(const object::MachOObjectFile &Obj);
  void loadCurrentLibSourceAddresses();
  /// Returns the address in the current library of the symbol named \p Name
  /// in the current source file. Warns if several symbols could be meant.
  std::optional<uint64_t> getCurrentLibAddressFromSource(StringRef Name);

  void handleStabOSOEntry(uint32_t StringIndex, uint8_t Type,
                          uint8_t SectionIndex, uint16_t Flags, uint64_t Value,
                          llvm::DenseSet<OSO> &OSOs,
                          llvm::SmallSet<OSO, 4> &Duplicates);
  void handleStabSymbolTableEntry(uint32_t StringIndex, uint8_t Type,
                                  uint8_t SectionIndex, uint16_t Flags,
                                  uint64_t Value,
                                  const llvm::SmallSet<OSO, 4> &Duplicates);

  template <typename STEType>
  void handleStabDebugMapEntry(
      const STEType &STE,
      std::function<void(uint32_t, uint8_t, uint8_t, uint16_t, uint64_t)> F) {
    F(STE.n_strx, STE.n_type, STE.n_sect, STE.n_desc, STE.n_value);
  }

  void addCommonSymbols();

  /// Check if a debug map object should be included based on the
  /// object filter.
  bool shouldIncludeObject(StringRef Path) const {
    if (!ObjectFilter.has_value())
      return true;
    bool InSet = ObjectFilter->contains(Path);
    return ObjectFilterType == Allow ? InSet : !InSet;
  }

  /// Dump the symbol table output header.
  void dumpSymTabHeader(raw_ostream &OS, StringRef Arch);

  /// Dump the contents of nlist entries.
  void dumpSymTabEntry(raw_ostream &OS, uint64_t Index, uint32_t StringIndex,
                       uint8_t Type, uint8_t SectionIndex, uint16_t Flags,
                       uint64_t Value);

  template <typename STEType>
  void dumpSymTabEntry(raw_ostream &OS, uint64_t Index, const STEType &STE) {
    dumpSymTabEntry(OS, Index, STE.n_strx, STE.n_type, STE.n_sect, STE.n_desc,
                    STE.n_value);
  }
  void dumpOneBinaryStab(const MachOObjectFile &MainBinary,
                         StringRef BinaryPath);

  void Warning(const Twine &Msg, StringRef File = StringRef()) {
    assert(Result &&
           "The debug map must be initialized before calling this function");
    BinHolder.diagnostics().warning(
        "(" + MachOUtils::getArchName(Result->getTriple().getArchName()) +
        ") " + File + " " + Msg);
  }
};

} // anonymous namespace

/// Reset the parser state corresponding to the current object
/// file. This is to be called after an object file is finished
/// processing.
void MachODebugMapParser::resetParserState() {
  CommonSymbols.clear();
  CurrentObjectAddresses.clear();
  CurrentObjectAliasMap.clear();
  SeenAliasValues.clear();
  CurrentDebugMapObject = nullptr;
  SkipDebugMapObject = false;
  CurrentLibAddress.reset();
  CurrentLibHomonyms.clear();
  CurrentLibSourceAddresses.reset();
}

/// Commons symbols won't show up in the symbol map but might need to be
/// relocated. We can add them to the symbol table ourselves by combining the
/// information in the object file (the symbol name) and the main binary (the
/// address).
void MachODebugMapParser::addCommonSymbols() {
  for (auto &CommonSymbol : CommonSymbols) {
    uint64_t CommonAddr = getMainBinarySymbolAddress(CommonSymbol);
    if (CommonAddr == 0) {
      // The main binary doesn't have an address for the given symbol.
      continue;
    }
    if (!CurrentDebugMapObject->addSymbol(CommonSymbol,
                                          std::nullopt /*ObjectAddress*/,
                                          CommonAddr, 0 /*size*/)) {
      // The symbol is already present.
      continue;
    }
  }
}

Expected<const MachOObjectFile &> MachODebugMapParser::getObjectFile(
    StringRef Path, sys::TimePoint<std::chrono::seconds> Timestamp) {
  auto ObjectEntry = BinHolder.getObjectEntry(Path, Timestamp);
  if (!ObjectEntry)
    return ObjectEntry.takeError();
  return ObjectEntry->getObjectAs<MachOObjectFile>(Result->getTriple());
}

/// Create a new DebugMapObject. This function resets the state of the
/// parser that was referring to the last object file and sets
/// everything up to add symbols to the new one.
void MachODebugMapParser::switchToNewDebugMapObject(
    StringRef Filename, sys::TimePoint<std::chrono::seconds> Timestamp) {
  addCommonSymbols();
  resetParserState();

  SmallString<80> Path(PathPrefix);
  sys::path::append(Path, Filename);

  if (!shouldIncludeObject(Path)) {
    SkipDebugMapObject = true;
    return;
  }

  auto Object = getObjectFile(Path, Timestamp);
  if (!Object) {
    Warning("unable to open object file: " + toString(Object.takeError()),
            Path.str());
    return;
  }

  CurrentDebugMapObject =
      &Result->addDebugMapObject(Path, Timestamp, MachO::N_OSO);

  loadCurrentObjectFileSymbols(*Object);
}

/// Returns whether every relocation of \p RM that dsymutil applies fits in the
/// section of \p Obj it applies to. A relocation map describing another DWARF
/// is only caught when one of its relocations does not.
static bool relocationsFitSections(const RelocationMap &RM,
                                   const object::MachOObjectFile &Obj) {
  uint64_t DebugInfoSize = 0;
  uint64_t DebugAddrSize = 0;
  for (const object::SectionRef &Section : Obj.sections()) {
    Expected<StringRef> Name = Section.getName();
    if (!Name) {
      consumeError(Name.takeError());
      continue;
    }
    if (*Name == "__debug_info")
      DebugInfoSize = Section.getSize();
    else if (*Name == "__debug_addr")
      DebugAddrSize = Section.getSize();
  }

  auto Fits = [](uint64_t SectionSize) {
    return [SectionSize](const ValidReloc &Reloc) {
      uint64_t Size = Reloc.Size;
      uint64_t Offset = Reloc.Offset;
      return !Reloc.hasSupportedSize() ||
             (Offset <= SectionSize && Size <= SectionSize - Offset);
    };
  };
  return all_of(RM.debugInfoRelocations(), Fits(DebugInfoSize)) &&
         all_of(RM.debugAddrRelocations(), Fits(DebugAddrSize));
}

/// Create a new DebugMapObject of type MachO::N_LIB.
/// This function resets the state of the parser that was
/// referring to the last object file and sets everything
/// up to add symbols to the new one.
void MachODebugMapParser::switchToNewLibDebugMapObject(
    StringRef Filename, sys::TimePoint<std::chrono::seconds> Timestamp) {
  // A merged library has an N_LIB entry ahead of each of its object files.
  if (CurrentDebugMapObject &&
      CurrentDebugMapObject->getType() == MachO::N_LIB &&
      CurrentDebugMapObject->getInstallName() == Filename)
    return;

  // Unless a dSYM of the library is found, the N_OSO entries which follow
  // describe the object files of the library, which are linked instead.
  addCommonSymbols();
  resetParserState();

  // A library is looked for once, and keeps its debug map object.
  auto [LibIt, IsNewLib] = LibDebugMapObjects.try_emplace(Filename, nullptr);
  if (!IsNewLib) {
    DebugMapObject *LibObject = LibIt->second;
    if (!LibObject)
      return;
    auto Object = getObjectFile(LibObject->getObjectFilename(), Timestamp);
    if (!Object) {
      Warning("unable to open object file: " + toString(Object.takeError()),
              LibObject->getObjectFilename());
      return;
    }
    CurrentDebugMapObject = LibObject;
    loadCurrentObjectFileSymbols(*Object);
    return;
  }

  if (DSYMSearchPaths.empty()) {
    Warning("no dSYM search path was specified", Filename);
    return;
  }

  StringRef LeafName = sys::path::filename(Filename);
  SmallString<128> VariantLeafName;
  SmallVector<std::string, 3> ProductNames;

  // For Framework.framework/Framework and -build-variant-suffix=_debug,
  // look in the following order:
  // 1) Framework.framework.dSYM/Contents/Resources/DWARF/Framework_debug
  // 2) Framework.framework.dSYM/Contents/Resources/DWARF/Framework
  //
  // For libName.dylib and -build-variant-suffix=_debug,
  // look in the following order:
  // 1) libName.dylib.dSYM/Contents/Resources/DWARF/libName_debug.dylib
  // 2) libName.dylib.dSYM/Contents/Resources/DWARF/libName.dylib
  //
  // For Bundle.app/Contents/MacOS/binary and -build-variant-suffix=_debug,
  // look in the following order, then as for any other binary:
  // 1) Bundle.app.dSYM/Contents/Resources/DWARF/binary_debug
  // 2) Bundle.app.dSYM/Contents/Resources/DWARF/binary
  //
  // For any other binary and -build-variant-suffix=_debug, look in the
  // following order, then as for the framework of the same name:
  // 1) binary.dSYM/Contents/Resources/DWARF/binary_debug
  // 2) binary.dSYM/Contents/Resources/DWARF/binary

  size_t libExt = LeafName.rfind(".dylib");
  if (libExt != StringRef::npos) {
    ProductNames.push_back(LeafName.str());
    if (!VariantSuffix.empty()) {
      VariantLeafName.append(LeafName.substr(0, libExt));
      VariantLeafName.append(VariantSuffix);
      VariantLeafName.append(".dylib");
    }
  } else {
    // The dSYM of a binary in a bundle is named after the bundle, which is the
    // innermost directory with an extension. Only that one is tried, as an
    // outer bundle can hold another binary with the same name.
    StringRef Parent = sys::path::parent_path(Filename);
    for (StringRef Dir :
         make_range(sys::path::rbegin(Parent), sys::path::rend(Parent))) {
      if (sys::path::has_extension(Dir)) {
        ProductNames.push_back(Dir.str());
        break;
      }
    }
    // A binary is the one of a framework if inside of it. Otherwise, its dSYM
    // is named after it, and lacking that, it is still taken for a framework.
    std::string Framework = (LeafName + ".framework").str();
    if (!is_contained(
            make_range(sys::path::begin(Filename), sys::path::end(Filename)),
            Framework))
      ProductNames.push_back(LeafName.str());
    if (!is_contained(ProductNames, Framework))
      ProductNames.push_back(std::move(Framework));
    if (!VariantSuffix.empty()) {
      VariantLeafName.append(LeafName);
      VariantLeafName.append(VariantSuffix);
    }
  }

  for (auto DSYMSearchPath : DSYMSearchPaths) {
    for (StringRef ProductName : ProductNames) {
      SmallString<256> DSYMPath(DSYMSearchPath);
      sys::path::append(DSYMPath, ProductName + ".dSYM");
      // The DWARF of the library describes other code than its variant, so it
      // only stands in for a variant the dSYM does not have.
      LibDWARF Found = LibDWARF::Missing;
      if (!VariantLeafName.empty())
        Found = loadLibDebugMapObject(Filename, Timestamp, DSYMPath,
                                      VariantLeafName);
      if (Found == LibDWARF::Missing)
        Found = loadLibDebugMapObject(Filename, Timestamp, DSYMPath, LeafName);
      if (Found == LibDWARF::Loaded) {
        LibIt->second = CurrentDebugMapObject;
        return;
      }
    }
  }

  Warning("no usable dSYM of the library was found in the dSYM search paths, "
          "linking its object files instead",
          Filename);
}

MachODebugMapParser::LibDWARF MachODebugMapParser::loadLibDebugMapObject(
    StringRef Filename, sys::TimePoint<std::chrono::seconds> Timestamp,
    StringRef DSYMPath, StringRef DWARFName) {
  SmallString<256> Path(DSYMPath);
  sys::path::append(Path, "Contents", "Resources", "DWARF", DWARFName);

  auto Object = getObjectFile(Path, Timestamp);
  if (!Object) {
    // Most of the places to look at are expected to be empty.
    std::string Msg;
    bool IsMissing = false;
    handleAllErrors(Object.takeError(), [&](const ErrorInfoBase &E) {
      IsMissing |=
          E.convertToErrorCode() == std::errc::no_such_file_or_directory;
      Msg = E.message();
    });
    if (IsMissing)
      return LibDWARF::Missing;
    Warning("unable to open object file: " + Msg, Path);
    return LibDWARF::Unusable;
  }

  // The relocation map describes the DWARF of the dSYM it is named after,
  // which is the variant's if there is one.
  SmallString<256> RMPath(DSYMPath);
  StringRef ArchName = Triple::getArchName(Result->getTriple().getArch(),
                                           Result->getTriple().getSubArch());
  sys::path::append(RMPath, "Contents", "Resources", "Relocations");
  sys::path::append(RMPath, ArchName, DWARFName + ".yml");
  auto RelocMapPtrOrErr =
      RelocationMap::parseYAMLRelocationMap(RMPath, PathPrefix);
  if (!RelocMapPtrOrErr) {
    Warning("cannot parse relocation map file: " +
                RelocMapPtrOrErr.getError().message(),
            RMPath);
    return LibDWARF::Unusable;
  }
  // Without relocations to apply, no debug info of the library could be
  // merged.
  RelocationMap &RM = **RelocMapPtrOrErr;
  auto IsApplied = std::mem_fn(&ValidReloc::hasSupportedSize);
  if (none_of(RM.debugInfoRelocations(), IsApplied) &&
      none_of(RM.debugAddrRelocations(), IsApplied)) {
    Warning("relocation map file has no usable relocation", RMPath);
    return LibDWARF::Unusable;
  }
  if (!relocationsFitSections(RM, *Object)) {
    Warning("relocation map file does not match the DWARF of the dSYM", RMPath);
    return LibDWARF::Unusable;
  }

  CurrentDebugMapObject =
      &Result->addDebugMapObject(Path, Timestamp, MachO::N_LIB);
  CurrentDebugMapObject->setInstallName(Filename);
  CurrentDebugMapObject->setRelocationMap(RM);

  loadCurrentObjectFileSymbols(*Object);
  return LibDWARF::Loaded;
}

static std::string getArchName(const object::MachOObjectFile &Obj) {
  Triple T = Obj.getArchTriple();
  return std::string(T.getArchName());
}

void MachODebugMapParser::handleStabDebugMap(
    const MachOObjectFile &MainBinary,
    std::function<void(uint32_t, uint8_t, uint8_t, uint16_t, uint64_t)> F) {
  for (const SymbolRef &Symbol : MainBinary.symbols()) {
    const DataRefImpl &DRI = Symbol.getRawDataRefImpl();
    if (MainBinary.is64Bit())
      handleStabDebugMapEntry(MainBinary.getSymbol64TableEntry(DRI), F);
    else
      handleStabDebugMapEntry(MainBinary.getSymbolTableEntry(DRI), F);
  }
}

std::unique_ptr<DebugMap>
MachODebugMapParser::parseOneBinary(const MachOObjectFile &MainBinary,
                                    StringRef BinaryPath) {
  Result = std::make_unique<DebugMap>(MainBinary.getArchTriple(), BinaryPath,
                                      MainBinary.getUuid());
  LibDebugMapObjects.clear();
  loadMainBinarySymbols(MainBinary);
  MainBinaryStrings = MainBinary.getStringTableData();

  // Static archives can contain multiple object files with identical names, in
  // which case the timestamp is used to disambiguate. However, if both are
  // identical, there's no way to tell them apart. Detect this and skip
  // duplicate debug map objects.
  llvm::DenseSet<OSO> OSOs;
  llvm::SmallSet<OSO, 4> Duplicates;

  // Iterate over all the STABS to find duplicate OSO entries.
  handleStabDebugMap(MainBinary,
                     [&](uint32_t StringIndex, uint8_t Type,
                         uint8_t SectionIndex, uint16_t Flags, uint64_t Value) {
                       handleStabOSOEntry(StringIndex, Type, SectionIndex,
                                          Flags, Value, OSOs, Duplicates);
                     });

  // Print an informative warning with the duplicate object file name and time
  // stamp.
  for (const auto &OSO : Duplicates) {
    std::string Buffer;
    llvm::raw_string_ostream OS(Buffer);
    OS << sys::TimePoint<std::chrono::seconds>(sys::toTimePoint(OSO.second));
    Warning("skipping debug map object with duplicate name and timestamp: " +
            Buffer + Twine(" ") + Twine(OSO.first));
  }

  // Build the debug map by iterating over the STABS again but ignore the
  // duplicate debug objects.
  handleStabDebugMap(MainBinary, [&](uint32_t StringIndex, uint8_t Type,
                                     uint8_t SectionIndex, uint16_t Flags,
                                     uint64_t Value) {
    handleStabSymbolTableEntry(StringIndex, Type, SectionIndex, Flags, Value,
                               Duplicates);
  });

  resetParserState();
  return std::move(Result);
}

// Table that maps Darwin's Mach-O stab constants to strings to allow printing.
// llvm-nm has very similar code, the strings used here are however slightly
// different and part of the interface of dsymutil (some project's build-systems
// parse the ouptut of dsymutil -s), thus they shouldn't be changed.
struct DarwinStabName {
  uint8_t NType;
  const char *Name;
};

const struct DarwinStabName DarwinStabNames[] = {
    {MachO::N_GSYM, "N_GSYM"},       {MachO::N_FNAME, "N_FNAME"},
    {MachO::N_FUN, "N_FUN"},         {MachO::N_STSYM, "N_STSYM"},
    {MachO::N_LCSYM, "N_LCSYM"},     {MachO::N_BNSYM, "N_BNSYM"},
    {MachO::N_PC, "N_PC"},           {MachO::N_AST, "N_AST"},
    {MachO::N_OPT, "N_OPT"},         {MachO::N_RSYM, "N_RSYM"},
    {MachO::N_SLINE, "N_SLINE"},     {MachO::N_ENSYM, "N_ENSYM"},
    {MachO::N_SSYM, "N_SSYM"},       {MachO::N_SO, "N_SO"},
    {MachO::N_OSO, "N_OSO"},         {MachO::N_LIB, "N_LIB"},
    {MachO::N_LIBADDR, "N_LIBADDR"}, {MachO::N_LSYM, "N_LSYM"},
    {MachO::N_BINCL, "N_BINCL"},     {MachO::N_SOL, "N_SOL"},
    {MachO::N_PARAMS, "N_PARAM"},    {MachO::N_VERSION, "N_VERS"},
    {MachO::N_OLEVEL, "N_OLEV"},     {MachO::N_PSYM, "N_PSYM"},
    {MachO::N_EINCL, "N_EINCL"},     {MachO::N_ENTRY, "N_ENTRY"},
    {MachO::N_LBRAC, "N_LBRAC"},     {MachO::N_EXCL, "N_EXCL"},
    {MachO::N_RBRAC, "N_RBRAC"},     {MachO::N_BCOMM, "N_BCOMM"},
    {MachO::N_ECOMM, "N_ECOMM"},     {MachO::N_ECOML, "N_ECOML"},
    {MachO::N_LENG, "N_LENG"},       {0, nullptr}};

static const char *getDarwinStabString(uint8_t NType) {
  for (unsigned i = 0; DarwinStabNames[i].Name; i++) {
    if (DarwinStabNames[i].NType == NType)
      return DarwinStabNames[i].Name;
  }
  return nullptr;
}

void MachODebugMapParser::dumpSymTabHeader(raw_ostream &OS, StringRef Arch) {
  OS << "-----------------------------------"
        "-----------------------------------\n";
  OS << "Symbol table for: '" << BinaryPath << "' (" << Arch.data() << ")\n";
  OS << "-----------------------------------"
        "-----------------------------------\n";
  OS << "Index    n_strx   n_type             n_sect n_desc n_value\n";
  OS << "======== -------- ------------------ ------ ------ ----------------\n";
}

void MachODebugMapParser::dumpSymTabEntry(raw_ostream &OS, uint64_t Index,
                                          uint32_t StringIndex, uint8_t Type,
                                          uint8_t SectionIndex, uint16_t Flags,
                                          uint64_t Value) {
  // Index
  OS << '[' << format_decimal(Index, 6)
     << "] "
     // n_strx
     << format_hex_no_prefix(StringIndex, 8)
     << ' '
     // n_type...
     << format_hex_no_prefix(Type, 2) << " (";

  if (Type & MachO::N_STAB)
    OS << left_justify(getDarwinStabString(Type), 13);
  else {
    if (Type & MachO::N_PEXT)
      OS << "PEXT ";
    else
      OS << "     ";
    switch (Type & MachO::N_TYPE) {
    case MachO::N_UNDF: // 0x0 undefined, n_sect == NO_SECT
      OS << "UNDF";
      break;
    case MachO::N_ABS: // 0x2 absolute, n_sect == NO_SECT
      OS << "ABS ";
      break;
    case MachO::N_SECT: // 0xe defined in section number n_sect
      OS << "SECT";
      break;
    case MachO::N_PBUD: // 0xc prebound undefined (defined in a dylib)
      OS << "PBUD";
      break;
    case MachO::N_INDR: // 0xa indirect
      OS << "INDR";
      break;
    default:
      OS << format_hex_no_prefix(Type, 2) << "    ";
      break;
    }
    if (Type & MachO::N_EXT)
      OS << " EXT";
    else
      OS << "    ";
  }

  OS << ") "
     // n_sect
     << format_hex_no_prefix(SectionIndex, 2)
     << "     "
     // n_desc
     << format_hex_no_prefix(Flags, 4)
     << "   "
     // n_value
     << format_hex_no_prefix(Value, 16);

  const char *Name = &MainBinaryStrings.data()[StringIndex];
  if (Name && Name[0])
    OS << " '" << Name << "'";

  OS << "\n";
}

void MachODebugMapParser::dumpOneBinaryStab(const MachOObjectFile &MainBinary,
                                            StringRef BinaryPath) {
  loadMainBinarySymbols(MainBinary);
  MainBinaryStrings = MainBinary.getStringTableData();
  raw_ostream &OS(llvm::outs());

  dumpSymTabHeader(OS, getArchName(MainBinary));
  uint64_t Idx = 0;
  for (const SymbolRef &Symbol : MainBinary.symbols()) {
    const DataRefImpl &DRI = Symbol.getRawDataRefImpl();
    if (MainBinary.is64Bit())
      dumpSymTabEntry(OS, Idx, MainBinary.getSymbol64TableEntry(DRI));
    else
      dumpSymTabEntry(OS, Idx, MainBinary.getSymbolTableEntry(DRI));
    Idx++;
  }

  OS << "\n\n";
  resetParserState();
}

static bool shouldLinkArch(SmallVectorImpl<StringRef> &Archs, StringRef Arch) {
  if (Archs.empty() || is_contained(Archs, "all") || is_contained(Archs, "*"))
    return true;

  if (Arch.starts_with("arm") && Arch != "arm64" && is_contained(Archs, "arm"))
    return true;

  SmallString<16> ArchName = Arch;
  if (Arch.starts_with("thumb"))
    ArchName = ("arm" + Arch.substr(5)).str();

  return is_contained(Archs, ArchName);
}

bool MachODebugMapParser::dumpStab() {
  auto ObjectEntry = BinHolder.getObjectEntry(BinaryPath);
  if (!ObjectEntry) {
    auto Err = ObjectEntry.takeError();
    return BinHolder.diagnostics().error("cannot load '" + BinaryPath +
                                         "': " + toString(std::move(Err)));
  }

  auto Objects = ObjectEntry->getObjectsAs<MachOObjectFile>();
  if (!Objects) {
    auto Err = Objects.takeError();
    return BinHolder.diagnostics().error(
        "cannot get '" + BinaryPath +
        "' as MachO file: " + toString(std::move(Err)));
  }

  for (const auto *Object : *Objects)
    if (shouldLinkArch(Archs, Object->getArchTriple().getArchName()))
      dumpOneBinaryStab(*Object, BinaryPath);

  return true;
}

/// This main parsing routine tries to open the main binary and if
/// successful iterates over the STAB entries. The real parsing is
/// done in handleStabSymbolTableEntry.
ErrorOr<std::vector<std::unique_ptr<DebugMap>>> MachODebugMapParser::parse() {
  auto ObjectEntry = BinHolder.getObjectEntry(BinaryPath);
  if (!ObjectEntry) {
    return errorToErrorCode(ObjectEntry.takeError());
  }

  auto Objects = ObjectEntry->getObjectsAs<MachOObjectFile>();
  if (!Objects) {
    return errorToErrorCode(Objects.takeError());
  }

  std::vector<std::unique_ptr<DebugMap>> Results;
  for (const auto *Object : *Objects)
    if (shouldLinkArch(Archs, Object->getArchTriple().getArchName()))
      Results.push_back(parseOneBinary(*Object, BinaryPath));

  return std::move(Results);
}

void MachODebugMapParser::handleStabOSOEntry(
    uint32_t StringIndex, uint8_t Type, uint8_t SectionIndex, uint16_t Flags,
    uint64_t Value, llvm::DenseSet<OSO> &OSOs,
    llvm::SmallSet<OSO, 4> &Duplicates) {
  if (Type != MachO::N_OSO)
    return;

  OSO O(&MainBinaryStrings.data()[StringIndex], Value);
  if (!OSOs.insert(O).second)
    Duplicates.insert(O);
}

/// Interpret the STAB entries to fill the DebugMap.
void MachODebugMapParser::handleStabSymbolTableEntry(
    uint32_t StringIndex, uint8_t Type, uint8_t SectionIndex, uint16_t Flags,
    uint64_t Value, const llvm::SmallSet<OSO, 4> &Duplicates) {
  if (!(Type & MachO::N_STAB))
    return;

  const char *Name = &MainBinaryStrings.data()[StringIndex];

  // The N_SO entries ahead of an object file hold the directory and the name
  // of its source file. An empty one ends the object file.
  if (Type == MachO::N_SO) {
    if (Name[0] == '\0')
      CurrentSourceFile.clear();
    else
      sys::path::append(CurrentSourceFile, sys::path::Style::posix, Name);
    return;
  }

  // An N_LIB entry represents the start of a new library file description.
  if (Type == MachO::N_LIB) {
    switchToNewLibDebugMapObject(Name, sys::toTimePoint(Value));
    return;
  }

  // An N_OSO entry represents the start of a new object file description.
  // If an N_LIB entry was present, this is parsed only if the library
  // dSYM file could not be found.
  if (Type == MachO::N_OSO) {
    if (!CurrentDebugMapObject ||
        CurrentDebugMapObject->getType() != MachO::N_LIB) {
      if (Duplicates.count(OSO(Name, Value))) {
        SkipDebugMapObject = true;
        return;
      }
      switchToNewDebugMapObject(Name, sys::toTimePoint(Value));
    }
    return;
  }

  if (SkipDebugMapObject)
    return;

  if (Type == MachO::N_AST) {
    SmallString<80> Path(PathPrefix);
    sys::path::append(Path, Name);
    Result->addDebugMapObject(Path, sys::toTimePoint(Value), Type);
    return;
  }

  // If the last N_OSO object file wasn't found, CurrentDebugMapObject will be
  // null. Do not update anything until we find the next valid N_OSO entry.
  if (!CurrentDebugMapObject)
    return;

  uint32_t Size = 0;
  switch (Type) {
  case MachO::N_LIBADDR:
    CurrentLibAddress = Value;
    return;
  case MachO::N_GSYM:
    // This is a global variable. We need to query the main binary
    // symbol table to find its address as it might not be in the
    // debug map (for common symbols).
    Value = getMainBinarySymbolAddress(Name);
    break;
  case MachO::N_FUN:
    // Functions are scopes in STABS. They have an end marker that
    // contains the function size.
    if (Name[0] == '\0') {
      Size = Value;
      Value = CurrentFunctionAddress;
      Name = CurrentFunctionName;
      break;
    } else {
      CurrentFunctionName = Name;
      CurrentFunctionAddress = Value;
      return;
    }
  case MachO::N_STSYM:
    break;
  default:
    return;
  }

  const std::optional<uint64_t> *ObjectAddress = nullptr;

  // Several symbols of a library may share a name, so the linker gives the
  // address of this one. It is no address in the object files of the library,
  // which are linked when its dSYM is not found.
  std::optional<uint64_t> LibAddress =
      std::exchange(CurrentLibAddress, std::nullopt);

  bool IsLib = CurrentDebugMapObject->getType() == MachO::N_LIB;
  if (LibAddress && IsLib) {
    ObjectAddress = &LibAddress;
  } else if (IsLib && Type != MachO::N_GSYM &&
             CurrentLibHomonyms.contains(Name)) {
    // Without an N_LIBADDR entry, the source file tells apart symbols of the
    // library with the same name. An N_GSYM entry needs none, as its name
    // refers to the symbol with external linkage.
    LibAddress = getCurrentLibAddressFromSource(Name);
    if (!LibAddress)
      return;
    ObjectAddress = &LibAddress;
  } else if (auto ObjectSymIt = CurrentObjectAddresses.find(Name);
             ObjectSymIt != CurrentObjectAddresses.end()) {
    ObjectAddress = &ObjectSymIt->getValue();
  } else if (Type != MachO::N_STSYM) {
    // If the name of a (non-static) symbol is not in the current object, we
    // check all its aliases from the main binary.
    if (SeenAliasValues.count(Value) == 0) {
      auto Aliases = getMainBinarySymbolNames(Value);
      for (const auto &Alias : Aliases) {
        auto It = CurrentObjectAddresses.find(Alias);
        if (It != CurrentObjectAddresses.end()) {
          auto AliasValue = It->getValue();
          for (const auto &Alias : Aliases)
            CurrentObjectAliasMap[Alias] = AliasValue;
          break;
        }
      }
      SeenAliasValues.insert(Value);
    }

    auto AliasIt = CurrentObjectAliasMap.find(Name);
    if (AliasIt != CurrentObjectAliasMap.end())
      ObjectAddress = &AliasIt->getValue();
  }

  // ThinLTO adds a unique suffix to exported private symbols.
  if (!ObjectAddress) {
    for (auto Iter = CurrentObjectAddresses.begin();
         Iter != CurrentObjectAddresses.end(); ++Iter) {
      llvm::StringRef SymbolName = Iter->getKey();
      auto Pos = SymbolName.rfind(".llvm.");
      if (Pos != llvm::StringRef::npos && SymbolName.substr(0, Pos) == Name) {
        ObjectAddress = &Iter->getValue();
        break;
      }
    }
  }

  if (!ObjectAddress) {
    Warning("could not find symbol '" + Twine(Name) + "' in object file '" +
            CurrentDebugMapObject->getObjectFilename() + "'");
    return;
  }

  if (!CurrentDebugMapObject->addSymbol(Name, *ObjectAddress, Value, Size)) {
    Warning(Twine("failed to insert symbol '") + Name + "' in the debug map.");
    return;
  }
}

/// Load the current object file symbols into CurrentObjectAddresses.
void MachODebugMapParser::loadCurrentObjectFileSymbols(
    const object::MachOObjectFile &Obj) {
  CurrentObjectAddresses.clear();
  CurrentLibHomonyms.clear();
  CurrentLibSourceAddresses.reset();
  bool IsLib = CurrentDebugMapObject->getType() == MachO::N_LIB;

  for (auto Sym : Obj.symbols()) {
    uint64_t Addr = cantFail(Sym.getValue());
    Expected<StringRef> Name = Sym.getName();
    if (!Name) {
      auto Err = Name.takeError();
      Warning("failed to get symbol name: " + toString(std::move(Err)),
              Obj.getFileName());
      continue;
    }
    // The value of some categories of symbols isn't meaningful. For
    // example common symbols store their size in the value field, not
    // their address. Absolute symbols have a fixed address that can
    // conflict with standard symbols. These symbols (especially the
    // common ones), might still be referenced by relocations. These
    // relocations will use the symbol itself, and won't need an
    // object file address. The object file address field is optional
    // in the DebugMap, leave it unassigned for these symbols.
    uint32_t Flags = cantFail(Sym.getFlags());
    if (Flags & SymbolRef::SF_Absolute) {
      CurrentObjectAddresses[*Name] = std::nullopt;
    } else if (Flags & SymbolRef::SF_Common) {
      CurrentObjectAddresses[*Name] = std::nullopt;
      CommonSymbols.push_back(std::string(*Name));
    } else if (!IsLib) {
      CurrentObjectAddresses[*Name] = Addr;
    } else {
      auto [It, IsNewName] = CurrentObjectAddresses.try_emplace(*Name, Addr);
      if (IsNewName)
        continue;
      // Multiple symbols of a library can have the same name. The name alone
      // refers to the one with external linkage.
      if (It->second != Addr)
        CurrentLibHomonyms.insert(*Name);
      if (Flags & (SymbolRef::SF_Global | SymbolRef::SF_Hidden))
        It->second = Addr;
    }
  }
}

/// Fill CurrentLibSourceAddresses. The relocation map of the library names the
/// symbol of each address in its DWARF, and the compile unit holding that
/// address gives the source file.
void MachODebugMapParser::loadCurrentLibSourceAddresses() {
  CurrentLibSourceAddresses.emplace();
  auto Object = getObjectFile(CurrentDebugMapObject->getObjectFilename(),
                              CurrentDebugMapObject->getTimestamp());
  if (!Object) {
    consumeError(Object.takeError());
    return;
  }
  std::unique_ptr<DWARFContext> DICtx = DWARFContext::create(*Object);

  DenseMap<DWARFUnit *, NameToAddresses *> UnitAddresses;
  std::vector<std::pair<uint64_t, DWARFUnit *>> AddrBases;
  for (const std::unique_ptr<DWARFUnit> &Unit : DICtx->compile_units()) {
    DWARFDie UnitDie = Unit->getUnitDIE();
    StringRef UnitName = UnitDie.getShortName();
    if (UnitName.empty())
      continue;
    // The linker makes the N_SO entries out of these two attributes.
    SmallString<128> Source;
    if (!sys::path::is_absolute(UnitName, sys::path::Style::posix))
      Source = Unit->getCompilationDir();
    sys::path::append(Source, sys::path::Style::posix, UnitName);
    sys::path::remove_dots(Source, /*remove_dot_dot=*/true,
                           sys::path::Style::posix);
    UnitAddresses[Unit.get()] = &(*CurrentLibSourceAddresses)[Source];
    if (std::optional<uint64_t> Base =
            dwarf::toSectionOffset(UnitDie.find(dwarf::DW_AT_addr_base)))
      AddrBases.emplace_back(*Base, Unit.get());
  }
  llvm::sort(AddrBases, llvm::less_first());

  auto AddReloc = [&](DWARFUnit *Unit, const ValidReloc &Reloc) {
    NameToAddresses *Addresses = UnitAddresses.lookup(Unit);
    if (!Addresses || !CurrentLibHomonyms.contains(Reloc.SymbolName))
      return;
    SmallVector<uint64_t, 1> &Known = (*Addresses)[Reloc.SymbolName];
    if (!is_contained(Known, Reloc.SymbolMapping.BinaryAddress))
      Known.push_back(Reloc.SymbolMapping.BinaryAddress);
  };

  const RelocationMap &RM = *CurrentDebugMapObject->getRelocationMap();
  for (const ValidReloc &Reloc : RM.debugInfoRelocations())
    AddReloc(DICtx->getCompileUnitForOffset(Reloc.Offset), Reloc);

  // An address of .debug_addr belongs to the unit with the closest
  // DW_AT_addr_base below it.
  for (const ValidReloc &Reloc : RM.debugAddrRelocations()) {
    auto It = llvm::upper_bound(
        AddrBases, Reloc.Offset,
        [](uint64_t Offset, const auto &Base) { return Offset < Base.first; });
    if (It != AddrBases.begin())
      AddReloc(std::prev(It)->second, Reloc);
  }
}

std::optional<uint64_t>
MachODebugMapParser::getCurrentLibAddressFromSource(StringRef Name) {
  if (!CurrentLibSourceAddresses)
    loadCurrentLibSourceAddresses();
  SmallString<128> Source = CurrentSourceFile;
  sys::path::remove_dots(Source, /*remove_dot_dot=*/true,
                         sys::path::Style::posix);
  auto SourceIt = CurrentLibSourceAddresses->find(Source);
  if (SourceIt != CurrentLibSourceAddresses->end()) {
    auto It = SourceIt->second.find(Name);
    // No address in the DWARF of the source file is in this symbol, so it has
    // no debug info to lose.
    if (It == SourceIt->second.end())
      return std::nullopt;
    if (It->second.size() == 1)
      return It->second.front();
  }
  Warning("could not tell apart symbols named '" + Twine(Name) + "' in '" +
          CurrentDebugMapObject->getObjectFilename() + "'");
  return std::nullopt;
}

/// Lookup a symbol address in the main binary symbol table. The
/// parser only needs to query common symbols, thus not every symbol's
/// address is available through this function.
uint64_t MachODebugMapParser::getMainBinarySymbolAddress(StringRef Name) {
  auto Sym = MainBinarySymbolAddresses.find(Name);
  if (Sym == MainBinarySymbolAddresses.end())
    return 0;
  return Sym->second;
}

/// Get all symbol names in the main binary for the given value.
std::vector<StringRef>
MachODebugMapParser::getMainBinarySymbolNames(uint64_t Value) {
  std::vector<StringRef> Names;
  for (auto It = llvm::lower_bound(MainBinarySymbolNames, Value,
                                   [](const auto &Entry, uint64_t Address) {
                                     return Entry.first < Address;
                                   });
       It != MainBinarySymbolNames.end() && It->first == Value; ++It)
    Names.push_back(It->second);
  return Names;
}

/// Load the interesting main binary symbols' addresses into
/// MainBinarySymbolAddresses and index their names by address.
void MachODebugMapParser::loadMainBinarySymbols(
    const MachOObjectFile &MainBinary) {
  section_iterator Section = MainBinary.section_end();
  MainBinarySymbolAddresses.clear();
  for (const auto &Sym : MainBinary.symbols()) {
    Expected<SymbolRef::Type> TypeOrErr = Sym.getType();
    if (!TypeOrErr) {
      auto Err = TypeOrErr.takeError();
      Warning("failed to get symbol type: " + toString(std::move(Err)),
              MainBinary.getFileName());
      continue;
    }
    SymbolRef::Type Type = *TypeOrErr;
    // Skip undefined and STAB entries.
    if ((Type == SymbolRef::ST_Debug) || (Type == SymbolRef::ST_Unknown))
      continue;
    // In theory, the only symbols of interest are the global variables. These
    // are the only ones that need to be queried because the address of common
    // data won't be described in the debug map. All other addresses should be
    // fetched for the debug map. In reality, by playing with 'ld -r' and
    // export lists, you can get symbols described as N_GSYM in the debug map,
    // but associated with a local symbol. Gather all the symbols, but prefer
    // the global ones.
    uint8_t SymType =
        MainBinary.getSymbolTableEntry(Sym.getRawDataRefImpl()).n_type;
    bool Extern = SymType & (MachO::N_EXT | MachO::N_PEXT);
    Expected<section_iterator> SectionOrErr = Sym.getSection();
    if (!SectionOrErr) {
      auto Err = TypeOrErr.takeError();
      Warning("failed to get symbol section: " + toString(std::move(Err)),
              MainBinary.getFileName());
      continue;
    }
    Section = *SectionOrErr;
    if ((Section == MainBinary.section_end() || Section->isText()) && !Extern)
      continue;
    uint64_t Addr = cantFail(Sym.getValue());
    Expected<StringRef> NameOrErr = Sym.getName();
    if (!NameOrErr) {
      auto Err = NameOrErr.takeError();
      Warning("failed to get symbol name: " + toString(std::move(Err)),
              MainBinary.getFileName());
      continue;
    }
    StringRef Name = *NameOrErr;
    if (Name.size() == 0 || Name[0] == '\0')
      continue;
    // Override only if the new key is global.
    if (Extern)
      MainBinarySymbolAddresses[Name] = Addr;
    else
      MainBinarySymbolAddresses.try_emplace(Name, Addr);
  }

  // Symbols with the same address keep their order in
  // MainBinarySymbolAddresses.
  MainBinarySymbolNames.clear();
  MainBinarySymbolNames.reserve(MainBinarySymbolAddresses.size());
  for (const auto &Entry : MainBinarySymbolAddresses)
    MainBinarySymbolNames.emplace_back(Entry.second, Entry.first());
  llvm::stable_sort(MainBinarySymbolNames, llvm::less_first());
}

namespace llvm {
namespace dsymutil {
llvm::ErrorOr<std::vector<std::unique_ptr<DebugMap>>>
parseDebugMap(BinaryHolder &BinHolder, StringRef InputFile,
              ArrayRef<std::string> Archs,
              ArrayRef<std::string> DSYMSearchPaths, StringRef PrependPath,
              StringRef VariantSuffix, bool Verbose, bool InputIsYAML,
              const std::optional<StringSet<>> &ObjectFilter,
              enum ObjectFilterType ObjectFilterType) {
  if (InputIsYAML)
    return DebugMap::parseYAMLDebugMap(BinHolder, InputFile, PrependPath,
                                       Verbose);

  MachODebugMapParser Parser(BinHolder, InputFile, Archs, DSYMSearchPaths,
                             PrependPath, VariantSuffix, Verbose, ObjectFilter,
                             ObjectFilterType);

  return Parser.parse();
}

bool dumpStab(BinaryHolder &BinHolder, StringRef InputFile,
              ArrayRef<std::string> Archs,
              ArrayRef<std::string> DSYMSearchPaths, StringRef PrependPath,
              StringRef VariantSuffix) {
  MachODebugMapParser Parser(BinHolder, InputFile, Archs, DSYMSearchPaths,
                             PrependPath, VariantSuffix, false);
  return Parser.dumpStab();
}
} // namespace dsymutil
} // namespace llvm
