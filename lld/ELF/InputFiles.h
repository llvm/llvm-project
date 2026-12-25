//===- InputFiles.h ---------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLD_ELF_INPUT_FILES_H
#define LLD_ELF_INPUT_FILES_H

#include "Config.h"
#include "Symbols.h"
#include "lld/Common/ErrorHandler.h"
#include "lld/Common/LLVM.h"
#include "lld/Common/Reproduce.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/TinyPtrVector.h"
#include "llvm/BinaryFormat/Magic.h"
#include "llvm/Object/ELF.h"
#include "llvm/Support/MemoryBufferRef.h"
#include "llvm/Support/Threading.h"
#include <atomic>

namespace llvm {
struct DILineInfo;
class TarWriter;
namespace lto {
class InputFile;
}
} // namespace llvm

namespace lld {
class DWARFCache;

namespace elf {
class InputSection;
struct RelaxAux;
class Symbol;

// Returns "<internal>", "foo.a(bar.o)" or "baz.o".
std::string toStr(Ctx &, const InputFile *f);
const ELFSyncStream &operator<<(const ELFSyncStream &, const InputFile *);

// Opens a given file.
std::optional<MemoryBufferRef> readFile(Ctx &, StringRef path);

// Add symbols in File to the symbol table.
void parseFile(Ctx &, InputFile *file);
void parseFiles(Ctx &, const SmallVector<std::unique_ptr<InputFile>, 0> &);

// The root class of input files.
class InputFile {
public:
  Ctx &ctx;

protected:
  std::unique_ptr<Symbol *[]> symbols;
  size_t numSymbols = 0;
  SmallVector<InputSection *, 0> sections;

public:
  enum Kind : uint8_t {
    ObjKind,
    SharedKind,
    BitcodeKind,
    BinaryKind,
    InternalKind,
  };

  InputFile(Ctx &, Kind k, MemoryBufferRef m);
  virtual ~InputFile();
  Kind kind() const { return fileKind; }

  bool isElf() const {
    Kind k = kind();
    return k == ObjKind || k == SharedKind;
  }
  bool isInternal() const { return kind() == InternalKind; }

  StringRef getName() const { return mb.getBufferIdentifier(); }
  MemoryBufferRef mb;

  // Returns sections. It is a runtime error to call this function
  // on files that don't have the notion of sections.
  ArrayRef<InputSection *> getSections() const {
    assert(fileKind == ObjKind || fileKind == BinaryKind);
    return sections;
  }

  // Returns object file symbols. It is a runtime error to call this
  // function on files of other types.
  ArrayRef<Symbol *> getSymbols() const {
    assert(fileKind == BinaryKind || fileKind == ObjKind ||
           fileKind == BitcodeKind);
    return {symbols.get(), numSymbols};
  }

  MutableArrayRef<Symbol *> getMutableSymbols() {
    assert(fileKind == BinaryKind || fileKind == ObjKind ||
           fileKind == BitcodeKind);
    return {symbols.get(), numSymbols};
  }

  Symbol &getSymbol(uint32_t symbolIndex) const {
    assert(fileKind == ObjKind);
    if (symbolIndex >= numSymbols)
      Fatal(ctx) << this << ": invalid symbol index";
    return *this->symbols[symbolIndex];
  }

  template <typename RelT> Symbol &getRelocTargetSym(const RelT &rel) const {
    uint32_t symIndex = rel.getSymbol(ctx.arg.isMips64EL);
    return getSymbol(symIndex);
  }

  // Get filename to use for linker script processing.
  StringRef getNameForScript() const;

  // .got2 in the current file. This is used by PPC32 -fPIC/-fPIE to compute
  // offsets in PLT call stubs.
  InputSection *ppc32Got2 = nullptr;

  // Index of MIPS GOT built for this file.
  uint32_t mipsGotIndex = -1;

  // groupId is used for --warn-backrefs which is an optional error
  // checking feature. All files within the same --{start,end}-group or
  // --{start,end}-lib get the same group ID. Otherwise, each file gets a new
  // group ID. For more info, see checkDependency() in SymbolTable.cpp.
  uint32_t groupId = 0;

  // If this is an architecture-specific file, the following members
  // have ELF type (i.e. ELF{32,64}{LE,BE}) and target machine type.
  uint16_t emachine = llvm::ELF::EM_NONE;
  const Kind fileKind;
  ELFKind ekind = ELFNoneKind;
  uint8_t osabi = 0;
  uint8_t abiVersion = 0;
  uint32_t eflags = 0;

  // True if this is a relocatable object file/bitcode file in an ar archive
  // or between --start-lib and --end-lib.
  bool lazy = false;

  // True if this is an argument for --just-symbols. Usually false.
  bool justSymbols = false;

  // On PPC64 we need to keep track of which files contain small code model
  // relocations that access the .toc section. To minimize the chance of a
  // relocation overflow, files that do contain said relocations should have
  // their .toc sections sorted closer to the .got section than files that do
  // not contain any small code model relocations. Thats because the toc-pointer
  // is defined to point at .got + 0x8000 and the instructions used with small
  // code model relocations support immediates in the range [-0x8000, 0x7FFC],
  // making the addressable range relative to the toc pointer
  // [.got, .got + 0xFFFC].
  bool ppc64SmallCodeModelTocRelocs = false;

public:
  // If not empty, this stores the name of the archive containing this file.
  // We use this string for creating error messages.
  SmallString<0> archiveName;
  // Cache for toStr(Ctx &, const InputFile *). Only toStr should use this
  // member.
  mutable SmallString<0> toStringCache;

private:
  // Cache for getNameForScript().
  mutable SmallString<0> nameForScriptCache;
};

class ELFFileBase : public InputFile {
public:
  ELFFileBase(Ctx &ctx, Kind k, ELFKind ekind, MemoryBufferRef m);
  ~ELFFileBase();
  static bool classof(const InputFile *f) { return f->isElf(); }

  void init();
  template <typename ELFT> llvm::object::ELFFile<ELFT> getObj() const {
    return check(llvm::object::ELFFile<ELFT>::create(mb.getBuffer()));
  }

  StringRef getStringTable() const { return stringTable; }

  ArrayRef<Symbol *> getLocalSymbols() {
    if (numSymbols == 0)
      return {};
    return llvm::ArrayRef(symbols.get() + 1, firstGlobal - 1);
  }
  ArrayRef<Symbol *> getGlobalSymbols() {
    return llvm::ArrayRef(symbols.get() + firstGlobal,
                          numSymbols - firstGlobal);
  }
  MutableArrayRef<Symbol *> getMutableGlobalSymbols() {
    return llvm::MutableArrayRef(symbols.get() + firstGlobal,
                                     numSymbols - firstGlobal);
  }

  // Section headers and symbols in the ELF64LE layout. For a file of another
  // kind, they are copies converted when the file is loaded.
  ArrayRef<llvm::object::ELF64LE::Shdr> getELFShdrs() const {
    return {elfShdrs, numELFShdrs};
  }
  ArrayRef<llvm::object::ELF64LE::Sym> getELFSyms() const {
    return {elfSyms, numSymbols};
  }
  ArrayRef<llvm::object::ELF64LE::Sym> getGlobalELFSyms() const {
    return getELFSyms().slice(firstGlobal);
  }

  // The section headers in the file's own layout, for
  // llvm::object::ELFFile<ELFT> calls, which validate in that layout.
  template <typename ELFT> ArrayRef<typename ELFT::Shdr> getRawShdrs() const {
    return {reinterpret_cast<const typename ELFT::Shdr *>(rawShdrs),
            numELFShdrs};
  }
  template <typename ELFT>
  const typename ELFT::Shdr &
  getRawShdr(const llvm::object::ELF64LE::Shdr &sec) const {
    return getRawShdrs<ELFT>()[&sec - elfShdrs];
  }

  // Wrappers of llvm::object::ELFFile functions. `sec` is an element of
  // getELFShdrs().
  Expected<StringRef> getSectionStringTable() const;
  Expected<StringRef> getSectionName(const llvm::object::ELF64LE::Shdr &sec,
                                     StringRef shstrtab) const;
  Expected<ArrayRef<uint8_t>>
  getSectionContents(const llvm::object::ELF64LE::Shdr &sec) const;
  // The contents of an SHT_GROUP or SHT_SYMTAB_SHNDX section.
  Expected<ArrayRef<llvm::object::ELF64LE::Word>>
  getSectionWords(const llvm::object::ELF64LE::Shdr &sec) const;

  // Return the value. On failure, report an error and return T().
  template <class T> T checkOrDefault(Expected<T> v) const {
    if (LLVM_LIKELY(!!v))
      return std::move(*v);
    ErrAlways(ctx) << this << ": " << v.takeError();
    return {};
  }

  // Get cached DWARF information.
  DWARFCache *getDwarf();

protected:
  // Initializes this class's member variables.
  template <typename ELFT> void init(InputFile::Kind k);

  StringRef stringTable;
  const llvm::object::ELF64LE::Shdr *elfShdrs = nullptr;
  const llvm::object::ELF64LE::Sym *elfSyms = nullptr;
  const void *rawShdrs = nullptr;
  uint32_t numELFShdrs = 0;
  uint32_t firstGlobal = 0;

  // Below are ObjFile specific members.

  // Debugging information to retrieve source file and line for error
  // reporting. Linker may find reasonable number of errors in a
  // single object file, so we cache debugging information in order to
  // parse it only once for each object file we link.
  llvm::once_flag initDwarf;
  std::unique_ptr<DWARFCache> dwarf;

public:
  // With --gc-sections, the parsed embedded dynamic debugging object. Its
  // sections are GC nodes of the outer link but are never output.
  std::unique_ptr<ELFFileBase> dynDbgObj;

  // Name of source file obtained from STT_FILE, if present.
  StringRef sourceFile;
  uint32_t andFeatures = 0;
  bool hasCommonSyms = false;
  std::optional<AArch64PauthAbiCoreInfo> aarch64PauthAbiCoreInfo;
};

// .o file.
class ObjFile : public ELFFileBase {
  using Elf_Shdr = llvm::object::ELF64LE::Shdr;
  using Elf_Sym = llvm::object::ELF64LE::Sym;
  using Elf_Word = llvm::object::ELF64LE::Word;

public:
  static bool classof(const InputFile *f) { return f->kind() == ObjKind; }

  ObjFile(Ctx &ctx, ELFKind ekind, MemoryBufferRef m, StringRef archiveName);
  ~ObjFile();

  void parse(bool ignoreComdats = false);
  void parseLazy();

  // Intern global symbol names and COMDAT group signatures and then set
  // `interned`. This usually runs on a worker thread.
  void internSymbols();
  std::atomic<bool> interned = false;

  StringRef getShtGroupSignature(ArrayRef<Elf_Shdr> sections,
                                 const Elf_Shdr &sec);
  const InputFile *findComdatOwner(uint32_t groupSecIdx) const;

  uint32_t getSectionIndex(const Elf_Sym &sym) const;


  // Pointer to this input file's .llvm_addrsig section, if it has one.
  const Elf_Shdr *addrsigSec = nullptr;

  // Embedded unoptimized dynamic debug input section.
  std::unique_ptr<InputSection> dynDbgSec;

  // SHT_LLVM_CALL_GRAPH_PROFILE section index.
  uint32_t cgProfileSectionIndex = 0;

  // MIPS GP0 value defined by this file. This value represents the gp value
  // used to create the relocatable object and required to support
  // R_MIPS_GPREL16 / R_MIPS_GPREL32 relocations.
  uint32_t mipsGp0 = 0;

  // True if the file defines functions compiled with
  // -fsplit-stack. Usually false.
  bool splitStack = false;

  // True if the file defines functions compiled with -fsplit-stack,
  // but had one or more functions with the no_split_stack attribute.
  bool someNoSplitStack = false;

  // Indexed by section index. Empty if no section has a RelaxAux.
  SmallVector<RelaxAux *, 0> relaxAux;
  // Indexed by section index. Empty if no section has dependents.
  SmallVector<llvm::TinyPtrVector<InputSection *>, 0> dependents;
  // Indexed by section index. Empty if no group is subject to --gc-sections.
  SmallVector<uint32_t, 0> nextInSectionGroup;

  void initSectionsAndLocalSyms();
  void postParse();
  void importCmseSymbols();

private:
  // Handle the sections that update global state, e.g. dependent libraries, and
  // diagnose malformed groups. Called by parse() if hasSerialSections is true.
  void parseSerialSections();
  void initializeSections();
  Symbol *insertGlobal(size_t i);
  void initializeSymbols();
  template <class ELFT> void initDynDbgSymbols();
  void initDynDbgSections();
  void initLocalSymbols();
  void initializeJustSymbols();

  InputSection *getRelocTarget(uint32_t idx, uint32_t info);
  InputSection *createInputSection(uint32_t idx, const Elf_Shdr &sec,
                                   StringRef name);
  void addDependent(uint32_t target, InputSection *dependent);

  bool shouldMerge(const Elf_Shdr &sec, StringRef name);

  // Each ELF symbol contains a section index which the symbol belongs to.
  // However, because the number of bits dedicated for that is limited, a
  // symbol can directly point to a section only when the section index is
  // equal to or smaller than 65280.
  //
  // If an object file contains more than 65280 sections, the file must
  // contain .symtab_shndx section. The section contains an array of
  // 32-bit integers whose size is the same as the number of symbols.
  // Nth symbol's section index is in the Nth entry of .symtab_shndx.
  //
  // The following variable contains the contents of .symtab_shndx.
  // If the section does not exist (which is common), the array is empty.
  ArrayRef<Elf_Word> shndxTable;

  // A COMDAT group recorded by internSymbols(), in section header order.
  struct ComdatGroup {
    uint32_t secIdx;
    // Set by parse(): true if this is the first group with the signature in
    // link order. initializeSections() discards the members of other groups.
    bool kept;
    Symbol *signature;
  };
  SmallVector<ComdatGroup, 0> groups;
  // Set by internSymbols(): true if the file needs parseSerialSections().
  bool hasSerialSections = false;
};

class BitcodeFile : public InputFile {
public:
  BitcodeFile(Ctx &, MemoryBufferRef m, StringRef archiveName,
              uint64_t offsetInArchive, bool lazy);
  static bool classof(const InputFile *f) { return f->kind() == BitcodeKind; }
  void parse();
  void parseLazy();
  void postParse();
  std::unique_ptr<llvm::lto::InputFile> obj;
  std::vector<bool> keptComdats;
  // Signatures of the kept COMDATs, for diagnostics after LTO consumes `obj`.
  SmallVector<Symbol *, 0> keptComdatSigs;
};

// .so file.
class SharedFile : public ELFFileBase {
public:
  SharedFile(Ctx &, MemoryBufferRef m, StringRef defaultSoName);

  // Version definitions indexed by vd_ndx: vd_hash and the vda_name of the
  // first Verdaux.
  struct Verdef {
    uint32_t hash = 0;
    uint32_t name = 0;
  };
  SmallVector<Verdef, 0> verdefs;

  // Parallel to verdefs. If a version definition is referenced by a relocatable
  // file, the entry records the assigned Vernaux index in the output file and
  // whether all references are weak.
  struct VerneedInfo {
    uint16_t id = 0;
    // True if all references to this version are weak. Used to set
    // VER_FLG_WEAK.
    bool weak = true;
  };
  SmallVector<VerneedInfo, 0> verneedInfo;

  SmallVector<StringRef, 0> dtNeeded;
  StringRef soName;

  static bool classof(const InputFile *f) { return f->kind() == SharedKind; }

  void parse();

  // Used for --as-needed
  std::atomic<bool> isNeeded;

  // Non-weak undefined symbols which are not yet resolved when the SO is
  // parsed. Only filled for `--no-allow-shlib-undefined`.
  SmallVector<Symbol *, 0> requiredSymbols;

private:
  template <typename ELFT> void parse();
  void addSymbols(ArrayRef<uint16_t> versyms, ArrayRef<uint32_t> verneeds);
  template <typename ELFT>
  std::vector<uint32_t> parseVerneed(const llvm::object::ELFFile<ELFT> &obj,
                                     const typename ELFT::Shdr *sec);
  template <typename ELFT>
  void parseGnuAndFeatures(const llvm::object::ELFFile<ELFT> &obj);
};

class BinaryFile : public InputFile {
public:
  explicit BinaryFile(Ctx &ctx, MemoryBufferRef m)
      : InputFile(ctx, BinaryKind, m) {}
  static bool classof(const InputFile *f) { return f->kind() == BinaryKind; }
  void parse();
};

// Call fn with the ELFType of the file's kind.
template <class F> decltype(auto) invokeOnKind(const ELFFileBase &f, F &&fn) {
  switch (f.ekind) {
  case ELF32LEKind:
    return fn(llvm::object::ELF32LE());
  case ELF32BEKind:
    return fn(llvm::object::ELF32BE());
  case ELF64LEKind:
    return fn(llvm::object::ELF64LE());
  case ELF64BEKind:
    return fn(llvm::object::ELF64BE());
  default:
    llvm_unreachable("unknown ELFKind");
  }
}

InputFile *createInternalFile(Ctx &, StringRef name);
std::unique_ptr<ELFFileBase> createObjFile(Ctx &, MemoryBufferRef mb,
                                           StringRef archiveName = "",
                                           bool lazy = false);

std::string replaceThinLTOSuffix(Ctx &, StringRef path);

// Name of embedded unoptimized dynamic debug input/output section.
constexpr StringRef dynDbgSecName = ".debug_llvm_dyndbg";
} // namespace elf
} // namespace lld

#endif
