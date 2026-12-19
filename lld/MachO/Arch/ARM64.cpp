//===- ARM64.cpp ----------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Arch/ARM64Common.h"
#include "Driver.h"
#include "InputFiles.h"
#include "Symbols.h"
#include "SyntheticSections.h"
#include "Target.h"

#include "lld/Common/ErrorHandler.h"
#include "mach-o/compact_unwind_encoding.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/BinaryFormat/MachO.h"
#include "llvm/Option/ArgList.h"

using namespace llvm;
using namespace llvm::MachO;
using namespace lld;
using namespace lld::macho;

namespace {

struct ARM64 : ARM64Common {
  ARM64();
  void configureBranchExtenders(const llvm::opt::ArgList &args) override;
  void writeStub(uint8_t *buf, const Symbol &, uint64_t) const override;
  void writeStubHelperHeader(uint8_t *buf) const override;
  void writeStubHelperEntry(uint8_t *buf, const Symbol &,
                            uint64_t entryAddr) const override;

  void writeObjCMsgSendStub(uint8_t *buf, Symbol *sym, uint64_t stubsAddr,
                            uint64_t &stubOffset, uint64_t selrefVA,
                            Symbol *objcMsgSend) const override;
  void writeObjCMsgSendClassStub(uint8_t *buf, Symbol *sym, uint64_t stubsAddr,
                                 uint64_t &stubOffset, uint64_t selrefVA,
                                 Symbol *classSym,
                                 Symbol *objcMsgSend) const override;
  bool supportsObjCClassStubs() const override { return true; }

  void initICFSafeThunkBody(InputSection *thunk,
                            Symbol *targetSym) const override;
  Symbol *getThunkBranchTarget(InputSection *thunk) const override;
  uint32_t getICFSafeThunkSize() const override;
};

struct ARM64e final : ARM64 {
  ARM64e();
  void writeStub(uint8_t *buf, const Symbol &, uint64_t) const override;
  void writeObjCMsgSendStub(uint8_t *buf, Symbol *sym, uint64_t stubsAddr,
                            uint64_t &stubOffset, uint64_t selrefVA,
                            Symbol *objcMsgSend) const override;
  void writeObjCMsgSendClassStub(uint8_t *buf, Symbol *sym, uint64_t stubsAddr,
                                 uint64_t &stubOffset, uint64_t selrefVA,
                                 Symbol *classSym,
                                 Symbol *objcMsgSend) const override;
};
} // namespace

// Random notes on reloc types:
// ADDEND always pairs with BRANCH26, PAGE21, or PAGEOFF12
// POINTER_TO_GOT: ld64 supports a 4-byte pc-relative form as well as an 8-byte
// absolute version of this relocation. The semantics of the absolute relocation
// are weird -- it results in the value of the GOT slot being written, instead
// of the address. Let's not support it unless we find a real-world use case.
static constexpr std::array<RelocAttrs, 12> relocAttrsArray{{
#define B(x) RelocAttrBits::x
    {"UNSIGNED",
     B(UNSIGNED) | B(ABSOLUTE) | B(EXTERN) | B(LOCAL) | B(BYTE4) | B(BYTE8)},
    {"SUBTRACTOR", B(SUBTRAHEND) | B(EXTERN) | B(BYTE4) | B(BYTE8)},
    {"BRANCH26", B(PCREL) | B(EXTERN) | B(BRANCH) | B(BYTE4)},
    {"PAGE21", B(PCREL) | B(EXTERN) | B(BYTE4)},
    {"PAGEOFF12", B(ABSOLUTE) | B(EXTERN) | B(BYTE4)},
    {"GOT_LOAD_PAGE21", B(PCREL) | B(EXTERN) | B(GOT) | B(BYTE4)},
    {"GOT_LOAD_PAGEOFF12",
     B(ABSOLUTE) | B(EXTERN) | B(GOT) | B(LOAD) | B(BYTE4)},
    {"POINTER_TO_GOT", B(PCREL) | B(EXTERN) | B(GOT) | B(POINTER) | B(BYTE4)},
    {"TLVP_LOAD_PAGE21", B(PCREL) | B(EXTERN) | B(TLV) | B(BYTE4)},
    {"TLVP_LOAD_PAGEOFF12",
     B(ABSOLUTE) | B(EXTERN) | B(TLV) | B(LOAD) | B(BYTE4)},
    {"ADDEND", B(ADDEND)},
    // arm64e only.
    {"AUTHENTICATED_POINTER",
     B(ABSOLUTE) | B(UNSIGNED) | B(EXTERN) | B(BYTE8) | B(AUTH)},
#undef B
}};

static constexpr uint32_t stubCode[] = {
    0x90000010, // 00: adrp  x16, __la_symbol_ptr@page
    0xf9400210, // 04: ldr   x16, [x16, __la_symbol_ptr@pageoff]
    0xd61f0200, // 08: br    x16
};

void ARM64::writeStub(uint8_t *buf8, const Symbol &sym,
                      uint64_t pointerVA) const {
  ::writeStub(buf8, stubCode, sym, pointerVA);
}

static constexpr uint32_t stubHelperHeaderCode[] = {
    0x90000011, // 00: adrp  x17, _dyld_private@page
    0x91000231, // 04: add   x17, x17, _dyld_private@pageoff
    0xa9bf47f0, // 08: stp   x16/x17, [sp, #-16]!
    0x90000010, // 0c: adrp  x16, dyld_stub_binder@page
    0xf9400210, // 10: ldr   x16, [x16, dyld_stub_binder@pageoff]
    0xd61f0200, // 14: br    x16
};

void ARM64::writeStubHelperHeader(uint8_t *buf8) const {
  ::writeStubHelperHeader<LP64>(buf8, stubHelperHeaderCode);
}

static constexpr uint32_t stubHelperEntryCode[] = {
    0x18000050, // 00: ldr  w16, l0
    0x14000000, // 04: b    stubHelperHeader
    0x00000000, // 08: l0: .long 0
};

void ARM64::writeStubHelperEntry(uint8_t *buf8, const Symbol &sym,
                                 uint64_t entryVA) const {
  ::writeStubHelperEntry(buf8, stubHelperEntryCode, sym, entryVA);
}

static constexpr uint32_t objcStubsFastCode[] = {
    0x90000001, // adrp  x1, __objc_selrefs@page
    0xf9400021, // ldr   x1, [x1, @selector("foo")@pageoff]
    0x90000010, // adrp  x16, _got@page
    0xf9400210, // ldr   x16, [x16, _objc_msgSend@pageoff]
    0xd61f0200, // br    x16
    0xd4200020, // brk   #0x1
    0xd4200020, // brk   #0x1
    0xd4200020, // brk   #0x1
};

static constexpr uint32_t objcStubsSmallCode[] = {
    0x90000001, // adrp  x1, __objc_selrefs@page
    0xf9400021, // ldr   x1, [x1, @selector("foo")@pageoff]
    0x14000000, // b     _objc_msgSend
};

static constexpr uint32_t objcClassStubsFastCode[] = {
    // A locally defined class uses adrp @page and add @pageoff instead.
    0x90000000, // adrp  x0, _OBJC_CLASS_$_Foo@gotpage
    0xf9400000, // ldr   x0, [x0, _OBJC_CLASS_$_Foo@gotpageoff]
    0x90000001, // adrp  x1, @selector("foo")@page
    0xf9400021, // ldr   x1, [x1, @selector("foo")@pageoff]
    0x90000010, // adrp  x16, _objc_msgSend@gotpage
    0xf9400210, // ldr   x16, [x16, _objc_msgSend@gotpageoff]
    0xd61f0200, // br    x16
    0xd4200020, // brk   #0x1
};

static constexpr uint32_t objcClassStubsSmallCode[] = {
    // A locally defined class uses adrp @page and add @pageoff instead.
    0x90000000, // adrp  x0, _OBJC_CLASS_$_Foo@gotpage
    0xf9400000, // ldr   x0, [x0, _OBJC_CLASS_$_Foo@gotpageoff]
    0x90000001, // adrp  x1, @selector("foo")@page
    0xf9400021, // ldr   x1, [x1, @selector("foo")@pageoff]
    0x14000000, // b     _objc_msgSend
};

void ARM64::writeObjCMsgSendStub(uint8_t *buf, Symbol *sym, uint64_t stubsAddr,
                                 uint64_t &stubOffset, uint64_t selrefVA,
                                 Symbol *objcMsgSend) const {
  uint64_t objcMsgSendAddr;
  uint64_t objcStubSize;
  uint64_t objcMsgSendIndex;

  if (config->objcStubsMode == ObjCStubsMode::fast) {
    objcStubSize = target->objcStubsFastSize;
    objcMsgSendAddr = in.got->addr;
    objcMsgSendIndex = objcMsgSend->gotIndex;
    ::writeObjCMsgSendFastStub<LP64>(buf, objcStubsFastCode, sym, stubsAddr,
                                     stubOffset, selrefVA, objcMsgSendAddr,
                                     objcMsgSendIndex);
  } else {
    assert(config->objcStubsMode == ObjCStubsMode::small);
    objcStubSize = target->objcStubsSmallSize;
    if (auto *d = dyn_cast<Defined>(objcMsgSend)) {
      objcMsgSendAddr = d->getVA();
      objcMsgSendIndex = 0;
    } else {
      objcMsgSendAddr = in.stubs->addr;
      objcMsgSendIndex = objcMsgSend->stubsIndex;
    }
    ::writeObjCMsgSendSmallStub<LP64>(buf, objcStubsSmallCode, sym, stubsAddr,
                                      stubOffset, selrefVA, objcMsgSendAddr,
                                      objcMsgSendIndex);
  }
  stubOffset += objcStubSize;
}

// Loads the class into x0, through its GOT slot if it needs binding.
static void writeObjCClassLoad(uint32_t *buf32, const SymbolDiagnostic &d,
                               Symbol *classSym, const uint32_t code[2],
                               uint64_t pcVA) {
  uint64_t classVA;
  uint32_t pageOffCode = code[1];
  if (needsBinding(classSym)) {
    classVA = in.got->getVA(classSym->gotIndex);
  } else {
    classVA = classSym->getVA();
    pageOffCode = 0x91000000; // add x0, x0, _OBJC_CLASS_$_Foo@pageoff
  }
  encodePage21(&buf32[0], d, code[0], pageBits(classVA) - pageBits(pcVA));
  encodePageOff12(&buf32[1], d, pageOffCode, classVA);
}

// Shared with ARM64e, which passes its own code and _objc_msgSend slot.
static void writeObjCMsgSendClassFastStub(uint8_t *buf, Symbol *stubSym,
                                          uint64_t stubsAddr,
                                          uint64_t &stubOffset,
                                          uint64_t selrefVA, Symbol *classSym,
                                          const uint32_t fastCode[8],
                                          uint64_t msgSendSlotVA) {
  SymbolDiagnostic d = {stubSym, stubSym->getName()};
  auto *buf32 = reinterpret_cast<uint32_t *>(buf);
  uint64_t pcVA = stubsAddr + stubOffset;
  writeObjCClassLoad(buf32, d, classSym, fastCode, pcVA);
  encodePage21(&buf32[2], d, fastCode[2],
               pageBits(selrefVA) - pageBits(pcVA + 2 * sizeof(uint32_t)));
  encodePageOff12(&buf32[3], d, fastCode[3], selrefVA);
  encodePage21(&buf32[4], d, fastCode[4],
               pageBits(msgSendSlotVA) - pageBits(pcVA + 4 * sizeof(uint32_t)));
  encodePageOff12(&buf32[5], d, fastCode[5], msgSendSlotVA);
  buf32[6] = fastCode[6];
  buf32[7] = fastCode[7];
  assert(target->objcClassStubsFastSize == 8 * sizeof(uint32_t));
  stubOffset += target->objcClassStubsFastSize;
}

void ARM64::writeObjCMsgSendClassStub(uint8_t *buf, Symbol *stubSym,
                                      uint64_t stubsAddr, uint64_t &stubOffset,
                                      uint64_t selrefVA, Symbol *classSym,
                                      Symbol *objcMsgSend) const {
  if (config->objcStubsMode == ObjCStubsMode::fast) {
    writeObjCMsgSendClassFastStub(buf, stubSym, stubsAddr, stubOffset, selrefVA,
                                  classSym, objcClassStubsFastCode,
                                  in.got->getVA(objcMsgSend->gotIndex));
    return;
  }

  assert(config->objcStubsMode == ObjCStubsMode::small);
  SymbolDiagnostic d = {stubSym, stubSym->getName()};
  auto *buf32 = reinterpret_cast<uint32_t *>(buf);
  uint64_t pcVA = stubsAddr + stubOffset;
  writeObjCClassLoad(buf32, d, classSym, objcClassStubsSmallCode, pcVA);
  encodePage21(&buf32[2], d, objcClassStubsSmallCode[2],
               pageBits(selrefVA) - pageBits(pcVA + 2 * sizeof(uint32_t)));
  encodePageOff12(&buf32[3], d, objcClassStubsSmallCode[3], selrefVA);
  uint64_t msgSendStubVA;
  if (auto *defined = dyn_cast<Defined>(objcMsgSend))
    msgSendStubVA = defined->getVA();
  else
    msgSendStubVA = in.stubs->addr + objcMsgSend->stubsIndex * target->stubSize;
  encodeBranch26(&buf32[4], {nullptr, "objc_msgSend class stub"},
                 objcClassStubsSmallCode[4],
                 msgSendStubVA - (pcVA + 4 * sizeof(uint32_t)));
  assert(target->objcClassStubsSmallSize == 5 * sizeof(uint32_t));
  stubOffset += target->objcClassStubsSmallSize;
}

// A thunk is the relaxed variation of stubCode. We don't need the
// extra indirection through a lazy pointer because the target address
// is known at link time.
static constexpr uint32_t thunkCode[] = {
    0x90000010, // 00: adrp  x16, <thunk.ptr>@page
    0x91000210, // 04: add   x16, [x16,<thunk.ptr>@pageoff]
    0xd61f0200, // 08: br    x16
};

// A branch island preserves all registers and may be chained to other islands.
static constexpr uint32_t islandCode[] = {
    0x14000000, // b <target>
};

namespace {
class Island final : public BranchExtender {
public:
  Island() : BranchExtender(/*maxReach=*/uint64_t{1} << 27) {}
  std::pair<uint64_t, uint64_t> getSourceRange(uint64_t to) const override {
    assert(to % 4 == 0 && "unaligned branch destination");
    constexpr uint64_t range = uint64_t{1} << 27;
    return {to - std::min(to, range - 4), SaturatingAdd(to, range)};
  }
  size_t getSize() const override { return sizeof(islandCode); }
  uint32_t getAlign() const override { return 4; }
  StringRef getSuffix() const override { return ".island."; }
  void populate(InputSection *isec, Symbol *sym,
                int64_t addend) const override {
    isec->align = getAlign();
    isec->data = {reinterpret_cast<const uint8_t *>(islandCode), getSize()};
    isec->relocs.emplace_back(/*type=*/ARM64_RELOC_BRANCH26,
                              /*pcrel=*/true, /*length=*/2,
                              /*offset=*/0, /*addend=*/addend,
                              /*referent=*/sym);
  }
};

class Thunk final : public BranchExtender {
public:
  Thunk() : BranchExtender(/*maxReach=*/(uint64_t{1} << 32) + 4095) {}
  std::pair<uint64_t, uint64_t> getSourceRange(uint64_t to) const override {
    // ADRP encodes a signed 21-bit displacement between 4 KiB pages.
    constexpr uint64_t range = uint64_t{1} << 32;
    to &= ~uint64_t{4095};
    return {to - std::min(to, range - 4096), SaturatingAdd(to, range + 4095)};
  }
  size_t getSize() const override { return sizeof(thunkCode); }
  uint32_t getAlign() const override { return 4; }
  StringRef getSuffix() const override { return ".thunk."; }
  void populate(InputSection *isec, Symbol *sym,
                int64_t addend) const override {
    isec->align = getAlign();
    isec->data = {reinterpret_cast<const uint8_t *>(thunkCode), getSize()};
    isec->relocs.emplace_back(/*type=*/ARM64_RELOC_PAGEOFF12,
                              /*pcrel=*/false, /*length=*/2,
                              /*offset=*/4, /*addend=*/addend,
                              /*referent=*/sym);
    isec->relocs.emplace_back(/*type=*/ARM64_RELOC_PAGE21,
                              /*pcrel=*/true, /*length=*/2,
                              /*offset=*/0, /*addend=*/addend,
                              /*referent=*/sym);
  }
};
} // namespace

// Just a single direct branch to the target function.
static constexpr uint32_t icfSafeThunkCode[] = {
    0x14000000, // 08: b    target
};

void ARM64::initICFSafeThunkBody(InputSection *thunk, Symbol *targetSym) const {
  // The base data here will not be itself modified, we'll just be adding a
  // reloc below. So we can directly use the constexpr above as the data.
  thunk->data = {reinterpret_cast<const uint8_t *>(icfSafeThunkCode),
                 sizeof(icfSafeThunkCode)};

  thunk->relocs.emplace_back(/*type=*/ARM64_RELOC_BRANCH26,
                             /*pcrel=*/true, /*length=*/2,
                             /*offset=*/0, /*addend=*/0,
                             /*referent=*/targetSym);
}

Symbol *ARM64::getThunkBranchTarget(InputSection *thunk) const {
  assert(thunk->relocs.size() == 1 &&
         "expected a single reloc on ARM64 ICF thunk");
  auto &reloc = thunk->relocs[0];
  assert(isa<Symbol *>(reloc.referent) &&
         "ARM64 thunk reloc is expected to point to a Symbol");

  return cast<Symbol *>(reloc.referent);
}

uint32_t ARM64::getICFSafeThunkSize() const { return sizeof(icfSafeThunkCode); }

void ARM64::configureBranchExtenders(const llvm::opt::ArgList &args) {
  auto getInteger = [&](unsigned option, uint32_t defaultValue) {
    const llvm::opt::Arg *arg = args.getLastArg(option);
    if (!arg)
      return defaultValue;
    uint32_t value;
    if (llvm::to_integer(arg->getValue(), value))
      return value;
    error(arg->getSpelling() +
          ": expected an integer in the range [0, 4294967295], but got '" +
          arg->getValue() + "'");
    return defaultValue;
  };
  static Island island;
  static Thunk thunk;
  static const BranchExtender *const extenders[] = {&island, &thunk};
  island.maxHops = getInteger(OPT_arm64_islands_max_hops, 2);
  thunk.maxHops = getInteger(OPT_arm64_thunks_max_hops, 1);
  coarseBoundarySpacing = getInteger(
      OPT_arm64_branch_extension_coarse_boundary_spacing, 1024 * 1024);
  branchExtenders = extenders;
  for ([[maybe_unused]] const BranchExtender *extender : branchExtenders)
    assert(extender->maxReach > 0 && extender->maxReach >= forwardBranchRange &&
           extender->maxReach >= backwardBranchRange);
}

ARM64::ARM64() : ARM64Common(LP64()) {
  cpuType = CPU_TYPE_ARM64;
  cpuSubtype = CPU_SUBTYPE_ARM64_ALL;

  stubSize = sizeof(stubCode);

  objcStubsFastSize = sizeof(objcStubsFastCode);
  objcStubsFastAlignment = 32;
  objcStubsSmallSize = sizeof(objcStubsSmallCode);
  objcStubsSmallAlignment = 4;
  objcClassStubsFastSize = sizeof(objcClassStubsFastCode);
  objcClassStubsSmallSize = sizeof(objcClassStubsSmallCode);

  // Branch immediate is two's complement 26 bits, which is implicitly
  // multiplied by 4 (since all functions are 4-aligned: The branch range
  // is -4*(2**(26-1))..4*(2**(26-1) - 1).
  backwardBranchRange = 128 * 1024 * 1024;
  forwardBranchRange = backwardBranchRange - 4;

  modeDwarfEncoding = UNWIND_ARM64_MODE_DWARF;
  subtractorRelocType = ARM64_RELOC_SUBTRACTOR;
  unsignedRelocType = ARM64_RELOC_UNSIGNED;

  stubHelperHeaderSize = sizeof(stubHelperHeaderCode);
  stubHelperEntrySize = sizeof(stubHelperEntryCode);

  relocAttrs = ArrayRef(relocAttrsArray).drop_back();
}

TargetInfo *macho::createARM64TargetInfo() {
  static ARM64 t;
  return &t;
}

// arm64e stubs authenticate the target they load from __auth_got.
static constexpr uint32_t authStubCode[] = {
    0x90000011, // 00: adrp  x17, __auth_got@page
    0x91000231, // 04: add   x17, x17, __auth_got@pageoff
    0xf9400230, // 08: ldr   x16, [x17]
    0xd71f0a11, // 0c: braa  x16, x17
};

void ARM64e::writeStub(uint8_t *buf8, const Symbol &sym,
                       uint64_t pointerVA) const {
  auto *buf32 = reinterpret_cast<uint32_t *>(buf8);
  SymbolDiagnostic d = {&sym, "stub"};
  uint64_t pcPageBits = pageBits(in.stubs->addr + sym.stubsIndex * stubSize);
  encodePage21(&buf32[0], d, authStubCode[0], pageBits(pointerVA) - pcPageBits);
  encodePageOff12(&buf32[1], d, authStubCode[1], pointerVA);
  buf32[2] = authStubCode[2];
  buf32[3] = authStubCode[3];
}

// The fast stubs reach _objc_msgSend through __auth_got in the same way.
static constexpr uint32_t authObjcStubsFastCode[] = {
    0x90000001, // adrp  x1, __objc_selrefs@page
    0xf9400021, // ldr   x1, [x1, @selector("foo")@pageoff]
    0x90000011, // adrp  x17, __auth_got@page
    0x91000231, // add   x17, x17, _objc_msgSend@pageoff
    0xf9400230, // ldr   x16, [x17]
    0xd71f0a11, // braa  x16, x17
    0xd4200020, // brk   #0x1
    0xd4200020, // brk   #0x1
};

void ARM64e::writeObjCMsgSendStub(uint8_t *buf, Symbol *sym, uint64_t stubsAddr,
                                  uint64_t &stubOffset, uint64_t selrefVA,
                                  Symbol *objcMsgSend) const {
  // Small stubs branch to _objc_msgSend or its stub, as on arm64.
  if (config->objcStubsMode == ObjCStubsMode::small) {
    ARM64::writeObjCMsgSendStub(buf, sym, stubsAddr, stubOffset, selrefVA,
                                objcMsgSend);
    return;
  }
  ::writeObjCMsgSendFastStub<LP64>(buf, authObjcStubsFastCode, sym, stubsAddr,
                                   stubOffset, selrefVA,
                                   in.authGot->getVA(objcMsgSend),
                                   /*msgSendIndex=*/0);
  stubOffset += objcStubsFastSize;
}

// Fast class stubs reach _objc_msgSend in the same way. The class pointer they
// load is the receiver and stays unsigned, as on arm64.
static constexpr uint32_t authObjcClassStubsFastCode[] = {
    // A locally defined class uses adrp @page and add @pageoff instead.
    0x90000000, // adrp  x0, _OBJC_CLASS_$_Foo@gotpage
    0xf9400000, // ldr   x0, [x0, _OBJC_CLASS_$_Foo@gotpageoff]
    0x90000001, // adrp  x1, @selector("foo")@page
    0xf9400021, // ldr   x1, [x1, @selector("foo")@pageoff]
    0x90000011, // adrp  x17, __auth_got@page
    0x91000231, // add   x17, x17, _objc_msgSend@pageoff
    0xf9400230, // ldr   x16, [x17]
    0xd71f0a11, // braa  x16, x17
};
static_assert(sizeof(authObjcClassStubsFastCode) ==
                  sizeof(objcClassStubsFastCode),
              "objcClassStubsFastSize is shared with arm64");

void ARM64e::writeObjCMsgSendClassStub(uint8_t *buf, Symbol *stubSym,
                                       uint64_t stubsAddr, uint64_t &stubOffset,
                                       uint64_t selrefVA, Symbol *classSym,
                                       Symbol *objcMsgSend) const {
  // Small stubs branch to _objc_msgSend or its stub, as on arm64.
  if (config->objcStubsMode == ObjCStubsMode::small) {
    ARM64::writeObjCMsgSendClassStub(buf, stubSym, stubsAddr, stubOffset,
                                     selrefVA, classSym, objcMsgSend);
    return;
  }
  writeObjCMsgSendClassFastStub(buf, stubSym, stubsAddr, stubOffset, selrefVA,
                                classSym, authObjcClassStubsFastCode,
                                in.authGot->getVA(objcMsgSend));
}

ARM64e::ARM64e() {
  cpuSubtype = CPU_SUBTYPE_ARM64E;
  stubSize = sizeof(authStubCode);
  relocAttrs = relocAttrsArray;
}

TargetInfo *macho::createARM64eTargetInfo() {
  static ARM64e t;
  return &t;
}
