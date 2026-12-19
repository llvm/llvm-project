//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/X86/XState.h"
#include "lldb/Register/X86_32/ID.h"
#include "lldb/Register/X86_64/ID.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Endian.h"
#include <cstddef>
#include <iterator>

using namespace lldb_private;
namespace lldb_private::registers::x86 {

static uint16_t AbridgedToFullTagWord(uint8_t abridged_tw, uint16_t sw,
                                      llvm::ArrayRef<MMSReg> st_regs) {
  // Tag word is using internal FPU register numbering rather than ST(i).
  // Mapping to ST(i): i = FPU regno - TOP (Status Word, bits 11:13).
  // Here we start with FPU reg 7 and go down.
  int st = 7 - ((sw >> 11) & 7);
  uint16_t tw = 0;

  for (uint8_t mask = 0x80; mask != 0; mask >>= 1) {
    tw <<= 2;

    if (abridged_tw & mask) {
      // The register is non-empty, so we need to check the value of ST(i).
      uint16_t exp =
          st_regs[st].comp.sign_exp & 0x7fff; // Discard the sign bit.
      if (exp == 0) {
        if (st_regs[st].comp.mantissa == 0)
          tw |= 1; // Zero
        else
          tw |= 2; // Denormal
      } else if (exp == 0x7fff)
        tw |= 2; // Infinity or NaN
      // 0 if normal number
    } else
      tw |= 3; // Empty register

    // Rotate ST down.
    st = (st - 1) & 7;
  }

  return tw;
}

// Convert the 16-bit FPU Tag Word to the abridged 8-bit value, to be written
// into FXSAVE.
static uint8_t FullToAbridgedTagWord(uint16_t tw) {
  uint8_t abridged_tw = 0;

  for (uint16_t mask = 0xc000; mask != 0; mask >>= 2) {
    abridged_tw <<= 1;

    // full TW uses 11 for empty registers, aTW uses 0
    if ((tw & mask) != mask)
      abridged_tw |= 1;
  }

  return abridged_tw;
}

static llvm::Error ReadX87Tag(llvm::ArrayRef<RegisterBuffer> buffers,
                              lldb::ByteOrder byte_order,
                              llvm::MutableArrayRef<uint8_t> value) {
  if (byte_order != lldb::eByteOrderLittle)
    return llvm::createStringError(
        "x87 saved state requires little-endian storage");

  auto buffer = llvm::find_if(
      buffers, [](const auto &buffer) { return buffer.buffer == buffer::FPR; });
  if (buffer == buffers.end() ||
      buffer->bytes.size() < offsetof(FXSAVE, stmm) + sizeof(FXSAVE::stmm))
    return llvm::createStringError("truncated x87 saved state");

  const auto *bytes = buffer->bytes.data();
  MMSReg st[8]{};

  for (size_t i = 0; i != 8; ++i) {
    const auto *slot = bytes + offsetof(FXSAVE, stmm) + i * sizeof(MMSReg);
    st[i].comp.mantissa = llvm::support::endian::read64le(slot);
    st[i].comp.sign_exp = llvm::support::endian::read16le(slot + 8);
  }

  uint16_t tag = AbridgedToFullTagWord(
      bytes[offsetof(FXSAVE, ftag)],
      llvm::support::endian::read16le(bytes + offsetof(FXSAVE, fstat)), st);
  llvm::support::endian::write16le(value.data(), tag);

  return llvm::Error::success();
}

static llvm::Error WriteX87Tag(llvm::ArrayRef<uint8_t> value,
                               lldb::ByteOrder byte_order,
                               llvm::ArrayRef<MutableRegisterBuffer> buffers) {
  if (byte_order != lldb::eByteOrderLittle)
    return llvm::createStringError(
        "x87 saved state requires little-endian storage");

  auto buffer = llvm::find_if(
      buffers, [](const auto &buffer) { return buffer.buffer == buffer::FPR; });
  if (buffer == buffers.end() || buffer->bytes.size() <= offsetof(FXSAVE, ftag))
    return llvm::createStringError("truncated x87 saved state");

  buffer->bytes[offsetof(FXSAVE, ftag)] =
      FullToAbridgedTagWord(llvm::support::endian::read16le(value.data()));

  return llvm::Error::success();
}

const RegisterConversion &GetX87TagConversion() {
  static const RegisterConversion conversion{2, ReadX87Tag, WriteX87Tag};
  return conversion;
}

RegisterID GetX86_64GPR(RegisterID id) {
  namespace r32 = registers::x86_32::id;
  namespace r64 = registers::x86_64::id;
  switch (static_cast<uint32_t>(id)) {
  case r32::eax:
    return RegisterID{r64::rax};
  case r32::ebx:
    return RegisterID{r64::rbx};
  case r32::ecx:
    return RegisterID{r64::rcx};
  case r32::edx:
    return RegisterID{r64::rdx};
  case r32::esi:
    return RegisterID{r64::rsi};
  case r32::edi:
    return RegisterID{r64::rdi};
  case r32::ebp:
    return RegisterID{r64::rbp};
  case r32::esp:
    return RegisterID{r64::rsp};
  case r32::eip:
    return RegisterID{r64::rip};
  case r32::eflags:
    return RegisterID{r64::rflags};
  case r32::cs:
    return RegisterID{r64::cs};
  case r32::ss:
    return RegisterID{r64::ss};
  case r32::ds:
    return RegisterID{r64::ds};
  case r32::es:
    return RegisterID{r64::es};
  case r32::fs:
    return RegisterID{r64::fs};
  case r32::gs:
    return RegisterID{r64::gs};
  default:
    return RegisterID::Invalid;
  }
}

std::vector<std::pair<RegisterID, uint32_t>>
GetGPRWidths(uint32_t register_count, GPRLookup get_field) {
  std::vector<std::pair<RegisterID, uint32_t>> widths;
  for (uint32_t id = 0; id != register_count; ++id)
    if (auto field = get_field(RegisterID{id}))
      widths.emplace_back(RegisterID{id}, field->byte_size);

  return widths;
}

namespace {

namespace Info = registers::x86;

struct HardwareRegisters {
  RegisterID st, mm, xmm, ymm, bnd, bndcfgu, bndstatus, dr, ftag;
  uint32_t vector_count;
  llvm::ArrayRef<RegisterID> scalars;
};

constexpr uint32_t ScalarOffsets[] = {offsetof(Info::FXSAVE, fctrl),
                                      offsetof(Info::FXSAVE, fstat),
                                      offsetof(Info::FXSAVE, ftag),
                                      offsetof(Info::FXSAVE, fop),
                                      offsetof(Info::FXSAVE, ptr.x86_32.fiseg),
                                      offsetof(Info::FXSAVE, ptr.x86_32.fioff),
                                      offsetof(Info::FXSAVE, ptr.x86_32.foseg),
                                      offsetof(Info::FXSAVE, ptr.x86_32.fooff),
                                      offsetof(Info::FXSAVE, mxcsr),
                                      offsetof(Info::FXSAVE, mxcsrmask),
                                      offsetof(Info::FXSAVE, ptr.x86_64.fip),
                                      offsetof(Info::FXSAVE, ptr.x86_64.fdp)};

namespace hardware_x86_32 {

using namespace registers::x86_32::id;

constexpr RegisterID Scalars[] = {
    RegisterID{fctrl},   RegisterID{registers::x86_32::id::fstat},
    RegisterID{ftag},    RegisterID{fop},
    RegisterID{fiseg},   RegisterID{fioff},
    RegisterID{foseg},   RegisterID{fooff},
    RegisterID{mxcsr},   RegisterID{mxcsrmask},
    RegisterID::Invalid, RegisterID::Invalid};
static_assert(std::size(Scalars) == std::size(ScalarOffsets));

const HardwareRegisters Registers{RegisterID{st0},
                                  RegisterID{mm0},
                                  RegisterID{xmm0},
                                  RegisterID{ymm0},
                                  RegisterID{bnd0},
                                  RegisterID{bndcfgu},
                                  RegisterID{bndstatus},
                                  RegisterID{dr0},
                                  RegisterID{ftag},
                                  8,
                                  Scalars};

} // namespace hardware_x86_32

namespace hardware_x86_64 {

using namespace registers::x86_64::id;

constexpr RegisterID Scalars[] = {
    RegisterID{fctrl}, RegisterID{registers::x86_64::id::fstat},
    RegisterID{ftag},  RegisterID{fop},
    RegisterID{fiseg}, RegisterID{fioff},
    RegisterID{foseg}, RegisterID{fooff},
    RegisterID{mxcsr}, RegisterID{mxcsrmask},
    RegisterID{fip},   RegisterID{fdp}};
static_assert(std::size(Scalars) == std::size(ScalarOffsets));

const HardwareRegisters Registers{RegisterID{st0},
                                  RegisterID{mm0},
                                  RegisterID{xmm0},
                                  RegisterID{ymm0},
                                  RegisterID{bnd0},
                                  RegisterID{bndcfgu},
                                  RegisterID{bndstatus},
                                  RegisterID{dr0},
                                  RegisterID{ftag},
                                  16,
                                  Scalars};

} // namespace hardware_x86_64

} // namespace

std::array<RegisterBufferSpec, 5>
GetHardwareBufferSpecs(uint32_t debug_slot_size) {
  return {{{buffer::FPR, sizeof(FXSAVE)},
           {buffer::YMMHigh, 256},
           {buffer::Bounds, 64},
           {buffer::BoundsControl, 16},
           {buffer::Debug, 8 * debug_slot_size}}};
}

std::optional<RegisterLocation>
GetRegisterLocation(const RegisterDescriptor &reg, GPRLookup get_field,
                    bool is_64_bit, uint32_t debug_slot_size,
                    TagWordView tag_word) {
  const RegisterID id = reg.id;
  if (auto field = get_field(id))
    return RegisterLocation::InBuffer(field->buffer, field->byte_offset,
                                      reg.byte_size);

  const auto &ids =
      is_64_bit ? hardware_x86_64::Registers : hardware_x86_32::Registers;
  const auto stored = [&](RegisterBufferID buffer, uint64_t offset) {
    return RegisterLocation::InBuffer(buffer, offset, reg.byte_size);
  };
  const auto in_range = [id](RegisterID first, uint32_t count) {
    return id >= first &&
           static_cast<uint32_t>(id) - static_cast<uint32_t>(first) < count;
  };

  if (id == ids.ftag && tag_word == TagWordView::Full) {
    auto tag = RegisterLocation::Converted(
        GetX87TagConversion(),
        {{buffer::FPR, offsetof(FXSAVE, ftag), 1},
         {buffer::FPR, offsetof(FXSAVE, fstat), 2},
         {buffer::FPR, offsetof(FXSAVE, stmm), sizeof(FXSAVE::stmm)}});
    return tag;
  }

  for (size_t i = 0; i != ids.scalars.size(); ++i)
    if (ids.scalars[i] == id)
      return stored(buffer::FPR, ScalarOffsets[i]);

  if (in_range(ids.st, 8))
    return stored(buffer::FPR,
                  offsetof(FXSAVE, stmm) + (static_cast<uint32_t>(id) -
                                            static_cast<uint32_t>(ids.st)) *
                                               sizeof(MMSReg));
  if (in_range(ids.mm, 8))
    return stored(buffer::FPR,
                  offsetof(FXSAVE, stmm) + (static_cast<uint32_t>(id) -
                                            static_cast<uint32_t>(ids.mm)) *
                                               sizeof(MMSReg));
  if (in_range(ids.dr, 8))
    return stored(buffer::Debug,
                  (static_cast<uint32_t>(id) - static_cast<uint32_t>(ids.dr)) *
                      debug_slot_size);
  if (in_range(ids.xmm, ids.vector_count))
    return stored(buffer::FPR,
                  offsetof(FXSAVE, xmm) + (static_cast<uint32_t>(id) -
                                           static_cast<uint32_t>(ids.xmm)) *
                                              sizeof(XMMReg));
  if (in_range(ids.ymm, ids.vector_count)) {
    const uint32_t i =
        static_cast<uint32_t>(id) - static_cast<uint32_t>(ids.ymm);
    auto ymm = RegisterLocation::Split(
        {{buffer::FPR, offsetof(FXSAVE, xmm) + i * sizeof(XMMReg), 16, 0},
         {buffer::YMMHigh, i * sizeof(YMMHReg), 16, 16}});
    return ymm;
  }
  if (in_range(ids.bnd, 4))
    return stored(buffer::Bounds,
                  (static_cast<uint32_t>(id) - static_cast<uint32_t>(ids.bnd)) *
                      sizeof(MPXReg));
  if (id == ids.bndcfgu)
    return stored(buffer::BoundsControl, 0);
  if (id == ids.bndstatus)
    return stored(buffer::BoundsControl, sizeof(MPXCsr));

  return std::nullopt;
}

} // namespace lldb_private::registers::x86
