//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_X86_XSTATE_H
#define LLDB_REGISTER_X86_XSTATE_H

#include "lldb/Register/UnixBuffers.h"
#include "llvm/Support/Compiler.h"
#include <array>
#include <cstdint>
#include <utility>

namespace lldb_private::registers::x86 {
// Generic floating-point registers

LLVM_PACKED_START
struct MMSRegComp {
  uint64_t mantissa;
  uint16_t sign_exp;
};

struct MMSReg {
  union {
    uint8_t bytes[10];
    MMSRegComp comp;
  };
  uint8_t pad[6];
};
LLVM_PACKED_END

static_assert(sizeof(MMSRegComp) == 10, "MMSRegComp is not 10 bytes of size");
static_assert(sizeof(MMSReg) == 16, "MMSReg is not 16 bytes of size");

struct XMMReg {
  uint8_t bytes[16]; // 128-bits for each XMM register
};

// i387_fxsave_struct
struct FXSAVE {
  uint16_t fctrl; // FPU Control Word (fcw)
  uint16_t fstat; // FPU Status Word (fsw)
  uint16_t ftag;  // FPU Tag Word (ftw)
  uint16_t fop;   // Last Instruction Opcode (fop)
  union {
    struct {
      uint64_t fip; // Instruction Pointer
      uint64_t fdp; // Data Pointer
    } x86_64;
    struct {
      uint32_t fioff; // FPU IP Offset (fip)
      uint32_t fiseg; // FPU IP Selector (fcs)
      uint32_t fooff; // FPU Operand Pointer Offset (foo)
      uint32_t foseg; // FPU Operand Pointer Selector (fos)
    } x86_32;
  } ptr;
  uint32_t mxcsr;     // MXCSR Register State
  uint32_t mxcsrmask; // MXCSR Mask
  MMSReg stmm[8];     // 8*16 bytes for each FP-reg = 128 bytes
  XMMReg xmm[16];     // 16*16 bytes for each XMM-reg = 256 bytes
  uint8_t padding1[48];
  uint64_t xcr0;
  uint8_t padding2[40];
};

// Extended floating-point registers

struct YMMHReg {
  uint8_t bytes[16]; // 16 * 8 bits for the high bytes of each YMM register
};

struct MPXReg {
  uint8_t bytes[16]; // MPX 128 bit bound registers
};

struct MPXCsr {
  uint8_t bytes[8]; // MPX 64 bit bndcfgu and bndstatus registers
                    // (collectively BNDCSR state)
};

namespace buffer {
using unix_buffers::FPR;
using unix_buffers::GPR;
constexpr RegisterBufferID YMMHigh{2};
constexpr RegisterBufferID Bounds{3};
constexpr RegisterBufferID BoundsControl{4};
constexpr RegisterBufferID Debug{5};
} // namespace buffer

/// Live contexts expose a full x87 tag word; ELF-core retains its historical
/// saved, abridged view. Both interpretations use the ordinary layout API.
enum class TagWordView { Full, Abridged };

/// Shared conversion between the FXSAVE tag byte and a full logical tag word.
/// Layouts declare the tag byte, status word, and saved x87 values as inputs.
/// The returned object has static lifetime and performs no process access.
const RegisterConversion &GetX87TagConversion();

/// Native 32-bit slots or the corresponding fields of a 64-bit GPR buffer.
enum class GPRMode { Native, Compat64 };

enum class Presentation { Core, Native };

/// XSAVE components available to a live Linux thread.
struct NativeFeatures {
  bool avx;
  bool mpx;
};

using GPRLookup =
    llvm::function_ref<std::optional<RegisterByteMapping>(RegisterID)>;

/// Return the saved 64-bit field ID for a 32-bit logical register.
RegisterID GetX86_64GPR(RegisterID id);

std::vector<std::pair<RegisterID, uint32_t>>
GetGPRWidths(uint32_t register_count, GPRLookup get_field);

std::array<RegisterBufferSpec, 5>
GetHardwareBufferSpecs(uint32_t debug_slot_size);

std::optional<RegisterLocation>
GetRegisterLocation(const RegisterDescriptor &reg, GPRLookup get_field,
                    bool is_64_bit, uint32_t debug_slot_size,
                    TagWordView tag_word);

} // namespace lldb_private::registers::x86

#endif
