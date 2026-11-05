//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Check that the register infos used by NativeProcessOpenBSD match the layout
// of the structures that OpenBSD's ptrace(2) returns, since the register
// contexts access registers by their byte_offset into those structures, or
// on powerpc, powerpc64 and riscv64, by their number and name.

// clang-format off
#include <sys/types.h>
#include <machine/reg.h>
// clang-format on

#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include "Register/Common/RegisterInfo_arm.h"
#include "Register/Common/RegisterInfo_arm64.h"
#include "Register/Common/RegisterInfo_ppc64.h"
#include "Register/Common/RegisterInfo_riscv64.h"
#include "Register/OpenBSD/RegisterInfoOpenBSD_i386.h"
#include "Register/OpenBSD/RegisterInfoOpenBSD_x86_64.h"
#include "lldb/Register/ARM32/ID.h"
#include "lldb/Register/ARM64/ID.h"
#include "lldb/Register/PPC64/ID.h"
#include "lldb/Register/RISCV/ID.h"
#include "lldb/Register/X86_32/ID.h"
#include "lldb/Register/X86_64/ID.h"

#include <cstddef>
#include <iterator>
#include <optional>
#include <string>

using namespace lldb;
using namespace lldb_private;

[[maybe_unused]] static std::pair<size_t, size_t>
GetRegParams(RegisterInfoInterface &ctx, uint32_t reg) {
  const RegisterInfo &info = ctx.GetRegisterInfo()[reg];
  return {info.byte_offset, info.byte_size};
}

[[maybe_unused]] static std::optional<uint32_t>
FindRegister(RegisterInfoInterface &ctx, llvm::StringRef name) {
  for (uint32_t i = 0; i < ctx.GetRegisterCount(); ++i)
    if (name == ctx.GetRegisterInfo()[i].name)
      return i;

  return std::nullopt;
}

#define EXPECT_REG(reg, offset, size)                                          \
  EXPECT_THAT(GetRegParams(reg_ctx, reg), ::testing::Pair(offset, size))

#if defined(__x86_64__)

#define EXPECT_GPR_X86_64(regname)                                             \
  EXPECT_REG(lldb_##regname##_x86_64, offsetof(reg, r_##regname),              \
             sizeof(reg::r_##regname))
#define EXPECT_FPR_X86_64(regname, offset, size)                               \
  EXPECT_REG(lldb_##regname##_x86_64, base_offset + (offset), size)

TEST(RegisterInfoOpenBSDTest, x86_64) {
  ArchSpec arch{"x86_64-unknown-openbsd"};
  RegisterInfoOpenBSD_x86_64 reg_ctx{arch};

  EXPECT_EQ(reg_ctx.GetGPRSize(), sizeof(reg));

  EXPECT_GPR_X86_64(rdi);
  EXPECT_GPR_X86_64(rsi);
  EXPECT_GPR_X86_64(rdx);
  EXPECT_GPR_X86_64(rcx);
  EXPECT_GPR_X86_64(r8);
  EXPECT_GPR_X86_64(r9);
  EXPECT_GPR_X86_64(r10);
  EXPECT_GPR_X86_64(r11);
  EXPECT_GPR_X86_64(r12);
  EXPECT_GPR_X86_64(r13);
  EXPECT_GPR_X86_64(r14);
  EXPECT_GPR_X86_64(r15);
  EXPECT_GPR_X86_64(rbp);
  EXPECT_GPR_X86_64(rbx);
  EXPECT_GPR_X86_64(rax);
  EXPECT_GPR_X86_64(rsp);
  EXPECT_GPR_X86_64(rip);
  EXPECT_GPR_X86_64(rflags);
  EXPECT_GPR_X86_64(cs);
  EXPECT_GPR_X86_64(ss);
  EXPECT_GPR_X86_64(ds);
  EXPECT_GPR_X86_64(es);
  EXPECT_GPR_X86_64(fs);
  EXPECT_GPR_X86_64(gs);

  // struct fpreg is the FXSAVE area. fctrl is its first field and gives the
  // offset of the whole area.
  EXPECT_EQ(sizeof(fpreg), 512u);
  size_t base_offset =
      reg_ctx.GetRegisterInfo()[registers::x86_64::id::fctrl].byte_offset;

  EXPECT_FPR_X86_64(fctrl, offsetof(fxsave64, fx_fcw), 2);
  EXPECT_FPR_X86_64(fstat, offsetof(fxsave64, fx_fsw), 2);
  // TODO: This is a known bug, the abridged ftag is 8 bits in length.
  EXPECT_FPR_X86_64(ftag, offsetof(fxsave64, fx_ftw), 2);
  EXPECT_FPR_X86_64(fop, offsetof(fxsave64, fx_fop), 2);
  // fioff/fiseg and fooff/foseg are the two halves of FIP and FDP.
  EXPECT_FPR_X86_64(fioff, offsetof(fxsave64, fx_rip), 4);
  EXPECT_FPR_X86_64(fiseg, offsetof(fxsave64, fx_rip) + 4, 4);
  EXPECT_FPR_X86_64(fip, offsetof(fxsave64, fx_rip), 8);
  EXPECT_FPR_X86_64(fooff, offsetof(fxsave64, fx_rdp), 4);
  EXPECT_FPR_X86_64(foseg, offsetof(fxsave64, fx_rdp) + 4, 4);
  EXPECT_FPR_X86_64(fdp, offsetof(fxsave64, fx_rdp), 8);
  EXPECT_FPR_X86_64(mxcsr, offsetof(fxsave64, fx_mxcsr), 4);
  EXPECT_FPR_X86_64(mxcsrmask, offsetof(fxsave64, fx_mxcsr_mask), 4);

  for (uint32_t i = 0; i < 8; ++i) {
    const size_t st =
        offsetof(fxsave64, fx_st) + i * sizeof(fxsave64::fx_st[0]);
    EXPECT_REG(registers::x86_64::id::st0 + i, base_offset + st, 10u)
        << "st" << i;
    EXPECT_REG(registers::x86_64::id::mm0 + i, base_offset + st, 8u)
        << "mm" << i;
  }

  for (uint32_t i = 0; i < 16; ++i)
    EXPECT_REG(registers::x86_64::id::xmm0 + i,
               base_offset + offsetof(fxsave64, fx_xmm) +
                   i * sizeof(fxsave64::fx_xmm[0]),
               sizeof(fxsave64::fx_xmm[0]))
        << "xmm" << i;
}

#endif // defined(__x86_64__)

#if defined(__i386__)

#define EXPECT_GPR_I386(regname)                                               \
  EXPECT_REG(lldb_##regname##_i386, offsetof(reg, r_##regname),                \
             sizeof(reg::r_##regname))
#define EXPECT_FPR_I386(regname, offset, size)                                 \
  EXPECT_REG(lldb_##regname##_i386, base_offset + (offset), size)

TEST(RegisterInfoOpenBSDTest, i386) {
  ArchSpec arch{"i386-unknown-openbsd"};
  RegisterInfoOpenBSD_i386 reg_ctx{arch};

  EXPECT_EQ(reg_ctx.GetGPRSize(), sizeof(reg));

  EXPECT_GPR_I386(eax);
  EXPECT_GPR_I386(ecx);
  EXPECT_GPR_I386(edx);
  EXPECT_GPR_I386(ebx);
  EXPECT_GPR_I386(esp);
  EXPECT_GPR_I386(ebp);
  EXPECT_GPR_I386(esi);
  EXPECT_GPR_I386(edi);
  EXPECT_GPR_I386(eip);
  EXPECT_GPR_I386(eflags);
  EXPECT_GPR_I386(cs);
  EXPECT_GPR_I386(ss);
  EXPECT_GPR_I386(ds);
  EXPECT_GPR_I386(es);
  EXPECT_GPR_I386(fs);
  EXPECT_GPR_I386(gs);

  // The FP registers are read with PT_GETXMMREGS, whose struct xmmregs is an
  // opaque FXSAVE area, so check against the FXSAVE layout. fctrl is its first
  // field and gives the offset of the whole area.
  EXPECT_EQ(sizeof(xmmregs), 512u);
  size_t base_offset =
      reg_ctx.GetRegisterInfo()[registers::x86_32::id::fctrl].byte_offset;

  EXPECT_FPR_I386(fctrl, 0x00, 2);
  EXPECT_FPR_I386(fstat, 0x02, 2);
  // TODO: This is a known bug, the abridged ftag is 8 bits in length.
  EXPECT_FPR_I386(ftag, 0x04, 2);
  EXPECT_FPR_I386(fop, 0x06, 2);
  EXPECT_FPR_I386(fioff, 0x08, 4);
  EXPECT_FPR_I386(fiseg, 0x0C, 4);
  EXPECT_FPR_I386(fooff, 0x10, 4);
  EXPECT_FPR_I386(foseg, 0x14, 4);
  EXPECT_FPR_I386(mxcsr, 0x18, 4);
  EXPECT_FPR_I386(mxcsrmask, 0x1C, 4);

  for (uint32_t i = 0; i < 8; ++i) {
    EXPECT_REG(registers::x86_32::id::st0 + i, base_offset + 0x20 + i * 0x10,
               10u)
        << "st" << i;
    EXPECT_REG(registers::x86_32::id::mm0 + i, base_offset + 0x20 + i * 0x10,
               8u)
        << "mm" << i;
    EXPECT_REG(registers::x86_32::id::xmm0 + i, base_offset + 0xA0 + i * 0x10,
               16u)
        << "xmm" << i;
  }
}

#endif // defined(__i386__)

#if defined(__aarch64__)

TEST(RegisterInfoOpenBSDTest, arm64) {
  ArchSpec arch{"aarch64-unknown-openbsd"};
  // The register sets that NativeRegisterContextOpenBSD_arm64 provides.
  Flags opt_regsets =
      RegisterInfo_arm64::eRegsetMaskPAuth | RegisterInfo_arm64::eRegsetMaskTLS;
  RegisterInfo_arm64 reg_ctx{arch, opt_regsets};

  // struct reg starts with the same layout as RegisterInfo_arm64::GPR, but is
  // longer because it also holds r_tpidr.
  for (uint32_t i = 0; i <= 28; ++i)
    EXPECT_REG(registers::arm64::id::gpr_x0 + i,
               offsetof(reg, r_reg) + i * sizeof(reg::r_reg[0]),
               sizeof(reg::r_reg[0]))
        << "x" << i;
  EXPECT_REG(registers::arm64::id::gpr_fp,
             offsetof(reg, r_reg) + 29 * sizeof(reg::r_reg[0]),
             sizeof(reg::r_reg[0]));
  EXPECT_REG(registers::arm64::id::gpr_lr, offsetof(reg, r_lr),
             sizeof(reg::r_lr));
  EXPECT_REG(registers::arm64::id::gpr_sp, offsetof(reg, r_sp),
             sizeof(reg::r_sp));
  EXPECT_REG(registers::arm64::id::gpr_pc, offsetof(reg, r_pc),
             sizeof(reg::r_pc));
  // cpsr is the low 32 bits of r_spsr.
  EXPECT_REG(registers::arm64::id::gpr_cpsr, offsetof(reg, r_spsr), 4u);
  EXPECT_GE(sizeof(reg), sizeof(RegisterInfo_arm64::GPR));

  // The FP registers follow the GPR struct, and struct fpreg starts with the
  // same layout as RegisterInfo_arm64::FPU.
  size_t base_offset =
      reg_ctx.GetRegisterInfo()[registers::arm64::id::fpu_v0].byte_offset;
  EXPECT_EQ(base_offset, sizeof(RegisterInfo_arm64::GPR));

  for (uint32_t i = 0; i < 32; ++i)
    EXPECT_REG(registers::arm64::id::fpu_v0 + i,
               base_offset + offsetof(fpreg, fp_reg) +
                   i * sizeof(fpreg::fp_reg[0]),
               sizeof(fpreg::fp_reg[0]))
        << "v" << i;
  EXPECT_REG(registers::arm64::id::fpu_fpsr,
             base_offset + offsetof(fpreg, fp_sr), sizeof(fpreg::fp_sr));
  EXPECT_REG(registers::arm64::id::fpu_fpcr,
             base_offset + offsetof(fpreg, fp_cr), sizeof(fpreg::fp_cr));

  // PT_PACMASK returns the data mask followed by the code mask.
  std::optional<uint32_t> data_mask = FindRegister(reg_ctx, "data_mask");
  std::optional<uint32_t> code_mask = FindRegister(reg_ctx, "code_mask");
  ASSERT_TRUE(data_mask);
  ASSERT_TRUE(code_mask);
  EXPECT_REG(*data_mask, reg_ctx.GetPAuthOffset(), sizeof(register_t));
  EXPECT_REG(*code_mask, reg_ctx.GetPAuthOffset() + sizeof(register_t),
             sizeof(register_t));

  // The TLS set has only tpidr, which is r_tpidr in struct reg.
  std::optional<uint32_t> tpidr = FindRegister(reg_ctx, "tpidr");
  ASSERT_TRUE(tpidr);
  EXPECT_TRUE(reg_ctx.IsTLSReg(*tpidr));
  EXPECT_REG(*tpidr, reg_ctx.GetTLSOffset(), sizeof(reg::r_tpidr));
  EXPECT_FALSE(FindRegister(reg_ctx, "tpidr2"));
}

#endif // defined(__aarch64__)

#if defined(__arm__)

TEST(RegisterInfoOpenBSDTest, arm) {
  ArchSpec arch{"armv7-unknown-openbsd"};
  RegisterInfo_arm reg_ctx{arch};

  // struct reg has the same layout as RegisterInfo_arm::GPR.
  EXPECT_EQ(sizeof(reg), sizeof(RegisterInfo_arm::GPR));
  for (uint32_t i = 0; i <= 12; ++i)
    EXPECT_REG(registers::arm32::id::gpr_r0 + i,
               offsetof(reg, r) + i * sizeof(reg::r[0]), sizeof(reg::r[0]))
        << "r" << i;
  EXPECT_REG(registers::arm32::id::gpr_sp, offsetof(reg, r_sp),
             sizeof(reg::r_sp));
  EXPECT_REG(registers::arm32::id::gpr_lr, offsetof(reg, r_lr),
             sizeof(reg::r_lr));
  EXPECT_REG(registers::arm32::id::gpr_pc, offsetof(reg, r_pc),
             sizeof(reg::r_pc));
  EXPECT_REG(registers::arm32::id::gpr_cpsr, offsetof(reg, r_cpsr),
             sizeof(reg::r_cpsr));

  // struct fpreg follows struct reg and has the same layout as
  // RegisterInfo_arm::FPU.
  EXPECT_EQ(sizeof(fpreg), sizeof(RegisterInfo_arm::FPU));
  size_t base_offset = sizeof(reg);

  for (uint32_t i = 0; i < 32; ++i) {
    EXPECT_REG(registers::arm32::id::fpu_s0 + i,
               base_offset + offsetof(fpreg, fp_reg) + i * 4, 4u)
        << "s" << i;
    EXPECT_REG(registers::arm32::id::fpu_d0 + i,
               base_offset + offsetof(fpreg, fp_reg) +
                   i * sizeof(fpreg::fp_reg[0]),
               sizeof(fpreg::fp_reg[0]))
        << "d" << i;
  }

  for (uint32_t i = 0; i < 16; ++i)
    EXPECT_REG(registers::arm32::id::fpu_q0 + i,
               base_offset + offsetof(fpreg, fp_reg) +
                   i * 2 * sizeof(fpreg::fp_reg[0]),
               2 * sizeof(fpreg::fp_reg[0]))
        << "q" << i;
  EXPECT_REG(registers::arm32::id::fpu_fpscr,
             base_offset + offsetof(fpreg, fp_scr), sizeof(fpreg::fp_scr));
}

#endif // defined(__arm__)

#if defined(__powerpc__) && !defined(__powerpc64__)

TEST(RegisterInfoOpenBSDTest, powerpc) {
  ArchSpec arch{"powerpc-unknown-openbsd"};
  RegisterInfo_ppc64 reg_ctx{arch};
  const RegisterInfo *infos = reg_ctx.GetRegisterInfo();
  auto name = [&](uint32_t r) { return llvm::StringRef(infos[r].name); };

  // struct reg has r0 to r31 in gpr, then the pc, the msr in ps, cr in cnd,
  // lr, ctr in cnt and xer.
  EXPECT_EQ(std::size(reg{}.gpr), 32u);
  for (uint32_t i = 0; i < 32; ++i)
    EXPECT_EQ(name(registers::ppc64::id::gpr_r0 + i), "r" + std::to_string(i));

  EXPECT_EQ(name(registers::ppc64::id::gpr_cr), "cr");
  EXPECT_EQ(name(registers::ppc64::id::gpr_msr), "msr");
  EXPECT_EQ(name(registers::ppc64::id::gpr_xer), "xer");
  EXPECT_EQ(name(registers::ppc64::id::gpr_lr), "lr");
  EXPECT_EQ(name(registers::ppc64::id::gpr_ctr), "ctr");
  EXPECT_EQ(name(registers::ppc64::id::gpr_pc), "pc");
  for (uint32_t r = registers::ppc64::id::k_first_gpr;
       r <= registers::ppc64::id::k_last_gpr; ++r)
    EXPECT_EQ(infos[r].byte_size, sizeof(reg::gpr[0])) << name(r).str();

  // struct fpreg has f0 to f31 in fpr, then fpscr, which is 32 bits rather
  // than the 64 bits of the register info.
  EXPECT_EQ(std::size(fpreg{}.fpr), 32u);
  for (uint32_t i = 0; i < 32; ++i) {
    EXPECT_EQ(name(registers::ppc64::id::fpr_f0 + i), "f" + std::to_string(i));
    EXPECT_EQ(infos[registers::ppc64::id::fpr_f0 + i].byte_size,
              sizeof(fpreg::fpr[0]));
  }

  EXPECT_EQ(name(registers::ppc64::id::fpr_fpscr), "fpscr");
  EXPECT_EQ(infos[registers::ppc64::id::fpr_fpscr].byte_size, 8u);
  EXPECT_EQ(sizeof(fpreg::fpscr), 4u);

  // The AltiVec and VSX registers, which are not provided, come after the
  // GPRs and FP registers.
  EXPECT_EQ(registers::ppc64::id::k_first_fpr,
            registers::ppc64::id::k_last_gpr + 1);
  EXPECT_GT(registers::ppc64::id::k_first_vmx,
            registers::ppc64::id::k_last_fpr);
}

#endif // defined(__powerpc__) && !defined(__powerpc64__)

#if defined(__powerpc64__)

TEST(RegisterInfoOpenBSDTest, powerpc64) {
  ArchSpec arch{"powerpc64-unknown-openbsd"};
  RegisterInfo_ppc64 reg_ctx{arch};
  const RegisterInfo *infos = reg_ctx.GetRegisterInfo();
  auto name = [&](uint32_t r) { return llvm::StringRef(infos[r].name); };

  // struct reg has r0 to r31 in r_reg, then lr, cr, xer, ctr, the pc and the
  // msr, in r_ps.
  EXPECT_EQ(std::size(reg{}.r_reg), 32u);
  for (uint32_t i = 0; i < 32; ++i)
    EXPECT_EQ(name(registers::ppc64::id::gpr_r0 + i), "r" + std::to_string(i));

  EXPECT_EQ(name(registers::ppc64::id::gpr_cr), "cr");
  EXPECT_EQ(name(registers::ppc64::id::gpr_msr), "msr");
  EXPECT_EQ(name(registers::ppc64::id::gpr_xer), "xer");
  EXPECT_EQ(name(registers::ppc64::id::gpr_lr), "lr");
  EXPECT_EQ(name(registers::ppc64::id::gpr_ctr), "ctr");
  EXPECT_EQ(name(registers::ppc64::id::gpr_pc), "pc");
  for (uint32_t r = registers::ppc64::id::k_first_gpr;
       r <= registers::ppc64::id::k_last_gpr; ++r)
    EXPECT_EQ(infos[r].byte_size, sizeof(reg::r_reg[0])) << name(r).str();

  // struct fpreg holds the 64 VSX registers. f0 to f31 are the first
  // doubleword of vs0 to vs31, and vr0 to vr31 are vs32 to vs63.
  EXPECT_EQ(std::size(fpreg{}.fp_vsx), 64u);
  EXPECT_EQ(sizeof(fpreg::fp_vsx[0]), 16u);
  for (uint32_t i = 0; i < 32; ++i) {
    EXPECT_EQ(name(registers::ppc64::id::fpr_f0 + i), "f" + std::to_string(i));
    EXPECT_EQ(infos[registers::ppc64::id::fpr_f0 + i].byte_size, 8u);
    EXPECT_EQ(name(registers::ppc64::id::vmx_vr0 + i),
              "vr" + std::to_string(i));
    EXPECT_EQ(infos[registers::ppc64::id::vmx_vr0 + i].byte_size,
              sizeof(fpreg::fp_vsx[0]));
  }

  for (uint32_t i = 0; i < 64; ++i) {
    EXPECT_EQ(name(registers::ppc64::id::vsx_vs0 + i),
              "vs" + std::to_string(i));
    EXPECT_EQ(infos[registers::ppc64::id::vsx_vs0 + i].byte_size,
              sizeof(fpreg::fp_vsx[0]));
  }

  // fpscr is fp_fpscr. vscr and vrsave are 32 bits, the low half of fp_vscr
  // and fp_vrsave.
  EXPECT_EQ(name(registers::ppc64::id::fpr_fpscr), "fpscr");
  EXPECT_EQ(infos[registers::ppc64::id::fpr_fpscr].byte_size,
            sizeof(fpreg::fp_fpscr));
  EXPECT_EQ(name(registers::ppc64::id::vmx_vscr), "vscr");
  EXPECT_EQ(infos[registers::ppc64::id::vmx_vscr].byte_size, 4u);
  EXPECT_EQ(sizeof(fpreg::fp_vscr), 8u);
  EXPECT_EQ(name(registers::ppc64::id::vmx_vrsave), "vrsave");
  EXPECT_EQ(infos[registers::ppc64::id::vmx_vrsave].byte_size, 4u);
  EXPECT_EQ(sizeof(fpreg::fp_vrsave), 8u);

  EXPECT_EQ(reg_ctx.GetRegisterCount(),
            uint32_t(registers::ppc64::id::k_num_registers));
}

#endif // defined(__powerpc64__)

#if defined(__riscv) && __riscv_xlen == 64

TEST(RegisterInfoOpenBSDTest, riscv64) {
  ArchSpec arch{"riscv64-unknown-openbsd"};
  // NativeRegisterContextOpenBSD_riscv64 always provides the FP registers.
  RegisterInfo_riscv64 reg_ctx{arch, RegisterInfo_riscv64::eRegsetMaskFP};
  const RegisterInfo *infos = reg_ctx.GetRegisterInfo();
  auto name = [&](uint32_t r) { return llvm::StringRef(infos[r].name); };

  // The GPRs are pc, then x1 to x31, then x0.
  EXPECT_EQ(name(registers::riscv::id::gpr_pc), "pc");
  for (uint32_t i = 1; i <= 31; ++i)
    EXPECT_EQ(
        llvm::StringRef(infos[registers::riscv::id::gpr_x1 + i - 1].alt_name),
        "x" + std::to_string(i));
  EXPECT_EQ(name(registers::riscv::id::gpr_x0), "zero");
  for (uint32_t r = registers::riscv::id::gpr_first;
       r <= registers::riscv::id::gpr_last; ++r)
    EXPECT_EQ(infos[r].byte_size, 8u) << name(r).str();

  // struct reg names its fields after the ABI names, which the register
  // context maps the x registers onto.
  EXPECT_EQ(std::size(reg{}.r_t), 7u);
  EXPECT_EQ(std::size(reg{}.r_s), 12u);
  EXPECT_EQ(std::size(reg{}.r_a), 8u);
  EXPECT_EQ(name(registers::riscv::id::gpr_ra), "ra");
  EXPECT_EQ(name(registers::riscv::id::gpr_sp), "sp");
  EXPECT_EQ(name(registers::riscv::id::gpr_gp), "gp");
  EXPECT_EQ(name(registers::riscv::id::gpr_tp), "tp");
  for (uint32_t i = 0; i <= 2; ++i)
    EXPECT_EQ(name(registers::riscv::id::gpr_t0 + i), "t" + std::to_string(i));
  // s0 is called fp.
  EXPECT_EQ(name(registers::riscv::id::gpr_fp), "fp");
  EXPECT_EQ(name(registers::riscv::id::gpr_s1), "s1");
  for (uint32_t i = 0; i <= 7; ++i)
    EXPECT_EQ(name(registers::riscv::id::gpr_a0 + i), "a" + std::to_string(i));
  for (uint32_t i = 2; i <= 11; ++i)
    EXPECT_EQ(name(registers::riscv::id::gpr_s2 + i - 2),
              "s" + std::to_string(i));
  for (uint32_t i = 3; i <= 6; ++i)
    EXPECT_EQ(name(registers::riscv::id::gpr_t3 + i - 3),
              "t" + std::to_string(i));

  // The FP registers are f0 to f31 in fp_f, then fcsr, which is the low 32
  // bits of fp_fcsr.
  EXPECT_EQ(std::size(fpreg{}.fp_f), 32u);
  for (uint32_t i = 0; i < 32; ++i) {
    EXPECT_EQ(llvm::StringRef(infos[registers::riscv::id::fpr_f0 + i].alt_name),
              "f" + std::to_string(i));
    EXPECT_EQ(infos[registers::riscv::id::fpr_f0 + i].byte_size,
              sizeof(fpreg::fp_f[0]));
  }

  EXPECT_EQ(name(registers::riscv::id::fpr_fcsr), "fcsr");
  EXPECT_EQ(infos[registers::riscv::id::fpr_fcsr].byte_size, 4u);
  EXPECT_GE(sizeof(fpreg::fp_fcsr), 4u);
  EXPECT_EQ(reg_ctx.GetRegisterCount(),
            uint32_t(registers::riscv::id::fpr_last + 1));
}

#endif // defined(__riscv) && __riscv_xlen == 64
