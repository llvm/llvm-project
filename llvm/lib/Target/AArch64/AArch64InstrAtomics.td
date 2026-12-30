//=- AArch64InstrAtomics.td - AArch64 Atomic codegen support -*- tablegen -*-=//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// AArch64 Atomic operand code-gen constructs.
//
//===----------------------------------------------------------------------===//

//===----------------------------------
// Atomic fences
//===----------------------------------
let AddedComplexity = 15 in
def : Pat<(atomic_fence (timm), 0), (MEMBARRIER)>;
def : Pat<(atomic_fence (i64 4), (timm)), (DMB (i32 0x9))>;
def : Pat<(atomic_fence (timm), (timm)), (DMB (i32 0xb))>;

//===----------------------------------
// Atomic loads
//===----------------------------------

// When they're actually atomic, only one addressing mode (GPR64sp) is
// supported, but when they're relaxed and anything can be used, all the
// standard modes would be valid and may give efficiency gains.

// An atomic load operation that does not need either acquire or release
// semantics.
class relaxed_load<PatFrags base>
  : PatFrag<(ops node:$ptr), (base node:$ptr)> {
  let IsAtomic = 1;
  let IsAtomicOrderingAcquireOrStronger = 0;
}

// A atomic load operation that actually needs acquire semantics.
class acquiring_load<PatFrags base>
  : PatFrag<(ops node:$ptr), (base node:$ptr)> {
  let IsAtomic = 1;
  let IsAtomicOrderingAcquire = 1;
}

// An atomic load operation that needs sequential consistency.
class seq_cst_load<PatFrags base>
  : PatFrag<(ops node:$ptr), (base node:$ptr)> {
  let IsAtomic = 1;
  let IsAtomicOrderingSequentiallyConsistent = 1;
}

class atomic_fp_patfrag<ValueType VTy, dag Ops, dag Frag> :
  PatFrag<Ops, Frag> {
  let IsAtomic = 1;
  let MemoryVT = VTy;
}

def atomic_load_nonext_f16 :
  atomic_fp_patfrag<f16, (ops node:$ptr), (atomic_load_nonext node:$ptr)>;
def atomic_load_nonext_bf16 :
  atomic_fp_patfrag<bf16, (ops node:$ptr), (atomic_load_nonext node:$ptr)>;
def atomic_load_nonext_f32 :
  atomic_fp_patfrag<f32, (ops node:$ptr), (atomic_load_nonext node:$ptr)>;
def atomic_load_nonext_f64 :
  atomic_fp_patfrag<f64, (ops node:$ptr), (atomic_load_nonext node:$ptr)>;

let Predicates = [HasRCPC] in {
  // v8.3 Release Consistent Processor Consistent support, optional in v8.2.
  // 8-bit loads
  def : Pat<(acquiring_load<atomic_load_azext_8> GPR64sp:$ptr), (LDAPRB GPR64sp:$ptr)>;
  // 16-bit loads
  def : Pat<(acquiring_load<atomic_load_azext_16> GPR64sp:$ptr), (LDAPRH GPR64sp:$ptr)>;
  // 32-bit loads
  def : Pat<(acquiring_load<atomic_load_nonext_32> GPR64sp:$ptr), (LDAPRW GPR64sp:$ptr)>;
  // 64-bit loads
  def : Pat<(acquiring_load<atomic_load_nonext_64> GPR64sp:$ptr), (LDAPRX GPR64sp:$ptr)>;
}

// Unconditional patterns for the __ldapr* MSVC builtins. These force LDAPR*
// emission regardless of the RCPC subtarget feature.
def : Pat<(i32 (int_aarch64_ldapr8  GPR64sp:$Rn)), (LDAPRB_cg GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_ldapr16 GPR64sp:$Rn)), (LDAPRH_cg GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_ldapr32 GPR64sp:$Rn)), (LDAPRW_cg GPR64sp:$Rn)>;
def : Pat<(i64 (int_aarch64_ldapr64 GPR64sp:$Rn)), (LDAPRX_cg GPR64sp:$Rn)>;

// 8-bit loads
def : Pat<(seq_cst_load<atomic_load_azext_8>  GPR64sp:$ptr), (LDARB GPR64sp:$ptr)>;
def : Pat<(acquiring_load<atomic_load_azext_8>  GPR64sp:$ptr), (LDARB GPR64sp:$ptr)>;
def : Pat<(relaxed_load<atomic_load_azext_8> (ro_Windexed8 GPR64sp:$Rn, GPR32:$Rm,
                                                        ro_Wextend8:$offset)),
          (LDRBBroW GPR64sp:$Rn, GPR32:$Rm, ro_Wextend8:$offset)>;
def : Pat<(relaxed_load<atomic_load_azext_8> (ro_Xindexed8 GPR64sp:$Rn, GPR64:$Rm,
                                                           ro_Xextend8:$offset)),
          (LDRBBroX GPR64sp:$Rn, GPR64:$Rm, ro_Xextend8:$offset)>;
def : Pat<(relaxed_load<atomic_load_azext_8> (am_indexed8 GPR64sp:$Rn,
                                              uimm12s1:$offset)),
          (LDRBBui GPR64sp:$Rn, uimm12s1:$offset)>;
def : Pat<(relaxed_load<atomic_load_azext_8>
               (am_unscaled8 GPR64sp:$Rn, simm9:$offset)),
          (LDURBBi GPR64sp:$Rn, simm9:$offset)>;

// 16-bit loads
def : Pat<(seq_cst_load<atomic_load_azext_16> GPR64sp:$ptr), (LDARH GPR64sp:$ptr)>;
def : Pat<(acquiring_load<atomic_load_azext_16> GPR64sp:$ptr), (LDARH GPR64sp:$ptr)>;
def : Pat<(relaxed_load<atomic_load_azext_16> (ro_Windexed16 GPR64sp:$Rn, GPR32:$Rm,
                                                          ro_Wextend16:$extend)),
          (LDRHHroW GPR64sp:$Rn, GPR32:$Rm, ro_Wextend16:$extend)>;
def : Pat<(relaxed_load<atomic_load_azext_16> (ro_Xindexed16 GPR64sp:$Rn, GPR64:$Rm,
                                                             ro_Xextend16:$extend)),
          (LDRHHroX GPR64sp:$Rn, GPR64:$Rm, ro_Xextend16:$extend)>;
def : Pat<(relaxed_load<atomic_load_azext_16> (am_indexed16 GPR64sp:$Rn,
                                                            uimm12s2:$offset)),
          (LDRHHui GPR64sp:$Rn, uimm12s2:$offset)>;
def : Pat<(relaxed_load<atomic_load_azext_16>
               (am_unscaled16 GPR64sp:$Rn, simm9:$offset)),
          (LDURHHi GPR64sp:$Rn, simm9:$offset)>;

// 32-bit loads
def : Pat<(seq_cst_load<atomic_load_nonext_32> GPR64sp:$ptr),
          (LDARW GPR64sp:$ptr)>;
def : Pat<(acquiring_load<atomic_load_nonext_32> GPR64sp:$ptr),
          (LDARW GPR64sp:$ptr)>;
def : Pat<(relaxed_load<atomic_load_nonext_32>
               (ro_Windexed32 GPR64sp:$Rn, GPR32:$Rm, ro_Wextend32:$extend)),
          (LDRWroW GPR64sp:$Rn, GPR32:$Rm, ro_Wextend32:$extend)>;
def : Pat<(relaxed_load<atomic_load_nonext_32>
               (ro_Xindexed32 GPR64sp:$Rn, GPR64:$Rm, ro_Xextend32:$extend)),
          (LDRWroX GPR64sp:$Rn, GPR64:$Rm, ro_Xextend32:$extend)>;
def : Pat<(relaxed_load<atomic_load_nonext_32>
               (am_indexed32 GPR64sp:$Rn, uimm12s4:$offset)),
          (LDRWui GPR64sp:$Rn, uimm12s4:$offset)>;
def : Pat<(relaxed_load<atomic_load_nonext_32>
               (am_unscaled32 GPR64sp:$Rn, simm9:$offset)),
          (LDURWi GPR64sp:$Rn, simm9:$offset)>;

// 64-bit loads
def : Pat<(seq_cst_load<atomic_load_nonext_64> GPR64sp:$ptr),
          (LDARX GPR64sp:$ptr)>;
def : Pat<(acquiring_load<atomic_load_nonext_64> GPR64sp:$ptr),
          (LDARX GPR64sp:$ptr)>;
def : Pat<(relaxed_load<atomic_load_nonext_64>
               (ro_Windexed64 GPR64sp:$Rn, GPR32:$Rm, ro_Wextend64:$extend)),
          (LDRXroW GPR64sp:$Rn, GPR32:$Rm, ro_Wextend64:$extend)>;
def : Pat<(relaxed_load<atomic_load_nonext_64>
               (ro_Xindexed64 GPR64sp:$Rn, GPR64:$Rm, ro_Xextend64:$extend)),
          (LDRXroX GPR64sp:$Rn, GPR64:$Rm, ro_Xextend64:$extend)>;
def : Pat<(relaxed_load<atomic_load_nonext_64>
               (am_indexed64 GPR64sp:$Rn, uimm12s8:$offset)),
          (LDRXui GPR64sp:$Rn, uimm12s8:$offset)>;
def : Pat<(relaxed_load<atomic_load_nonext_64>
               (am_unscaled64 GPR64sp:$Rn, simm9:$offset)),
          (LDURXi GPR64sp:$Rn, simm9:$offset)>;

// BF16 loads
def : Pat<(bf16 (relaxed_load<atomic_load_nonext_bf16>
               (ro_Windexed16 GPR64sp:$Rn, GPR32:$Rm, ro_Wextend16:$extend))),
          (LDRHroW GPR64sp:$Rn, GPR32:$Rm, ro_Wextend16:$extend)>;
def : Pat<(bf16 (relaxed_load<atomic_load_nonext_bf16>
               (ro_Xindexed16 GPR64sp:$Rn, GPR64:$Rm, ro_Xextend16:$extend))),
          (LDRHroX GPR64sp:$Rn, GPR64:$Rm, ro_Xextend16:$extend)>;
def : Pat<(bf16 (relaxed_load<atomic_load_nonext_bf16>
               (am_indexed16 GPR64sp:$Rn, uimm12s2:$offset))),
          (LDRHui GPR64sp:$Rn, uimm12s2:$offset)>;
def : Pat<(bf16 (relaxed_load<atomic_load_nonext_bf16>
               (am_unscaled16 GPR64sp:$Rn, simm9:$offset))),
          (LDURHi GPR64sp:$Rn, simm9:$offset)>;

// FP 16-bit loads
def : Pat<(f16 (relaxed_load<atomic_load_nonext_f16>
               (ro_Windexed16 GPR64sp:$Rn, GPR32:$Rm, ro_Wextend16:$extend))),
          (LDRHroW GPR64sp:$Rn, GPR32:$Rm, ro_Wextend16:$extend)>;
def : Pat<(f16 (relaxed_load<atomic_load_nonext_f16>
               (ro_Xindexed16 GPR64sp:$Rn, GPR64:$Rm, ro_Xextend16:$extend))),
          (LDRHroX GPR64sp:$Rn, GPR64:$Rm, ro_Xextend16:$extend)>;
def : Pat<(f16 (relaxed_load<atomic_load_nonext_f16>
               (am_indexed16 GPR64sp:$Rn, uimm12s2:$offset))),
          (LDRHui GPR64sp:$Rn, uimm12s2:$offset)>;
def : Pat<(f16 (relaxed_load<atomic_load_nonext_f16>
               (am_unscaled16 GPR64sp:$Rn, simm9:$offset))),
          (LDURHi GPR64sp:$Rn, simm9:$offset)>;

// FP 32-bit loads
multiclass relaxed_f32_load_pats<PatFrag base> {
  def : Pat<(base (ro_Windexed32 GPR64sp:$Rn, GPR32:$Rm, ro_Wextend32:$extend)),
            (LDRSroW GPR64sp:$Rn, GPR32:$Rm, ro_Wextend32:$extend)>;
  def : Pat<(base (ro_Xindexed32 GPR64sp:$Rn, GPR64:$Rm, ro_Xextend32:$extend)),
            (LDRSroX GPR64sp:$Rn, GPR64:$Rm, ro_Xextend32:$extend)>;
  def : Pat<(base (am_indexed32 GPR64sp:$Rn, uimm12s4:$offset)),
            (LDRSui GPR64sp:$Rn, uimm12s4:$offset)>;
  def : Pat<(base (am_unscaled32 GPR64sp:$Rn, simm9:$offset)),
            (LDURSi GPR64sp:$Rn, simm9:$offset)>;
}

def relaxed_i32_load_casted_to_f32 : PatFrag<(ops node:$ptr),
    (f32 (bitconvert
        (i32 (relaxed_load<atomic_load_nonext_32> node:$ptr))))>;
def relaxed_f32_load : PatFrag<(ops node:$ptr),
    (f32 (relaxed_load<atomic_load_nonext_f32> node:$ptr))>;
defm : relaxed_f32_load_pats<relaxed_i32_load_casted_to_f32>;
defm : relaxed_f32_load_pats<relaxed_f32_load>;

// FP 64-bit loads
multiclass relaxed_f64_load_pats<PatFrag base> {
  def : Pat<(base (ro_Windexed64 GPR64sp:$Rn, GPR32:$Rm, ro_Wextend64:$extend)),
            (LDRDroW GPR64sp:$Rn, GPR32:$Rm, ro_Wextend64:$extend)>;
  def : Pat<(base (ro_Xindexed64 GPR64sp:$Rn, GPR64:$Rm, ro_Xextend64:$extend)),
            (LDRDroX GPR64sp:$Rn, GPR64:$Rm, ro_Xextend64:$extend)>;
  def : Pat<(base (am_indexed64 GPR64sp:$Rn, uimm12s8:$offset)),
            (LDRDui GPR64sp:$Rn, uimm12s8:$offset)>;
  def : Pat<(base (am_unscaled64 GPR64sp:$Rn, simm9:$offset)),
            (LDURDi GPR64sp:$Rn, simm9:$offset)>;
}

def relaxed_i64_load_casted_to_f64 : PatFrag<(ops node:$ptr),
    (f64 (bitconvert
        (i64 (relaxed_load<atomic_load_nonext_64> node:$ptr))))>;
def relaxed_f64_load : PatFrag<(ops node:$ptr),
    (f64 (relaxed_load<atomic_load_nonext_f64> node:$ptr))>;
defm : relaxed_f64_load_pats<relaxed_i64_load_casted_to_f64>;
defm : relaxed_f64_load_pats<relaxed_f64_load>;

//===----------------------------------
// Atomic stores
//===----------------------------------

// When they're actually atomic, only one addressing mode (GPR64sp) is
// supported, but when they're relaxed and anything can be used, all the
// standard modes would be valid and may give efficiency gains.

// A store operation that actually needs release semantics.
class releasing_store<PatFrag base>
  : PatFrag<(ops node:$ptr, node:$val), (base node:$val, node:$ptr)> {
  let IsAtomic = 1;
  let IsAtomicOrderingReleaseOrStronger = 1;
}

// An atomic store operation that doesn't actually need to be atomic on AArch64.
class relaxed_store<PatFrag base>
  : PatFrag<(ops node:$ptr, node:$val), (base node:$val, node:$ptr)> {
  let IsAtomic = 1;
  let IsAtomicOrderingReleaseOrStronger = 0;
}

class atomic_store_fp<ValueType VTy>
  : atomic_fp_patfrag<VTy, (ops node:$val, node:$ptr),
                      (atomic_store node:$val, node:$ptr)>;

def atomic_store_bf16 : atomic_store_fp<bf16>;
def atomic_store_f16 : atomic_store_fp<f16>;
def atomic_store_f32 : atomic_store_fp<f32>;
def atomic_store_f64 : atomic_store_fp<f64>;

// 8-bit stores
def : Pat<(releasing_store<atomic_store_8> GPR64sp:$ptr, GPR32:$val),
          (STLRB GPR32:$val, GPR64sp:$ptr)>;
def : Pat<(relaxed_store<atomic_store_8>
               (ro_Windexed8 GPR64sp:$Rn, GPR32:$Rm, ro_Wextend8:$extend),
               GPR32:$val),
          (STRBBroW GPR32:$val, GPR64sp:$Rn, GPR32:$Rm, ro_Wextend8:$extend)>;
def : Pat<(relaxed_store<atomic_store_8>
               (ro_Xindexed8 GPR64sp:$Rn, GPR64:$Rm, ro_Xextend8:$extend),
               GPR32:$val),
          (STRBBroX GPR32:$val, GPR64sp:$Rn, GPR64:$Rm, ro_Xextend8:$extend)>;
def : Pat<(relaxed_store<atomic_store_8>
               (am_indexed8 GPR64sp:$Rn, uimm12s1:$offset), GPR32:$val),
          (STRBBui GPR32:$val, GPR64sp:$Rn, uimm12s1:$offset)>;
def : Pat<(relaxed_store<atomic_store_8>
               (am_unscaled8 GPR64sp:$Rn, simm9:$offset), GPR32:$val),
          (STURBBi GPR32:$val, GPR64sp:$Rn, simm9:$offset)>;

// 16-bit stores
def : Pat<(releasing_store<atomic_store_16> GPR64sp:$ptr, GPR32:$val),
          (STLRH GPR32:$val, GPR64sp:$ptr)>;
def : Pat<(relaxed_store<atomic_store_16> (ro_Windexed16 GPR64sp:$Rn, GPR32:$Rm,
                                                         ro_Wextend16:$extend),
                                          GPR32:$val),
          (STRHHroW GPR32:$val, GPR64sp:$Rn, GPR32:$Rm, ro_Wextend16:$extend)>;
def : Pat<(relaxed_store<atomic_store_16> (ro_Xindexed16 GPR64sp:$Rn, GPR64:$Rm,
                                                         ro_Xextend16:$extend),
                                          GPR32:$val),
          (STRHHroX GPR32:$val, GPR64sp:$Rn, GPR64:$Rm, ro_Xextend16:$extend)>;
def : Pat<(relaxed_store<atomic_store_16>
              (am_indexed16 GPR64sp:$Rn, uimm12s2:$offset), GPR32:$val),
          (STRHHui GPR32:$val, GPR64sp:$Rn, uimm12s2:$offset)>;
def : Pat<(relaxed_store<atomic_store_16>
               (am_unscaled16 GPR64sp:$Rn, simm9:$offset), GPR32:$val),
          (STURHHi GPR32:$val, GPR64sp:$Rn, simm9:$offset)>;

// 32-bit stores
def : Pat<(releasing_store<atomic_store_32> GPR64sp:$ptr, GPR32:$val),
          (STLRW GPR32:$val, GPR64sp:$ptr)>;
def : Pat<(relaxed_store<atomic_store_32> (ro_Windexed32 GPR64sp:$Rn, GPR32:$Rm,
                                                         ro_Wextend32:$extend),
                                          GPR32:$val),
          (STRWroW GPR32:$val, GPR64sp:$Rn, GPR32:$Rm, ro_Wextend32:$extend)>;
def : Pat<(relaxed_store<atomic_store_32> (ro_Xindexed32 GPR64sp:$Rn, GPR64:$Rm,
                                                         ro_Xextend32:$extend),
                                          GPR32:$val),
          (STRWroX GPR32:$val, GPR64sp:$Rn, GPR64:$Rm, ro_Xextend32:$extend)>;
def : Pat<(relaxed_store<atomic_store_32>
              (am_indexed32 GPR64sp:$Rn, uimm12s4:$offset), GPR32:$val),
          (STRWui GPR32:$val, GPR64sp:$Rn, uimm12s4:$offset)>;
def : Pat<(relaxed_store<atomic_store_32>
               (am_unscaled32 GPR64sp:$Rn, simm9:$offset), GPR32:$val),
          (STURWi GPR32:$val, GPR64sp:$Rn, simm9:$offset)>;

// 64-bit stores
def : Pat<(releasing_store<atomic_store_64> GPR64sp:$ptr, GPR64:$val),
          (STLRX GPR64:$val, GPR64sp:$ptr)>;
def : Pat<(relaxed_store<atomic_store_64> (ro_Windexed64 GPR64sp:$Rn, GPR32:$Rm,
                                                         ro_Wextend64:$extend),
                                          GPR64:$val),
          (STRXroW GPR64:$val, GPR64sp:$Rn, GPR32:$Rm, ro_Wextend64:$extend)>;
def : Pat<(relaxed_store<atomic_store_64> (ro_Xindexed64 GPR64sp:$Rn, GPR64:$Rm,
                                                         ro_Xextend64:$extend),
                                          GPR64:$val),
          (STRXroX GPR64:$val, GPR64sp:$Rn, GPR64:$Rm, ro_Xextend64:$extend)>;
def : Pat<(relaxed_store<atomic_store_64>
              (am_indexed64 GPR64sp:$Rn, uimm12s8:$offset), GPR64:$val),
          (STRXui GPR64:$val, GPR64sp:$Rn, uimm12s8:$offset)>;
def : Pat<(relaxed_store<atomic_store_64>
               (am_unscaled64 GPR64sp:$Rn, simm9:$offset), GPR64:$val),
          (STURXi GPR64:$val, GPR64sp:$Rn, simm9:$offset)>;

// BF16 stores
def : Pat<(relaxed_store<atomic_store_bf16> (ro_Windexed16 GPR64sp:$Rn, GPR32:$Rm,
                                                         ro_Wextend16:$extend),
                                          (bf16 FPR16Op:$val)),
          (STRHroW FPR16Op:$val, GPR64sp:$Rn, GPR32:$Rm, ro_Wextend16:$extend)>;
def : Pat<(relaxed_store<atomic_store_bf16> (ro_Xindexed16 GPR64sp:$Rn, GPR64:$Rm,
                                                         ro_Xextend16:$extend),
                                          (bf16 FPR16Op:$val)),
          (STRHroX FPR16Op:$val, GPR64sp:$Rn, GPR64:$Rm, ro_Xextend16:$extend)>;
def : Pat<(relaxed_store<atomic_store_bf16>
              (am_indexed16 GPR64sp:$Rn, uimm12s2:$offset), (bf16 FPR16Op:$val)),
          (STRHui FPR16Op:$val, GPR64sp:$Rn, uimm12s2:$offset)>;
def : Pat<(relaxed_store<atomic_store_bf16>
               (am_unscaled16 GPR64sp:$Rn, simm9:$offset), (bf16 FPR16Op:$val)),
          (STURHi FPR16Op:$val, GPR64sp:$Rn, simm9:$offset)>;

// FP 16-bit stores
def : Pat<(relaxed_store<atomic_store_f16> (ro_Windexed16 GPR64sp:$Rn, GPR32:$Rm,
                                                         ro_Wextend16:$extend),
                                          (f16 FPR16Op:$val)),
          (STRHroW FPR16Op:$val, GPR64sp:$Rn, GPR32:$Rm, ro_Wextend16:$extend)>;
def : Pat<(relaxed_store<atomic_store_f16> (ro_Xindexed16 GPR64sp:$Rn, GPR64:$Rm,
                                                         ro_Xextend16:$extend),
                                          (f16 FPR16Op:$val)),
          (STRHroX FPR16Op:$val, GPR64sp:$Rn, GPR64:$Rm, ro_Xextend16:$extend)>;
def : Pat<(relaxed_store<atomic_store_f16>
              (am_indexed16 GPR64sp:$Rn, uimm12s2:$offset), (f16 FPR16Op:$val)),
          (STRHui FPR16Op:$val, GPR64sp:$Rn, uimm12s2:$offset)>;
def : Pat<(relaxed_store<atomic_store_f16>
               (am_unscaled16 GPR64sp:$Rn, simm9:$offset), (f16 FPR16Op:$val)),
          (STURHi FPR16Op:$val, GPR64sp:$Rn, simm9:$offset)>;

// FP 32-bit stores
multiclass relaxed_f32_store_pats<PatFrag base, dag val_to_store> {
  def : Pat<(relaxed_store<base> (ro_Windexed32 GPR64sp:$Rn, GPR32:$Rm,
                                  ro_Wextend32:$extend), val_to_store),
            (STRSroW FPR32Op:$val, GPR64sp:$Rn, GPR32:$Rm, ro_Wextend32:$extend)>;
  def : Pat<(relaxed_store<base> (ro_Xindexed32 GPR64sp:$Rn, GPR64:$Rm,
                                  ro_Xextend32:$extend), val_to_store),
            (STRSroX FPR32Op:$val, GPR64sp:$Rn, GPR64:$Rm, ro_Xextend32:$extend)>;
  def : Pat<(relaxed_store<base>
             (am_indexed32 GPR64sp:$Rn, uimm12s4:$offset), val_to_store),
            (STRSui FPR32Op:$val, GPR64sp:$Rn, uimm12s4:$offset)>;
  def : Pat<(relaxed_store<base>
             (am_unscaled32 GPR64sp:$Rn, simm9:$offset), val_to_store),
            (STURSi FPR32Op:$val, GPR64sp:$Rn, simm9:$offset)>;
}

defm : relaxed_f32_store_pats<atomic_store_32,
                              (i32 (bitconvert (f32 FPR32Op:$val)))>;
defm : relaxed_f32_store_pats<atomic_store_f32, (f32 FPR32Op:$val)>;

// FP 64-bit stores
multiclass relaxed_f64_store_pats<PatFrag base, dag val_to_store> {
  def : Pat<(relaxed_store<base> (ro_Windexed64 GPR64sp:$Rn, GPR32:$Rm,
                                  ro_Wextend64:$extend), val_to_store),
            (STRDroW FPR64Op:$val, GPR64sp:$Rn, GPR32:$Rm, ro_Wextend64:$extend)>;
  def : Pat<(relaxed_store<base> (ro_Xindexed64 GPR64sp:$Rn, GPR64:$Rm,
                                  ro_Xextend64:$extend), val_to_store),
            (STRDroX FPR64Op:$val, GPR64sp:$Rn, GPR64:$Rm, ro_Xextend64:$extend)>;
  def : Pat<(relaxed_store<base>
             (am_indexed64 GPR64sp:$Rn, uimm12s8:$offset), val_to_store),
            (STRDui FPR64Op:$val, GPR64sp:$Rn, uimm12s8:$offset)>;
  def : Pat<(relaxed_store<base>
             (am_unscaled64 GPR64sp:$Rn, simm9:$offset), val_to_store),
            (STURDi FPR64Op:$val, GPR64sp:$Rn, simm9:$offset)>;
}

defm : relaxed_f64_store_pats<atomic_store_64,
                              (i64 (bitconvert (f64 FPR64Op:$val)))>;
defm : relaxed_f64_store_pats<atomic_store_f64, (f64 FPR64Op:$val)>;

//===----------------------------------
// Atomic operations with hint pseudos
//===----------------------------------

let Size = 8, isCodeGenOnly = 1, hasSideEffects = 1, mayStore = 1 in {
  class BaseStoreHintPseudo<RegisterClass regtype>
        : Pseudo<(outs), (ins regtype:$data, GPR64sp:$addr,
                          i32imm:$relaxed, i32imm:$hint), []>, Sched<[WriteAtomic]>;

  class BaseStoreHintPseudoROW<RegisterClass regtype, Operand WExt>
        : Pseudo<(outs), (ins regtype:$data, GPR64sp:$Rn, GPR32:$Rm, WExt:$extend,
                          i32imm:$relaxed, i32imm:$hint), []>, Sched<[WriteAtomic]>;

  class BaseStoreHintPseudoROX<RegisterClass regtype, Operand XExt>
        : Pseudo<(outs), (ins regtype:$data, GPR64sp:$Rn, GPR64:$Rm, XExt:$extend,
                          i32imm:$relaxed, i32imm:$hint), []>, Sched<[WriteAtomic]>;

  class BaseStoreHintPseudoUImm<RegisterClass regtype, Operand UImmOp>
        : Pseudo<(outs), (ins regtype:$data, GPR64sp:$Rn, UImmOp:$offset,
                          i32imm:$relaxed, i32imm:$hint), []>, Sched<[WriteAtomic]>;

  class BaseStoreHintPseudoImm<RegisterClass regtype>
        : Pseudo<(outs), (ins regtype:$data, GPR64sp:$Rn, simm9:$offset,
                          i32imm:$relaxed, i32imm:$hint), []>, Sched<[WriteAtomic]>;
}

multiclass AtomicStoreHintPseudos<RegisterClass regtype, Operand WExt, Operand XExt, Operand UImmOp> {
  def NAME : BaseStoreHintPseudo<regtype>;
  def NAME # roW : BaseStoreHintPseudoROW<regtype, WExt>;
  def NAME # roX : BaseStoreHintPseudoROX<regtype, XExt>;
  def NAME # ui  : BaseStoreHintPseudoUImm<regtype, UImmOp>;
  def NAME # i   : BaseStoreHintPseudoImm<regtype>;
}

defm ATOMIC_STORE_HINT_B : AtomicStoreHintPseudos<GPR32, ro_Wextend8,  ro_Xextend8,  uimm12s1>;
defm ATOMIC_STORE_HINT_H : AtomicStoreHintPseudos<GPR32, ro_Wextend16, ro_Xextend16, uimm12s2>;
defm ATOMIC_STORE_HINT_W : AtomicStoreHintPseudos<GPR32, ro_Wextend32, ro_Xextend32, uimm12s4>;
defm ATOMIC_STORE_HINT_X : AtomicStoreHintPseudos<GPR64, ro_Wextend64, ro_Xextend64, uimm12s8>;
defm ATOMIC_STORE_HINT_S : AtomicStoreHintPseudos<FPR32, ro_Wextend32, ro_Xextend32, uimm12s4>;
defm ATOMIC_STORE_HINT_D : AtomicStoreHintPseudos<FPR64, ro_Wextend64, ro_Xextend64, uimm12s8>;

class atomic_hint_store<PatFrag Base, int Relaxed, code Pred>
  : PatFrag<(ops node:$val, node:$ptr),
            (Base node:$val, node:$ptr), Pred> {
  let IsAtomic = 1;
  let IsAtomicOrderingReleaseOrStronger = !eq(Relaxed, 0);
}

multiclass AtomicHintPatternsAddrMode<int Hint, code Pred> {
  def : Pat<(atomic_hint_store<atomic_store_8, 1, Pred>
             GPR32:$data, (ro_Windexed8 GPR64sp:$addr, GPR32:$Rm, ro_Wextend8:$extend)),
            (ATOMIC_STORE_HINT_BroW GPR32:$data, GPR64sp:$addr, GPR32:$Rm, ro_Wextend8:$extend, (i32 1), (i32 Hint))>;
  def : Pat<(atomic_hint_store<atomic_store_16, 1, Pred>
             GPR32:$data, (ro_Windexed16 GPR64sp:$addr, GPR32:$Rm, ro_Wextend16:$extend)),
            (ATOMIC_STORE_HINT_HroW GPR32:$data, GPR64sp:$addr, GPR32:$Rm, ro_Wextend16:$extend, (i32 1), (i32 Hint))>;
  def : Pat<(atomic_hint_store<atomic_store_32, 1, Pred>
             GPR32:$data, (ro_Windexed32 GPR64sp:$addr, GPR32:$Rm, ro_Wextend32:$extend)),
            (ATOMIC_STORE_HINT_WroW GPR32:$data, GPR64sp:$addr, GPR32:$Rm, ro_Wextend32:$extend, (i32 1), (i32 Hint))>;
  def : Pat<(atomic_hint_store<atomic_store_64, 1, Pred>
             GPR64:$data, (ro_Windexed64 GPR64sp:$addr, GPR32:$Rm, ro_Wextend64:$extend)),
            (ATOMIC_STORE_HINT_XroW GPR64:$data, GPR64sp:$addr, GPR32:$Rm, ro_Wextend64:$extend, (i32 1), (i32 Hint))>;
  def : Pat<(atomic_hint_store<atomic_store_32, 1, Pred>
             (i32 (bitconvert (f32 FPR32Op:$data))), (ro_Windexed32 GPR64sp:$addr, GPR32:$Rm, ro_Wextend32:$extend)),
            (ATOMIC_STORE_HINT_SroW FPR32:$data, GPR64sp:$addr, GPR32:$Rm, ro_Wextend32:$extend, (i32 1), (i32 Hint))>;
  def : Pat<(atomic_hint_store<atomic_store_64, 1, Pred>
             (i64 (bitconvert (f64 FPR64Op:$data))), (ro_Windexed64 GPR64sp:$addr, GPR32:$Rm, ro_Wextend64:$extend)),
            (ATOMIC_STORE_HINT_DroW FPR64:$data, GPR64sp:$addr, GPR32:$Rm, ro_Wextend64:$extend, (i32 1), (i32 Hint))>;

  def : Pat<(atomic_hint_store<atomic_store_8, 1, Pred>
             GPR32:$data, (ro_Xindexed8 GPR64sp:$addr, GPR64:$Rm, ro_Xextend8:$extend)),
            (ATOMIC_STORE_HINT_BroX GPR32:$data, GPR64sp:$addr, GPR64:$Rm, ro_Xextend8:$extend, (i32 1), (i32 Hint))>;
  def : Pat<(atomic_hint_store<atomic_store_16, 1, Pred>
             GPR32:$data, (ro_Xindexed16 GPR64sp:$addr, GPR64:$Rm, ro_Xextend16:$extend)),
            (ATOMIC_STORE_HINT_HroX GPR32:$data, GPR64sp:$addr, GPR64:$Rm, ro_Xextend16:$extend, (i32 1), (i32 Hint))>;
  def : Pat<(atomic_hint_store<atomic_store_32, 1, Pred>
             GPR32:$data, (ro_Xindexed32 GPR64sp:$addr, GPR64:$Rm, ro_Xextend32:$extend)),
            (ATOMIC_STORE_HINT_WroX GPR32:$data, GPR64sp:$addr, GPR64:$Rm, ro_Xextend32:$extend, (i32 1), (i32 Hint))>;
  def : Pat<(atomic_hint_store<atomic_store_64, 1, Pred>
             GPR64:$data, (ro_Xindexed64 GPR64sp:$addr, GPR64:$Rm, ro_Xextend64:$extend)),
            (ATOMIC_STORE_HINT_XroX GPR64:$data, GPR64sp:$addr, GPR64:$Rm, ro_Xextend64:$extend, (i32 1), (i32 Hint))>;
  def : Pat<(atomic_hint_store<atomic_store_32, 1, Pred>
             (i32 (bitconvert (f32 FPR32Op:$data))), (ro_Xindexed32 GPR64sp:$addr, GPR64:$Rm, ro_Xextend32:$extend)),
            (ATOMIC_STORE_HINT_SroX FPR32:$data, GPR64sp:$addr, GPR64:$Rm, ro_Xextend32:$extend, (i32 1), (i32 Hint))>;
  def : Pat<(atomic_hint_store<atomic_store_64, 1, Pred>
             (i64 (bitconvert (f64 FPR64Op:$data))), (ro_Xindexed64 GPR64sp:$addr, GPR64:$Rm, ro_Xextend64:$extend)),
            (ATOMIC_STORE_HINT_DroX FPR64:$data, GPR64sp:$addr, GPR64:$Rm, ro_Xextend64:$extend, (i32 1), (i32 Hint))>;

  def : Pat<(atomic_hint_store<atomic_store_8, 1, Pred>
             GPR32:$data, (am_indexed8 GPR64sp:$addr, uimm12s1:$offset)),
            (ATOMIC_STORE_HINT_Bui GPR32:$data, GPR64sp:$addr, uimm12s1:$offset, (i32 1), (i32 Hint))>;
  def : Pat<(atomic_hint_store<atomic_store_16, 1, Pred>
             GPR32:$data, (am_indexed16 GPR64sp:$addr, uimm12s2:$offset)),
            (ATOMIC_STORE_HINT_Hui GPR32:$data, GPR64sp:$addr, uimm12s2:$offset, (i32 1), (i32 Hint))>;
  def : Pat<(atomic_hint_store<atomic_store_32, 1, Pred>
             GPR32:$data, (am_indexed32 GPR64sp:$addr, uimm12s4:$offset)),
            (ATOMIC_STORE_HINT_Wui GPR32:$data, GPR64sp:$addr, uimm12s4:$offset, (i32 1), (i32 Hint))>;
  def : Pat<(atomic_hint_store<atomic_store_64, 1, Pred>
             GPR64:$data, (am_indexed64 GPR64sp:$addr, uimm12s8:$offset)),
            (ATOMIC_STORE_HINT_Xui GPR64:$data, GPR64sp:$addr, uimm12s8:$offset, (i32 1), (i32 Hint))>;
  def : Pat<(atomic_hint_store<atomic_store_32, 1, Pred>
             (i32 (bitconvert (f32 FPR32Op:$data))), (am_indexed32 GPR64sp:$addr, uimm12s4:$offset)),
            (ATOMIC_STORE_HINT_Sui FPR32:$data, GPR64sp:$addr, uimm12s4:$offset, (i32 1), (i32 Hint))>;
  def : Pat<(atomic_hint_store<atomic_store_64, 1, Pred>
             (i64 (bitconvert (f64 FPR64Op:$data))), (am_indexed64 GPR64sp:$addr, uimm12s8:$offset)),
            (ATOMIC_STORE_HINT_Dui FPR64:$data, GPR64sp:$addr, uimm12s8:$offset, (i32 1), (i32 Hint))>;

  def : Pat<(atomic_hint_store<atomic_store_8, 1, Pred>
             GPR32:$data, (am_unscaled8 GPR64sp:$addr, simm9:$offset)),
            (ATOMIC_STORE_HINT_Bi GPR32:$data, GPR64sp:$addr, simm9:$offset, (i32 1), (i32 Hint))>;
  def : Pat<(atomic_hint_store<atomic_store_16, 1, Pred>
             GPR32:$data, (am_unscaled16 GPR64sp:$addr, simm9:$offset)),
            (ATOMIC_STORE_HINT_Hi GPR32:$data, GPR64sp:$addr, simm9:$offset, (i32 1), (i32 Hint))>;
  def : Pat<(atomic_hint_store<atomic_store_32, 1, Pred>
             GPR32:$data, (am_unscaled32 GPR64sp:$addr, simm9:$offset)),
            (ATOMIC_STORE_HINT_Wi GPR32:$data, GPR64sp:$addr, simm9:$offset, (i32 1), (i32 Hint))>;
  def : Pat<(atomic_hint_store<atomic_store_64, 1, Pred>
             GPR64:$data, (am_unscaled64 GPR64sp:$addr, simm9:$offset)),
            (ATOMIC_STORE_HINT_Xi GPR64:$data, GPR64sp:$addr, simm9:$offset, (i32 1), (i32 Hint))>;
  def : Pat<(atomic_hint_store<atomic_store_32, 1, Pred>
             (i32 (bitconvert (f32 FPR32Op:$data))), (am_unscaled32 GPR64sp:$addr, simm9:$offset)),
            (ATOMIC_STORE_HINT_Si FPR32:$data, GPR64sp:$addr, simm9:$offset, (i32 1), (i32 Hint))>;
  def : Pat<(atomic_hint_store<atomic_store_64, 1, Pred>
             (i64 (bitconvert (f64 FPR64Op:$data))), (am_unscaled64 GPR64sp:$addr, simm9:$offset)),
            (ATOMIC_STORE_HINT_Di FPR64:$data, GPR64sp:$addr, simm9:$offset, (i32 1), (i32 Hint))>;
}

multiclass AtomicHintPatterns<int Relaxed, int Hint, code Pred> {
  def : Pat<(atomic_hint_store<atomic_store_8,  Relaxed, Pred> GPR32:$data, GPR64sp:$addr),
            (ATOMIC_STORE_HINT_B GPR32:$data, GPR64sp:$addr, (i32 Relaxed), (i32 Hint))>;
  def : Pat<(atomic_hint_store<atomic_store_16, Relaxed, Pred> GPR32:$data, GPR64sp:$addr),
            (ATOMIC_STORE_HINT_H GPR32:$data, GPR64sp:$addr, (i32 Relaxed), (i32 Hint))>;
  def : Pat<(atomic_hint_store<atomic_store_32, Relaxed, Pred> GPR32:$data, GPR64sp:$addr),
            (ATOMIC_STORE_HINT_W GPR32:$data, GPR64sp:$addr, (i32 Relaxed), (i32 Hint))>;
  def : Pat<(atomic_hint_store<atomic_store_64, Relaxed, Pred> GPR64:$data, GPR64sp:$addr),
            (ATOMIC_STORE_HINT_X GPR64:$data, GPR64sp:$addr, (i32 Relaxed), (i32 Hint))>;
}

let AddedComplexity = 1, GISelShouldIgnore = 1 in {
  defm : AtomicHintPatternsAddrMode<48, [{ return isAtomicMemoryHint(N, AArch64MemoryHint::STSHH_KEEP); }]>;
  defm : AtomicHintPatternsAddrMode<49, [{ return isAtomicMemoryHint(N, AArch64MemoryHint::STSHH_STRM); }]>;
  defm : AtomicHintPatternsAddrMode<52, [{ return isAtomicMemoryHint(N, AArch64MemoryHint::STCPH); }]>;
  defm : AtomicHintPatternsAddrMode<50, [{ return isAtomicMemoryHint(N, AArch64MemoryHint::SHUH); }]>;
  defm : AtomicHintPatternsAddrMode<51, [{ return isAtomicMemoryHint(N, AArch64MemoryHint::SHUH_PH); }]>;

  defm : AtomicHintPatterns<1, 48, [{ return isAtomicMemoryHint(N, AArch64MemoryHint::STSHH_KEEP); }]>;
  defm : AtomicHintPatterns<0, 48, [{ return isAtomicMemoryHint(N, AArch64MemoryHint::STSHH_KEEP); }]>;
  defm : AtomicHintPatterns<1, 49, [{ return isAtomicMemoryHint(N, AArch64MemoryHint::STSHH_STRM); }]>;
  defm : AtomicHintPatterns<0, 49, [{ return isAtomicMemoryHint(N, AArch64MemoryHint::STSHH_STRM); }]>;
  defm : AtomicHintPatterns<1, 52, [{ return isAtomicMemoryHint(N, AArch64MemoryHint::STCPH); }]>;
  defm : AtomicHintPatterns<0, 52, [{ return isAtomicMemoryHint(N, AArch64MemoryHint::STCPH); }]>;
  defm : AtomicHintPatterns<1, 50, [{ return isAtomicMemoryHint(N, AArch64MemoryHint::SHUH); }]>;
  defm : AtomicHintPatterns<0, 50, [{ return isAtomicMemoryHint(N, AArch64MemoryHint::SHUH); }]>;
  defm : AtomicHintPatterns<1, 51, [{ return isAtomicMemoryHint(N, AArch64MemoryHint::SHUH_PH); }]>;
  defm : AtomicHintPatterns<0, 51, [{ return isAtomicMemoryHint(N, AArch64MemoryHint::SHUH_PH); }]>;
}

// Keep the hint and the LSE instruction together until assembly emission.
// The opcode operand lets all operations and orderings share these pseudos.
let Size = 8, isCodeGenOnly = 1, hasSideEffects = 1, mayLoad = 1,
    mayStore = 1 in {
  class BaseFetchHintPseudo<RegisterClass dsttype, RegisterClass srctype>
      : Pseudo<(outs dsttype:$result),
               (ins srctype:$data, GPR64sp:$addr, i32imm:$opcode,
                    i32imm:$hint), []>, Sched<[WriteAtomic]>;

  def ATOMIC_FETCH_HINT_W : BaseFetchHintPseudo<GPR32common, GPR32>;
  def ATOMIC_FETCH_HINT_X : BaseFetchHintPseudo<GPR64common, GPR64>;
}

class atomic_hint_fetch<PatFrag Base, code Pred>
  : PatFrag<(ops node:$ptr, node:$val),
            (Base node:$ptr, node:$val), Pred>;

// Pass the LSE opcode as an immediate so all operations and orderings can use
// the same two fetch pseudos.
class AtomicFetchOpcode<string Inst> : SDNodeXForm<imm,
  "return CurDAG->getTargetConstant(AArch64::" # Inst # ", SDLoc(N), MVT::i32);">;

multiclass AtomicFetchHintPatternsForOpcode<string Inst, string Op,
                                          RegisterClass RC, Instruction Pseudo> {
  defvar Base = !cast<PatFrag>(Op);
  defvar Opcode = AtomicFetchOpcode<Inst>;
  def : Pat<(atomic_hint_fetch<Base, [{ return isAtomicMemoryHint(N, AArch64MemoryHint::SHUH); }]>
             GPR64sp:$addr, RC:$data),
            (Pseudo RC:$data, GPR64sp:$addr, (Opcode (i32 0)), (i32 50))>;
  def : Pat<(atomic_hint_fetch<Base, [{ return isAtomicMemoryHint(N, AArch64MemoryHint::SHUH_PH); }]>
             GPR64sp:$addr, RC:$data),
            (Pseudo RC:$data, GPR64sp:$addr, (Opcode (i32 0)), (i32 51))>;
}

multiclass AtomicFetchHintPatternsOrd<string Inst, string Suffix, string Op,
                                    RegisterClass RC, Instruction Pseudo> {
  defm : AtomicFetchHintPatternsForOpcode<Inst # Suffix, Op # "_monotonic", RC, Pseudo>;
  defm : AtomicFetchHintPatternsForOpcode<Inst # "A" # Suffix, Op # "_acquire", RC, Pseudo>;
  defm : AtomicFetchHintPatternsForOpcode<Inst # "L" # Suffix, Op # "_release", RC, Pseudo>;
  defm : AtomicFetchHintPatternsForOpcode<Inst # "AL" # Suffix, Op # "_acq_rel", RC, Pseudo>;
  defm : AtomicFetchHintPatternsForOpcode<Inst # "AL" # Suffix, Op # "_seq_cst", RC, Pseudo>;
}

multiclass AtomicFetchHintPatterns<string Inst, string Op> {
  defm : AtomicFetchHintPatternsOrd<Inst, "X", Op # "_i64", GPR64, ATOMIC_FETCH_HINT_X>;
  defm : AtomicFetchHintPatternsOrd<Inst, "W", Op # "_i32", GPR32, ATOMIC_FETCH_HINT_W>;
  defm : AtomicFetchHintPatternsOrd<Inst, "H", Op # "_i16", GPR32, ATOMIC_FETCH_HINT_W>;
  defm : AtomicFetchHintPatternsOrd<Inst, "B", Op # "_i8", GPR32, ATOMIC_FETCH_HINT_W>;
}

// SelectionDAG lowers SUB to ADD with a negated value and AND to CLR with a
// complemented value. Hinted atomics use SelectionDAG, so separate SUB/AND
// patterns are not needed here (unlike the GlobalISel patterns below).
let Predicates = [HasLSE], AddedComplexity = 1 in {
  defm : AtomicFetchHintPatterns<"LDADD", "atomic_load_add">;
  defm : AtomicFetchHintPatterns<"LDSET", "atomic_load_or">;
  defm : AtomicFetchHintPatterns<"LDEOR", "atomic_load_xor">;
  defm : AtomicFetchHintPatterns<"LDCLR", "atomic_load_clr">;
}

//===----------------------------------
// Low-level exclusive operations
//===----------------------------------

// Load-exclusives.

def ldxr_1 : PatFrag<(ops node:$ptr), (int_aarch64_ldxr node:$ptr), [{
  return cast<MemIntrinsicSDNode>(N)->getMemoryVT() == MVT::i8;
}]> {
  let GISelPredicateCode = [{ return isLoadStoreOfNumBytes(MI, 1); }];
}

def ldxr_2 : PatFrag<(ops node:$ptr), (int_aarch64_ldxr node:$ptr), [{
  return cast<MemIntrinsicSDNode>(N)->getMemoryVT() == MVT::i16;
}]> {
  let GISelPredicateCode = [{ return isLoadStoreOfNumBytes(MI, 2); }];
}

def ldxr_4 : PatFrag<(ops node:$ptr), (int_aarch64_ldxr node:$ptr), [{
  return cast<MemIntrinsicSDNode>(N)->getMemoryVT() == MVT::i32;
}]> {
  let GISelPredicateCode = [{ return isLoadStoreOfNumBytes(MI, 4); }];
}

def ldxr_8 : PatFrag<(ops node:$ptr), (int_aarch64_ldxr node:$ptr), [{
  return cast<MemIntrinsicSDNode>(N)->getMemoryVT() == MVT::i64;
}]> {
  let GISelPredicateCode = [{ return isLoadStoreOfNumBytes(MI, 8); }];
}

def : Pat<(ldxr_1 GPR64sp:$addr),
          (SUBREG_TO_REG (LDXRB GPR64sp:$addr), sub_32)>;
def : Pat<(ldxr_2 GPR64sp:$addr),
          (SUBREG_TO_REG (LDXRH GPR64sp:$addr), sub_32)>;
def : Pat<(ldxr_4 GPR64sp:$addr),
          (SUBREG_TO_REG (LDXRW GPR64sp:$addr), sub_32)>;
def : Pat<(ldxr_8 GPR64sp:$addr), (LDXRX GPR64sp:$addr)>;

def : Pat<(and (ldxr_1 GPR64sp:$addr), 0xff),
          (SUBREG_TO_REG (LDXRB GPR64sp:$addr), sub_32)>;
def : Pat<(and (ldxr_2 GPR64sp:$addr), 0xffff),
          (SUBREG_TO_REG (LDXRH GPR64sp:$addr), sub_32)>;
def : Pat<(and (ldxr_4 GPR64sp:$addr), 0xffffffff),
          (SUBREG_TO_REG (LDXRW GPR64sp:$addr), sub_32)>;

// Load-exclusives.

def ldaxr_1 : PatFrag<(ops node:$ptr), (int_aarch64_ldaxr node:$ptr), [{
  return cast<MemIntrinsicSDNode>(N)->getMemoryVT() == MVT::i8;
}]> {
  let GISelPredicateCode = [{ return isLoadStoreOfNumBytes(MI, 1); }];
}

def ldaxr_2 : PatFrag<(ops node:$ptr), (int_aarch64_ldaxr node:$ptr), [{
  return cast<MemIntrinsicSDNode>(N)->getMemoryVT() == MVT::i16;
}]> {
  let GISelPredicateCode = [{ return isLoadStoreOfNumBytes(MI, 2); }];
}

def ldaxr_4 : PatFrag<(ops node:$ptr), (int_aarch64_ldaxr node:$ptr), [{
  return cast<MemIntrinsicSDNode>(N)->getMemoryVT() == MVT::i32;
}]> {
  let GISelPredicateCode = [{ return isLoadStoreOfNumBytes(MI, 4); }];
}

def ldaxr_8 : PatFrag<(ops node:$ptr), (int_aarch64_ldaxr node:$ptr), [{
  return cast<MemIntrinsicSDNode>(N)->getMemoryVT() == MVT::i64;
}]> {
  let GISelPredicateCode = [{ return isLoadStoreOfNumBytes(MI, 8); }];
}

def : Pat<(ldaxr_1 GPR64sp:$addr),
          (SUBREG_TO_REG (LDAXRB GPR64sp:$addr), sub_32)>;
def : Pat<(ldaxr_2 GPR64sp:$addr),
          (SUBREG_TO_REG (LDAXRH GPR64sp:$addr), sub_32)>;
def : Pat<(ldaxr_4 GPR64sp:$addr),
          (SUBREG_TO_REG (LDAXRW GPR64sp:$addr), sub_32)>;
def : Pat<(ldaxr_8 GPR64sp:$addr), (LDAXRX GPR64sp:$addr)>;

def : Pat<(and (ldaxr_1 GPR64sp:$addr), 0xff),
          (SUBREG_TO_REG (LDAXRB GPR64sp:$addr), sub_32)>;
def : Pat<(and (ldaxr_2 GPR64sp:$addr), 0xffff),
          (SUBREG_TO_REG (LDAXRH GPR64sp:$addr), sub_32)>;
def : Pat<(and (ldaxr_4 GPR64sp:$addr), 0xffffffff),
          (SUBREG_TO_REG (LDAXRW GPR64sp:$addr), sub_32)>;

// Store-exclusives.

def stxr_1 : PatFrag<(ops node:$val, node:$ptr),
                     (int_aarch64_stxr node:$val, node:$ptr), [{
  return cast<MemIntrinsicSDNode>(N)->getMemoryVT() == MVT::i8;
}]> {
  let GISelPredicateCode = [{ return isLoadStoreOfNumBytes(MI, 1); }];
}

def stxr_2 : PatFrag<(ops node:$val, node:$ptr),
                     (int_aarch64_stxr node:$val, node:$ptr), [{
  return cast<MemIntrinsicSDNode>(N)->getMemoryVT() == MVT::i16;
}]> {
  let GISelPredicateCode = [{ return isLoadStoreOfNumBytes(MI, 2); }];
}

def stxr_4 : PatFrag<(ops node:$val, node:$ptr),
                     (int_aarch64_stxr node:$val, node:$ptr), [{
  return cast<MemIntrinsicSDNode>(N)->getMemoryVT() == MVT::i32;
}]> {
  let GISelPredicateCode = [{ return isLoadStoreOfNumBytes(MI, 4); }];
}

def stxr_8 : PatFrag<(ops node:$val, node:$ptr),
                     (int_aarch64_stxr node:$val, node:$ptr), [{
  return cast<MemIntrinsicSDNode>(N)->getMemoryVT() == MVT::i64;
}]> {
  let GISelPredicateCode = [{ return isLoadStoreOfNumBytes(MI, 8); }];
}


def : Pat<(stxr_1 GPR64:$val, GPR64sp:$addr),
          (STXRB (EXTRACT_SUBREG GPR64:$val, sub_32), GPR64sp:$addr)>;
def : Pat<(stxr_2 GPR64:$val, GPR64sp:$addr),
          (STXRH (EXTRACT_SUBREG GPR64:$val, sub_32), GPR64sp:$addr)>;
def : Pat<(stxr_4 GPR64:$val, GPR64sp:$addr),
          (STXRW (EXTRACT_SUBREG GPR64:$val, sub_32), GPR64sp:$addr)>;
def : Pat<(stxr_8 GPR64:$val, GPR64sp:$addr),
          (STXRX GPR64:$val, GPR64sp:$addr)>;

def : Pat<(stxr_1 (zext (and GPR32:$val, 0xff)), GPR64sp:$addr),
          (STXRB GPR32:$val, GPR64sp:$addr)>;
def : Pat<(stxr_2 (zext (and GPR32:$val, 0xffff)), GPR64sp:$addr),
          (STXRH GPR32:$val, GPR64sp:$addr)>;
def : Pat<(stxr_4 (zext GPR32:$val), GPR64sp:$addr),
          (STXRW GPR32:$val, GPR64sp:$addr)>;

def : Pat<(stxr_1 (and GPR64:$val, 0xff), GPR64sp:$addr),
          (STXRB (EXTRACT_SUBREG GPR64:$val, sub_32), GPR64sp:$addr)>;
def : Pat<(stxr_2 (and GPR64:$val, 0xffff), GPR64sp:$addr),
          (STXRH (EXTRACT_SUBREG GPR64:$val, sub_32), GPR64sp:$addr)>;
def : Pat<(stxr_4 (and GPR64:$val, 0xffffffff), GPR64sp:$addr),
          (STXRW (EXTRACT_SUBREG GPR64:$val, sub_32), GPR64sp:$addr)>;

// Store-release-exclusives.

def stlxr_1 : PatFrag<(ops node:$val, node:$ptr),
                     (int_aarch64_stlxr node:$val, node:$ptr), [{
  return cast<MemIntrinsicSDNode>(N)->getMemoryVT() == MVT::i8;
}]> {
  let GISelPredicateCode = [{ return isLoadStoreOfNumBytes(MI, 1); }];
}

def stlxr_2 : PatFrag<(ops node:$val, node:$ptr),
                     (int_aarch64_stlxr node:$val, node:$ptr), [{
  return cast<MemIntrinsicSDNode>(N)->getMemoryVT() == MVT::i16;
}]> {
  let GISelPredicateCode = [{ return isLoadStoreOfNumBytes(MI, 2); }];
}

def stlxr_4 : PatFrag<(ops node:$val, node:$ptr),
                     (int_aarch64_stlxr node:$val, node:$ptr), [{
  return cast<MemIntrinsicSDNode>(N)->getMemoryVT() == MVT::i32;
}]> {
  let GISelPredicateCode = [{ return isLoadStoreOfNumBytes(MI, 4); }];
}

def stlxr_8 : PatFrag<(ops node:$val, node:$ptr),
                     (int_aarch64_stlxr node:$val, node:$ptr), [{
  return cast<MemIntrinsicSDNode>(N)->getMemoryVT() == MVT::i64;
}]> {
  let GISelPredicateCode = [{ return isLoadStoreOfNumBytes(MI, 8); }];
}


def : Pat<(stlxr_1 GPR64:$val, GPR64sp:$addr),
          (STLXRB (EXTRACT_SUBREG GPR64:$val, sub_32), GPR64sp:$addr)>;
def : Pat<(stlxr_2 GPR64:$val, GPR64sp:$addr),
          (STLXRH (EXTRACT_SUBREG GPR64:$val, sub_32), GPR64sp:$addr)>;
def : Pat<(stlxr_4 GPR64:$val, GPR64sp:$addr),
          (STLXRW (EXTRACT_SUBREG GPR64:$val, sub_32), GPR64sp:$addr)>;
def : Pat<(stlxr_8 GPR64:$val, GPR64sp:$addr),
          (STLXRX GPR64:$val, GPR64sp:$addr)>;

def : Pat<(stlxr_1 (zext (and GPR32:$val, 0xff)), GPR64sp:$addr),
          (STLXRB GPR32:$val, GPR64sp:$addr)>;
def : Pat<(stlxr_2 (zext (and GPR32:$val, 0xffff)), GPR64sp:$addr),
          (STLXRH GPR32:$val, GPR64sp:$addr)>;
def : Pat<(stlxr_4 (zext GPR32:$val), GPR64sp:$addr),
          (STLXRW GPR32:$val, GPR64sp:$addr)>;

def : Pat<(stlxr_1 (and GPR64:$val, 0xff), GPR64sp:$addr),
          (STLXRB (EXTRACT_SUBREG GPR64:$val, sub_32), GPR64sp:$addr)>;
def : Pat<(stlxr_2 (and GPR64:$val, 0xffff), GPR64sp:$addr),
          (STLXRH (EXTRACT_SUBREG GPR64:$val, sub_32), GPR64sp:$addr)>;
def : Pat<(stlxr_4 (and GPR64:$val, 0xffffffff), GPR64sp:$addr),
          (STLXRW (EXTRACT_SUBREG GPR64:$val, sub_32), GPR64sp:$addr)>;


// And clear exclusive. The (int_aarch64_clrex imm) pattern is defined on the
// CLREX instruction in AArch64InstrInfo.td.

//===----------------------------------
// Atomic cmpxchg for -O0
//===----------------------------------

// The fast register allocator used during -O0 inserts spills to cover any VRegs
// live across basic block boundaries. When this happens between an LDXR and an
// STXR it can clear the exclusive monitor, causing all cmpxchg attempts to
// fail.

// Unfortunately, this means we have to have an alternative (expanded
// post-regalloc) path for -O0 compilations. Fortunately this path can be
// significantly more naive than the standard expansion: we conservatively
// assume seq_cst, strong cmpxchg and omit clrex on failure.

let Constraints = "@earlyclobber $Rd,@earlyclobber $scratch",
    mayLoad = 1, mayStore = 1 in {
def CMP_SWAP_8 : Pseudo<(outs GPR32:$Rd, GPR32:$scratch),
                        (ins GPR64:$addr, GPR32:$desired, GPR32:$new), []>,
                 Sched<[WriteAtomic]>;

def CMP_SWAP_16 : Pseudo<(outs GPR32:$Rd, GPR32:$scratch),
                         (ins GPR64:$addr, GPR32:$desired, GPR32:$new), []>,
                  Sched<[WriteAtomic]>;

def CMP_SWAP_32 : Pseudo<(outs GPR32:$Rd, GPR32:$scratch),
                         (ins GPR64:$addr, GPR32:$desired, GPR32:$new), []>,
                  Sched<[WriteAtomic]>;

def CMP_SWAP_64 : Pseudo<(outs GPR64:$Rd, GPR32:$scratch),
                         (ins GPR64:$addr, GPR64:$desired, GPR64:$new), []>,
                  Sched<[WriteAtomic]>;
}

let Constraints = "@earlyclobber $RdLo,@earlyclobber $RdHi,@earlyclobber $scratch",
    mayLoad = 1, mayStore = 1 in {
class cmp_swap_128 : Pseudo<(outs GPR64common:$RdLo, GPR64common:$RdHi,
                                  GPR32common:$scratch),
                           (ins GPR64:$addr, GPR64:$desiredLo, GPR64:$desiredHi,
                                GPR64:$newLo, GPR64:$newHi), []>,
                     Sched<[WriteAtomic]>;
def CMP_SWAP_128 : cmp_swap_128;
def CMP_SWAP_128_RELEASE : cmp_swap_128;
def CMP_SWAP_128_ACQUIRE : cmp_swap_128;
def CMP_SWAP_128_MONOTONIC : cmp_swap_128;
}

// v8.1 Atomic instructions:
let Predicates = [HasLSE] in {
  defm : LDOPregister_patterns<"LDADD", "atomic_load_add">;
  defm : LDOPregister_patterns<"LDSET", "atomic_load_or">;
  defm : LDOPregister_patterns<"LDEOR", "atomic_load_xor">;
  defm : LDOPregister_patterns<"LDCLR", "atomic_load_clr">;
  defm : LDOPregister_patterns<"LDSMAX", "atomic_load_max">;
  defm : LDOPregister_patterns<"LDSMIN", "atomic_load_min">;
  defm : LDOPregister_patterns<"LDUMAX", "atomic_load_umax">;
  defm : LDOPregister_patterns<"LDUMIN", "atomic_load_umin">;
  defm : LDOPregister_patterns<"SWP", "atomic_swap">;
  defm : CASregister_patterns<"CAS", "atomic_cmp_swap">;

  // These two patterns are only needed for global isel, selection dag isel
  // converts atomic load-sub into a sub and atomic load-add, and likewise for
  // and -> clr.
  defm : LDOPregister_patterns_mod<"LDADD", "atomic_load_sub", "SUB">;
  defm : LDOPregister_patterns_mod<"LDCLR", "atomic_load_and", "ORN">;
}

defm atomic_load_fadd  : binary_atomic_op_fp<atomic_load_fadd>;
defm atomic_load_fmin  : binary_atomic_op_fp<atomic_load_fmin>;
defm atomic_load_fmax  : binary_atomic_op_fp<atomic_load_fmax>;

defm atomic_load_fminimum  : binary_atomic_op_fp<atomic_load_fminimum>;
defm atomic_load_fmaximum  : binary_atomic_op_fp<atomic_load_fmaximum>;

let Predicates = [HasLSFE] in {
  defm : LDFPOPregister_patterns<"LDFADD",   "atomic_load_fadd">;
  defm : LDFPOPregister_patterns<"LDFMAXNM", "atomic_load_fmax">;
  defm : LDFPOPregister_patterns<"LDFMINNM", "atomic_load_fmin">;
  defm : LDFPOPregister_patterns<"LDFMAX",   "atomic_load_fmaximum">;
  defm : LDFPOPregister_patterns<"LDFMIN",   "atomic_load_fminimum">;

  defm : LDBFPOPregister_patterns<"LDBFADD",   "atomic_load_fadd">;
  defm : LDBFPOPregister_patterns<"LDBFMAXNM", "atomic_load_fmax">;
  defm : LDBFPOPregister_patterns<"LDBFMINNM", "atomic_load_fmin">;
  defm : LDBFPOPregister_patterns<"LDBFMAX",   "atomic_load_fmaximum">;
  defm : LDBFPOPregister_patterns<"LDBFMIN",   "atomic_load_fminimum">;
}

// Unconditional patterns for the __cas* MSVC builtins to emit CAS* regardless
// of the LSE subtarget feature.  cas{b,h} use only the low bits of the
// comparison register, so the zero extension masking emitted by CodeGen
// (zext i8/i16 -> i32 -> 'and w,w,#mask') is redundant.
def : Pat<(i32 (int_aarch64_cas8  GPR64sp:$Rn,
               (and GPR32:$Rs, (i32 255)),   (and GPR32:$Rt, (i32 255)))),
          (CASB_cg GPR32:$Rs, GPR32:$Rt, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_cas8  GPR64sp:$Rn, GPR32:$Rs, GPR32:$Rt)),
          (CASB_cg GPR32:$Rs, GPR32:$Rt, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_cas16 GPR64sp:$Rn,
               (and GPR32:$Rs, (i32 65535)), (and GPR32:$Rt, (i32 65535)))),
          (CASH_cg GPR32:$Rs, GPR32:$Rt, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_cas16 GPR64sp:$Rn, GPR32:$Rs, GPR32:$Rt)),
          (CASH_cg GPR32:$Rs, GPR32:$Rt, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_cas32 GPR64sp:$Rn, GPR32:$Rs, GPR32:$Rt)),
          (CASW_cg GPR32:$Rs, GPR32:$Rt, GPR64sp:$Rn)>;
def : Pat<(i64 (int_aarch64_cas64 GPR64sp:$Rn, GPR64:$Rs, GPR64:$Rt)),
          (CASX_cg GPR64:$Rs, GPR64:$Rt, GPR64sp:$Rn)>;

// Unconditional patterns for the __casa* MSVC builtins (acquire ordering).
def : Pat<(i32 (int_aarch64_casa8  GPR64sp:$Rn,
               (and GPR32:$Rs, (i32 255)),   (and GPR32:$Rt, (i32 255)))),
          (CASAB_cg GPR32:$Rs, GPR32:$Rt, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_casa8  GPR64sp:$Rn, GPR32:$Rs, GPR32:$Rt)),
          (CASAB_cg GPR32:$Rs, GPR32:$Rt, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_casa16 GPR64sp:$Rn,
               (and GPR32:$Rs, (i32 65535)), (and GPR32:$Rt, (i32 65535)))),
          (CASAH_cg GPR32:$Rs, GPR32:$Rt, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_casa16 GPR64sp:$Rn, GPR32:$Rs, GPR32:$Rt)),
          (CASAH_cg GPR32:$Rs, GPR32:$Rt, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_casa32 GPR64sp:$Rn, GPR32:$Rs, GPR32:$Rt)),
          (CASAW_cg GPR32:$Rs, GPR32:$Rt, GPR64sp:$Rn)>;
def : Pat<(i64 (int_aarch64_casa64 GPR64sp:$Rn, GPR64:$Rs, GPR64:$Rt)),
          (CASAX_cg GPR64:$Rs, GPR64:$Rt, GPR64sp:$Rn)>;

// Unconditional patterns for the __casl* MSVC builtins (release ordering).
def : Pat<(i32 (int_aarch64_casl8  GPR64sp:$Rn,
               (and GPR32:$Rs, (i32 255)),   (and GPR32:$Rt, (i32 255)))),
          (CASLB_cg GPR32:$Rs, GPR32:$Rt, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_casl8  GPR64sp:$Rn, GPR32:$Rs, GPR32:$Rt)),
          (CASLB_cg GPR32:$Rs, GPR32:$Rt, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_casl16 GPR64sp:$Rn,
               (and GPR32:$Rs, (i32 65535)), (and GPR32:$Rt, (i32 65535)))),
          (CASLH_cg GPR32:$Rs, GPR32:$Rt, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_casl16 GPR64sp:$Rn, GPR32:$Rs, GPR32:$Rt)),
          (CASLH_cg GPR32:$Rs, GPR32:$Rt, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_casl32 GPR64sp:$Rn, GPR32:$Rs, GPR32:$Rt)),
          (CASLW_cg GPR32:$Rs, GPR32:$Rt, GPR64sp:$Rn)>;
def : Pat<(i64 (int_aarch64_casl64 GPR64sp:$Rn, GPR64:$Rs, GPR64:$Rt)),
          (CASLX_cg GPR64:$Rs, GPR64:$Rt, GPR64sp:$Rn)>;

// Unconditional patterns for the __casal* MSVC builtins (acquire/release ordering).
def : Pat<(i32 (int_aarch64_casal8  GPR64sp:$Rn,
               (and GPR32:$Rs, (i32 255)),   (and GPR32:$Rt, (i32 255)))),
          (CASALB_cg GPR32:$Rs, GPR32:$Rt, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_casal8  GPR64sp:$Rn, GPR32:$Rs, GPR32:$Rt)),
          (CASALB_cg GPR32:$Rs, GPR32:$Rt, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_casal16 GPR64sp:$Rn,
               (and GPR32:$Rs, (i32 65535)), (and GPR32:$Rt, (i32 65535)))),
          (CASALH_cg GPR32:$Rs, GPR32:$Rt, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_casal16 GPR64sp:$Rn, GPR32:$Rs, GPR32:$Rt)),
          (CASALH_cg GPR32:$Rs, GPR32:$Rt, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_casal32 GPR64sp:$Rn, GPR32:$Rs, GPR32:$Rt)),
          (CASALW_cg GPR32:$Rs, GPR32:$Rt, GPR64sp:$Rn)>;
def : Pat<(i64 (int_aarch64_casal64 GPR64sp:$Rn, GPR64:$Rs, GPR64:$Rt)),
          (CASALX_cg GPR64:$Rs, GPR64:$Rt, GPR64sp:$Rn)>;

// Unconditional patterns for the __swp* MSVC builtins (no ordering).
// As with swp{b,h}, the zero-extension mask may survive or be eliminated by the
// DAG combiner, so both masked and plain forms are needed.
def : Pat<(i32 (int_aarch64_swp8  GPR64sp:$Rn, (and GPR32:$Rs, (i32 255)))),
          (SWPB_cg GPR32:$Rs, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_swp8  GPR64sp:$Rn, GPR32:$Rs)),
          (SWPB_cg GPR32:$Rs, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_swp16 GPR64sp:$Rn, (and GPR32:$Rs, (i32 65535)))),
          (SWPH_cg GPR32:$Rs, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_swp16 GPR64sp:$Rn, GPR32:$Rs)),
          (SWPH_cg GPR32:$Rs, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_swp32 GPR64sp:$Rn, GPR32:$Rs)),
          (SWPW_cg GPR32:$Rs, GPR64sp:$Rn)>;
def : Pat<(i64 (int_aarch64_swp64 GPR64sp:$Rn, GPR64:$Rs)),
          (SWPX_cg GPR64:$Rs, GPR64sp:$Rn)>;

def : Pat<(i32 (int_aarch64_swpa8  GPR64sp:$Rn, (and GPR32:$Rs, (i32 255)))),
          (SWPAB_cg GPR32:$Rs, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_swpa8  GPR64sp:$Rn, GPR32:$Rs)),
          (SWPAB_cg GPR32:$Rs, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_swpa16 GPR64sp:$Rn, (and GPR32:$Rs, (i32 65535)))),
          (SWPAH_cg GPR32:$Rs, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_swpa16 GPR64sp:$Rn, GPR32:$Rs)),
          (SWPAH_cg GPR32:$Rs, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_swpa32 GPR64sp:$Rn, GPR32:$Rs)),
          (SWPAW_cg GPR32:$Rs, GPR64sp:$Rn)>;
def : Pat<(i64 (int_aarch64_swpa64 GPR64sp:$Rn, GPR64:$Rs)),
          (SWPAX_cg GPR64:$Rs, GPR64sp:$Rn)>;

def : Pat<(i32 (int_aarch64_swpl8  GPR64sp:$Rn, (and GPR32:$Rs, (i32 255)))),
          (SWPLB_cg GPR32:$Rs, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_swpl8  GPR64sp:$Rn, GPR32:$Rs)),
          (SWPLB_cg GPR32:$Rs, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_swpl16 GPR64sp:$Rn, (and GPR32:$Rs, (i32 65535)))),
          (SWPLH_cg GPR32:$Rs, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_swpl16 GPR64sp:$Rn, GPR32:$Rs)),
          (SWPLH_cg GPR32:$Rs, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_swpl32 GPR64sp:$Rn, GPR32:$Rs)),
          (SWPLW_cg GPR32:$Rs, GPR64sp:$Rn)>;
def : Pat<(i64 (int_aarch64_swpl64 GPR64sp:$Rn, GPR64:$Rs)),
          (SWPLX_cg GPR64:$Rs, GPR64sp:$Rn)>;

def : Pat<(i32 (int_aarch64_swpal8  GPR64sp:$Rn, (and GPR32:$Rs, (i32 255)))),
          (SWPALB_cg GPR32:$Rs, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_swpal8  GPR64sp:$Rn, GPR32:$Rs)),
          (SWPALB_cg GPR32:$Rs, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_swpal16 GPR64sp:$Rn, (and GPR32:$Rs, (i32 65535)))),
          (SWPALH_cg GPR32:$Rs, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_swpal16 GPR64sp:$Rn, GPR32:$Rs)),
          (SWPALH_cg GPR32:$Rs, GPR64sp:$Rn)>;
def : Pat<(i32 (int_aarch64_swpal32 GPR64sp:$Rn, GPR32:$Rs)),
          (SWPALW_cg GPR32:$Rs, GPR64sp:$Rn)>;
def : Pat<(i64 (int_aarch64_swpal64 GPR64sp:$Rn, GPR64:$Rs)),
          (SWPALX_cg GPR64:$Rs, GPR64sp:$Rn)>;

// v8.9a/v9.4a FEAT_LRCPC patterns
let Predicates = [HasRCPC3, HasNEON] in {
  def : Pat<(bf16 (acquiring_load<atomic_load_nonext_bf16> GPR64sp:$Rn)),
            (LDAPURhi GPR64sp:$Rn, (i64 0))>;
  def : Pat<(bf16 (acquiring_load<atomic_load_nonext_bf16>
                  (am_unscaled16 GPR64sp:$Rn, simm9:$offset))),
            (LDAPURhi GPR64sp:$Rn, simm9:$offset)>;

  def : Pat<(f16 (acquiring_load<atomic_load_nonext_f16> GPR64sp:$Rn)),
            (LDAPURhi GPR64sp:$Rn, (i64 0))>;
  def : Pat<(f16 (acquiring_load<atomic_load_nonext_f16>
                 (am_unscaled16 GPR64sp:$Rn, simm9:$offset))),
            (LDAPURhi GPR64sp:$Rn, simm9:$offset)>;

  def : Pat<(f32 (acquiring_load<atomic_load_nonext_f32> GPR64sp:$Rn)),
            (LDAPURsi GPR64sp:$Rn, (i64 0))>;
  def : Pat<(f32 (acquiring_load<atomic_load_nonext_f32>
                 (am_unscaled32 GPR64sp:$Rn, simm9:$offset))),
            (LDAPURsi GPR64sp:$Rn, simm9:$offset)>;

  def : Pat<(f64 (acquiring_load<atomic_load_nonext_f64> GPR64sp:$Rn)),
            (LDAPURdi GPR64sp:$Rn, (i64 0))>;
  def : Pat<(f64 (acquiring_load<atomic_load_nonext_f64>
                 (am_unscaled64 GPR64sp:$Rn, simm9:$offset))),
            (LDAPURdi GPR64sp:$Rn, simm9:$offset)>;

  def : Pat<(releasing_store<atomic_store_bf16> GPR64sp:$Rn,
                  (bf16 FPR16:$val)),
            (STLURhi FPR16:$val, GPR64sp:$Rn, (i64 0))>;
  def : Pat<(releasing_store<atomic_store_bf16>
                 (am_unscaled16 GPR64sp:$Rn, simm9:$offset),
                 (bf16 FPR16:$val)),
            (STLURhi FPR16:$val, GPR64sp:$Rn, simm9:$offset)>;
  def : Pat<(releasing_store<atomic_store_f16> GPR64sp:$Rn,
                  (f16 FPR16:$val)),
            (STLURhi FPR16:$val, GPR64sp:$Rn, (i64 0))>;
  def : Pat<(releasing_store<atomic_store_f16>
                 (am_unscaled16 GPR64sp:$Rn, simm9:$offset),
                 (f16 FPR16:$val)),
            (STLURhi FPR16:$val, GPR64sp:$Rn, simm9:$offset)>;
  def : Pat<(releasing_store<atomic_store_f32> GPR64sp:$Rn,
                  (f32 FPR32:$val)),
            (STLURsi FPR32:$val, GPR64sp:$Rn, (i64 0))>;
  def : Pat<(releasing_store<atomic_store_f32>
                 (am_unscaled32 GPR64sp:$Rn, simm9:$offset),
                 (f32 FPR32:$val)),
            (STLURsi FPR32:$val, GPR64sp:$Rn, simm9:$offset)>;
  def : Pat<(releasing_store<atomic_store_f64> GPR64sp:$Rn,
                  (f64 FPR64:$val)),
            (STLURdi FPR64:$val, GPR64sp:$Rn, (i64 0))>;
  def : Pat<(releasing_store<atomic_store_f64>
                 (am_unscaled64 GPR64sp:$Rn, simm9:$offset),
                 (f64 FPR64:$val)),
            (STLURdi FPR64:$val, GPR64sp:$Rn, simm9:$offset)>;

  // LDAP1 loads
  def : Pat<(vector_insert (v2i64 VecListOne128:$Rd),
                (i64 (acquiring_load<atomic_load_nonext_64> GPR64sp:$Rn)), (i64 VectorIndexD:$idx)),
            (LDAP1 VecListOne128:$Rd, VectorIndexD:$idx, GPR64sp:$Rn)>;
  def : Pat<(vector_insert (v2f64 VecListOne128:$Rd),
                (f64 (bitconvert (i64 (acquiring_load<atomic_load_nonext_64> GPR64sp:$Rn)))), (i64 VectorIndexD:$idx)),
            (LDAP1 VecListOne128:$Rd, VectorIndexD:$idx, GPR64sp:$Rn)>;
  def : Pat<(vector_insert (v2f64 VecListOne128:$Rd),
                (f64 (acquiring_load<atomic_load_nonext_f64> GPR64sp:$Rn)),
                (i64 VectorIndexD:$idx)),
            (LDAP1 VecListOne128:$Rd, VectorIndexD:$idx, GPR64sp:$Rn)>;
  def : Pat<(v1i64 (scalar_to_vector_v1f64
                (i64 (acquiring_load<atomic_load_nonext_64> GPR64sp:$Rn)))),
            (EXTRACT_SUBREG (LDAP1 (v2i64 (IMPLICIT_DEF)), (i64 0), GPR64sp:$Rn), dsub)>;
  def : Pat<(v1f64 (scalar_to_vector_v1f64
                (f64 (bitconvert (i64 (acquiring_load<atomic_load_nonext_64> GPR64sp:$Rn)))))),
            (EXTRACT_SUBREG (LDAP1 (v2f64 (IMPLICIT_DEF)), (i64 0), GPR64sp:$Rn), dsub)>;
  def : Pat<(v1f64 (scalar_to_vector_v1f64
                (f64 (acquiring_load<atomic_load_nonext_f64> GPR64sp:$Rn)))),
            (EXTRACT_SUBREG (LDAP1 (v2f64 (IMPLICIT_DEF)), (i64 0),
                             GPR64sp:$Rn), dsub)>;

  // STL1 stores
  def : Pat<(releasing_store<atomic_store_64> GPR64sp:$Rn,
                (i64 (vector_extract (v2i64 VecListOne128:$Vt), VectorIndexD:$idx))),
            (STL1 VecListOne128:$Vt, VectorIndexD:$idx, GPR64sp:$Rn)>;
  def : Pat<(releasing_store<atomic_store_64> GPR64sp:$Rn,
                (i64 (bitconvert (f64 (vector_extract (v2f64 VecListOne128:$Vt), VectorIndexD:$idx))))),
            (STL1 VecListOne128:$Vt, VectorIndexD:$idx, GPR64sp:$Rn)>;
  def : Pat<(releasing_store<atomic_store_f64> GPR64sp:$Rn,
                (f64 (vector_extract (v2f64 VecListOne128:$Vt),
                                     VectorIndexD:$idx))),
            (STL1 VecListOne128:$Vt, VectorIndexD:$idx, GPR64sp:$Rn)>;
  // The v1i64 version of the vldap1_lane_* intrinsic is represented as a
  // vector_insert -> vector_extract -> atomic store sequence, which is captured
  // by the patterns above. We only need to cover the v1f64 case manually.
  def : Pat<(releasing_store<atomic_store_64> GPR64sp:$Rn,
                (i64 (bitconvert (v1f64 VecListOne64:$Vt)))),
            (STL1 (SUBREG_TO_REG VecListOne64:$Vt, dsub), (i64 0), GPR64sp:$Rn)>;
  def : Pat<(releasing_store<atomic_store_f64> GPR64sp:$Rn,
                (f64 (bitconvert (v1f64 VecListOne64:$Vt)))),
            (STL1 (SUBREG_TO_REG VecListOne64:$Vt, dsub), (i64 0),
                  GPR64sp:$Rn)>;
}

// v8.4a FEAT_LRCPC2 patterns
let Predicates = [HasRCPC_IMMO, UseLDAPUR] in {
  // Load-Acquire RCpc Register unscaled loads
  def : Pat<(acquiring_load<atomic_load_azext_8>
               (am_unscaled8 GPR64sp:$Rn, simm9:$offset)),
          (LDAPURBi GPR64sp:$Rn, simm9:$offset)>;
  def : Pat<(acquiring_load<atomic_load_azext_16>
               (am_unscaled16 GPR64sp:$Rn, simm9:$offset)),
          (LDAPURHi GPR64sp:$Rn, simm9:$offset)>;
  def : Pat<(acquiring_load<atomic_load_nonext_32>
               (am_unscaled32 GPR64sp:$Rn, simm9:$offset)),
          (LDAPURi GPR64sp:$Rn, simm9:$offset)>;
  def : Pat<(acquiring_load<atomic_load_nonext_64>
               (am_unscaled64 GPR64sp:$Rn, simm9:$offset)),
          (LDAPURXi GPR64sp:$Rn, simm9:$offset)>;
}

let Predicates = [HasRCPC_IMMO] in {
  // Store-Release Register unscaled stores
  def : Pat<(releasing_store<atomic_store_8>
               (am_unscaled8 GPR64sp:$Rn, simm9:$offset), GPR32:$val),
          (STLURBi GPR32:$val, GPR64sp:$Rn, simm9:$offset)>;
  def : Pat<(releasing_store<atomic_store_16>
               (am_unscaled16 GPR64sp:$Rn, simm9:$offset), GPR32:$val),
          (STLURHi GPR32:$val, GPR64sp:$Rn, simm9:$offset)>;
  def : Pat<(releasing_store<atomic_store_32>
               (am_unscaled32 GPR64sp:$Rn, simm9:$offset), GPR32:$val),
          (STLURWi GPR32:$val, GPR64sp:$Rn, simm9:$offset)>;
  def : Pat<(releasing_store<atomic_store_64>
               (am_unscaled64 GPR64sp:$Rn, simm9:$offset), GPR64:$val),
          (STLURXi GPR64:$val, GPR64sp:$Rn, simm9:$offset)>;
}
