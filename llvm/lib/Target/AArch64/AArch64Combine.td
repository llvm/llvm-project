//=- AArch64Combine.td - Define AArch64 Combine Rules ---------*-tablegen -*-=//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
//
//===----------------------------------------------------------------------===//

include "llvm/Target/GlobalISel/Combine.td"

def icmp_redundant_trunc : GICombineRule<
  (defs root:$root, register_matchinfo:$matchinfo),
  (match (G_ICMP $dst, $tst, $src1, $src2):$root,
         [{ return matchICmpRedundantTrunc(*${root}, MRI, Helper.getValueTracking(), ${matchinfo}); }]),
  (apply [{ applyICmpRedundantTrunc(*${root}, MRI, B, Observer, ${matchinfo}); }])>;

// AArch64-specific offset folding for G_GLOBAL_VALUE.
def fold_global_offset_matchdata : GIDefMatchData<"std::pair<uint64_t, uint64_t>">;
def fold_global_offset : GICombineRule<
  (defs root:$root, fold_global_offset_matchdata:$matchinfo),
  (match (G_GLOBAL_VALUE $dst, $gv):$root,
          [{ return matchFoldGlobalOffset(*${root}, MRI, ${matchinfo}); }]),
  (apply [{ applyFoldGlobalOffset(*${root}, MRI, B, Observer, ${matchinfo});}])
>;

let Predicates = [HasDotProd] in {
def ext_addv_to_udot_addv : GICombineRule<
  (defs root:$root),
  (match (G_ZEXT $t1, $src),
         (G_VECREDUCE_ADD $dst, $t1):$root,
         [{ return MRI.hasOneNonDBGUse(${t1}.getReg()) &&
                   MRI.getType(${dst}.getReg()).getScalarSizeInBits() == 32 &&
                   MRI.getType(${src}.getReg()).getScalarSizeInBits() == 8 &&
                   MRI.getType(${src}.getReg()).getNumElements() % 8 == 0; }]),
  (apply [{ applyExtAddvToDotAddv(*${root}, MRI, B, Observer, ${src}.getReg(), 0, 0); }])
>;
def ext_addv_to_sdot_addv : GICombineRule<
  (defs root:$root),
  (match (G_SEXT $t1, $src),
         (G_VECREDUCE_ADD $dst, $t1):$root,
         [{ return MRI.hasOneNonDBGUse(${t1}.getReg()) &&
                   MRI.getType(${dst}.getReg()).getScalarSizeInBits() == 32 &&
                   MRI.getType(${src}.getReg()).getScalarSizeInBits() == 8 &&
                   MRI.getType(${src}.getReg()).getNumElements() % 8 == 0; }]),
  (apply [{ applyExtAddvToDotAddv(*${root}, MRI, B, Observer, ${src}.getReg(), 0, 1); }])
>;

def ext_mul_addv_to_udot_addv : GICombineRule<
  (defs root:$root),
  (match (G_UMULL $t1, $src1, $src2),
         (G_ZEXT $t2, $t1),
         (G_VECREDUCE_ADD $dst, $t2):$root,
         [{ return MRI.hasOneNonDBGUse(${t1}.getReg()) &&
                   MRI.getType(${dst}.getReg()).getScalarSizeInBits() == 32 &&
                   MRI.getType(${src1}.getReg()).getScalarSizeInBits() == 8 &&
                   MRI.getType(${src1}.getReg()).getNumElements() % 8 == 0; }]),
  (apply [{ applyExtAddvToDotAddv(*${root}, MRI, B, Observer, ${src1}.getReg(), ${src2}.getReg(), 0); }])>;
def ext_mul_addv_to_sdot_addv : GICombineRule<
  (defs root:$root),
  (match (G_SMULL $t1, $src1, $src2),
         (G_SEXT $t2, $t1),
         (G_VECREDUCE_ADD $dst, $t2):$root,
         [{ return MRI.hasOneNonDBGUse(${t1}.getReg()) &&
                   MRI.getType(${dst}.getReg()).getScalarSizeInBits() == 32 &&
                   MRI.getType(${src1}.getReg()).getScalarSizeInBits() == 8 &&
                   MRI.getType(${src1}.getReg()).getNumElements() % 8 == 0; }]),
  (apply [{ applyExtAddvToDotAddv(*${root}, MRI, B, Observer, ${src1}.getReg(), ${src2}.getReg(), 1); }])>;
}

def ext_uaddv_to_uaddlv_matchinfo : GIDefMatchData<"std::pair<Register, bool>">;
def ext_uaddv_to_uaddlv : GICombineRule<
  (defs root:$root, ext_uaddv_to_uaddlv_matchinfo:$matchinfo),
  (match (G_VECREDUCE_ADD $dst, $src):$root,
         [{ return matchExtUaddvToUaddlv(*${root}, MRI, ${matchinfo}); }]),
  (apply [{ applyExtUaddvToUaddlv(*${root}, MRI, B, Observer, ${matchinfo}); }])
>;

class push_opcode_through_ext<Instruction opcode, Instruction extOpcode> : GICombineRule<
  (defs root:$root),
  (match (extOpcode $ext1, $src1):$ExtMI,
         (extOpcode $ext2, $src2),
         (opcode $dst, $ext1, $ext2):$root,
         [{ return matchPushAddSubExt(*${root}, MRI, ${dst}.getReg(), ${src1}.getReg(), ${src2}.getReg()); }]),
  (apply [{ applyPushAddSubExt(*${root}, MRI, B, ${ExtMI}->getOpcode() == TargetOpcode::G_SEXT, ${dst}.getReg(), ${src1}.getReg(), ${src2}.getReg()); }])>;

def push_sub_through_zext : push_opcode_through_ext<G_SUB, G_ZEXT>;
def push_add_through_zext : push_opcode_through_ext<G_ADD, G_ZEXT>;
def push_mul_through_zext : push_opcode_through_ext<G_MUL, G_ZEXT>;
def push_sub_through_sext : push_opcode_through_ext<G_SUB, G_SEXT>;
def push_add_through_sext : push_opcode_through_ext<G_ADD, G_SEXT>;
def push_mul_through_sext : push_opcode_through_ext<G_MUL, G_SEXT>;

def simplify_uaddo : GICombineRule<
  (defs root:$root, register_pair_matchinfo:$matchinfo),
  (match (G_UADDO $dst, $carry_out, $src1, $src2):$root,
         [{ return matchSimplifyUADDO(*${root}, MRI, ${matchinfo}); }]),
  (apply [{ applySimplifyUADDO(*${root}, MRI, B, Observer, Helper,
                               ${matchinfo}); }])>;

def emit_bzero : GICombineRule<
  (defs root:$root),
  (match (G_MEMSET $dst_addr, $value, $size, $tailcall):$root,
         [{ return llvm::AArch64GISelUtils::matchEmitBZero(*${root}, MRI,
                                                           Libcalls,
                                                           CInfo.EnableMinSize); }]),
  (apply [{ llvm::AArch64GISelUtils::applyEmitBZero(*${root}, B); }])>;

// Convert load + shuffles to ld2/ld3/ld4
let Predicates = [HasNEON] in
def deinterleave_load : GICombineRule<
  (defs root:$root, register_vector_matchinfo:$matchinfo),
  (match (G_LOAD $value, $addr):$root,
         [{ return matchDeinterleavingLoad(*${root}, MRI, ${matchinfo}); }]),
  (apply [{ applyDeinterleavingLoad(*${root}, MRI, B, ${matchinfo}); }])
>;

// Convert store + shuffle to st2/st3/st4
def interleave_store : GICombineRule<
  (defs root:$root, register_vector_matchinfo:$matchinfo),
  (match (G_STORE $value, $addr):$root,
         [{ return matchInterleavingStore(*${root}, MRI, ${matchinfo}); }]),
  (apply [{ applyInterleavingStore(*${root}, MRI, B, ${matchinfo}); }])
>;

// Combines Mul(And(Srl(X, 15), 0x10001), 0xffff) into CMLTz
def combine_mul_cmlt : GICombineRule<
  (defs root:$root, register_matchinfo:$matchinfo),
  (match (G_MUL $dst, $src1, $src2):$root,
        [{ return AArch64GISelUtils::matchCombineMulCMLT(*${root}, MRI, ${matchinfo}); }]),
  (apply [{ AArch64GISelUtils::applyCombineMulCMLT(*${root}, MRI, B, ${matchinfo}); }])
>;

def v2i64extmultomull : GICombineRule<
  (defs root:$root, mull_matchdata:$matchinfo),
  (match (G_MUL $dst, $src1, $src2):$root,
         [{ return Helper.matchAggressiveExtMulToMULL(*${root}, MRI, VT, ${matchinfo},
                    [](LLT Ty) { return Ty.isVector() && Ty.getScalarSizeInBits() > 32; }); }]),
  (apply [{ Helper.applyExtMulToMULL(*${root}, MRI, B, Observer, ${matchinfo}); }])
>;

def AArch64PreLegalizerCombiner: GICombiner<
  "AArch64PreLegalizerCombinerImpl", [all_combines,
                                      fold_carry_into_add,
                                      combine_build_unmerge_to_shuffle,
                                      select_zero_true,
                                      combine_shuffle_vector,
                                      icmp_redundant_trunc,
                                      fold_global_offset,
                                      ext_addv_to_udot_addv,
                                      ext_addv_to_sdot_addv,
                                      ext_mul_addv_to_udot_addv,
                                      ext_mul_addv_to_sdot_addv,
                                      ext_uaddv_to_uaddlv,
                                      push_sub_through_zext,
                                      push_add_through_zext,
                                      push_mul_through_zext,
                                      push_sub_through_sext,
                                      push_add_through_sext,
                                      push_mul_through_sext,
                                      simplify_uaddo,
                                      v2i64extmultomull,
                                      memcpy_family_combines,
                                      emit_bzero,
                                      combine_mul_cmlt,
                                      deinterleave_load, interleave_store]> {
  let CombineAllMethodName = "tryCombineAllImpl";
}

def AArch64O0PreLegalizerCombiner: GICombiner<
  "AArch64O0PreLegalizerCombinerImpl", [optnone_combines,
                                        combine_shuffle_vector,
                                        memcpy_family_combines,
                                        emit_bzero]> {
  let CombineAllMethodName = "tryCombineAllImpl";
}

// Matchdata for combines which replace a G_SHUFFLE_VECTOR with a
// target-specific opcode.
def shuffle_matchdata : GIDefMatchData<"ShuffleVectorPseudo">;

def rev : GICombineRule<
  (defs root:$root, shuffle_matchdata:$matchinfo),
  (match (G_SHUFFLE_VECTOR $dst, $src1, $src2, $mask):$root,
         [{ return matchREV(*${root}, MRI, ${matchinfo}); }]),
  (apply [{ applyShuffleVectorPseudo(*${root}, MRI, ${matchinfo}); }])
>;

def zip : GICombineRule<
  (defs root:$root, shuffle_matchdata:$matchinfo),
  (match (G_SHUFFLE_VECTOR $dst, $src1, $src2, $mask):$root,
         [{ return matchZip(*${root}, MRI, ${matchinfo}); }]),
  (apply [{ applyShuffleVectorPseudo(*${root}, MRI, ${matchinfo}); }])
>;

def uzp : GICombineRule<
  (defs root:$root, shuffle_matchdata:$matchinfo),
  (match (G_SHUFFLE_VECTOR $dst, $src1, $src2, $mask):$root,
         [{ return matchUZP(*${root}, MRI, ${matchinfo}); }]),
  (apply [{ applyShuffleVectorPseudo(*${root}, MRI, ${matchinfo}); }])
>;

def dup: GICombineRule<
  (defs root:$root, shuffle_matchdata:$matchinfo),
  (match (G_SHUFFLE_VECTOR $dst, $src1, $src2, $mask):$root,
         [{ return matchDup(*${root}, MRI, ${matchinfo}); }]),
  (apply [{ applyShuffleVectorPseudo(*${root}, MRI, ${matchinfo}); }])
>;

def trn : GICombineRule<
  (defs root:$root, shuffle_matchdata:$matchinfo),
  (match (G_SHUFFLE_VECTOR $dst, $src1, $src2, $mask):$root,
         [{ return matchTRN(*${root}, MRI, ${matchinfo}); }]),
  (apply [{ applyShuffleVectorPseudo(*${root}, MRI, ${matchinfo}); }])
>;

def ext: GICombineRule<
  (defs root:$root, shuffle_matchdata:$matchinfo),
  (match (G_SHUFFLE_VECTOR $dst, $src1, $src2, $mask):$root,
         [{ return matchEXT(*${root}, MRI, ${matchinfo}); }]),
  (apply [{ applyEXT(*${root}, ${matchinfo}); }])
>;

// src2 == G_IMPLICIT_DEF is checked in C++, not as a nested operand match, to
// keep fullrev equal-priority with the other shuffle rules (so it stays last).
def fullrev: GICombineRule <
  (defs root:$root, shuffle_matchdata:$matchinfo),
  (match (G_SHUFFLE_VECTOR $src, $src1, $src2, $mask):$root,
         [{ return matchFullRev(*${root}, MRI); }]),
  (apply [{ applyFullRev(*${root}, MRI); }])
>;

def insertelt_nonconst: GICombineRule <
  (defs root:$root, shuffle_matchdata:$matchinfo),
  (match (G_INSERT_VECTOR_ELT $dst, $src, $elt, $idx):$root,
         [{ return matchNonConstInsert(*${root}, MRI); }]),
  (apply [{ applyNonConstInsert(*${root}, MRI, B); }])
>;

def shuf_to_ins_matchdata : GIDefMatchData<"std::tuple<Register, int, Register, int>">;
def shuf_to_ins: GICombineRule<
  (defs root:$root, shuf_to_ins_matchdata:$matchinfo),
  (match (G_SHUFFLE_VECTOR $dst, $src1, $src2, $mask):$root,
         [{ return matchINS(*${root}, MRI, ${matchinfo}); }]),
  (apply [{ applyINS(*${root}, MRI, B, ${matchinfo}); }])
>;

def vashr_vlshr_imm_frags : GICombinePatFrag<
  (outs root:$dst), (ins),
  !foreach(op, [G_ASHR, G_LSHR], (pattern (op $dst, $src, $amt)))>;
def vashr_vlshr_imm : GICombineRule<
  (defs root:$root, int64_matchinfo:$matchinfo),
  (match (vashr_vlshr_imm_frags $root):$mi,
          [{ return matchVAshrLshrImm(*${mi}, MRI, ${matchinfo}); }]),
  (apply [{ applyVAshrLshrImm(*${mi}, MRI, ${matchinfo}); }])
>;

// Lower a vector shift right by a non-immediate amount to SSHL/USHL of the
// negated amount, so the negation folds away when the amount is constant.
def vashr_to_sshl : GICombineRule<
  (defs root:$dst),
  (match (G_ASHR $dst, $src, $amt):$mi,
         [{ return matchVAshrLshrToSShl(*${mi}, MRI); }]),
  (apply (G_SUB $neg, 0, $amt),
         (int_aarch64_neon_sshl $dst, $src, $neg))>;

def vlshr_to_ushl : GICombineRule<
  (defs root:$dst),
  (match (G_LSHR $dst, $src, $amt):$mi,
         [{ return matchVAshrLshrToSShl(*${mi}, MRI); }]),
  (apply (G_SUB $neg, 0, $amt),
         (int_aarch64_neon_ushl $dst, $src, $neg))>;

def form_duplane_matchdata :
  GIDefMatchData<"std::pair<unsigned, int>">;
def form_duplane : GICombineRule <
  (defs root:$root, form_duplane_matchdata:$matchinfo),
  (match (G_SHUFFLE_VECTOR $dst, $src1, $src2, $mask):$root,
          [{ return matchDupLane(*${root}, MRI, ${matchinfo}); }]),
  (apply [{ applyDupLane(*${root}, MRI, B, ${matchinfo}); }])
>;

// Clean up G_UNMERGE(G_DUPLANE16) -> G_DUPLANE16
class unmerge_duplane<Instruction Op> : GICombineRule<
  (defs root:$root),
  (match (Op $a, $src, $c),
         (G_UNMERGE_VALUES $d1, $d2, $a):$root,
         [{ return MRI.getType(${d1}.getReg()).getSizeInBits() == 64; }]),
  (apply (GIReplaceReg $d2, $d1), (Op $d1, $src, $c))
>;
def unmerge_duplane8 : unmerge_duplane<G_DUPLANE8>;
def unmerge_duplane16 : unmerge_duplane<G_DUPLANE16>;
def unmerge_duplane32 : unmerge_duplane<G_DUPLANE32>;
// G_DUPLANE64 is not included as the result in scalar.

// G_EXTRACT_SUBVECTOR(G_DUPLANE16) -> G_DUPLANE16
class extract_duplane<Instruction Op> : GICombineRule<
  (defs root:$root),
  (match (Op $a, $src, $c),
         (G_EXTRACT_SUBVECTOR $d1, $a, $l):$root,
         [{ return MRI.getType(${d1}.getReg()).getSizeInBits() == 64; }]),
  (apply (Op $d1, $src, $c))
>;
def extract_duplane8 : extract_duplane<G_DUPLANE8>;
def extract_duplane16 : extract_duplane<G_DUPLANE16>;
def extract_duplane32 : extract_duplane<G_DUPLANE32>;

def unmerge_duplanes : GICombineGroup<[unmerge_duplane8, unmerge_duplane16,
                                       unmerge_duplane32, extract_duplane8,
                                       extract_duplane16, extract_duplane32]>;

def perfectshuffle_matchdata : GIDefMatchData<"SmallVector<ShuffleEntry>">;
def perfect_shuffle: GICombineRule<
  (defs root:$root, perfectshuffle_matchdata:$matchinfo),
  (match (G_SHUFFLE_VECTOR $dst, $src1, $src2, $mask):$root,
         [{ return matchPerfectShuffle(*${root}, MRI, ${matchinfo}); }]),
  (apply [{ applyPerfectShuffle(*${root}, MRI, B, ${matchinfo}); }])
>;

def shuffle_vector_lowering : GICombineGroup<[dup, form_duplane, rev, ext, zip,
                                              uzp, trn, shuf_to_ins, fullrev,
                                              perfect_shuffle]>;

// Turn G_UNMERGE_VALUES -> G_EXTRACT_VECTOR_ELT's
def vector_unmerge_lowering : GICombineRule<
  (defs root:$root),
  (match (wip_match_opcode G_UNMERGE_VALUES):$root,
          [{ return matchScalarizeVectorUnmerge(*${root}, MRI); }]),
  (apply [{ applyScalarizeVectorUnmerge(*${root}, MRI, B); }])
>;

def adjust_icmp_imm_matchdata :
  GIDefMatchData<"std::pair<uint64_t, CmpInst::Predicate>">;
def adjust_icmp_imm : GICombineRule<
  (defs root:$root, adjust_icmp_imm_matchdata:$matchinfo),
  (match (G_ICMP $dst, $tst, $src1, $src2):$root,
          [{ return matchAdjustICmpImmAndPred(*${root}, MRI, ${matchinfo}); }]),
  (apply [{ applyAdjustICmpImmAndPred(*${root}, ${matchinfo}, B, Observer); }])
>;

def swap_icmp_operands : GICombineRule<
  (defs root:$root),
  (match (G_ICMP $dst, $tst, $src1, $src2):$root,
          [{ return trySwapICmpOperands(*${root}, MRI); }]),
  (apply [{ applySwapICmpOperands(*${root}, Observer); }])
>;

def icmp_lowering : GICombineGroup<[adjust_icmp_imm, swap_icmp_operands]>;

def extractvecelt_pairwise_add_matchdata : GIDefMatchData<"std::tuple<unsigned, LLT, Register>">;
def extractvecelt_pairwise_add : GICombineRule<
  (defs root:$root, extractvecelt_pairwise_add_matchdata:$matchinfo),
  (match (G_EXTRACT_VECTOR_ELT $dst, $src, $idx):$root,
          [{ return matchExtractVecEltPairwiseAdd(*${root}, MRI, ${matchinfo}); }]),
  (apply [{ applyExtractVecEltPairwiseAdd(*${root}, MRI, B, ${matchinfo}); }])
>;

def mul_const_matchdata : GIDefMatchData<"std::function<void(MachineIRBuilder&, Register)>">;
foreach opc = [G_MUL, G_UMULL] in
def opc#_const : GICombineRule<
  (defs root:$root, mul_const_matchdata:$matchinfo),
  (match (opc $dst, $src1, $src2):$root,
         [{ return matchAArch64MulConstCombine(*${root}, MRI, ${matchinfo}); }]),
  (apply [{ applyAArch64MulConstCombine(*${root}, MRI, B, ${matchinfo}); }])
>;
def mul_const : GICombineGroup<[G_MUL_const, G_UMULL_const]>;

// The mid end will reassociate sub(sub(x, m1), m2) to sub(x, add(m1, m2))
// This reassociates it back to allow the creation of more mls instructions.
// src3 - (src1 + src2) -> (src3 - src1) - src2, when src1/src2 are muls.
def subaddmulreassoc : GICombineRule<
  (defs root:$dst),
  (match (G_ADD $tmp, $src1, $src2):$sub,
         (G_SUB $dst, $src3, $tmp):$root,
         [{ return matchSubAddMulReassoc(${src1}.getReg(), ${src2}.getReg(),
                                         ${tmp}.getReg(), ${src3}.getReg(), MRI); }]),
  (apply (G_SUB $t, $src3, $src1), (G_SUB $dst, $t, $src2))>;

def build_vector_to_dup : GICombineRule<
  (defs root:$root, register_matchinfo:$matchinfo),
  (match (G_BUILD_VECTOR $dst, GIVariadic<>:$unused):$root,
          [{ return matchBuildVectorToDup(*${root}, ${matchinfo}, MRI); }]),
  (apply [{ applyBuildVectorToDup(*${root}, ${matchinfo}, MRI, B); }])
>;

def build_vector_to_half_dup : GICombineRule<
  (defs root:$root, register_pair_matchinfo:$matchinfo),
  (match (G_BUILD_VECTOR $dst, GIVariadic<>:$unused):$root,
          [{ return matchBuildVectorToHalfDup(*${root}, ${matchinfo}, MRI); }]),
  (apply [{ applyBuildVectorToHalfDup(*${root}, ${matchinfo}, MRI, B); }])
>;

def build_vector_to_vector_insert : GICombineRule<
  (defs root:$root),
  (match (G_BUILD_VECTOR $dst, GIVariadic<>:$unused):$root,
          [{ return matchLowerBuildToInsertVecElt(*${root}, MRI); }]),
  (apply [{ applyLowerBuildToInsertVecElt(*${root}, MRI, B); }])
>;

def const_build_vector_to_fneg_matchdata : GIDefMatchData<"std::pair<APInt, unsigned>">;
def const_build_vector_to_fneg : GICombineRule<
  (defs root:$root, const_build_vector_to_fneg_matchdata:$matchinfo),
  (match (G_BUILD_VECTOR $dst, GIVariadic<>:$unused):$root,
          [{ return matchConstBuildVectorToFNeg(*${root}, MRI, STI, ${matchinfo}); }]),
  (apply [{ applyConstBuildVectorToFNeg(*${root}, MRI, B, ${matchinfo}); }])
>;

def build_vector_lowering : GICombineGroup<[const_build_vector_to_fneg,
                                            build_vector_to_dup,
                                            build_vector_to_half_dup,
                                            build_vector_to_vector_insert]>;

def lower_vector_fcmp : GICombineRule<
  (defs root:$root),
  (match (G_FCMP $dst, $tst, $src1, $src2):$root,
    [{ return matchLowerVectorFCMP(*${root}, MRI, B); }]),
  (apply [{ applyLowerVectorFCMP(*${root}, MRI, B); }])>;

def form_truncstore : GICombineRule<
  (defs root:$root, register_matchinfo:$matchinfo),
  (match (G_STORE $src, $addr):$root,
          [{ return matchFormTruncstore(*${root}, MRI, ${matchinfo}); }]),
  (apply [{ applyFormTruncstore(*${root}, MRI, B, Observer, ${matchinfo}); }])
>;

def fold_merge_to_zext : GICombineRule<
  (defs root:$d),
  (match (G_CONSTANT $zero, 0),
         (G_MERGE_VALUES $dst, $x, $zero):$d,
         [{ return MRI.getType(${x}.getReg()) == LLT::scalar(32); }]),
  (apply (G_ZEXT $dst, $x))
>;

// G_ANYEXT of a scalar compare (0/1) -> G_ZEXT, to expose more KnownBits combines.
class mutate_anyext_to_zext_cmp<Instruction cmpOpc> : GICombineRule<
  (defs root:$d),
  (match (cmpOpc $cmp, $p, $a, $b),
         (G_ANYEXT $dst, $cmp):$d,
         [{ return MRI.getType(${dst}.getReg()).isScalar(); }]),
  (apply (G_ZEXT $dst, $cmp))
>;
def mutate_anyext_to_zext_icmp : mutate_anyext_to_zext_cmp<G_ICMP>;
def mutate_anyext_to_zext_fcmp : mutate_anyext_to_zext_cmp<G_FCMP>;
def mutate_anyext_to_zext : GICombineGroup<[mutate_anyext_to_zext_icmp,
                                            mutate_anyext_to_zext_fcmp]>;

def split_store_zero_128 : GICombineRule<
  (defs root:$d),
  (match (G_STORE $src, $addr):$d,
          [{ return matchSplitStoreZero128(*${d}, MRI); }]),
  (apply [{ applySplitStoreZero128(*${d}, MRI, B, Observer); }])
>;

// Keeping the low 64 or 32 bits of a 128-bit vector selects to a single fmov d
// or s, which clears the upper bits. Other vectors are viewed as v4i32, so that
// their low half is a v2i32 and their low 32 bits are lane 0.
def and_keep_low_64_v4i32 : GICombineRule<
  (defs root:$dst),
  (match (G_AND $dst, $src, $mask),
         [{ return MRI.getType(${dst}.getReg()).getScalarSizeInBits() == 32 &&
                   isVectorLowLaneMask(${mask}.getReg(), 128, 64, MRI); }]),
  (apply (G_EXTRACT_SUBVECTOR v2i32:$lo, $src, 0),
         (G_CONCAT_VECTORS $dst, $lo, (v2i32 0)))>;

def and_keep_low_64 : GICombineRule<
  (defs root:$dst),
  (match (G_AND $dst, $src, $mask),
         [{ return MRI.getType(${dst}.getReg()).getScalarSizeInBits() != 32 &&
                   isVectorLowLaneMask(${mask}.getReg(), 128, 64, MRI); }]),
  (apply (G_BITCAST v4i32:$view, $src),
         (G_EXTRACT_SUBVECTOR v2i32:$lo, $view, 0),
         (G_CONCAT_VECTORS v4i32:$cat, $lo, (v2i32 0)),
         (G_BITCAST $dst, $cat))>;

def and_keep_low_32_v4i32 : GICombineRule<
  (defs root:$dst),
  (match (G_AND $dst, $src, $mask),
         [{ return MRI.getType(${dst}.getReg()).getScalarSizeInBits() == 32 &&
                   isVectorLowLaneMask(${mask}.getReg(), 128, 32, MRI); }]),
  (apply (G_EXTRACT_VECTOR_ELT i32:$elt, $src, (i64 0)),
         (G_INSERT_VECTOR_ELT $dst, (v4i32 0), $elt, (i64 0)))>;

def and_keep_low_32 : GICombineRule<
  (defs root:$dst),
  (match (G_AND $dst, $src, $mask),
         [{ return MRI.getType(${dst}.getReg()).getScalarSizeInBits() != 32 &&
                   isVectorLowLaneMask(${mask}.getReg(), 128, 32, MRI); }]),
  (apply (G_BITCAST v4i32:$view, $src),
         (G_EXTRACT_VECTOR_ELT i32:$elt, $view, (i64 0)),
         (G_INSERT_VECTOR_ELT v4i32:$ins, (v4i32 0), $elt, (i64 0)),
         (G_BITCAST $dst, $ins))>;

// For 64-bit vectors, use the 128-bit form: widen with an undefined upper
// half, keep lane 0 with an insert into zero, which selects to fmov s, and
// take the low half back.
def and_keep_low_32_v2i32 : GICombineRule<
  (defs root:$dst),
  (match (G_AND $dst, $src, $mask),
         [{ return MRI.getType(${dst}.getReg()).getScalarSizeInBits() == 32 &&
                   isVectorLowLaneMask(${mask}.getReg(), 64, 32, MRI); }]),
  (apply (G_IMPLICIT_DEF v2i32:$undef),
         (G_CONCAT_VECTORS v4i32:$wide, $src, $undef),
         (G_EXTRACT_VECTOR_ELT i32:$elt, $wide, (i64 0)),
         (G_INSERT_VECTOR_ELT v4i32:$ins, (v4i32 0), $elt, (i64 0)),
         (G_EXTRACT_SUBVECTOR $dst, $ins, 0))>;

def and_keep_low_32_64bit : GICombineRule<
  (defs root:$dst),
  (match (G_AND $dst, $src, $mask),
         [{ return MRI.getType(${dst}.getReg()).getScalarSizeInBits() != 32 &&
                   isVectorLowLaneMask(${mask}.getReg(), 64, 32, MRI); }]),
  (apply (G_BITCAST v2i32:$view, $src),
         (G_IMPLICIT_DEF v2i32:$undef),
         (G_CONCAT_VECTORS v4i32:$wide, $view, $undef),
         (G_EXTRACT_VECTOR_ELT i32:$elt, $wide, (i64 0)),
         (G_INSERT_VECTOR_ELT v4i32:$ins, (v4i32 0), $elt, (i64 0)),
         (G_EXTRACT_SUBVECTOR v2i32:$lo, $ins, 0),
         (G_BITCAST $dst, $lo))>;

def and_keep_low_bits : GICombineGroup<[
  and_keep_low_64_v4i32, and_keep_low_64,
  and_keep_low_32_v4i32, and_keep_low_32,
  and_keep_low_32_v2i32, and_keep_low_32_64bit
]>;

def vector_sext_inreg_to_shift : GICombineRule<
  (defs root:$d),
  (match (G_SEXT_INREG $dst, $src, $imm):$d,
          [{ return matchVectorSextInReg(*${d}, MRI); }]),
  (apply [{ applyVectorSextInReg(*${d}, MRI, B, Observer); }])
>;

def unmerge_ext_to_unmerge : GICombineRule<
  (defs root:$d, register_matchinfo:$matchinfo),
  (match (wip_match_opcode G_UNMERGE_VALUES):$d,
          [{ return matchUnmergeExtToUnmerge(*${d}, MRI, ${matchinfo}); }]),
  (apply [{ applyUnmergeExtToUnmerge(*${d}, MRI, B, Observer, ${matchinfo}); }])
>;

def regtriple_matchdata : GIDefMatchData<"std::tuple<Register, Register, Register>">;
def or_to_bsp: GICombineRule<
  (defs root:$root, regtriple_matchdata:$matchinfo),
  (match (G_OR $dst, $src1, $src2):$root,
         [{ return matchOrToBSP(*${root}, MRI, ${matchinfo}); }]),
  (apply [{ applyOrToBSP(*${root}, MRI, B, ${matchinfo}); }])
>;

def trunc_or_to_addhn : GICombineRule<
  (defs root:$root),
  (match (G_OR $trunc_src, $src1, $src2),
         (G_TRUNC $dst, $trunc_src):$root,
         [{ return matchTruncOrToADDHN(*${root}, MRI, VT, ${dst}.getReg(),
                                       ${trunc_src}.getReg(), ${src1}.getReg(),
                                       ${src2}.getReg()); }]),
  (apply (G_ADDHN $dst, $src1, $src2))
>;

def hoist_bitcast_from_concat : GICombineRule<
  (defs root:$root),
  (match (G_BITCAST $cast_high, $high),
         (G_CONCAT_VECTORS $dst, $low, $cast_high):$root,
         [{ return matchHoistBitcastFromConcat(*${root}, ${high}.getReg(),
                                               Helper, MRI); }]),
  (apply [{ applyHoistBitcastFromConcat(*${root}, ${high}.getReg(), B); }])
>;

// Post-legalization combines which should happen at all optimization levels.
// (E.g. ones that facilitate matching for the selector) For example, matching
// pseudos.
def AArch64PostLegalizerLowering
    : GICombiner<"AArch64PostLegalizerLoweringImpl",
                       [shuffle_vector_lowering, vashr_vlshr_imm,
                        icmp_lowering, build_vector_lowering,
                        lower_vector_fcmp, form_truncstore,
                        vector_sext_inreg_to_shift,
                        unmerge_ext_to_unmerge,
                        vector_unmerge_lowering, insertelt_nonconst,
                        unmerge_duplanes, and_keep_low_bits]> {
}

// Turn an AND whose constant mask clears exactly one lane into an insert of
// zero, which selects to a single "mov v.<T>[i], wzr". Skip ANDs that feed a
// G_OR, since the AND/OR pair is better matched as a bitwise select.
def and_clear_one_lane_matchdata : GIDefMatchData<"std::pair<Register, unsigned>">;
def and_clear_one_lane : GICombineRule<
  (defs root:$root, and_clear_one_lane_matchdata:$matchinfo),
  (match (G_AND $dst, $lhs, $rhs):$root,
         [{ return matchAndClearOneLane(*${root}, MRI, ${matchinfo}); }]),
  (apply [{ applyAndClearOneLane(*${root}, MRI, B, ${matchinfo}); }])>;

// Keep the carry in NZCV by placing its consumer next to its producer.
def carry_motion_sink : GIDefMatchData<"bool">;
def pair_uaddo_uadde : GICombineRule<
  (defs root:$root, carry_motion_sink:$sink),
  (match (G_UADDO $lo, $carry, $a, $b):$producer,
         (G_UADDE $hi, $cout, $x, $y, $carry):$root,
         [{ return matchPairUAddoUAdde(*${producer}, *${root}, MRI, ${sink}); }]),
  (apply [{
    if (${sink})
      ${producer}->moveBefore(${root});
    else
      ${root}->moveBefore(${producer}->getNextNode());
  }])>;

// Post-legalization combines which are primarily optimizations.
def AArch64PostLegalizerCombiner
    : GICombiner<"AArch64PostLegalizerCombinerImpl",
                       [copy_prop, mul_to_shl, cast_of_cast_combines, constant_fold_fp_ops,
                        buildvector_of_truncate, integer_of_truncate,
                        combine_shuffle_of_buildvector_to_buildvector,
                        combine_shuffle_of_buildvectors_to_buildvector,
                        mutate_anyext_to_zext, combines_for_extload,
                        combine_indexed_load_store, sext_trunc_sextload,
                        hoist_logic_op_with_same_opcode_hands,
                        redundant_and, xor_of_and_with_same_reg,
                        extractvecelt_pairwise_add, redundant_or,
                        mul_by_zero_one_vector, and_clear_one_lane,
                        mul_const, redundant_sext_inreg,
                        redundant_zext_sext_inreg, redundant_aext_sext_inreg,
                        redundant_aext_unmerge_sext_inreg, redundant_zext_unmerge_sext_inreg,
                        form_bitfield_extract, ubfx_sign_bit_to_lshr, ubfx_lsb0_to_and,
                        rotate_out_of_range,
                        icmp_to_true_false_known_bits, overflow_combines,
                        pair_uaddo_uadde,
                        select_combines, select_zero_true, select_zero_false, select_not,
                        fold_merge_to_zext, merge_combines, combine_build_unmerge_to_shuffle,
                        constant_fold_binops, constant_fold_cast_op, identity_combines,
                        ptr_add_immed_chain, shift_immed_chain, overlapping_and,
                        split_store_zero_128, undef_combines,
                        select_to_minmax, or_to_bsp, trunc_or_to_addhn,
                        combine_concat_vector, hoist_bitcast_from_concat,
                        combine_build_vector_of_bitcast,
                        commute_constant_to_rhs, extract_vec_elt_combines,
                        push_freeze_to_prevent_poison_from_propagating,
                        combine_mul_cmlt, combine_use_vector_truncate,
                        extmultomull, subaddmulreassoc, truncsat_combines,
                        lshr_of_trunc_of_lshr,
                        funnel_shift_from_or_shift_constants_are_legal,
                        vashr_to_sshl, vlshr_to_ushl, simplify_demanded_bits,
                        sdiv_by_const]> {
}
