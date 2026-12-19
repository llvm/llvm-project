//===- Combine.td - Combine rule definitions ---------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Declare GlobalISel combine rules and provide mechanisms to opt-out.
//
//===----------------------------------------------------------------------===//


//===----------------------------------------------------------------------===//
// Base Classes
//
// These are the core classes that the combiner backend relies on.
//===----------------------------------------------------------------------===//

/// All arguments of the defs operator must be subclasses of GIDefKind or
/// sub-dags whose operator is GIDefKindWithArgs.
class GIDefKind;
class GIDefKindWithArgs;

/// Declare a root node. There must be at least one of these in every combine
/// rule.
def root : GIDefKind;

def defs;

def pattern;
def match;
def apply;
def combine;
def empty_action;

def wip_match_opcode;

// Common base class for GICombineRule and GICombineGroup.
class GICombine {
  // See GICombineGroup. We only declare it here to make the tablegen pass
  // simpler.
  list<GICombine> Rules = ?;
}

// A group of combine rules that can be added to a GICombiner or another group.
class GICombineGroup<list<GICombine> rules> : GICombine {
  // The rules contained in this group. The rules in a group are flattened into
  // a single list and sorted into whatever order is most efficient. However,
  // they will never be re-ordered such that behaviour differs from the
  // specified order. It is therefore possible to use the order of rules in this
  // list to describe priorities.
  let Rules = rules;
}

// Declares a combiner implementation class
class GICombiner<string classname, list<GICombine> rules>
    : GICombineGroup<rules> {
  // The class name to use in the generated output.
  string Classname = classname;
  // Combiners can use this so they're free to define tryCombineAll themselves
  // and do extra work before/after calling the TableGen-erated code.
  string CombineAllMethodName = "tryCombineAll";
}

/// Declares data that is passed from the match stage to the apply stage.
class GIDefMatchData<string type>  {
  /// A C++ type name indicating the storage type.
  string Type = type;
}

class GICombineRule<dag defs, dag a0, dag a1 = (empty_action)> : GICombine {
  /// Defines the external interface of the match rule. This includes:
  /// * The names of the root nodes (requires at least one)
  /// See GIDefKind for details.
  dag Defs = defs;

  // The patterns that will be used. Two types of list can exist:
  //  match (Action0) + apply (Action1).
  //  combine (Action0) + empty_action (Action1).
  dag Action0 = a0;
  dag Action1 = a1;

  /// Defines the predicates that are checked before the match function
  /// is called. Targets can use this to, for instance, check Subtarget
  /// features.
  list<Predicate> Predicates = [];

  // Maximum number of permutations of this rule that can be emitted.
  // Set to -1 to disable the limit.
  int MaxPermutations = 16;
}

def gi_mo;
def gi_imm;

// This is an equivalent of PatFrags but for MIR Patterns.
//
// GICombinePatFrags can be used in place of instructions for 'match' patterns.
// Much like normal instructions, the defs (outs) come first, and the ins second
//
// Out operands can only be of type "root" or "gi_mo", and they must be defined
// by an instruction pattern in all alternatives.
//
// In operands can be gi_imm or gi_mo. They cannot be redefined in any alternative
// pattern and may only appear in the C++ code, or in the output operand of an
// instruction pattern.
class GICombinePatFrag<dag outs, dag ins, list<dag> alts> {
  dag InOperands = ins;
  dag OutOperands = outs;
  list<dag> Alternatives = alts;
}

//===----------------------------------------------------------------------===//
// Pattern Special Types
//===----------------------------------------------------------------------===//

class GISpecialType;

// In an apply pattern, GITypeOf can be used to set the type of a new temporary
// register to match the type of a matched register.
//
// This can only be used on temporary registers defined by the apply pattern.
//
// TODO: Make this work in matchers as well?
//
// FIXME: Syntax is very ugly.
class GITypeOf<string opName> : GISpecialType {
  string OpName = opName;
}

// The type of an operand that can match a variable amount of operands.
// This type contains a minimum and maximum number of operands to match.
// The minimum must be 1 or more, as we cannot have an operand representing
// zero operands, and the max can be zero (which means "unlimited") or a value
// greater than the minimum.
class GIVariadic<int min = 1, int max = 0> : GISpecialType {
  int MinArgs = min;
  int MaxArgs = max;
}

//===----------------------------------------------------------------------===//
// Pattern Builtins
//===----------------------------------------------------------------------===//

// "Magic" Builtin instructions for MIR patterns.
// The definitions that implement
class GIBuiltinInst;

// Replace all references to a register with another one.
//
// Usage:
//    (apply (GIReplaceReg $old, $new))
//
// Operands:
// - $old (out) register defined by a matched instruction
// - $new (in)  register
//
// Semantics:
// - Can only appear in an 'apply' pattern.
// - If both old/new are operands of matched instructions,
//   "canReplaceReg" is checked before applying the rule.
def GIReplaceReg : GIBuiltinInst;

// Apply action that erases the match root.
//
// Usage:
//    (apply (GIEraseRoot))
//
// Semantics:
// - Can only appear as the only pattern of an 'apply' pattern list.
// - The root cannot have any output operands.
// - The root must be a CodeGenInstruction
//
// TODO: Allow using this directly, like (apply GIEraseRoot)
def GIEraseRoot : GIBuiltinInst;
/// Check that the first result of an instruction has only one use.
/// Used as a standalone predicate referencing a defined register:
///   (G_MUL $mul, $x, $y), (GIHasOneUse $mul)
def GIHasOneUse : GIBuiltinInst;

//===----------------------------------------------------------------------===//
// Pattern MIFlags
//===----------------------------------------------------------------------===//

class MIFlagEnum<string enumName> {
  string EnumName = "MachineInstr::" # enumName;
}

def FmNoNans    : MIFlagEnum<"FmNoNans">;
def FmNoInfs    : MIFlagEnum<"FmNoInfs">;
def FmNsz       : MIFlagEnum<"FmNsz">;
def FmArcp      : MIFlagEnum<"FmArcp">;
def FmContract  : MIFlagEnum<"FmContract">;
def FmAfn       : MIFlagEnum<"FmAfn">;
def FmReassoc   : MIFlagEnum<"FmReassoc">;
def IsExact     : MIFlagEnum<"IsExact">;
def NoSWrap     : MIFlagEnum<"NoSWrap">;
def NoUWrap     : MIFlagEnum<"NoUWrap">;
def NoUSWrap    : MIFlagEnum<"NoUSWrap">;
def Disjoint    : MIFlagEnum<"Disjoint">;
def NonNeg      : MIFlagEnum<"NonNeg">;
def SameSign    : MIFlagEnum<"SameSign">;
def InBounds    : MIFlagEnum<"InBounds">;

def MIFlags;
// def not; -> Already defined as a SDNode

//===----------------------------------------------------------------------===//

def extending_load_matchdata : GIDefMatchData<"PreferredTuple">;
def indexed_load_store_matchdata : GIDefMatchData<"IndexedLoadStoreMatchInfo">;
def instruction_steps_matchdata: GIDefMatchData<"InstructionStepsMatchInfo">;

def register_matchinfo: GIDefMatchData<"Register">;
def int64_matchinfo: GIDefMatchData<"int64_t">;
def apint_matchinfo : GIDefMatchData<"APInt">;
def constantfp_matchinfo : GIDefMatchData<"ConstantFP*">;
def build_fn_matchinfo :
GIDefMatchData<"std::function<void(MachineIRBuilder &)>">;
def unsigned_matchinfo: GIDefMatchData<"unsigned">;
def register_vector_matchinfo : GIDefMatchData<"SmallVector<Register>">;
def mi_vector_matchinfo : GIDefMatchData<"SmallVector<MachineInstr *>">;
def register_pair_matchinfo : GIDefMatchData<"std::pair<Register, Register>">;

def copy_prop : GICombineRule<
  (defs root:$d),
  (match (COPY $d, $s):$mi,
         [{ return Helper.matchCombineCopy(*${mi}); }]),
  (apply [{ Helper.applyCombineCopy(*${mi}); }])>;

// idempotent operations
// Fold (freeze (freeze x)) -> (freeze x).
// Fold (fabs (fabs x)) -> (fabs x).
// Fold (fcanonicalize (fcanonicalize x)) -> (fcanonicalize x).
def idempotent_prop_frags : GICombinePatFrag<
  (outs root:$dst, $src), (ins),
  !foreach(op, [G_FREEZE, G_FABS, G_FCANONICALIZE],
           (pattern (op $dst, $src), (op $src, $x)))>;

def idempotent_prop : GICombineRule<
   (defs root:$dst),
   (match (idempotent_prop_frags $dst, $src)),
   (apply (GIReplaceReg $dst, $src))>;

// Convert freeze(Op(Op0, NonPoisonOps...)) to Op(freeze(Op0), NonPoisonOps...)
// when Op0 is not guaranteed non-poison
def push_freeze_to_prevent_poison_from_propagating : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (G_FREEZE $dst, $src):$root,
         [{ return !isGuaranteedNotToBePoison(${src}.getReg(), MRI) && Helper.matchFreezeOfSingleMaybePoisonOperand(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${matchinfo}); }])>;

def load_sextload_zextload_frags : GICombinePatFrag<
  (outs root:$dst), (ins),
  !foreach(op, [G_LOAD, G_SEXTLOAD, G_ZEXTLOAD],
           (pattern (op $dst, $ptr)))>;
def extending_loads : GICombineRule<
  (defs root:$root, extending_load_matchdata:$matchinfo),
  (match (load_sextload_zextload_frags $root):$mi,
         [{ return Helper.matchCombineExtendingLoads(*${mi}, ${matchinfo}); }]),
  (apply [{ Helper.applyCombineExtendingLoads(*${mi}, ${matchinfo}); }])>;

def load_and_mask : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (G_AND $dst, $src1, $src2):$root,
        [{ return Helper.matchCombineLoadWithAndMask(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${matchinfo}); }])>;
def combines_for_extload: GICombineGroup<[extending_loads, load_and_mask]>;

def sext_trunc_sextload : GICombineRule<
  (defs root:$d),
  (match (G_SEXT_INREG $dst, $src, $sz):$d,
         [{ return Helper.matchSextTruncSextLoad(*${d}); }]),
  (apply (GIReplaceReg $dst, $src))>;

def sext_inreg_of_load_matchdata : GIDefMatchData<"std::tuple<Register, unsigned>">;
def sext_inreg_of_load : GICombineRule<
  (defs root:$root, sext_inreg_of_load_matchdata:$matchinfo),
  (match (G_SEXT_INREG $dst, $src, $sz):$root,
         [{ return Helper.matchSextInRegOfLoad(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applySextInRegOfLoad(*${root}, ${matchinfo}); }])>;

def sext_inreg_to_zext_inreg : GICombineRule<
  (defs root:$dst),
  (match
    (G_SEXT_INREG $dst, $src, $imm):$root,
      [{
        unsigned BitWidth = MRI.getType(${src}.getReg()).getScalarSizeInBits();
        return Helper.getValueTracking()->maskedValueIsZero(${src}.getReg(),
                 APInt::getOneBitSet(BitWidth, ${imm}.getImm() - 1)); }]),
    (apply [{
      Helper.getBuilder().setInstrAndDebugLoc(*${root});
      Helper.getBuilder().buildZExtInReg(${dst}, ${src}, ${imm}.getImm());
      ${root}->eraseFromParent();
  }])
>;

def combine_extracted_vector_load : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (G_EXTRACT_VECTOR_ELT $dst, $src, $idx):$root,
        [{ return Helper.matchCombineExtractedVectorLoad(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${matchinfo}); }])>;

def combine_indexed_load : GICombineRule<
  (defs root:$root, indexed_load_store_matchdata:$matchinfo),
  (match (load_sextload_zextload_frags $root):$mi,
         [{ return Helper.matchCombineIndexedLoadStore(*${mi}, ${matchinfo}); }]),
  (apply [{ Helper.applyCombineIndexedLoadStore(*${mi}, ${matchinfo}); }])>;
def combine_indexed_store : GICombineRule<
  (defs root:$root, indexed_load_store_matchdata:$matchinfo),
  (match (G_STORE $val, $ptr):$root,
         [{ return Helper.matchCombineIndexedLoadStore(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyCombineIndexedLoadStore(*${root}, ${matchinfo}); }])>;
def combine_indexed_load_store : GICombineGroup<[combine_indexed_load,
                                                 combine_indexed_store]>;

def memcpy_family_matchinfo : GIDefMatchData<"MemCpyFamilyLoweringInfo">;
def combine_memcpy_inline : GICombineRule<
  (defs root:$root, memcpy_family_matchinfo:$matchinfo),
  (match (G_MEMCPY_INLINE $dst_addr, $src_addr, $size):$root,
         [{ return Helper.matchCombineMemCpyFamily(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyCombineMemCpyFamily(*${root}, ${matchinfo}); }])>;

def combine_memset_inline : GICombineRule<
  (defs root:$root, memcpy_family_matchinfo:$matchinfo),
  (match (G_MEMSET_INLINE $dst_addr, $value, $size):$root,
         [{ return Helper.matchCombineMemCpyFamily(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyCombineMemCpyFamily(*${root}, ${matchinfo}); }])>;

def combine_memcpy : GICombineRule<
  (defs root:$root, memcpy_family_matchinfo:$matchinfo),
  (match (G_MEMCPY $dst_addr, $src_addr, $size, $tailcall):$root,
         [{ return Helper.matchCombineMemCpyFamily(*${root}, ${matchinfo},
                                                   CInfo.EnableOpt ? 0 : 32); }]),
  (apply [{ Helper.applyCombineMemCpyFamily(*${root}, ${matchinfo}); }])>;

def combine_memmove : GICombineRule<
  (defs root:$root, memcpy_family_matchinfo:$matchinfo),
  (match (G_MEMMOVE $dst_addr, $src_addr, $size, $tailcall):$root,
         [{ return Helper.matchCombineMemCpyFamily(*${root}, ${matchinfo},
                                                   CInfo.EnableOpt ? 0 : 32); }]),
  (apply [{ Helper.applyCombineMemCpyFamily(*${root}, ${matchinfo}); }])>;

def combine_memset : GICombineRule<
  (defs root:$root, memcpy_family_matchinfo:$matchinfo),
  (match (G_MEMSET $dst_addr, $value, $size, $tailcall):$root,
         [{ return Helper.matchCombineMemCpyFamily(*${root}, ${matchinfo},
                                                   CInfo.EnableOpt ? 0 : 32); }]),
  (apply [{ Helper.applyCombineMemCpyFamily(*${root}, ${matchinfo}); }])>;

def memcpy_family_combines : GICombineGroup<[combine_memcpy_inline,
                                             combine_memset_inline,
                                             combine_memcpy,
                                             combine_memmove,
                                             combine_memset]>;

def opt_brcond_by_inverting_cond_matchdata : GIDefMatchData<"MachineInstr *">;
def opt_brcond_by_inverting_cond : GICombineRule<
  (defs root:$root, opt_brcond_by_inverting_cond_matchdata:$matchinfo),
  (match (G_BR $tgt):$root,
         [{ return Helper.matchOptBrCondByInvertingCond(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyOptBrCondByInvertingCond(*${root}, ${matchinfo}); }])>;

def ptr_add_immed_matchdata : GIDefMatchData<"PtrAddChain">;
def ptr_add_immed_chain : GICombineRule<
  (defs root:$d, ptr_add_immed_matchdata:$matchinfo),
  (match (G_PTR_ADD $dst, $base, $offset):$d,
         [{ return Helper.matchPtrAddImmedChain(*${d}, ${matchinfo}); }]),
  (apply [{ Helper.applyPtrAddImmedChain(*${d}, ${matchinfo}); }])>;

def shift_const_op : GICombinePatFrag<
  (outs root:$dst), (ins),
  !foreach(op,
           [G_SHL, G_ASHR, G_LSHR],
           (pattern (op $dst, $shifted, $amt)))>;
def shifts_too_big : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (shift_const_op $root):$mi,
         [{ return Helper.matchShiftsTooBig(*${mi}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${mi}, ${matchinfo}); }])>;

// Shared frag for the shift-immed-chain rule below: all shift opcodes that have a
// (dst, base, amount) shape.
def shift_chain_frags : GICombinePatFrag<
  (outs root:$dst), (ins),
  !foreach(op, [G_SHL, G_ASHR, G_LSHR, G_SSHLSAT, G_USHLSAT],
           (pattern (op $dst, $base, $amt)))>;

// Fold shift (shift base x), y -> shift base, (x+y), if shifts are same
def shift_immed_matchdata : GIDefMatchData<"RegisterImmPair">;
def shift_immed_chain : GICombineRule<
  (defs root:$d, shift_immed_matchdata:$matchinfo),
  (match (shift_chain_frags $d):$mi,
         [{ return Helper.matchShiftImmedChain(*${mi}, ${matchinfo}); }]),
  (apply [{ Helper.applyShiftImmedChain(*${mi}, ${matchinfo}); }])>;

// Plain shifts that can distribute over bitwise operations (saturating shifts
// such as G_SSHLSAT and G_USHLSAT do not distribute over bitwise logic).
def plain_shift_chain_frags : GICombinePatFrag<
  (outs root:$dst), (ins),
  !foreach(op, [G_SHL, G_ASHR, G_LSHR],
           (pattern (op $dst, $base, $amt)))>;

// Transform shift (logic (shift X, C0), Y), C1
//        -> logic (shift X, (C0+C1)), (shift Y, C1), if shifts are same
def shift_of_shifted_logic_matchdata : GIDefMatchData<"ShiftOfShiftedLogic">;
def shift_of_shifted_logic_chain : GICombineRule<
  (defs root:$d, shift_of_shifted_logic_matchdata:$matchinfo),
  (match (plain_shift_chain_frags $d):$mi,
         [{ return Helper.matchShiftOfShiftedLogic(*${mi}, ${matchinfo}); }]),
  (apply [{ Helper.applyShiftOfShiftedLogic(*${mi}, ${matchinfo}); }])>;

foreach mulop = [G_MUL, G_SMULL, G_UMULL] in
def mulop#_to_shl : GICombineRule<
  (defs root:$dst, unsigned_matchinfo:$matchinfo),
  (match (mulop $dst, $src1, $src2):$mi,
         [{ return Helper.matchCombineMulToShl(*${mi}, ${matchinfo}); }]),
  (apply [{ Helper.applyCombineMulToShl(*${mi}, ${matchinfo}); }])>;
def mul_to_shl : GICombineGroup<[G_MUL_to_shl, G_SMULL_to_shl, G_UMULL_to_shl]>;

// (sub x, C) -> (add x, -C)
def sub_to_add : GICombineRule<
  (defs root:$d, build_fn_matchinfo:$matchinfo),
  (match (G_CONSTANT $c, $imm),
         (G_SUB $d, $op1, $c):$mi,
         [{ return Helper.matchCombineSubToAdd(*${mi}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFnNoErase(*${mi}, ${matchinfo}); }])>;

// Fold (sub a, (mul x, C)) -> (add a, (mul x, -C)), if mul has one use.
def sub_of_mul_const : GICombineRule<
  (defs root:$d),
  (match (G_CONSTANT $c, $imm),
         (G_MUL $mul, $x, $c),
         (G_SUB $d, $a, $mul),
         (GIHasOneUse $mul)),
  (apply (G_SUB $negc, 0, $c),
         (G_MUL $newmul, $x, $negc),
         (G_ADD $d, $a, $newmul))>;

// (sub -1, x) -> (xor x, -1)
def sub_minus_one : GICombineRule<
  (defs root:$root),
  (match (G_SUB $root, -1, $op1)),
  (apply (G_XOR $root, $op1, -1))>;

// shl ([asz]ext x), y => zext (shl x, y), if shift does not overflow int
def reduce_shl_of_extend_matchdata : GIDefMatchData<"RegisterImmPair">;
def reduce_shl_of_extend : GICombineRule<
  (defs root:$dst, reduce_shl_of_extend_matchdata:$matchinfo),
  (match (G_SHL $dst, $src0, $src1):$mi,
         [{ return Helper.matchCombineShlOfExtend(*${mi}, ${matchinfo}); }]),
  (apply [{ Helper.applyCombineShlOfExtend(*${mi}, ${matchinfo}); }])>;

// Combine bitreverse(shl (bitreverse x), y)) -> (lshr x, y)
def bitreverse_shl : GICombineRule<
  (defs root:$d),
  (match (G_BITREVERSE $rev, $val),
         (G_SHL $src, $rev, $amt):$mi,
         (G_BITREVERSE $d, $src),
         [{ return Helper.isLegalOrBeforeLegalizer({TargetOpcode::G_LSHR,
                                                   {MRI.getType(${val}.getReg()),
                                                    MRI.getType(${amt}.getReg())}}); }]),
  (apply (G_LSHR $d, $val, $amt))>;

// Combine bitreverse(lshr (bitreverse x), y)) -> (shl x, y)
def bitreverse_lshr : GICombineRule<
  (defs root:$d),
  (match (G_BITREVERSE $rev, $val),
         (G_LSHR $src, $rev, $amt):$mi,
         (G_BITREVERSE $d, $src),
         [{ return Helper.isLegalOrBeforeLegalizer({TargetOpcode::G_SHL,
                                                   {MRI.getType(${val}.getReg()),
                                                    MRI.getType(${amt}.getReg())}}); }]),
  (apply (G_SHL $d, $val, $amt))>;

// Combine (shl (add x, c1), c2) -> (add (shl x, c2), c1 << c2)
// Combine (shl (or x, c1), c2) -> (or (shl x, c2), c1 << c2)
class commute_shift_binop<Instruction binop> : GICombineRule<
  (defs root:$dst),
  (match (binop $binop_dst, $x, $c1):$binop,
         (G_SHL $dst, $binop_dst, $c2):$shl,
         [{ return MRI.hasOneNonDBGUse(${binop_dst}.getReg()) &&
                   isConstantOrConstantSplatVector(${c1}.getReg(), MRI) &&
                   isConstantOrConstantSplatVector(${c2}.getReg(), MRI) &&
                   Helper.isDesirableToCommuteWithShift(*${shl}); }]),
  (apply (G_SHL GITypeOf<"$dst">:$s1, $x, $c2),
         (G_SHL GITypeOf<"$dst">:$s2, $c1, $c2),
         (binop $dst, $s1, $s2))>;
def commute_shift_add : commute_shift_binop<G_ADD>;
def commute_shift_or : commute_shift_binop<G_OR>;
def commute_shift : GICombineGroup<[commute_shift_add, commute_shift_or]>;

// Fold (lshr (trunc (lshr x, C1)), C2) -> trunc (lshr x, (C1 + C2))
def lshr_of_trunc_of_lshr_matchdata : GIDefMatchData<"LshrOfTruncOfLshr">;
def lshr_of_trunc_of_lshr : GICombineRule<
  (defs root:$root, lshr_of_trunc_of_lshr_matchdata:$matchinfo),
  (match (G_LSHR $d1, $x, $y):$Shift,
         (G_TRUNC $d2, $d1),
         (G_LSHR $dst, $d2, $z):$root,
         [{ return Helper.matchLshrOfTruncOfLshr(*${root}, ${matchinfo}, *${Shift}); }]),
  (apply [{ Helper.applyLshrOfTruncOfLshr(*${root}, ${matchinfo}); }])>;

def narrow_binop_feeding_and : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (G_AND $dst, $src1, $src2):$root,
         [{ return Helper.matchNarrowBinopFeedingAnd(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFnNoErase(*${root}, ${matchinfo}); }])>;

// Reusable match fragments that fire when an operand of the root is undef
// (i.e. defined by G_IMPLICIT_DEF). Each is a class parameterized by the list
// of opcodes to match, so any set of opcodes sharing the same "undef operand"
// shape is expressed once here and combined at the match side; each rule then
// supplies its own 'apply' (fold to 0, -1, undef, ...). $dst is the root def.

// Unary op ($dst = op $x) with an undef source.
class unary_undef_frag<list<Instruction> ops> : GICombinePatFrag<
  (outs root:$dst), (ins),
  !foreach(op, ops, (pattern (op $dst, $x), (G_IMPLICIT_DEF $x)))>;

// Binary op ($dst = op $x, $y) with an undef left operand ($x).
class binop_left_undef_frag<list<Instruction> ops> : GICombinePatFrag<
  (outs root:$dst), (ins),
  !foreach(op, ops, (pattern (op $dst, $x, $y), (G_IMPLICIT_DEF $x)))>;

// Binary op ($dst = op $x, $y) with an undef right operand ($y).
class binop_right_undef_frag<list<Instruction> ops> : GICombinePatFrag<
  (outs root:$dst), (ins),
  !foreach(op, ops, (pattern (op $dst, $x, $y), (G_IMPLICIT_DEF $y)))>;

// Binary op ($dst = op $x, $y) with either operand undef. Both operand
// positions are enumerated because match patterns are not auto-commuted.
class binop_any_undef_frag<list<Instruction> ops> : GICombinePatFrag<
  (outs root:$dst), (ins),
  !listconcat(
    !foreach(op, ops, (pattern (op $dst, $x, $y), (G_IMPLICIT_DEF $x))),
    !foreach(op, ops, (pattern (op $dst, $x, $y), (G_IMPLICIT_DEF $y))))>;

// [us]itofp(undef) = 0, because the result value is bounded.
def undef_to_fp_zero_frags : unary_undef_frag<[G_UITOFP, G_SITOFP]>;
def undef_to_fp_zero : GICombineRule<
  (defs root:$dst),
  (match (undef_to_fp_zero_frags $dst)),
  (apply [{ Helper.replaceInstWithFConstant(*${dst}.getParent(), 0.0); }])>;

def undef_to_int_zero_frags : binop_any_undef_frag<[G_AND, G_MUL]>;
def undef_to_int_zero: GICombineRule<
  (defs root:$dst),
  (match (undef_to_int_zero_frags $dst)),
  (apply [{ Helper.replaceInstWithConstant(*${dst}.getParent(), 0); }])>;

def undef_to_negative_one_frags : binop_any_undef_frag<[G_OR]>;
def undef_to_negative_one: GICombineRule<
  (defs root:$dst),
  (match (undef_to_negative_one_frags $dst)),
  (apply [{ Helper.replaceInstWithConstant(*${dst}.getParent(), -1); }])>;

def binop_left_undef_to_zero_frags : binop_left_undef_frag<[G_SHL, G_UDIV, G_UREM]>;
def binop_left_undef_to_zero: GICombineRule<
  (defs root:$dst),
  (match (binop_left_undef_to_zero_frags $dst)),
  (apply [{ Helper.replaceInstWithConstant(*${dst}.getParent(), 0); }])>;

def binop_right_undef_to_undef_frags : binop_right_undef_frag<[G_SHL, G_ASHR, G_LSHR]>;
def binop_right_undef_to_undef: GICombineRule<
  (defs root:$dst),
  (match (binop_right_undef_to_undef_frags $dst)),
  (apply (G_IMPLICIT_DEF $dst))>;

def unary_undef_to_zero_frags : unary_undef_frag<[G_ABS]>;
def unary_undef_to_zero: GICombineRule<
  (defs root:$dst),
  (match (unary_undef_to_zero_frags $dst)),
  (apply [{ Helper.replaceInstWithConstant(*${dst}.getParent(), 0); }])>;

def unary_undef_to_undef_frags : unary_undef_frag<
  [G_TRUNC, G_BITCAST, G_ANYEXT, G_PTRTOINT, G_INTTOPTR, G_FPTOSI, G_FPTOUI]>;
def unary_undef_to_undef : GICombineRule<
  (defs root:$dst),
  (match (unary_undef_to_undef_frags $dst)),
  (apply (G_IMPLICIT_DEF $dst))>;

// Instructions where if any source operand is undef, the instruction can be
// replaced with undef.
def propagate_undef_any_op_frags : binop_any_undef_frag<[G_ADD, G_SUB, G_XOR]>;
def propagate_undef_any_op: GICombineRule<
  (defs root:$dst),
  (match (propagate_undef_any_op_frags $dst)),
  (apply (G_IMPLICIT_DEF $dst))>;

def propagate_undef_all_ops_shuffle_vector: GICombineRule<
  (defs root:$root),
  (match (G_SHUFFLE_VECTOR $root, $src1, $src2, $mask):$mi,
          [{ return Helper.matchAllExplicitUsesAreUndef(*${mi}); }]),
  (apply (G_IMPLICIT_DEF $root))>;
def propagate_undef_all_ops_build_vector: GICombineRule<
  (defs root:$root),
  (match (G_BUILD_VECTOR $root, GIVariadic<>:$srcs):$mi,
          [{ return Helper.matchAllExplicitUsesAreUndef(*${mi}); }]),
  (apply (G_IMPLICIT_DEF $root))>;

def propagate_undef_all_ops: GICombineGroup<[propagate_undef_all_ops_shuffle_vector,
                                             propagate_undef_all_ops_build_vector]>;

// Replace a G_SHUFFLE_VECTOR with an undef mask with a G_IMPLICIT_DEF.
def propagate_undef_shuffle_mask: GICombineRule<
  (defs root:$root),
  (match (G_SHUFFLE_VECTOR $dst, $src1, $src2, $mask):$root,
         [{ return Helper.matchUndefShuffleVectorMask(*${root}); }]),
  (apply (G_IMPLICIT_DEF $dst))>;

def insert_vec_elt_out_of_bounds : GICombineRule<
  (defs root:$root),
  (match (G_INSERT_VECTOR_ELT $root, $vec, $elt, $idx):$mi,
         [{ return Helper.matchInsertExtractVecEltOutOfBounds(*${mi}); }]),
  (apply (G_IMPLICIT_DEF $root))>;
def extract_vec_elt_out_of_bounds : GICombineRule<
  (defs root:$root),
  (match (G_EXTRACT_VECTOR_ELT $root, $vec, $idx):$mi,
         [{ return Helper.matchInsertExtractVecEltOutOfBounds(*${mi}); }]),
  (apply (G_IMPLICIT_DEF $root))>;

// Replace an insert/extract element of an out of bounds index with undef.
def insert_extract_vec_elt_out_of_bounds : GICombineGroup<[
  insert_vec_elt_out_of_bounds, extract_vec_elt_out_of_bounds]>;

// Fold (cond ? x : x) -> x
// _trivial: arms are the same register; _equiv: arms are provably equivalent.
def select_same_val_trivial : GICombineRule<
  (defs root:$dst),
  (match (G_SELECT $dst, $cond, $x, $x)),
  (apply (GIReplaceReg $dst, $x))
>;
def select_same_val_equiv: GICombineRule<
  (defs root:$root),
  (match (G_SELECT $dst, $cond, $tval, $fval):$root,
    [{ return Helper.matchSelectSameVal(*${root}); }]),
  (apply (GIReplaceReg $dst, $tval))
>;
def select_same_val : GICombineGroup<[select_same_val_trivial,
                                      select_same_val_equiv]>;

// Fold (undef ? x : y) -> y
def select_undef_cmp: GICombineRule<
  (defs root:$dst),
  (match (G_IMPLICIT_DEF $undef),
         (G_SELECT $dst, $undef, $x, $y)),
  (apply (GIReplaceReg $dst, $y))
>;

def select_constant_cmp_false : GICombineRule<
  (defs root:$dst),
  (match (G_CONSTANT $cond, 0),
         (G_SELECT $dst, $cond, $tval, $fval)),
  (apply (GIReplaceReg $dst, $fval))
>;
def select_constant_cmp_true : GICombineRule<
  (defs root:$dst),
  (match (G_CONSTANT $cond, 1),
         (G_SELECT $dst, $cond, $tval, $fval)),
  (apply (GIReplaceReg $dst, $tval))
>;

def select_constant_cmp_general_false: GICombineRule<
  (defs root:$dst),
  (match (G_SELECT $dst, $cond, $tval, $fval),
    [{
      auto C = isConstantOrConstantSplatVector(${cond}.getReg(), MRI);
      return C && C->isZero();
    }]),
  (apply (GIReplaceReg $dst, $fval))>;
def select_constant_cmp_general_true: GICombineRule<
  (defs root:$dst),
  (match (G_SELECT $dst, $cond, $tval, $fval),
    [{
      auto C = isConstantOrConstantSplatVector(${cond}.getReg(), MRI);
      return C && !C->isZero();
    }]),
  (apply (GIReplaceReg $dst, $tval))>;
def select_constant_cmp : GICombineGroup<[select_constant_cmp_false,
                                          select_constant_cmp_true,
                                          select_constant_cmp_general_false,
                                          select_constant_cmp_general_true]>;

// select c, 0, x -> and (not c), x
// Skip constant c: select_constant_cmp folds it directly, avoiding the freeze.
def select_zero_true: GICombineRule<
  (defs root:$root),
  (match (G_SELECT $dst, $c, 0, $x):$root,
    [{ return !isConstantOrConstantSplatVector(${c}.getReg(), MRI) &&
              MRI.getType(${c}.getReg()) == MRI.getType(${dst}.getReg()) &&
              VT->computeNumSignBits(${c}.getReg()) == MRI.getType(${dst}.getReg()).getScalarSizeInBits(); }]),
  (apply (G_XOR $xor, $c, -1),
         (G_FREEZE $f, $x),
         (G_AND $dst, $xor, $f))
>;

// select c, x, 0 -> and c, x
// Skip constant c: select_constant_cmp folds it directly, avoiding the freeze.
def select_zero_false: GICombineRule<
  (defs root:$root),
  (match (G_SELECT $dst, $c, $x, 0):$root,
    [{ return !isConstantOrConstantSplatVector(${c}.getReg(), MRI) &&
              MRI.getType(${c}.getReg()) == MRI.getType(${dst}.getReg()) &&
              VT->computeNumSignBits(${c}.getReg()) == MRI.getType(${dst}.getReg()).getScalarSizeInBits(); }]),
  (apply (G_FREEZE $f, $x),
         (G_AND $dst, $c, $f))
>;

// select (not c), x, y -> select c, y, x
def select_not: GICombineRule<
  (defs root:$root),
  (match (G_XOR $c, $src, -1),
         (G_SELECT $dst, $c, $x, $y):$root),
  (apply (G_SELECT $dst, $src, $y, $x))
>;

// Fold (C op x) -> (x op C)
// TODO: handle more isCommutable opcodes
// TODO: handle compares (currently not marked as isCommutable)
// The commutable integer opcodes have three operand shapes: plain 2-use
// single-def binops, 3-use [su]mulfix ops with a scale operand, and two-def
// overflow ops.
class commute_int_binop_rule<Instruction op> : GICombineRule<
  (defs root:$root),
  (match (op $dst, $lhs, $rhs):$root,
    [{ return Helper.matchCommuteConstantToRHS(*${root}); }]),
  (apply (op $dst, $rhs, $lhs, (MIFlags $root)))>;

class commute_int_mulfix_rule<Instruction op> : GICombineRule<
  (defs root:$root),
  (match (op $dst, $lhs, $rhs, $scale):$root,
    [{ return Helper.matchCommuteConstantToRHS(*${root}); }]),
  (apply (op $dst, $rhs, $lhs, $scale, (MIFlags $root)))>;

class commute_int_overflow_rule<Instruction op> : GICombineRule<
  (defs root:$root),
  (match (op $dst, $carry, $lhs, $rhs):$root,
    [{ return Helper.matchCommuteConstantToRHS(*${root}); }]),
  (apply (op $dst, $carry, $rhs, $lhs, (MIFlags $root)))>;

foreach op = [G_ADD, G_MUL, G_AND, G_OR, G_XOR, G_SMIN, G_SMAX, G_UMIN,
              G_UMAX, G_UMULH, G_SMULH, G_UMULL, G_SMULL, G_UADDSAT, G_SADDSAT] in
  def op#"_commute_constant_to_rhs" : commute_int_binop_rule<op>;
foreach op = [G_SMULFIX, G_UMULFIX, G_SMULFIXSAT, G_UMULFIXSAT] in
  def op#"_commute_constant_to_rhs" : commute_int_mulfix_rule<op>;
foreach op = [G_UADDO, G_SADDO, G_UMULO, G_SMULO] in
  def op#"_commute_constant_to_rhs" : commute_int_overflow_rule<op>;

def commute_int_constant_to_rhs : GICombineGroup<[
  G_ADD_commute_constant_to_rhs, G_MUL_commute_constant_to_rhs,
  G_AND_commute_constant_to_rhs, G_OR_commute_constant_to_rhs,
  G_XOR_commute_constant_to_rhs, G_SMIN_commute_constant_to_rhs,
  G_SMAX_commute_constant_to_rhs, G_UMIN_commute_constant_to_rhs,
  G_UMAX_commute_constant_to_rhs, G_UMULH_commute_constant_to_rhs,
  G_SMULH_commute_constant_to_rhs, G_UADDSAT_commute_constant_to_rhs,
  G_SADDSAT_commute_constant_to_rhs,
  G_SMULFIX_commute_constant_to_rhs, G_UMULFIX_commute_constant_to_rhs,
  G_SMULFIXSAT_commute_constant_to_rhs, G_UMULFIXSAT_commute_constant_to_rhs,
  G_UADDO_commute_constant_to_rhs, G_SADDO_commute_constant_to_rhs,
  G_UMULO_commute_constant_to_rhs, G_SMULO_commute_constant_to_rhs]>;

class commute_fp_binop_rule<Instruction op> : GICombineRule<
  (defs root:$root),
  (match (op $dst, $lhs, $rhs):$root,
    [{ return Helper.matchCommuteFPConstantToRHS(*${root}); }]),
  (apply (op $dst, $rhs, $lhs, (MIFlags $root)))>;

foreach op = [G_FADD, G_FMUL, G_FMINNUM, G_FMAXNUM, G_FMINNUM_IEEE,
              G_FMAXNUM_IEEE, G_FMINIMUM, G_FMAXIMUM] in
  def op#"_commute_fp_constant_to_rhs" : commute_fp_binop_rule<op>;

def commute_fp_constant_to_rhs : GICombineGroup<[
  G_FADD_commute_fp_constant_to_rhs, G_FMUL_commute_fp_constant_to_rhs,
  G_FMINNUM_commute_fp_constant_to_rhs, G_FMAXNUM_commute_fp_constant_to_rhs,
  G_FMINNUM_IEEE_commute_fp_constant_to_rhs,
  G_FMAXNUM_IEEE_commute_fp_constant_to_rhs,
  G_FMINIMUM_commute_fp_constant_to_rhs,
  G_FMAXIMUM_commute_fp_constant_to_rhs]>;

def commute_constant_to_rhs : GICombineGroup<[
  commute_int_constant_to_rhs,
  commute_fp_constant_to_rhs
]>;

// Fold x op 0 -> x
def right_identity_zero_frags : GICombinePatFrag<
  (outs root:$dst), (ins $x),
  !foreach(op,
           [G_SUB, G_ADD, G_OR, G_XOR, G_SHL, G_ASHR,
            G_LSHR, G_PTR_ADD, G_ROTL, G_ROTR],
           (pattern (op $dst, $x, 0)))>;
def right_identity_zero: GICombineRule<
  (defs root:$dst),
  (match (right_identity_zero_frags $dst, $lhs)),
  (apply (GIReplaceReg $dst, $lhs))
>;

def right_identity_neg_zero_fp: GICombineRule<
  (defs root:$dst),
  (match (G_FADD $dst, $x, $y):$root,
    [{ return Helper.matchConstantFPOp(${y}, -0.0); }]),
  (apply (GIReplaceReg $dst, $x))
>;

def right_identity_neg_zero_fp_nsz: GICombineRule<
  (defs root:$dst),
  (match (G_FADD $dst, $x, $y, (MIFlags FmNsz)):$root,
    [{ return Helper.matchConstantFPOp(${y}, 0.0); }]),
  (apply (GIReplaceReg $dst, $x))
>;

// Fold x op 1 -> x
def right_identity_one_int: GICombineRule<
  (defs root:$dst),
  (match (G_MUL $dst, $x, 1)),
  (apply (GIReplaceReg $dst, $x))
>;

// fold (A - B) - 1  ->  add (xor B, -1), A
def sub_one_from_sub: GICombineRule<
  (defs root:$dst),
  (match (G_SUB $sub1, $a, $b),
         (G_SUB $dst, $sub1, 1),
         [{ return MRI.hasOneNonDBGUse(${sub1}.getReg()); }]),
  (apply (G_XOR $xor1, $b, -1),
         (G_ADD $dst, $xor1, $a))>;

def right_identity_one_fp: GICombineRule<
  (defs root:$dst),
  (match (G_FMUL $dst, $x, $y):$root,
    [{ return Helper.matchConstantFPOp(${y}, 1.0); }]),
  (apply (GIReplaceReg $dst, $x))
>;

def right_identity_neg_one_fp: GICombineRule<
  (defs root:$dst),
  (match (G_FMUL $dst, $x, $y):$root,
    [{ return Helper.matchConstantFPOp(${y}, -1.0); }]),
  (apply (G_FNEG $dst, $x))
>;

def right_identity_one : GICombineGroup<[right_identity_one_int, right_identity_one_fp]>;

// Fold (x op x) - > x
def binop_same_val_frags : GICombinePatFrag<
  (outs root:$dst), (ins $x),
  [
    (pattern (G_AND $dst, $x, $x)),
    (pattern (G_OR $dst, $x, $x)),
  ]
>;
def binop_same_val: GICombineRule<
  (defs root:$dst),
  (match (binop_same_val_frags $dst, $src)),
  (apply (GIReplaceReg $dst, $src))
>;

// Fold x op x -> 0
def same_val_zero_frags : GICombinePatFrag<
  (outs root:$dst), (ins $x),
  !foreach(op,
           [G_SUB, G_XOR],
           (pattern (op $dst, $x, $x)))>;

def same_val_zero: GICombineRule<
  (defs root:$dst),
  (match (same_val_zero_frags $dst, $x)),
  (apply (COPY $dst, (GITypeOf<"$x"> 0)))
>;

// Fold (0 op x) -> 0. Use matchConstantOp so splat-zero LHS matches.
def binop_left_to_zero_frags : GICombinePatFrag<
  (outs root:$dst), (ins $zero, $rhs),
  !foreach(op,
           [G_SHL, G_LSHR, G_ASHR, G_SDIV, G_UDIV, G_SREM, G_UREM, G_MUL],
           (pattern (op $dst, $zero, $rhs)))>;

def binop_left_to_zero: GICombineRule<
  (defs root:$dst),
  (match (binop_left_to_zero_frags $dst, $zero, $rhs),
         [{ return Helper.matchConstantOp(${zero}, 0); }]),
  (apply (GIReplaceReg $dst, $zero))
>;

def bitwise_binop_frags : GICombinePatFrag<
  (outs root:$dst), (ins),
  !foreach(op, [G_AND, G_OR, G_XOR],
           (pattern (op $dst, $x, $y)))>;

// Fold `a bitwiseop (~b +/- c)` -> `a bitwiseop ~(b -/+ c)`
def binop_with_neg : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (bitwise_binop_frags $root):$mi,
    [{ return Helper.matchBinopWithNeg(*${mi}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${mi}, ${matchinfo}); }])
>;

def urem_pow2_to_mask : GICombineRule<
  (defs root:$root),
  (match (G_UREM $dst, $x, $y):$root,
    [{ return Helper.matchOperandIsKnownToBeAPowerOfTwo(${y},
                                                       /*OrNegative=*/false,
                                                       /*OrZero=*/true); }]),
  (apply [{ Helper.applySimplifyURemByPow2(*${root}); }])
>;

// Push a binary operator through a select on constants.
//
// binop (select cond, K0, K1), K2 ->
//   select cond, (binop K0, K2), (binop K1, K2)

// Every binary operator that has constant folding. We currently do
// not have constant folding for G_FPOW, G_FMAXNUM_IEEE or
// G_FMINNUM_IEEE.
// 26 opcodes exceed the 16-permutation cap for a single !foreach frag, so
// splitted into two frags under a group keeping the original rule name.
// All 26 share the (op $dst, $x, $y) shape, so the partition is arbitrary.
def fold_binop_into_select_frags_a : GICombinePatFrag<
  (outs root:$dst), (ins),
  !foreach(op, [G_ADD, G_SUB, G_PTR_ADD, G_AND, G_OR, G_XOR,
                G_SDIV, G_SREM, G_UDIV, G_UREM, G_LSHR, G_ASHR, G_SHL],
           (pattern (op $dst, $x, $y)))>;
def fold_binop_into_select_frags_b : GICombinePatFrag<
  (outs root:$dst), (ins),
  !foreach(op, [G_SMIN, G_SMAX, G_UMIN, G_UMAX,
                G_FMUL, G_FADD, G_FSUB, G_FDIV, G_FREM,
                G_FMINNUM, G_FMAXNUM, G_FMINIMUM, G_FMAXIMUM],
           (pattern (op $dst, $x, $y)))>;

class fold_binop_into_select_rule<GICombinePatFrag frags> : GICombineRule<
  (defs root:$root, unsigned_matchinfo:$select_op_no),
  (match (frags $root):$mi,
    [{ return Helper.matchFoldBinOpIntoSelect(*${mi}, ${select_op_no}); }]),
  (apply [{ Helper.applyFoldBinOpIntoSelect(*${mi}, ${select_op_no}); }])>;

def fold_binop_into_select_a : fold_binop_into_select_rule<fold_binop_into_select_frags_a>;
def fold_binop_into_select_b : fold_binop_into_select_rule<fold_binop_into_select_frags_b>;
def fold_binop_into_select : GICombineGroup<[fold_binop_into_select_a,
                                             fold_binop_into_select_b]>;

// Transform d = [su]div(x, y) and r = [su]rem(x, y) - > d, r = [su]divrem(x, y)
def div_rem_to_divrem_matchdata : GIDefMatchData<"MachineInstr *">;
def div_rem_to_divrem_frags : GICombinePatFrag<
  (outs root:$dst), (ins),
  !foreach(op, [G_SDIV, G_UDIV, G_SREM, G_UREM],
           (pattern (op $dst, $x, $y)))>;
def div_rem_to_divrem : GICombineRule<
  (defs root:$root, div_rem_to_divrem_matchdata:$matchinfo),
  (match (div_rem_to_divrem_frags $root):$mi,
    [{ return Helper.matchCombineDivRem(*${mi}, ${matchinfo}); }]),
  (apply [{ Helper.applyCombineDivRem(*${mi}, ${matchinfo}); }])
>;

// Fold (x op 0) - > 0
def binop_right_to_zero: GICombineRule<
  (defs root:$dst),
  (match (G_MUL $dst, $lhs, 0:$zero)),
  (apply (GIReplaceReg $dst, $zero))
>;

// Erase unordered stores of undef. Volatile and ordered atomic stores stay.
def erase_undef_store : GICombineRule<
  (defs root:$root),
  (match (G_IMPLICIT_DEF $val),
         (G_STORE $val, $ptr):$root,
         [{ return cast<GStore>(${root})->isUnordered(); }]),
  (apply (GIEraseRoot))
>;

// Fold ((0-A) + B) -> B - A, (A + (0-B)) -> A - B (negation is G_SUB 0, x).
// !foreach covers both G_ADD operand orders.
def simplify_add_to_sub_frags : GICombinePatFrag<
  (outs root:$dst), (ins $newlhs, $newrhs),
  !foreach(inst, [(G_ADD $dst, $neg, $newlhs), (G_ADD $dst, $newlhs, $neg)],
    (pattern (G_CONSTANT $zero, 0),
             (G_SUB $neg, $zero, $newrhs),
             inst))>;
def simplify_add_to_sub : GICombineRule <
  (defs root:$dst),
  (match (simplify_add_to_sub_frags $dst, $newlhs, $newrhs)),
  (apply (G_SUB $dst, $newlhs, $newrhs))
>;

// Fold fp_op(cst) to the constant result of the floating point operation.
class constant_fold_unary_fp_op_rule<Instruction opcode> : GICombineRule <
  (defs root:$dst, build_fn_matchinfo:$matchinfo),
  (match (opcode $dst, $src0):$root,
   [{ return Helper.matchConstantFoldFPUnary(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${matchinfo}); }])
>;

def constant_fold_fneg : constant_fold_unary_fp_op_rule<G_FNEG>;
def constant_fold_fabs : constant_fold_unary_fp_op_rule<G_FABS>;
def constant_fold_fsqrt : constant_fold_unary_fp_op_rule<G_FSQRT>;
def constant_fold_flog2 : constant_fold_unary_fp_op_rule<G_FLOG2>;
def constant_fold_fptrunc : constant_fold_unary_fp_op_rule<G_FPTRUNC>;
def constant_fold_fpext : constant_fold_unary_fp_op_rule<G_FPEXT>;
def constant_fold_fceil : constant_fold_unary_fp_op_rule<G_FCEIL>;
def constant_fold_ffloor : constant_fold_unary_fp_op_rule<G_FFLOOR>;
def constant_fold_intrinsic_trunc : constant_fold_unary_fp_op_rule<G_INTRINSIC_TRUNC>;
def constant_fold_intrinsic_round : constant_fold_unary_fp_op_rule<G_INTRINSIC_ROUND>;
def constant_fold_intrinsic_roundeven : constant_fold_unary_fp_op_rule<G_INTRINSIC_ROUNDEVEN>;
def constant_fold_frint : constant_fold_unary_fp_op_rule<G_FRINT>;
def constant_fold_fnearbyint : constant_fold_unary_fp_op_rule<G_FNEARBYINT>;

// Fold constant zero int to fp conversions.
class itof_const_zero_fold_rule<Instruction opcode> : GICombineRule <
  (defs root:$dst),
  (match (opcode $dst, 0)),
  // Can't use COPY $dst, 0 here because the 0 operand may be a smaller type
  // than the destination for itofp.
  (apply [{ Helper.replaceInstWithFConstant(*${dst}.getParent(), 0.0); }])
>;
def itof_const_zero_fold_si : itof_const_zero_fold_rule<G_SITOFP>;
def itof_const_zero_fold_ui : itof_const_zero_fold_rule<G_UITOFP>;

def constant_fold_fp_ops : GICombineGroup<[
  constant_fold_fneg,
  constant_fold_fabs,
  constant_fold_fsqrt,
  constant_fold_flog2,
  constant_fold_fptrunc,
  constant_fold_fpext,
  constant_fold_fceil,
  constant_fold_ffloor,
  constant_fold_intrinsic_trunc,
  constant_fold_intrinsic_round,
  constant_fold_intrinsic_roundeven,
  constant_fold_frint,
  constant_fold_fnearbyint,
  itof_const_zero_fold_si,
  itof_const_zero_fold_ui
]>;

// Fold int2ptr(ptr2int(x)) -> x, if the integer is at least as wide as the
// pointer.
def p2i_to_i2p: GICombineRule<
  (defs root:$root),
  (match (G_PTRTOINT $mid, $x),
         (G_INTTOPTR $dst, $mid):$root,
    [{ return MRI.getType(${x}.getReg()) == MRI.getType(${dst}.getReg()) &&
              MRI.getType(${mid}.getReg()).getScalarSizeInBits() >=
                  MRI.getType(${x}.getReg()).getScalarSizeInBits(); }]),
  (apply (GIReplaceReg $dst, $x))
>;

// Fold ptr2int(int2ptr(x)), preserving truncation to the pointer width.
def i2p_to_p2i: GICombineRule<
  (defs root:$root),
  (combine (G_INTTOPTR $t, $ptr),
           (G_PTRTOINT $dst, $t):$root,
    [{ unsigned PtrSize = MRI.getType(${t}.getReg()).getScalarSizeInBits();
       Register Src = ${ptr}.getReg();
       LLT SrcTy = MRI.getType(Src);
       LLT DstTy = MRI.getType(${dst}.getReg());
       if (PtrSize < SrcTy.getScalarSizeInBits() &&
           PtrSize < DstTy.getScalarSizeInBits()) {
         LLT TruncTy = SrcTy.changeElementSize(PtrSize);
         Src = Helper.getBuilder().buildTrunc(TruncTy, Src).getReg(0);
       }
       Helper.getBuilder().buildZExtOrTrunc(${dst}.getReg(), Src);
       ${root}->eraseFromParent();
       return true; }])>;

// Fold add ptrtoint(x), y -> ptrtoint (ptr_add x), y
// !foreach covers both G_ADD operand orders; residue checks equal bitwidths.
def add_p2i_to_ptradd_frags : GICombinePatFrag<
  (outs root:$dst), (ins $ptr, $other),
  !foreach(inst, [(G_ADD $dst, $x, $other), (G_ADD $dst, $other, $x)],
    (pattern (G_PTRTOINT $x, $ptr), inst))>;
def add_p2i_to_ptradd : GICombineRule<
  (defs root:$dst),
  (match (add_p2i_to_ptradd_frags $dst, $ptr, $other),
    [{ return MRI.getType(${ptr}.getReg()).getScalarSizeInBits() ==
              MRI.getType(${dst}.getReg()).getScalarSizeInBits(); }]),
  (apply (G_PTR_ADD $padd, $ptr, $other),
         (G_PTRTOINT $dst, $padd))
>;

// Fold (ptr_add (int2ptr C1), C2) -> C1 + C2 (zext(C1)+sext(C2) folded in C++).
def const_ptradd_to_i2p: GICombineRule<
  (defs root:$root, apint_matchinfo:$info),
  (match (G_CONSTANT $c1reg, $c1imm),
         (G_INTTOPTR $base, $c1reg),
         (G_CONSTANT $c2reg, $c2imm),
         (G_PTR_ADD $dst, $base, $c2reg):$root,
    [{ LLT DstTy = MRI.getType(${dst}.getReg());
       APInt NewCst = ${c1imm}.getCImm()->getValue().zextOrTrunc(
           DstTy.getSizeInBits());
       NewCst += ${c2imm}.getCImm()->getValue().sextOrTrunc(
           DstTy.getSizeInBits());
       ${info} = NewCst;
       return true; }]),
  (apply [{ Helper.getBuilder().setInstrAndDebugLoc(*${root});
            Helper.getBuilder().buildConstant(${dst}, ${info});
            ${root}->eraseFromParent(); }])
>;

// Simplify: (logic_op (op x...), (op y...)) -> (op (logic_op x, y))
def hoist_logic_op_with_same_opcode_hands: GICombineRule <
  (defs root:$root, instruction_steps_matchdata:$info),
  (match (bitwise_binop_frags $root):$mi,
    [{ return Helper.matchHoistLogicOpWithSameOpcodeHands(*${mi}, ${info}); }]),
  (apply [{ Helper.applyBuildInstructionSteps(*${mi}, ${info});}])
>;

// Fold ashr (shl x, C), C -> sext_inreg (C)
def shl_ashr_to_sext_inreg_matchinfo : GIDefMatchData<"std::tuple<Register, int64_t>">;
def shl_ashr_to_sext_inreg : GICombineRule<
  (defs root:$root, shl_ashr_to_sext_inreg_matchinfo:$info),
  (match (G_ASHR $dst, $src1, $src2): $root,
    [{ return Helper.matchAshrShlToSextInreg(*${root}, ${info}); }]),
  (apply [{ Helper.applyAshShlToSextInreg(*${root}, ${info});}])
>;

// Fold sub 0, (and x, 1) -> sext_inreg x, 1
def neg_and_one_to_sext_inreg : GICombineRule<
  (defs root:$dst),
  (match (G_AND $and, $x, 1),
         (G_SUB $dst, 0, $and),
         [{ return MRI.hasOneNonDBGUse(${and}.getReg()) &&
            Helper.isLegalOrBeforeLegalizer({
              TargetOpcode::G_SEXT_INREG,
              {MRI.getType(${x}.getReg())},
              {},
              {1}
            });
         }]),
  (apply (G_SEXT_INREG $dst, $x, 1))
>;

// Fold and(and(x, C1), C2) -> C1&C2 ? and(x, C1&C2) : 0
def overlapping_and: GICombineRule <
  (defs root:$root, build_fn_matchinfo:$info),
  (match (G_AND $dst, $x, $y):$root,
         [{ return Helper.matchOverlappingAnd(*${root}, ${info}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${info}); }])
>;

// Fold (x & y) -> x or (x & y) -> y when (x & y) is known to equal x or equal y.
def redundant_and: GICombineRule <
  (defs root:$root, register_matchinfo:$matchinfo),
  (match (G_AND $dst, $src1, $src2):$root,
         [{ return Helper.matchRedundantAnd(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.replaceSingleDefInstWithReg(*${root}, ${matchinfo}); }])
>;

// Fold (x | y) -> x or (x | y) -> y when (x | y) is known to equal x or equal y.
def redundant_or: GICombineRule <
  (defs root:$root, register_matchinfo:$matchinfo),
  (match (G_OR $dst, $src1, $src2):$root,
         [{ return Helper.matchRedundantOr(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.replaceSingleDefInstWithReg(*${root}, ${matchinfo}); }])
>;

// Extracting the top W bits and sign-extending is an arithmetic shift.
def sext_inreg_of_lshr_to_ashr : GICombineRule<
  (defs root:$root),
  (match (G_CONSTANT $amt, $shift),
         (G_LSHR $tmp, $src, $amt),
         (G_SEXT_INREG $dst, $tmp, $width):$root,
         [{ LLT Ty = MRI.getType(${dst}.getReg());
            int64_t Width = ${width}.getImm();
            const APInt &Shift = ${shift}.getCImm()->getValue();
            return Ty.isScalar() && Width > 0 &&
                   Width < Ty.getScalarSizeInBits() &&
                   Shift == Ty.getScalarSizeInBits() - Width &&
                   Helper.isLegalOrBeforeLegalizer(
                       {TargetOpcode::G_ASHR,
                        {Ty, MRI.getType(${amt}.getReg())}}); }]),
  (apply (G_ASHR $dst, $src, $amt))>;

// If the input is already sign extended, just drop the extension.
// sext_inreg x, K ->
//   if computeNumSignBits(x) >= (x.getScalarSizeInBits() - K + 1)
def redundant_sext_inreg: GICombineRule <
  (defs root:$root),
  (match (G_SEXT_INREG $dst, $src, $sz):$root,
         [{ return Helper.matchRedundantSExtInReg(*${root}); }]),
     (apply (GIReplaceReg $dst, $src))
>;

// Convert G_SEXT_INREG(G_ZEXT) -> G_SEXT
class redundant_ext_sext_inreg<Instruction Ext>: GICombineRule <
  (defs root:$root),
  (match (Ext $tmp, $src),
         (G_SEXT_INREG $dst, $tmp, $amt):$root,
         [{ LLT SrcTy = MRI.getType(${src}.getReg());
            return ${amt}.getImm() <= SrcTy.getScalarSizeInBits() &&
                   VT->computeNumSignBits(${src}.getReg()) >=
                   (SrcTy.getScalarSizeInBits() - ${amt}.getImm() + 1); }]),
  (apply (G_SEXT $dst, $src))
>;
def redundant_zext_sext_inreg : redundant_ext_sext_inreg<G_ZEXT>;
def redundant_aext_sext_inreg : redundant_ext_sext_inreg<G_ANYEXT>;

// Convert G_SEXT_INREG(G_ZEXT(G_UNMERGE(G_ZEXT))) -> G_SEXT(G_UNMERGE(G_SEXT))
class redundant_ext_unmerge_sext_inreg<Instruction Ext>: GICombineRule <
  (defs root:$root),
  (match (Ext $tmp1, $src),
         (G_UNMERGE_VALUES $tmp2, $tmp3, $tmp1):$unmerge,
         (Ext $tmp4, $tmp2),
         (G_SEXT_INREG $dst, $tmp4, $amt):$root,
         [{ LLT SrcTy = MRI.getType(${src}.getReg());
            return ${amt}.getImm() <= SrcTy.getScalarSizeInBits() &&
                   MRI.getType(${tmp2}.getReg()).getScalarType() ==
                     MRI.getType(${tmp1}.getReg()).getScalarType() &&
                   VT->computeNumSignBits(${src}.getReg()) >=
                     (SrcTy.getScalarSizeInBits() - ${amt}.getImm() + 1); }]),
  (apply [{ auto SExt1 = Helper.getBuilder().buildSExt(MRI.getType(${tmp1}.getReg()), ${src}.getReg());
            auto Unmerge = Helper.getBuilder().buildUnmerge(MRI.getType(${tmp2}.getReg()), SExt1);
            unsigned UnmergeDef = ${tmp2}.getReg() == ${unmerge}->getOperand(0).getReg() ? 0 : 1;
            Helper.getBuilder().buildSExt(${dst}.getReg(), Unmerge.getReg(UnmergeDef));
            ${root}->eraseFromParent(); }])
>;
def redundant_zext_unmerge_sext_inreg : redundant_ext_unmerge_sext_inreg<G_ZEXT>;
def redundant_aext_unmerge_sext_inreg : redundant_ext_unmerge_sext_inreg<G_ANYEXT>;

// Fold (anyext (trunc x)) -> x if the source type is same as
// the destination type.
def anyext_trunc_fold: GICombineRule <
  (defs root:$root, register_matchinfo:$matchinfo),
  (match (G_ANYEXT $dst, $src):$root,
         [{ return Helper.matchCombineAnyExtTrunc(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.replaceSingleDefInstWithReg(*${root}, ${matchinfo}); }])
>;

// Fold (zext (trunc x)) -> x if the source type is same as the destination type
// and truncated bits are known to be zero.
def zext_trunc_fold: GICombineRule <
  (defs root:$root, register_matchinfo:$matchinfo),
  (match (G_ZEXT $dst, $src):$root,
         [{ return Helper.matchCombineZextTrunc(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.replaceSingleDefInstWithReg(*${root}, ${matchinfo}); }])
>;

def not_cmp_fold : GICombineRule<
  (defs root:$d, register_vector_matchinfo:$info),
  (match (G_XOR $dst, $src1, $src2): $d,
  [{ return Helper.matchNotCmp(*${d}, ${info}); }]),
  (apply [{ Helper.applyNotCmp(*${d}, ${info}); }])
>;

// Fold (fneg (fneg x)) -> x.
def fneg_fneg_fold: GICombineRule <
  (defs root:$dst),
  (match (G_FNEG $t, $src),
         (G_FNEG $dst, $t)),
  (apply (GIReplaceReg $dst, $src))
>;

// TODO: convert the G_UNMERGE_VALUES based-rules to structural MIR patterns once the
// combiner emitter supports variadic-def roots (i.e. GIVariadic on defs).
// Fold (unmerge(merge x, y, z)) -> z, y, z.
def unmerge_merge : GICombineRule<
  (defs root:$d, register_vector_matchinfo:$info),
  (match (wip_match_opcode G_UNMERGE_VALUES): $d,
  [{ return Helper.matchCombineUnmergeMergeToPlainValues(*${d}, ${info}); }]),
  (apply [{ Helper.applyCombineUnmergeMergeToPlainValues(*${d}, ${info}); }])
>;

// Fold merge(unmerge).
def merge_unmerge : GICombineRule<
  (defs root:$dst, register_matchinfo:$src),
  (match (G_MERGE_VALUES $dst, GIVariadic<1>:$merge_srcs):$merge,
         [{
           // Check if first source comes from G_UNMERGE_VALUES.
           Register FirstMergeSrc = ${merge_srcs}[0].getReg();
           MachineInstr *UnmergeMI = MRI.getVRegDef(FirstMergeSrc);
           if (!UnmergeMI || UnmergeMI->getOpcode() != TargetOpcode::G_UNMERGE_VALUES)
             return false;

           // Check counts match.
           unsigned NumMergeSrcs = ${merge_srcs}.size();
           unsigned NumUnmergeDefs = UnmergeMI->getNumDefs();
           if (NumMergeSrcs != NumUnmergeDefs)
             return false;

           // Verify all merge sources match unmerge defs in order.
           for (unsigned I = 0; I < NumMergeSrcs; ++I) {
             Register MergeSrc = ${merge_srcs}[I].getReg();
             Register UnmergeDef = UnmergeMI->getOperand(I).getReg();

             if (MergeSrc != UnmergeDef)
               return false;

             if (!MRI.hasOneNonDBGUse(MergeSrc))
               return false;
           }

           // Check size compatibility.
           ${src} = UnmergeMI->getOperand(NumUnmergeDefs).getReg();
           LLT SrcTy = MRI.getType(${src});
           LLT DstTy = MRI.getType(${dst}.getReg());
           if (SrcTy.getSizeInBits() != DstTy.getSizeInBits())
             return false;

           // Check bitcast legality.
           if (SrcTy != DstTy) {
             std::array<LLT, 2> Types = {{DstTy, SrcTy}};
             LegalityQuery Query(TargetOpcode::G_BITCAST, Types);
             if (!Helper.isLegalOrBeforeLegalizer(Query))
               return false;
           }

           return true;
         }]),
  (apply [{
           LLT SrcTy = MRI.getType(${src});
           LLT DstTy = MRI.getType(${dst}.getReg());

           Helper.getBuilder().setInstrAndDebugLoc(*${merge});

           if (SrcTy == DstTy) {
             Helper.replaceRegWith(MRI, ${dst}.getReg(), ${src});
           } else {
             Helper.getBuilder().buildBitcast(${dst}.getReg(), ${src});
           }

           ${merge}->eraseFromParent();
         }])
>;

// Fold (fabs (fneg x)) -> (fabs x).
def fabs_fneg_fold: GICombineRule <
  (defs root:$dst),
  (match  (G_FNEG $tmp, $x),
          (G_FABS $dst, $tmp)),
  (apply (G_FABS $dst, $x))>;

// Fold (unmerge cst) -> cst1, cst2, ...
def unmerge_cst_matchinfo : GIDefMatchData<"SmallVector<APInt, 8>">;
def unmerge_cst : GICombineRule<
  (defs root:$d, unmerge_cst_matchinfo:$info),
  (match (wip_match_opcode G_UNMERGE_VALUES): $d,
  [{ return Helper.matchCombineUnmergeConstant(*${d}, ${info}); }]),
  (apply [{ Helper.applyCombineUnmergeConstant(*${d}, ${info}); }])
>;

// Fold (unmerge undef) -> undef, undef, ...
def unmerge_undef : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$info),
  (match (wip_match_opcode G_UNMERGE_VALUES): $root,
         [{ return Helper.matchCombineUnmergeUndef(*${root}, ${info}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${info}); }])
>;

// Transform x,y<dead> = unmerge z -> x = trunc z.
def unmerge_dead_to_trunc : GICombineRule<
  (defs root:$d),
  (match (wip_match_opcode G_UNMERGE_VALUES): $d,
  [{ return Helper.matchCombineUnmergeWithDeadLanesToTrunc(*${d}); }]),
  (apply [{ Helper.applyCombineUnmergeWithDeadLanesToTrunc(*${d}); }])
>;

// Transform unmerge any build vector -> build vector anyext
def unmerge_anyext_build_vector : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (wip_match_opcode G_UNMERGE_VALUES): $root,
  [{ return Helper.matchUnmergeValuesAnyExtBuildVector(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${matchinfo}); }])
>;

// Transform x,y = unmerge(zext(z)) -> x = zext z; y = 0.
def unmerge_zext_to_zext : GICombineRule<
  (defs root:$d),
  (match (wip_match_opcode G_UNMERGE_VALUES): $d,
  [{ return Helper.matchCombineUnmergeZExtToZExt(*${d}); }]),
  (apply [{ Helper.applyCombineUnmergeZExtToZExt(*${d}); }])
>;

/// Transform merge_x_undef -> anyext.
def merge_of_x_and_undef : GICombineRule <
  (defs root:$root),
  (match (G_IMPLICIT_DEF $undef),
         (G_MERGE_VALUES $root, $x, $undef):$MI,
         [{ return Helper.isLegalOrBeforeLegalizer(
                       {TargetOpcode::G_ANYEXT,
                        {MRI.getType(${root}.getReg()),
                         MRI.getType(${x}.getReg())}}); }]),
  (apply (G_ANYEXT $root, $x))>;

/// Transform merge_x_zero -> zext.
def merge_of_x_and_zero : GICombineRule <
  (defs root:$root),
  (match (G_CONSTANT $zero, 0),
         (G_MERGE_VALUES $root, $x, $zero):$MI,
         [{ return Helper.isLegalOrBeforeLegalizer(
                       {TargetOpcode::G_ZEXT,
                        {MRI.getType(${root}.getReg()),
                         MRI.getType(${x}.getReg())}}); }]),
  (apply (G_ZEXT $root, $x))>;

// Transform build_vector(unmerge(src, 0), ... unmerge(src, n), undef, ..., undef)
// => concat_vectors(src, undef)
def combine_build_unmerge : GICombineRule<
  (defs root:$root, register_matchinfo:$unmergeSrc),
  (match (G_BUILD_VECTOR $dst, GIVariadic<>:$unused):$root,
         [{ return Helper.matchCombineBuildUnmerge(*${root}, MRI, ${unmergeSrc}); }]),
  (apply [{ Helper.applyCombineBuildUnmerge(*${root}, MRI, B, ${unmergeSrc}); }])
>;

// Transform build_vector(unmerge(src, 0), ... unmerge(src, n), undef, ..., undef)
// => shuffle_vector(src, <mask>)
def shuffle_regs_mask_matchinfo : GIDefMatchData<"ShuffleRegsAndMask">;
def combine_build_unmerge_to_shuffle : GICombineRule<
  (defs root:$root, shuffle_regs_mask_matchinfo:$unmergeSrc),
  (match (G_BUILD_VECTOR $dst, GIVariadic<>:$unused):$root,
         [{ return Helper.matchCombineBuildUnmergeToShuffle(*${root}, MRI, ${unmergeSrc}); }]),
  (apply [{ Helper.applyCombineBuildUnmergeToShuffle(*${root}, MRI, B, ${unmergeSrc}); }])
>;

def merge_combines: GICombineGroup<[
  unmerge_anyext_build_vector,
  unmerge_merge,
  merge_unmerge,
  unmerge_cst,
  unmerge_undef,
  unmerge_dead_to_trunc,
  unmerge_zext_to_zext,
  merge_of_x_and_undef,
  merge_of_x_and_zero,
  combine_build_unmerge
]>;

// Under certain conditions, transform:
//  trunc (shl x, K)     -> shl (trunc x), K//
//  trunc ([al]shr x, K) -> (trunc ([al]shr (trunc x), K))
def trunc_shift_matchinfo : GIDefMatchData<"std::pair<MachineInstr*, LLT>">;
def trunc_shift: GICombineRule <
  (defs root:$root, trunc_shift_matchinfo:$matchinfo),
  (match (G_TRUNC $dst, $src):$root,
         [{ return Helper.matchCombineTruncOfShift(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyCombineTruncOfShift(*${root}, ${matchinfo}); }])
>;

def simplify_demanded_bits : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (wip_match_opcode G_AND, G_OR, G_SHL, G_LSHR, G_ASHR):$root,
         [{ return Helper.matchSimplifyDemandedBits(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFnNoErase(*${root}, ${matchinfo}); }])>;

// Transform (mul x, -1) -> (sub 0, x)
def mul_by_neg_one: GICombineRule <
  (defs root:$dst),
  (match (G_MUL $dst, $x, -1)),
  (apply (G_SUB $dst, 0, $x))
>;

// Fold (xor (and x, y), y) -> (and (not x), y)
def xor_of_and_with_same_reg: GICombineRule <
  (defs root:$root, register_pair_matchinfo:$matchinfo),
  (match (G_XOR $dst, $src1, $src2):$root,
         [{ return Helper.matchXorOfAndWithSameReg(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyXorOfAndWithSameReg(*${root}, ${matchinfo}); }])
>;

//Transform scalar (ptr_add (G_CONSTANT 0), x) -> (int_to_ptr x).
// A literal 0 matches through G_INTTOPTR; require G_CONSTANT so
// G_PTR_ADD(G_INTTOPTR(0), x) stays a G_PTR_ADD.
// Skip a constant x so const_ptradd_to_i2p folds (ptr_add 0, C).
def ptr_add_with_zero_scalar: GICombineRule<
  (defs root:$root),
  (match (G_CONSTANT $base, 0),
         (G_PTR_ADD $dst, $base, $offset):$root,
         [{
           LLT Ty = MRI.getType(${dst}.getReg());
           return Ty.isPointer() &&
                  !isConstantOrConstantSplatVector(${offset}.getReg(), MRI) &&
                  !${root}->getMF()->getDataLayout().isNonIntegralAddressSpace(
                      Ty.getAddressSpace());
         }]),
  (apply (G_INTTOPTR $dst, $offset))>;

// A zero vector may be represented by a G_BUILD_VECTOR splat, which cannot be
// expressed as a fixed-shape pattern.
def ptr_add_with_zero_vector: GICombineRule<
  (defs root:$root),
  (match (G_PTR_ADD $dst, $base, $offset):$root,
         [{ return Helper.matchPtrAddZeroVector(*${root}); }]),
  (apply (G_INTTOPTR $dst, $offset))>;
def ptr_add_with_zero : GICombineGroup<[
  ptr_add_with_zero_scalar, ptr_add_with_zero_vector]>;

def combine_insert_vec_elts_build_vector : GICombineRule<
  (defs root:$root, register_vector_matchinfo:$info),
  (match (G_INSERT_VECTOR_ELT $dst, $src, $elt, $idx):$root,
    [{ return Helper.matchCombineInsertVecElts(*${root}, ${info}); }]),
  (apply [{ Helper.applyCombineInsertVecElts(*${root}, ${info}); }])>;

def load_or_combine : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$info),
  (match (G_OR $dst, $src1, $src2):$root,
    [{ return Helper.matchLoadOrCombine(*${root}, ${info}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${info}); }])>;

def extend_through_phis_matchdata: GIDefMatchData<"MachineInstr*">;
def extend_through_phis : GICombineRule<
  (defs root:$root, extend_through_phis_matchdata:$matchinfo),
  (match (G_PHI $dst, GIVariadic<>:$srcs):$root,
    [{ return Helper.matchExtendThroughPhis(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyExtendThroughPhis(*${root}, ${matchinfo}); }])>;

// Currently only the one combine above.
def insert_vec_elt_combines : GICombineGroup<
                            [combine_insert_vec_elts_build_vector]>;

def extract_vec_elt_build_vec : GICombineRule<
  (defs root:$root, register_matchinfo:$matchinfo),
  (match (G_EXTRACT_VECTOR_ELT $dst, $src, $idx):$root,
    [{ return Helper.matchExtractVecEltBuildVec(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyExtractVecEltBuildVec(*${root}, ${matchinfo}); }])>;

// Fold away full elt extracts from a build_vector.
def extract_all_elts_from_build_vector_matchinfo :
  GIDefMatchData<"SmallVector<std::pair<Register, MachineInstr*>>">;
def extract_all_elts_from_build_vector : GICombineRule<
  (defs root:$root, extract_all_elts_from_build_vector_matchinfo:$matchinfo),
  (match (G_BUILD_VECTOR $dst, GIVariadic<>:$srcs):$root,
    [{ return Helper.matchExtractAllEltsFromBuildVector(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyExtractAllEltsFromBuildVector(*${root}, ${matchinfo}); }])>;

def extract_vec_elt_combines : GICombineGroup<[
  extract_vec_elt_build_vec,
  extract_all_elts_from_build_vector]>;

def funnel_shift_from_or_shift : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$info),
  (match (G_OR $dst, $src1, $src2):$root,
    [{ return Helper.matchOrShiftToFunnelShift(*${root}, false, ${info}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${info}); }])
>;

def funnel_shift_from_or_shift_constants_are_legal : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$info),
  (match (G_OR $dst, $src1, $src2):$root,
    [{ return Helper.matchOrShiftToFunnelShift(*${root}, true, ${info}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${info}); }])
>;


def funnel_shift_op_frags : GICombinePatFrag<
  (outs root:$dst), (ins),
  !foreach(op, [G_FSHL, G_FSHR], (pattern (op $dst, $x, $y, $amt)))>;

class funnel_shift_to_rotate_rule<Instruction fsh, Instruction rot>
    : GICombineRule<
  (defs root:$dst),
  (match (fsh $dst, $x, $x, $amt):$root,
         [{ return Helper.isLegalOrBeforeLegalizer(
                       {TargetOpcode::}] # rot # [{,
                        {MRI.getType(${x}.getReg()),
                         MRI.getType(${x}.getReg())}}); }]),
  (apply (rot $dst, $x, $amt))>;
def funnel_shift_to_rotate_left
    : funnel_shift_to_rotate_rule<G_FSHL, G_ROTL>;
def funnel_shift_to_rotate_right
    : funnel_shift_to_rotate_rule<G_FSHR, G_ROTR>;

def funnel_shift_to_rotate : GICombineGroup<[
  funnel_shift_to_rotate_left, funnel_shift_to_rotate_right]>;

// Fold fshr x, y, 0 -> y
def funnel_shift_right_zero: GICombineRule<
  (defs root:$root),
  (match (G_FSHR $x, $y, $z, 0):$root),
  (apply (COPY $x, $z))
>;

// Fold fshl x, y, 0 -> x
def funnel_shift_left_zero: GICombineRule<
  (defs root:$root),
  (match (G_FSHL $x, $y, $z, 0):$root),
  (apply (COPY $x, $y))
>;

// Fold fsh(l/r) x, y, C -> fsh(l/r) x, y, C % bw
def funnel_shift_overshift: GICombineRule<
  (defs root:$dst),
  (match (funnel_shift_op_frags $dst):$root,
    [{ return Helper.matchConstantLargerBitWidth(*${root}, 3); }]),
  (apply [{ Helper.applyFunnelShiftConstantModulo(*${root}); }])
>;

// Transform: fshl x, z, y | shl x, y -> fshl x, z, y
// Transform: shl x, y | fshl x, z, y  -> fshl x, z, y
// FIXME: TableGen didn't handle G_OR commutativity on its own,
//        necessitating the use of !foreach to handle it manually.
def funnel_shift_or_shift_to_funnel_shift_left_frags : GICombinePatFrag<
  (outs root: $dst, $out1, $out2), (ins),
  !foreach(inst, [(G_OR $dst, $out1, $out2), (G_OR $dst, $out2, $out1)],
           (pattern (G_FSHL $out1, $x, $z, $y), (G_SHL $out2, $x, $y), inst))>;
def funnel_shift_or_shift_to_funnel_shift_left: GICombineRule<
  (defs root:$root),
  (match (funnel_shift_or_shift_to_funnel_shift_left_frags $root, $out1, $out2)),
  (apply (GIReplaceReg $root, $out1))
>;

// Transform: fshr z, x, y | srl x, y -> fshr z, x, y
// Transform: srl x, y | fshr z, x, y -> fshr z, x, y
// FIXME: TableGen didn't handle G_OR commutativity on its own,
//        necessitating the use of !foreach to handle it manually.
def funnel_shift_or_shift_to_funnel_shift_right_frags : GICombinePatFrag<
  (outs root: $dst, $out1, $out2), (ins),
  !foreach(inst, [(G_OR $dst, $out1, $out2), (G_OR $dst, $out2, $out1)],
           (pattern (G_FSHR $out1, $z, $x, $y), (G_LSHR $out2, $x, $y), inst))>;
def funnel_shift_or_shift_to_funnel_shift_right: GICombineRule<
  (defs root:$root),
  (match (funnel_shift_or_shift_to_funnel_shift_right_frags $root, $out1, $out2)),
  (apply (GIReplaceReg $root, $out1))
>;

def rotate_op_frags : GICombinePatFrag<
  (outs root:$dst), (ins),
  !foreach(op, [G_ROTR, G_ROTL], (pattern (op $dst, $x, $amt)))>;

def rotate_out_of_range : GICombineRule<
  (defs root:$dst),
  (match (rotate_op_frags $dst):$root,
    [{ return Helper.matchRotateOutOfRange(*${root}); }]),
  (apply [{ Helper.applyRotateOutOfRange(*${root}); }])
>;

def icmp_to_true_false_known_bits : GICombineRule<
  (defs root:$d, int64_matchinfo:$matchinfo),
  (match (G_ICMP $dst, $pred, $src1, $src2):$d,
         [{ return Helper.matchICmpToTrueFalseKnownBits(*${d}, ${matchinfo}); }]),
  (apply [{ Helper.replaceInstWithConstant(*${d}, ${matchinfo}); }])>;

def icmp_to_lhs_known_bits : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$info),
  (match (G_ICMP $dst, $pred, $src1, $src2):$root,
         [{ return Helper.matchICmpToLHSKnownBits(*${root}, ${info}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${info}); }])>;

def redundant_binop_in_equality : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$info),
  (match (G_ICMP $dst, $pred, $src1, $src2):$root,
         [{ return Helper.matchRedundantBinOpInEquality(*${root}, ${info}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${info}); }])>;

// Transform: (X == 0 & Y == 0) -> (X | Y) == 0
def double_icmp_zero_and_combine: GICombineRule<
  (defs root:$root),
  (match (G_ICMP $d1, $p, $s1, 0),
         (G_ICMP $d2, $p, $s2, 0),
         (G_AND $root, $d1, $d2),
         [{ return ${p}.getPredicate() == CmpInst::ICMP_EQ &&
                       !MRI.getType(${s1}.getReg()).getScalarType().isPointer() &&
                       (MRI.getType(${s1}.getReg()) ==
                           MRI.getType(${s2}.getReg())); }]),
  (apply (G_OR $ordst, $s1, $s2),
         (G_ICMP $root, $p, $ordst, 0))
>;

// Transform: (X != 0 | Y != 0) -> (X | Y) != 0
def double_icmp_zero_or_combine: GICombineRule<
  (defs root:$root),
  (match (G_ICMP $d1, $p, $s1, 0),
         (G_ICMP $d2, $p, $s2, 0),
         (G_OR $root, $d1, $d2),
         [{ return ${p}.getPredicate() == CmpInst::ICMP_NE &&
                       !MRI.getType(${s1}.getReg()).getScalarType().isPointer() &&
                       (MRI.getType(${s1}.getReg()) ==
                           MRI.getType(${s2}.getReg())); }]),
  (apply (G_OR $ordst, $s1, $s2),
         (G_ICMP $root, $p, $ordst, 0))
>;

class canonicalize_icmp_bool_rule<string pred, string opcode, dag apply_pat,
                                  bit builds_not = true> : GICombineRule<
  (defs root:$dst),
  (match (G_ICMP i1:$dst, $cc, i1:$lhs, i1:$rhs),
    "return ${cc}.getPredicate() == CmpInst::" # pred # ";",
    "LLT Ty = MRI.getType(${dst}.getReg());" #
    "return Helper.isLegalOrBeforeLegalizer({TargetOpcode::" # opcode #
                                             ", {Ty}})" #
      !if(builds_not,
        "&& Helper.isConstantLegalOrBeforeLegalizer(Ty)" #
        !if(!ne(opcode, "G_XOR"),
          "&& Helper.isLegalOrBeforeLegalizer({TargetOpcode::G_XOR, {Ty}})",
          ""),
        "") # ";"),
  apply_pat>;

// ne X, Y -> X ^ Y;  eq X, Y -> ~(X ^ Y)
def canonicalize_icmp_bool_ne : canonicalize_icmp_bool_rule<"ICMP_NE", "G_XOR",
  (apply (G_XOR $dst, $lhs, $rhs)), builds_not = false>;
def canonicalize_icmp_bool_eq : canonicalize_icmp_bool_rule<
  "ICMP_EQ", "G_XOR",
  (apply (G_XOR $tmp, $lhs, $rhs), (G_XOR $dst, $tmp, -1))>;

// ult/sgt X, Y -> ~X & Y;  ugt/slt X, Y -> X & ~Y
def canonicalize_icmp_bool_ult : canonicalize_icmp_bool_rule<
  "ICMP_ULT", "G_AND",
  (apply (G_XOR $nlhs, $lhs, -1), (G_AND $dst, $nlhs, $rhs))>;
def canonicalize_icmp_bool_sgt : canonicalize_icmp_bool_rule<
  "ICMP_SGT", "G_AND",
  (apply (G_XOR $nlhs, $lhs, -1), (G_AND $dst, $nlhs, $rhs))>;
def canonicalize_icmp_bool_ugt : canonicalize_icmp_bool_rule<
  "ICMP_UGT", "G_AND",
  (apply (G_XOR $nrhs, $rhs, -1), (G_AND $dst, $lhs, $nrhs))>;
def canonicalize_icmp_bool_slt : canonicalize_icmp_bool_rule<
  "ICMP_SLT", "G_AND",
  (apply (G_XOR $nrhs, $rhs, -1), (G_AND $dst, $lhs, $nrhs))>;

// ule/sge X, Y -> ~X | Y;  uge/sle X, Y -> X | ~Y
def canonicalize_icmp_bool_ule : canonicalize_icmp_bool_rule<
  "ICMP_ULE", "G_OR",
  (apply (G_XOR $nlhs, $lhs, -1), (G_OR $dst, $nlhs, $rhs))>;
def canonicalize_icmp_bool_sge : canonicalize_icmp_bool_rule<
  "ICMP_SGE", "G_OR",
  (apply (G_XOR $nlhs, $lhs, -1), (G_OR $dst, $nlhs, $rhs))>;
def canonicalize_icmp_bool_uge : canonicalize_icmp_bool_rule<
  "ICMP_UGE", "G_OR",
  (apply (G_XOR $nrhs, $rhs, -1), (G_OR $dst, $lhs, $nrhs))>;
def canonicalize_icmp_bool_sle : canonicalize_icmp_bool_rule<
  "ICMP_SLE", "G_OR",
  (apply (G_XOR $nrhs, $rhs, -1), (G_OR $dst, $lhs, $nrhs))>;

def canonicalize_icmp_bool : GICombineGroup<[
  canonicalize_icmp_bool_eq, canonicalize_icmp_bool_ne,
  canonicalize_icmp_bool_ult, canonicalize_icmp_bool_sgt,
  canonicalize_icmp_bool_ugt, canonicalize_icmp_bool_slt,
  canonicalize_icmp_bool_ule, canonicalize_icmp_bool_sge,
  canonicalize_icmp_bool_uge, canonicalize_icmp_bool_sle]>;

def and_or_disjoint_mask : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$info),
  (match (G_AND $dst, $src1, $src2):$root,
         [{ return Helper.matchAndOrDisjointMask(*${root}, ${info}); }]),
  (apply [{ Helper.applyBuildFnNoErase(*${root}, ${info}); }])>;

// (X&~Y)|Y --> X|Y
def or_and_xor_to_or : GICombineRule<
  (defs root:$root),
  (match (G_XOR $not, $y, -1),
         (G_AND $and, $x, $not),
         (G_OR $root, $and, $y)),
  (apply (G_OR $root, $x, $y))>;

// (X&Y)|~Y --> X|~Y
def or_and_xor_to_xor_or : GICombineRule<
  (defs root:$root),
  (match (G_XOR $not, $y, -1),
         (G_AND $and, $x, $y),
         (G_OR $root, $and, $not)),
  (apply (G_XOR $xor, $y, -1),
         (G_OR $root, $x, $xor))>;

// (X|~Y)&Y --> X&Y
def and_xor_or_to_and : GICombineRule<
  (defs root:$root),
  (match (G_XOR $not, $y, -1),
         (G_OR $or, $x, $not),
         (G_AND $root, $or, $y)),
  (apply (G_AND $root, $x, $y))>;

// (X|Y)&~Y --> X&~Y
def and_xor_or_to_xor_and : GICombineRule<
  (defs root:$root),
  (match (G_XOR $not, $y, -1),
         (G_OR $or, $x, $y),
         (G_AND $root, $or, $not)),
  (apply (G_XOR $xor, $y, -1),
         (G_AND $root, $x, $xor))>;

// fold or (xor x, y), (x or y) --> or x, y
def or_xor_or : GICombineRule<
  (defs root:$root),
  (match (G_XOR $xor, $x, $y),
         (G_OR $or, $x, $y),
         (G_OR $root, $xor, $or)),
  (apply (G_OR $root, $x, $y))>;

// fold or (xor x, y), (x and y) --> or x, y
def or_xor_and : GICombineRule<
  (defs root:$root),
  (match (G_XOR $xor, $x, $y),
         (G_AND $and, $x, $y),
         (G_OR $root, $xor, $and)),
  (apply (G_OR $root, $x, $y))>;

def or_and_xor_combines : GICombineGroup<[or_and_xor_to_or,
                                          or_and_xor_to_xor_or,
                                          and_xor_or_to_and,
                                          and_xor_or_to_xor_and,
                                          or_xor_or,
                                          or_xor_and]>;

def bitfield_extract_from_and : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$info),
  (match (G_CONSTANT $mask, $imm2),
         (G_CONSTANT $lsb, $imm1),
         (G_LSHR $shift, $x, $lsb),
         (G_AND $root, $shift, $mask):$root,
    [{ return Helper.matchBitfieldExtractFromAnd(*${root}, ${info}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${info}); }])>;

def funnel_shift_combines : GICombineGroup<[funnel_shift_from_or_shift,
                                            funnel_shift_to_rotate,
                                            funnel_shift_right_zero,
                                            funnel_shift_left_zero,
                                            funnel_shift_overshift,
                                            funnel_shift_or_shift_to_funnel_shift_left,
                                            funnel_shift_or_shift_to_funnel_shift_right]>;

def bitfield_extract_from_sext_inreg : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$info),
  (match (G_SEXT_INREG $dst, $src, $sz):$root,
    [{ return Helper.matchBitfieldExtractFromSExtInReg(*${root}, ${info}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${info}); }])>;

def ashr_lshr_frags : GICombinePatFrag<
  (outs root:$dst), (ins),
  !foreach(op, [G_ASHR, G_LSHR], (pattern (op $dst, $src, $amt)))>;

def bitfield_extract_from_shr : GICombineRule<
  (defs root:$dst, build_fn_matchinfo:$info),
  (match (ashr_lshr_frags $dst):$root,
    [{ return Helper.matchBitfieldExtractFromShr(*${root}, ${info}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${info}); }])>;

// Replace a 1-bit G_UBFX of a bit that is a copy of the sign bit with a shift
// of the sign bit into bit 0, which can fold into users such as G_ADD.
def ubfx_sign_bit_to_lshr : GICombineRule<
  (defs root:$root),
  (match (G_CONSTANT $lsb, $lsbimm),
         (G_UBFX $dst, $src, $lsb, 1):$root,
         [{ LLT Ty = MRI.getType(${dst}.getReg());
            unsigned BitWidth = Ty.getSizeInBits();
            const APInt &Lsb = ${lsbimm}.getCImm()->getValue();
            return Ty.isScalar() && Lsb.ult(BitWidth) &&
                   VT->computeNumSignBits(${src}.getReg()) >=
                       BitWidth - Lsb.getZExtValue(); }]),
  (apply [{ LLT Ty = MRI.getType(${dst}.getReg());
            LLT ShiftAmtTy =
                Helper.getTargetLowering().getPreferredShiftAmountTy(Ty);
            auto Amt = B.buildConstant(ShiftAmtTy, Ty.getSizeInBits() - 1);
            B.buildLShr(${dst}.getReg(), ${src}.getReg(), Amt);
            ${root}->eraseFromParent(); }])>;

// Fold a G_UBFX that extracts from bit 0, which is a zero-extend in register,
// into a G_AND masking the low bits.
def ubfx_lsb0_to_and : GICombineRule<
  (defs root:$root),
  (match (G_CONSTANT $width, $widthimm),
         (G_UBFX $dst, $src, 0, $width):$root,
         [{ LLT Ty = MRI.getType(${dst}.getReg());
            const APInt &Width = ${widthimm}.getCImm()->getValue();
            return Ty.isScalar() && !Width.isZero() &&
                   Width.ule(Ty.getSizeInBits()) &&
                   Helper.isLegalOrBeforeLegalizer(
                       {TargetOpcode::G_AND, {Ty}}) &&
                   Helper.isConstantLegalOrBeforeLegalizer(Ty); }]),
  (apply [{ LLT Ty = MRI.getType(${dst}.getReg());
            unsigned Width = ${widthimm}.getCImm()->getZExtValue();
            auto Mask = B.buildConstant(
                Ty, APInt::getLowBitsSet(Ty.getSizeInBits(), Width));
            B.buildAnd(${dst}.getReg(), ${src}.getReg(), Mask);
            ${root}->eraseFromParent(); }])>;

def bitfield_extract_from_shr_and : GICombineRule<
  (defs root:$dst, build_fn_matchinfo:$info),
  (match (ashr_lshr_frags $dst):$root,
    [{ return Helper.matchBitfieldExtractFromShrAnd(*${root}, ${info}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${info}); }])>;

def form_bitfield_extract : GICombineGroup<[bitfield_extract_from_sext_inreg,
                                            bitfield_extract_from_and,
                                            bitfield_extract_from_shr,
                                            bitfield_extract_from_shr_and]>;

def udiv_by_const : GICombineRule<
  (defs root:$root),
  (match (G_UDIV $dst, $x, $y):$root,
   [{ return Helper.matchUDivOrURemByConst(*${root}); }]),
  (apply [{ Helper.applyUDivOrURemByConst(*${root}); }])>;

def sdiv_by_const : GICombineRule<
  (defs root:$root),
  (match (G_SDIV $dst, $x, $y):$root,
   [{ return Helper.matchSDivOrSRemByConst(*${root}); }]),
  (apply [{ Helper.applySDivOrSRemByConst(*${root}); }])>;

def sdiv_by_pow2 : GICombineRule<
  (defs root:$root),
  (match (G_SDIV $dst, $x, $y, (MIFlags (not IsExact))):$root,
   [{ return Helper.matchDivByPow2(*${root}, /*IsSigned=*/true); }]),
  (apply [{ Helper.applySDivByPow2(*${root}); }])>;

def udiv_by_pow2 : GICombineRule<
  (defs root:$root),
  (match (G_UDIV $dst, $x, $y, (MIFlags (not IsExact))):$root,
   [{ return Helper.matchDivByPow2(*${root}, /*IsSigned=*/false); }]),
  (apply [{ Helper.applyUDivByPow2(*${root}); }])>;

// Fold (udiv x, (shl C, y)) -> (lshr x, (add y, log2(C))) for power-of-two C.
def udiv_by_shifted_pow2 : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (G_UDIV $dst, $x, $y):$root,
   [{ return Helper.matchUDivByShiftedPow2(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${matchinfo}); }])>;

// Convert signed division or remainder of nonnegative operands to unsigned.
class signed_divrem_to_unsigned<Instruction signedOpcode,
                                Instruction unsignedOpcode> : GICombineRule<
  (defs root:$root),
  (match (signedOpcode $dst, $x, $y):$root,
   [{ return Helper.matchSignedDivRemToUnsigned(*${root},
                       TargetOpcode::}] # unsignedOpcode # [{); }]),
  (apply (unsignedOpcode $dst, $x, $y, (MIFlags $root)))>;

// Fold (sdiv x, y) -> (udiv x, y) when both operands are nonnegative.
def sdiv_to_unsigned : signed_divrem_to_unsigned<G_SDIV, G_UDIV>;
// Fold (srem x, y) -> (urem x, y) when both operands are nonnegative.
def srem_to_unsigned : signed_divrem_to_unsigned<G_SREM, G_UREM>;

def intdiv_combines : GICombineGroup<[udiv_by_pow2, udiv_by_shifted_pow2,
                                      sdiv_by_pow2,
                                      udiv_by_const, sdiv_by_const,]>;

def urem_by_const : GICombineRule<
  (defs root:$root),
  (match (G_UREM $dst, $x, $y):$root,
   [{ return Helper.matchUDivOrURemByConst(*${root}); }]),
  (apply [{ Helper.applyUDivOrURemByConst(*${root}); }])>;

def srem_by_const : GICombineRule<
  (defs root:$root),
  (match (G_SREM $dst, $x, $y):$root,
   [{ return Helper.matchSDivOrSRemByConst(*${root}); }]),
  (apply [{ Helper.applySDivOrSRemByConst(*${root}); }])>;

def srem_pow2_to_mask : GICombineRule<
  (defs root:$root),
  (match (G_SREM $dst, $x, $y):$root,
   [{ return Helper.matchOperandIsKnownToBeAPowerOfTwo(${y},
                                                      /*OrNegative=*/true); }]),
  (apply [{ Helper.applySimplifySRemByPow2(*${root}); }])>;

def intrem_combines : GICombineGroup<[srem_pow2_to_mask, urem_by_const,
                                      srem_by_const]>;

def reassoc_ptradd : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (G_PTR_ADD $dst, $base, $offset):$root,
    [{ return Helper.matchReassocPtrAdd(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFnNoErase(*${root}, ${matchinfo}); }])>;

def reassoc_comm_binops : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (G_ADD $root, $src1, $src2):$root,
    [{ return Helper.matchReassocCommBinOp(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${matchinfo}); }])>;

def reassocs : GICombineGroup<[reassoc_ptradd, reassoc_comm_binops]>;

// Constant fold operations.
def constant_fold_binop_frags : GICombinePatFrag<
  (outs root:$dst), (ins),
  !foreach(op,
           [G_ADD, G_PTR_ADD, G_AND, G_ASHR, G_LSHR, G_MUL, G_OR,
            G_SHL, G_SUB, G_XOR, G_UDIV, G_SDIV, G_UREM, G_SREM,
            G_SMIN, G_SMAX, G_UMIN, G_UMAX],
           (pattern (op $dst, $src0, $src1)))>;

def constant_fold_binop : GICombineRule<
  (defs root:$d, build_fn_matchinfo:$matchinfo),
  (match (constant_fold_binop_frags $d):$mi,
   [{ return Helper.matchConstantFoldBinOp(*${mi}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${mi}, ${matchinfo}); }])> {
  // 18 opcode alternatives exceed the default 16-permutation cap, so lift it.
  // A single frag (one rule id) keeps the rule name valid for --disable-rule.
  let MaxPermutations = -1;
}

def constant_fold_fp_binop_frags : GICombinePatFrag<
  (outs root:$dst), (ins),
  !foreach(op,
           [G_FADD, G_FSUB, G_FMUL, G_FDIV, G_FREM, G_FCOPYSIGN,
            G_FMINNUM, G_FMAXNUM, G_FMINIMUM, G_FMAXIMUM,
            G_FMINIMUMNUM, G_FMAXIMUMNUM],
           (pattern (op $dst, $src0, $src1)))>;

def constant_fold_fp_binop : GICombineRule<
  (defs root:$d, build_fn_matchinfo:$matchinfo),
  (match (constant_fold_fp_binop_frags $d):$mi,
   [{ return Helper.matchConstantFoldFPBinOp(*${mi}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${mi}, ${matchinfo}); }])>;


def constant_fold_fma_frags : GICombinePatFrag<
  (outs root:$dst), (ins),
  !foreach(op, [G_FMAD, G_FMA], (pattern (op $dst, $src0, $src1, $src2)))>;

def constant_fold_fma : GICombineRule<
  (defs root:$dst, build_fn_matchinfo:$matchinfo),
  (match (constant_fold_fma_frags $dst):$d,
   [{ return Helper.matchConstantFoldFMA(*${d}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${d}, ${matchinfo}); }])>;

def constant_fold_cast_op_frags : GICombinePatFrag<
  (outs root:$dst), (ins),
  !foreach(op, [G_ZEXT, G_SEXT, G_ANYEXT], (pattern (op $dst, $src)))>;

def constant_fold_cast_op : GICombineRule<
  (defs root:$dst, build_fn_matchinfo:$matchinfo),
  (match (constant_fold_cast_op_frags $dst):$d,
   [{ return Helper.matchConstantFoldCastOp(*${d}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${d}, ${matchinfo}); }])>;

def unary_int_op_frags : GICombinePatFrag<
  (outs root:$dst), (ins),
  !foreach(op,
           [G_CTLZ, G_CTLZ_ZERO_POISON, G_CTTZ, G_CTTZ_ZERO_POISON, G_CTPOP,
            G_ABS, G_BSWAP, G_BITREVERSE],
           (pattern (op $dst, $src)))>;

def constant_fold_unary_int_op : GICombineRule<
  (defs root:$dst, build_fn_matchinfo:$matchinfo),
  (match (unary_int_op_frags $dst):$mi,
   [{ return Helper.matchConstantFoldUnaryIntOp(*${mi}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${mi}, ${matchinfo}); }])>;

// G_UMULO/G_SMULO are two-def (result + carry) roots. A GICombinePatFrag root
// must have a single root def, so instead each opcode is a per-opcode rule
// (matching both defs structurally, like adde_to_addo) gathered under a group
// keeping the original rule name.
class mulo_by_2_rule<Instruction op, Instruction addo> : GICombineRule<
  (defs root:$root),
  (match (op $dst, $carry, $x, $rhs):$root,
         [{ return Helper.matchConstantOp(${rhs}, 2); }]),
  (apply (addo $dst, $carry, $x, $x, (MIFlags $root)))>;
def mulo_by_2_umulo : mulo_by_2_rule<G_UMULO, G_UADDO>;
def mulo_by_2_smulo : mulo_by_2_rule<G_SMULO, G_SADDO>;
def mulo_by_2 : GICombineGroup<[mulo_by_2_umulo, mulo_by_2_smulo]>;

class mulo_by_0_rule<Instruction op> : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (op $dst, $carry, $x, $y):$root,
         [{ return Helper.matchMulOBy0(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${matchinfo}); }])>;
def mulo_by_0_umulo : mulo_by_0_rule<G_UMULO>;
def mulo_by_0_smulo : mulo_by_0_rule<G_SMULO>;
def mulo_by_0 : GICombineGroup<[mulo_by_0_umulo, mulo_by_0_smulo]>;

// Transform (uadde x, y, 0) -> (uaddo x, y)
//           (sadde x, y, 0) -> (saddo x, y)
//           (usube x, y, 0) -> (usubo x, y)
//           (ssube x, y, 0) -> (ssubo x, y)
class adde_to_addo_rule<Instruction inop, Instruction outop> : GICombineRule<
  (defs root:$root),
  (match (inop $dst, $carry_out, $x, $y, $carry_in):$root,
         [{ return Helper.matchConstantOp(${carry_in}, 0); }]),
  (apply (outop $dst, $carry_out, $x, $y, (MIFlags $root)))>;
def adde_to_addo_uadde : adde_to_addo_rule<G_UADDE, G_UADDO>;
def adde_to_addo_sadde : adde_to_addo_rule<G_SADDE, G_SADDO>;
def adde_to_addo_usube : adde_to_addo_rule<G_USUBE, G_USUBO>;
def adde_to_addo_ssube : adde_to_addo_rule<G_SSUBE, G_SSUBO>;
def adde_to_addo: GICombineGroup<[adde_to_addo_uadde, adde_to_addo_sadde,
                                  adde_to_addo_usube, adde_to_addo_ssube]>;

def mulh_to_lshr : GICombineRule<
  (defs root:$root),
  (match (G_UMULH $dst, $src1, $src2):$root,
         [{ return Helper.matchUMulHToLShr(*${root}); }]),
  (apply [{ Helper.applyUMulHToLShr(*${root}); }])>;

def mulh_combines : GICombineGroup<[mulh_to_lshr]>;

def mull_matchdata : GIDefMatchData<"std::tuple<bool, Register, Register>">;
def extmultomull : GICombineRule<
  (defs root:$root, mull_matchdata:$matchinfo),
  (match (G_MUL $dst, $src1, $src2):$root,
         [{ return Helper.matchExtMulToMULL(*${root}, MRI, VT, ${matchinfo}); }]),
  (apply [{ Helper.applyExtMulToMULL(*${root}, MRI, B, Observer, ${matchinfo}); }])
>;

def trunc_ssats : GICombineRule<
  (defs root:$root, register_matchinfo:$matchinfo),
  (match (G_TRUNC $dst, $src):$root,
         [{ return Helper.matchTruncSSatS(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyTruncSSatS(*${root}, ${matchinfo}); }])>;

def trunc_ssatu : GICombineRule<
  (defs root:$root, register_matchinfo:$matchinfo),
  (match (G_TRUNC $dst, $src):$root,
    [{ return Helper.matchTruncSSatU(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyTruncSSatU(*${root}, ${matchinfo}); }])>;

def trunc_usatu : GICombineRule<
  (defs root:$root),
  (match (G_UMIN $min, $x, $y):$Min,
         (G_TRUNC $dst, $min):$root,
    [{ return Helper.matchTruncUSatU(*${root}, *${Min}); }]),
  (apply (G_TRUNC_USAT_U $dst, $x))>;

def truncusatu_to_fptouisat : GICombineRule<
  (defs root:$root),
  (match (G_FPTOUI $src, $x):$Src,
         (G_TRUNC_USAT_U $dst, $src):$root,
    [{ return Helper.matchTruncUSatUToFPTOUISat(*${root}, *${Src}); }]),
  (apply (G_FPTOUI_SAT $dst, $x))
>;

def truncsat_combines : GICombineGroup<[trunc_ssats, trunc_ssatu, trunc_usatu, truncusatu_to_fptouisat]>;

// Fold (fptoui (ffloor x)) -> (fptoui x). Flooring agrees with truncation for
// non-negative inputs. Negative inputs floor to at most -1, which makes the
// original conversion poison.
def fptoui_ffloor_fold : GICombineRule<
  (defs root:$dst),
  (match (G_FFLOOR $floor, $x),
         (G_FPTOUI $dst, $floor)),
  (apply (G_FPTOUI $dst, $x))>;

// Fold (fptoui_sat (ffloor x)) -> (fptoui_sat x). Both forms saturate negative
// inputs and NaN to 0.
def fptouisat_ffloor_fold : GICombineRule<
  (defs root:$dst),
  (match (G_FFLOOR $floor, $x),
         (G_FPTOUI_SAT $dst, $floor)),
  (apply (G_FPTOUI_SAT $dst, $x))>;

def fptoui_ffloor_combines : GICombineGroup<[fptoui_ffloor_fold,
                                             fptouisat_ffloor_fold]>;

// fold (fadd x, fneg(y)) -> (fsub x, y)  (G_FADD is commutative, so both
//   operand orders are covered by two rules). The swapped-opcode legality
//   check is inline; flags are carried via MIFlags.
def redundant_neg_operands_fadd_rhs: GICombineRule<
  (defs root:$dst),
  (match (G_FNEG $negy, $y),
         (G_FADD $dst, $x, $negy):$mi,
    [{ return Helper.isLegalOrBeforeLegalizer({TargetOpcode::G_FSUB,
                                              {MRI.getType(${dst}.getReg())}}); }]),
  (apply (G_FSUB $dst, $x, $y, (MIFlags $mi)))>;
def redundant_neg_operands_fadd_lhs: GICombineRule<
  (defs root:$dst),
  (match (G_FNEG $negy, $y),
         (G_FADD $dst, $negy, $x):$mi,
    [{ return Helper.isLegalOrBeforeLegalizer({TargetOpcode::G_FSUB,
                                              {MRI.getType(${dst}.getReg())}}); }]),
  (apply (G_FSUB $dst, $x, $y, (MIFlags $mi)))>;

// fold (fsub x, fneg(y)) -> (fadd x, y)  (G_FSUB is not commutative).
def redundant_neg_operands_fsub: GICombineRule<
  (defs root:$dst),
  (match (G_FNEG $negy, $y),
         (G_FSUB $dst, $x, $negy):$mi,
    [{ return Helper.isLegalOrBeforeLegalizer({TargetOpcode::G_FADD,
                                              {MRI.getType(${dst}.getReg())}}); }]),
  (apply (G_FADD $dst, $x, $y, (MIFlags $mi)))>;

// fold (fmul (fneg x), (fneg y)) -> (fmul x, y)
// fold (fdiv (fneg x), (fneg y)) -> (fdiv x, y)
foreach binop = [G_FMUL, G_FDIV] in {
  def binop#"_fneg_fneg" : GICombineRule<
    (defs root:$dst),
    (match (G_FNEG $nx, $x), (G_FNEG $ny, $y),
           (binop $dst, $nx, $ny):$root),
    (apply (binop $dst, $x, $y, (MIFlags $root)))>;
}

// fold (fmad (fneg x), (fneg y), z) -> (fmad x, y, z)
// fold (fma (fneg x), (fneg y), z) -> (fma x, y, z)
foreach fmaop = [G_FMAD, G_FMA] in {
  def fmaop#"_fneg_fneg" : GICombineRule<
    (defs root:$dst),
    (match (G_FNEG $nx, $x), (G_FNEG $ny, $y),
           (fmaop $dst, $nx, $ny, $z):$root),
    (apply (fmaop $dst, $x, $y, $z, (MIFlags $root)))>;
}

def redundant_neg_operands : GICombineGroup<
  [redundant_neg_operands_fadd_rhs, redundant_neg_operands_fadd_lhs,
   redundant_neg_operands_fsub,
   G_FMUL_fneg_fneg, G_FDIV_fneg_fneg,
   G_FMAD_fneg_fneg, G_FMA_fneg_fneg]>;

// Transform (fsub +-0.0, X) -> (fneg X)
def fsub_to_fneg: GICombineRule<
  (defs root:$dst),
  (match (G_FSUB $dst, $lhs, $rhs):$root,
    [{ return Helper.matchFsubToFneg(*${root}); }]),
  (apply (G_FCANONICALIZE GITypeOf<"$dst">:$canon, $rhs),
         (G_FNEG $dst, $canon))>;

// Transform (fadd x, (fmul y, z)) -> (fma y, z, x)
//           (fadd x, (fmul y, z)) -> (fmad y, z, x)
// Transform (fadd (fmul x, y), z) -> (fma x, y, z)
//           (fadd (fmul x, y), z) -> (fmad x, y, z)
def combine_fadd_fmul_to_fmad_or_fma: GICombineRule<
  (defs root:$root, build_fn_matchinfo:$info),
  (match (G_FADD $dst, $src1, $src2):$root,
         [{ return Helper.matchCombineFAddFMulToFMadOrFMA(*${root},
                                                          ${info}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${info}); }])>;

// Transform (fadd (fpext (fmul x, y)), z) -> (fma (fpext x), (fpext y), z)
//                                         -> (fmad (fpext x), (fpext y), z)
// Transform (fadd x, (fpext (fmul y, z))) -> (fma (fpext y), (fpext z), x)
//                                         -> (fmad (fpext y), (fpext z), x)
def combine_fadd_fpext_fmul_to_fmad_or_fma: GICombineRule<
  (defs root:$root, build_fn_matchinfo:$info),
  (match (G_FADD $dst, $src1, $src2):$root,
         [{ return Helper.matchCombineFAddFpExtFMulToFMadOrFMA(*${root},
                                                               ${info}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${info}); }])>;

// Transform (fadd (fma x, y, (fmul z, u)), v)  -> (fma x, y, (fma z, u, v))
//           (fadd (fmad x, y, (fmul z, u)), v) -> (fmad x, y, (fmad z, u, v))
// Transform (fadd v, (fma x, y, (fmul z, u)))  -> (fma x, y, (fma z, u, v))
//           (fadd v, (fmad x, y, (fmul z, u))) -> (fmad x, y, (fmad z, u, v))
def combine_fadd_fma_fmul_to_fmad_or_fma: GICombineRule<
  (defs root:$root, build_fn_matchinfo:$info),
  (match (G_FADD $dst, $src1, $src2):$root,
         [{ return Helper.matchCombineFAddFMAFMulToFMadOrFMA(*${root},
                                                             ${info}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${info}); }])>;

// Transform (fadd (fma x, y, (fpext (fmul u, v))), z) ->
//           (fma x, y, (fma (fpext u), (fpext v), z))
def combine_fadd_fpext_fma_fmul_to_fmad_or_fma: GICombineRule<
  (defs root:$root, build_fn_matchinfo:$info),
  (match (G_FADD $dst, $src1, $src2):$root,
         [{ return Helper.matchCombineFAddFpExtFMulToFMadOrFMAAggressive(
                                                  *${root}, ${info}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${info}); }])>;

// Transform (fsub (fmul x, y), z) -> (fma x, y, -z)
//                                 -> (fmad x, y, -z)
def combine_fsub_fmul_to_fmad_or_fma: GICombineRule<
  (defs root:$root, build_fn_matchinfo:$info),
  (match (G_FSUB $dst, $src1, $src2):$root,
         [{ return Helper.matchCombineFSubFMulToFMadOrFMA(*${root},
                                                          ${info}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${info}); }])>;

// Transform (fsub (fneg (fmul, x, y)), z) -> (fma (fneg x), y, (fneg z))
//           (fsub x, (fneg (fmul, y, z))) -> (fma y, z, x)
def combine_fsub_fneg_fmul_to_fmad_or_fma: GICombineRule<
  (defs root:$root, build_fn_matchinfo:$info),
  (match (G_FSUB $dst, $src1, $src2):$root,
         [{ return Helper.matchCombineFSubFNegFMulToFMadOrFMA(*${root},
                                                              ${info}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${info}); }])>;

// Transform (fsub (fpext (fmul x, y)), z) ->
//           (fma (fpext x), (fpext y), (fneg z))
def combine_fsub_fpext_fmul_to_fmad_or_fma: GICombineRule<
  (defs root:$root, build_fn_matchinfo:$info),
  (match (G_FSUB $dst, $src1, $src2):$root,
         [{ return Helper.matchCombineFSubFpExtFMulToFMadOrFMA(*${root},
                                                               ${info}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${info}); }])>;

// Transform (fsub (fneg (fpext (fmul x, y))), z) ->
//           (fneg (fma (fpext x), (fpext y), z))
def combine_fsub_fpext_fneg_fmul_to_fmad_or_fma: GICombineRule<
  (defs root:$root, build_fn_matchinfo:$info),
  (match (G_FSUB $dst, $src1, $src2):$root,
         [{ return Helper.matchCombineFSubFpExtFNegFMulToFMadOrFMA(
                                            *${root}, ${info}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${info}); }])>;

// Fold minnum/maxnum/minimum/maximum with a NaN operand.
// G_FMINNUM/G_FMAXNUM discard NaN (keep the other operand).
// G_FMINIMUM/G_FMAXIMUM return the NaN (IEEE 754-2019).
// When both operands are NaN, only the left-NaN rule fires so the two sides
// do not compete.
//
// PatFrags fan the opcodes. Each alternative is
//   (op $dst, $lhs, $rhs)
// with $dst the single root def (outs) and $lhs/$rhs the two uses (ins).
class combine_minmax_nan_frags<list<Instruction> ops> : GICombinePatFrag<
  (outs root:$dst), (ins $lhs, $rhs),
  !foreach(op, ops, (pattern (op $dst, $lhs, $rhs)))>;
def minmax_nan_num_frags
    : combine_minmax_nan_frags<[G_FMINNUM, G_FMAXNUM]>;
def minmax_nan_ieee_frags
    : combine_minmax_nan_frags<[G_FMINIMUM, G_FMAXIMUM]>;

defvar minmax_lhs_is_nan = [{
  return Helper.isConstantNaN(${lhs}.getReg());
}];
defvar minmax_rhs_is_nan_only = [{
  return Helper.isConstantNaN(${rhs}.getReg()) &&
         !Helper.isConstantNaN(${lhs}.getReg());
}];

class minmax_nan_keep_rhs<GICombinePatFrag frags, code pred> : GICombineRule<
  (defs root:$dst),
  (match (frags $dst, $lhs, $rhs), pred),
  (apply (GIReplaceReg $dst, $rhs))>;
class minmax_nan_keep_lhs<GICombinePatFrag frags, code pred> : GICombineRule<
  (defs root:$dst),
  (match (frags $dst, $lhs, $rhs), pred),
  (apply (GIReplaceReg $dst, $lhs))>;

// (G_FMINNUM|G_FMAXNUM $dst, NaN, $rhs) -> $rhs
def minmax_nan_num_lhs
    : minmax_nan_keep_rhs<minmax_nan_num_frags, minmax_lhs_is_nan>;
// (G_FMINNUM|G_FMAXNUM $dst, $lhs, NaN) -> $lhs
def minmax_nan_num_rhs
    : minmax_nan_keep_lhs<minmax_nan_num_frags, minmax_rhs_is_nan_only>;
// (G_FMINIMUM|G_FMAXIMUM $dst, NaN, $rhs) -> $lhs
def minmax_nan_ieee_lhs
    : minmax_nan_keep_lhs<minmax_nan_ieee_frags, minmax_lhs_is_nan>;
// (G_FMINIMUM|G_FMAXIMUM $dst, $lhs, NaN) -> $rhs
def minmax_nan_ieee_rhs
    : minmax_nan_keep_rhs<minmax_nan_ieee_frags, minmax_rhs_is_nan_only>;

def combine_minmax_nan: GICombineGroup<[
  minmax_nan_num_lhs, minmax_nan_num_rhs,
  minmax_nan_ieee_lhs, minmax_nan_ieee_rhs]>;

// Combine multiple FDIVs with the same divisor into multiple FMULs by the
// reciprocal.
def fdiv_repeated_divison: GICombineRule<
  (defs root:$root, mi_vector_matchinfo:$matchinfo),
  (match (G_FDIV $dst, $src1, $src2):$root,
         [{ return Helper.matchRepeatedFPDivisor(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyRepeatedFPDivisor(${matchinfo}); }])>;

// Transform (add x, (sub y, x)) -> y
// Transform (add (sub y, x), x) -> y
def add_sub_reg_frags : GICombinePatFrag<
  (outs root:$dst), (ins $src),
  [
    (pattern (G_ADD $dst, $x, $tmp), (G_SUB $tmp, $src, $x)),
    (pattern (G_ADD $dst, $tmp, $x), (G_SUB $tmp, $src, $x))
  ]>;
def add_sub_reg: GICombineRule <
  (defs root:$dst),
  (match (add_sub_reg_frags $dst, $src)),
  (apply (GIReplaceReg $dst, $src))>;

class buildvector_identity_fold_rule<Instruction op> : GICombineRule<
  (defs root:$build_vector, register_matchinfo:$matchinfo),
  (match (op $build_vector, GIVariadic<>:$srcs):$mi,
         [{ return Helper.matchBuildVectorIdentityFold(*${mi}, ${matchinfo}); }]),
  (apply [{ Helper.replaceSingleDefInstWithReg(*${mi}, ${matchinfo}); }])>;
def buildvector_identity_fold_bv : buildvector_identity_fold_rule<G_BUILD_VECTOR>;
def buildvector_identity_fold_bvt : buildvector_identity_fold_rule<G_BUILD_VECTOR_TRUNC>;
def buildvector_identity_fold : GICombineGroup<[buildvector_identity_fold_bv,
                                                buildvector_identity_fold_bvt]>;

def trunc_buildvector_fold : GICombineRule<
  (defs root:$op, register_matchinfo:$matchinfo),
  (match (G_TRUNC $dst, $src):$op,
      [{ return Helper.matchTruncBuildVectorFold(*${op}, ${matchinfo}); }]),
  (apply [{ Helper.replaceSingleDefInstWithReg(*${op}, ${matchinfo}); }])>;

def trunc_lshr_buildvector_fold : GICombineRule<
  (defs root:$op, register_matchinfo:$matchinfo),
  (match (G_TRUNC $dst, $src):$op,
      [{ return Helper.matchTruncLshrBuildVectorFold(*${op}, ${matchinfo}); }]),
  (apply [{ Helper.replaceSingleDefInstWithReg(*${op}, ${matchinfo}); }])>;

// Transform:
// (x + y) - z -> x     (if y == z)
// (x + y) - z -> y     (if x == z)
// x - (y + z) -> 0 - y (if x == z)
// x - (y + z) -> 0 - z (if x == y)
def sub_add_reg_rhs: GICombineRule<
  (defs root:$dst),
  (match (G_ADD $sum, $x, $y),
         (G_SUB $dst, $sum, $z),
         [{ return Helper.matchSameRegOrICstOrSplat(${y}.getReg(),
                                                    ${z}.getReg()); }]),
  (apply (GIReplaceReg $dst, $x))>;

def sub_add_reg_lhs: GICombineRule<
  (defs root:$dst),
  (match (G_ADD $sum, $x, $y),
         (G_SUB $dst, $sum, $z),
         [{ return Helper.matchSameRegOrICstOrSplat(${x}.getReg(),
                                                    ${z}.getReg()); }]),
  (apply (GIReplaceReg $dst, $y))>;

def sub_add_neg_rhs: GICombineRule<
  (defs root:$dst),
  (match (G_ADD $sum, $y, $z),
         (G_SUB $dst, $x, $sum),
         [{ return Helper.matchSameRegOrICstOrSplat(${x}.getReg(),
                                                    ${z}.getReg()); }]),
  (apply (G_SUB $dst, 0, $y))>;

def sub_add_neg_lhs: GICombineRule<
  (defs root:$dst),
  (match (G_ADD $sum, $y, $z),
         (G_SUB $dst, $x, $sum),
         [{ return Helper.matchSameRegOrICstOrSplat(${x}.getReg(),
                                                    ${y}.getReg()); }]),
  (apply (G_SUB $dst, 0, $z))>;

def sub_add_reg : GICombineGroup<[
  sub_add_reg_rhs, sub_add_reg_lhs, sub_add_neg_rhs, sub_add_neg_lhs]>;

def bitcast_bitcast_fold : GICombineRule<
  (defs root:$dst),
  (match (G_BITCAST $dst, $src1):$op, (G_BITCAST $src1, $src0),
      [{ return MRI.getType(${src0}.getReg()) == MRI.getType(${dst}.getReg()); }]),
  (apply (GIReplaceReg $dst, $src0))>;

def bitcast_bitcast_to_bitcast : GICombineRule<
  (defs root:$dst),
  (match (G_BITCAST $dst, $src1), (G_BITCAST $src1, $src0),
      [{ return MRI.getType(${src0}.getReg()) != MRI.getType(${dst}.getReg()); }]),
  (apply (G_BITCAST $dst, $src0))>;

def fptrunc_fpext_fold : GICombineRule<
  (defs root:$dst),
  (match (G_FPTRUNC $dst, $src1):$op, (G_FPEXT $src1, $src0),
      [{ return MRI.getType(${src0}.getReg()) == MRI.getType(${dst}.getReg()); }]),
  (apply (GIReplaceReg $dst, $src0))>;


def select_to_minmax: GICombineRule<
  (defs root:$root, build_fn_matchinfo:$info),
  (match (G_SELECT $dst, $cond, $tval, $fval):$root,
         [{ return Helper.matchSimplifySelectToMinMax(*${root}, ${info}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${info}); }])>;

def select_to_iminmax: GICombineRule<
  (defs root:$root, build_fn_matchinfo:$info),
  (match (G_ICMP $tst, $tst1, $a, $b),
         (G_SELECT $root, $tst, $x, $y),
         [{ return Helper.matchSelectIMinMax(${root}, ${info}); }]),
  (apply [{ Helper.applyBuildFnMO(${root}, ${info}); }])>;

def simplify_neg_minmax : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (G_SUB $dst, $src1, $src2):$root,
         [{ return Helper.matchSimplifyNegMinMax(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${matchinfo}); }])>;

def match_selects : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (G_SELECT $dst, $cond, $tval, $fval):$root,
        [{ return Helper.matchSelect(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${matchinfo}); }])>;

def match_ands : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (G_AND $dst, $src1, $src2):$root,
        [{ return Helper.matchAnd(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${matchinfo}); }])>;

def match_ors : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (G_OR $dst, $src1, $src2):$root,
        [{ return Helper.matchOr(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${matchinfo}); }])>;

class match_addos_dead_carry_rule<Instruction op> : GICombineRule<
  (defs root:$root),
  (match (op $dst, $carry, $x, $y):$root,
         [{ return MRI.use_nodbg_empty(${carry}.getReg()) &&
                   Helper.isLegalOrBeforeLegalizer(
                       {TargetOpcode::G_ADD,
                        {MRI.getType(${dst}.getReg())}}); }]),
  (apply (G_ADD $dst, $x, $y),
         (G_IMPLICIT_DEF $carry))>;

class match_addos_rule<Instruction op> : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (op $dst, $carry, $x, $y):$root,
        [{ return Helper.matchAddOverflow(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${matchinfo}); }])>;
def match_addos_saddo_dead_carry : match_addos_dead_carry_rule<G_SADDO>;
def match_addos_uaddo_dead_carry : match_addos_dead_carry_rule<G_UADDO>;
def match_addos_saddo : match_addos_rule<G_SADDO>;
def match_addos_uaddo : match_addos_rule<G_UADDO>;
def match_addos : GICombineGroup<[
  match_addos_saddo_dead_carry, match_addos_uaddo_dead_carry,
  match_addos_saddo, match_addos_uaddo]>;

class match_subo_no_overflow_rule<Instruction op> : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (op $dst, $carry, $x, $y):$root,
        [{ return Helper.matchSuboCarryOut(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${matchinfo}); }])>;
def match_subo_no_overflow_ssubo : match_subo_no_overflow_rule<G_SSUBO>;
def match_subo_no_overflow_usubo : match_subo_no_overflow_rule<G_USUBO>;
def match_subo_no_overflow : GICombineGroup<[match_subo_no_overflow_ssubo,
                                             match_subo_no_overflow_usubo]>;

// extractelement(undef_vector, idx) and extractelement(vector, undef_idx) are
// both undef. Either undef operand is matched by the shared frag.
def extract_vector_element_undef_frags : binop_any_undef_frag<[G_EXTRACT_VECTOR_ELT]>;
def extract_vector_element_undef : GICombineRule <
  (defs root:$root),
  (match (extract_vector_element_undef_frags $root)),
  (apply (G_IMPLICIT_DEF $root))
>;

def match_extract_of_element : GICombineRule<
  (defs root:$root),
  (match (G_EXTRACT_VECTOR_ELT $dst, $src, $idx):$root,
        [{ return Helper.matchExtractVectorElement(*${root}); }]),
  (apply (G_IMPLICIT_DEF $dst))>;

def extract_vector_element_not_const : GICombineRule<
   (defs root:$root),
   (match (G_INSERT_VECTOR_ELT $src, $x, $value, $idx),
          (G_EXTRACT_VECTOR_ELT $root, $src, $idx)),
   (apply (GIReplaceReg $root, $value))>;

def extract_vector_element_different_indices : GICombineRule<
   (defs root:$root, build_fn_matchinfo:$matchinfo),
   (match (G_INSERT_VECTOR_ELT $src, $x, $value, $idx2),
          (G_EXTRACT_VECTOR_ELT $root, $src, $idx1),
   [{ return Helper.matchExtractVectorElementWithDifferentIndices(${root}, ${matchinfo}); }]),
   (apply [{ Helper.applyBuildFnMO(${root}, ${matchinfo}); }])>;

def extract_vector_element_build_vector : GICombineRule<
   (defs root:$root, build_fn_matchinfo:$matchinfo),
   (match (G_CONSTANT $idx, $imm),
          (G_BUILD_VECTOR $src, GIVariadic<>:$unused):$Build,
          (G_EXTRACT_VECTOR_ELT $root, $src, $idx):$Extract,
   [{ return Helper.matchExtractVectorElementWithBuildVector(*${Extract}, *${Build},
      ${matchinfo}); }]),
   (apply [{ Helper.applyBuildFn(*${Extract}, ${matchinfo}); }])>;

def extract_vector_element_shuffle_vector : GICombineRule<
   (defs root:$root, build_fn_matchinfo:$matchinfo),
   (match (G_CONSTANT $idx, $imm),
          (G_SHUFFLE_VECTOR $src, $src1, $src2, $mask):$Shuffle,
          (G_EXTRACT_VECTOR_ELT $root, $src, $idx):$Extract,
   [{ return Helper.matchExtractVectorElementWithShuffleVector(*${Extract}, *${Shuffle},
      ${matchinfo}); }]),
   (apply [{ Helper.applyBuildFn(*${Extract}, ${matchinfo}); }])>;

def extract_vector_element_build_vector_trunc2 : GICombineRule<
   (defs root:$root, build_fn_matchinfo:$matchinfo),
   (match (G_BUILD_VECTOR_TRUNC $src, $x, $y),
          (G_EXTRACT_VECTOR_ELT $root, $src, $idx),
   [{ return Helper.matchExtractVectorElementWithBuildVectorTrunc(${root}, ${matchinfo}); }]),
   (apply [{ Helper.applyBuildFnMO(${root}, ${matchinfo}); }])>;

def extract_vector_element_build_vector_trunc3 : GICombineRule<
   (defs root:$root, build_fn_matchinfo:$matchinfo),
   (match (G_BUILD_VECTOR_TRUNC $src, $x, $y, $z),
          (G_EXTRACT_VECTOR_ELT $root, $src, $idx),
   [{ return Helper.matchExtractVectorElementWithBuildVectorTrunc(${root}, ${matchinfo}); }]),
   (apply [{ Helper.applyBuildFnMO(${root}, ${matchinfo}); }])>;

def extract_vector_element_build_vector_trunc4 : GICombineRule<
   (defs root:$root, build_fn_matchinfo:$matchinfo),
   (match (G_BUILD_VECTOR_TRUNC $src, $x, $y, $z, $a),
          (G_EXTRACT_VECTOR_ELT $root, $src, $idx),
   [{ return Helper.matchExtractVectorElementWithBuildVectorTrunc(${root}, ${matchinfo}); }]),
   (apply [{ Helper.applyBuildFnMO(${root}, ${matchinfo}); }])>;

def extract_vector_element_build_vector_trunc5 : GICombineRule<
   (defs root:$root, build_fn_matchinfo:$matchinfo),
   (match (G_BUILD_VECTOR_TRUNC $src, $x, $y, $z, $a, $b),
          (G_EXTRACT_VECTOR_ELT $root, $src, $idx),
   [{ return Helper.matchExtractVectorElementWithBuildVectorTrunc(${root}, ${matchinfo}); }]),
   (apply [{ Helper.applyBuildFnMO(${root}, ${matchinfo}); }])>;

def extract_vector_element_build_vector_trunc6 : GICombineRule<
   (defs root:$root, build_fn_matchinfo:$matchinfo),
   (match (G_BUILD_VECTOR_TRUNC $src, $x, $y, $z, $a, $b, $c),
          (G_EXTRACT_VECTOR_ELT $root, $src, $idx),
   [{ return Helper.matchExtractVectorElementWithBuildVectorTrunc(${root}, ${matchinfo}); }]),
   (apply [{ Helper.applyBuildFnMO(${root}, ${matchinfo}); }])>;

def extract_vector_element_build_vector_trunc7 : GICombineRule<
   (defs root:$root, build_fn_matchinfo:$matchinfo),
   (match (G_BUILD_VECTOR_TRUNC $src, $x, $y, $z, $a, $b, $c, $d),
          (G_EXTRACT_VECTOR_ELT $root, $src, $idx),
   [{ return Helper.matchExtractVectorElementWithBuildVectorTrunc(${root}, ${matchinfo}); }]),
   (apply [{ Helper.applyBuildFnMO(${root}, ${matchinfo}); }])>;

def extract_vector_element_build_vector_trunc8 : GICombineRule<
   (defs root:$root, build_fn_matchinfo:$matchinfo),
   (match (G_BUILD_VECTOR_TRUNC $src, $x, $y, $z, $a, $b, $c, $d, $e),
          (G_EXTRACT_VECTOR_ELT $root, $src, $idx),
   [{ return Helper.matchExtractVectorElementWithBuildVectorTrunc(${root}, ${matchinfo}); }]),
   (apply [{ Helper.applyBuildFnMO(${root}, ${matchinfo}); }])>;

def sext_trunc : GICombineRule<
   (defs root:$root, build_fn_matchinfo:$matchinfo),
   (match (G_TRUNC $src, $x),
          (G_SEXT $root, $src),
   [{ return Helper.matchSextOfTrunc(${root}, ${matchinfo}); }]),
   (apply [{ Helper.applyBuildFnMO(${root}, ${matchinfo}); }])>;

def zext_trunc : GICombineRule<
   (defs root:$root, build_fn_matchinfo:$matchinfo),
   (match (G_TRUNC $src, $x, (MIFlags NoUWrap)),
          (G_ZEXT $root, $src),
   [{ return Helper.matchZextOfTrunc(${root}, ${matchinfo}); }]),
   (apply [{ Helper.applyBuildFnMO(${root}, ${matchinfo}); }])>;

def nneg_zext : GICombineRule<
   (defs root:$root, build_fn_matchinfo:$matchinfo),
   (match (G_ZEXT $root, $x, (MIFlags NonNeg)),
   [{ return Helper.matchNonNegZext(${root}, ${matchinfo}); }]),
   (apply [{ Helper.applyBuildFnMO(${root}, ${matchinfo}); }])>;

// Combines concat operations
def combine_concat_vector : GICombineRule<
  (defs root:$root, register_vector_matchinfo:$matchinfo),
  (match (G_CONCAT_VECTORS $dst, GIVariadic<>:$srcs):$root,
        [{ return Helper.matchCombineConcatVectors(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyCombineConcatVectors(*${root}, ${matchinfo}); }])>;

// Combines shuffle operations
def combine_shuffle_vector : GICombineRule<
  (defs root:$root, register_vector_matchinfo:$matchinfo),
  (match (G_SHUFFLE_VECTOR $dst, $src1, $src2, $mask):$root,
        [{ return Helper.matchCombineShuffleVector(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyCombineShuffleVector(*${root}, ${matchinfo}); }])>;

// Combines Shuffles of Concats
// a = G_CONCAT_VECTORS x, y, undef, undef
// b = G_CONCAT_VECTORS z, undef, undef, undef
// c = G_SHUFFLE_VECTORS a, b, <0, 1, 4, undef>
// ===>
// c = G_CONCAT_VECTORS x, y, z, undef
def combine_shuffle_concat : GICombineRule<
  (defs root:$root, register_vector_matchinfo:$matchinfo),
  (match (G_SHUFFLE_VECTOR $dst, $src1, $src2, $mask):$root,
        [{ return Helper.matchCombineShuffleConcat(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyCombineShuffleConcat(*${root}, ${matchinfo}); }])>;

// Combines shuffles of vector into build_vector
def combine_shuffle_vector_to_build_vector : GICombineRule<
  (defs root:$root),
  (match (G_SHUFFLE_VECTOR $dst, $src1, $src2, $mask):$root),
  (apply [{ Helper.applyCombineShuffleToBuildVector(*${root}); }])>;

// Combines shuffles of buildvector into buildvector
def combine_shuffle_of_buildvector_to_buildvector : GICombineRule<
  (defs root:$root),
  (match (G_BUILD_VECTOR $src1, GIVariadic<>:$unused),
         (G_IMPLICIT_DEF $src2),
         (G_SHUFFLE_VECTOR $dst, $src1, $src2, $mask):$root),
  (apply [{ Helper.applyCombineShuffleOfBuildVector(*${root}); }])>;
def combine_shuffle_of_buildvectors_to_buildvector : GICombineRule<
  (defs root:$root),
  (match (G_BUILD_VECTOR $src1, GIVariadic<>:$unused1),
         (G_BUILD_VECTOR $src2, GIVariadic<>:$unused2),
         (G_SHUFFLE_VECTOR $dst, $src1, $src2, $mask):$root),
  (apply [{ Helper.applyCombineShuffleOfBuildVector(*${root}); }])>;

// Combines trunc of shuffles
def combine_trunc_of_shuffle : GICombineRule<
  (defs root:$root),
  (match (G_SHUFFLE_VECTOR $tmp, $src1, $src2, $mask),
         (G_TRUNC $dst, $tmp):$root),
  (apply [{ Helper.applyCombineTruncOfShuffle(*${root}); }])>;

// Combines buildvector operations
def combine_build_vector_of_bitcast : GICombineRule<
  (defs root:$root, register_vector_matchinfo:$matchinfo),
  (match (G_BUILD_VECTOR $dst, GIVariadic<>:$unused):$root,
         [{ return Helper.matchCombineBuildVectorOfBitcast(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyCombineBuildVectorOfBitcast(*${root}, ${matchinfo}); }])>;

def insert_vector_element_idx_undef : GICombineRule<
   (defs root:$root),
   (match (G_IMPLICIT_DEF $idx),
          (G_INSERT_VECTOR_ELT $root, $src, $elt, $idx)),
   (apply (G_IMPLICIT_DEF $root))>;

def insert_vector_element_elt_undef : GICombineRule<
   (defs root:$root),
   (match (G_IMPLICIT_DEF $elt),
          (G_INSERT_VECTOR_ELT $root, $src, $elt, $idx),
          [{ return isGuaranteedNotToBePoison(${src}.getReg(), MRI); }]),
   (apply (GIReplaceReg $root, $src))>;

def insert_vector_element_extract_vector_element : GICombineRule<
   (defs root:$root),
   (match (G_EXTRACT_VECTOR_ELT $elt, $src, $idx),
          (G_INSERT_VECTOR_ELT $root, $src, $elt, $idx)),
   (apply (GIReplaceReg $root, $src))>;

def insert_vector_elt_oob : GICombineRule<
  (defs root:$root),
  (match (G_INSERT_VECTOR_ELT $dst, $src, $elt, $idx):$root,
         [{ return Helper.matchInsertVectorElementOOB(*${root}); }]),
  (apply (G_IMPLICIT_DEF $dst))>;

// Combine v8i8 (buildvector i8 (trunc(unmerge)), i8 (trunc), i8 (trunc), i8 (trunc), undef, undef, undef, undef)
def combine_use_vector_truncate : GICombineRule<
  (defs root:$root, register_matchinfo:$matchinfo),
  (match (G_BUILD_VECTOR $dst, GIVariadic<>:$unused):$root,
         [{ return Helper.matchUseVectorTruncate(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyUseVectorTruncate(*${root}, ${matchinfo}); }])>;

def add_of_vscale : GICombineRule<
   (defs root:$root, build_fn_matchinfo:$matchinfo),
   (match (G_VSCALE $left, $imm1),
          (G_VSCALE $right, $imm2),
          (G_ADD $root, $left, $right, (MIFlags NoSWrap)),
   [{ return Helper.matchAddOfVScale(${root}, ${matchinfo}); }]),
   (apply [{ Helper.applyBuildFnMO(${root}, ${matchinfo}); }])>;

def mul_of_vscale : GICombineRule<
   (defs root:$root, build_fn_matchinfo:$matchinfo),
   (match (G_VSCALE $left, $scale),
          (G_CONSTANT $x, $imm1),
          (G_MUL $root, $left, $x, (MIFlags NoSWrap)),
   [{ return Helper.matchMulOfVScale(${root}, ${matchinfo}); }]),
   (apply [{ Helper.applyBuildFnMO(${root}, ${matchinfo}); }])>;

def shl_of_vscale : GICombineRule<
   (defs root:$root, build_fn_matchinfo:$matchinfo),
   (match (G_VSCALE $left, $imm),
          (G_CONSTANT $x, $imm1),
          (G_SHL $root, $left, $x, (MIFlags NoSWrap)),
   [{ return Helper.matchShlOfVScale(${root}, ${matchinfo}); }]),
   (apply [{ Helper.applyBuildFnMO(${root}, ${matchinfo}); }])>;

def sub_of_vscale : GICombineRule<
   (defs root:$root, build_fn_matchinfo:$matchinfo),
   (match (G_VSCALE $right, $imm),
          (G_SUB $root, $x, $right, (MIFlags NoSWrap)),
   [{ return Helper.matchSubOfVScale(${root}, ${matchinfo}); }]),
   (apply [{ Helper.applyBuildFnMO(${root}, ${matchinfo}); }])>;

def expand_const_fpowi : GICombineRule<
   (defs root:$root),
   (match (G_CONSTANT $int, $imm),
          (G_FPOWI $dst, $float, $int):$root,
          [{ return Helper.matchFPowIExpansion(*${root}, ${imm}.getCImm()->getSExtValue()); }]),
   (apply [{ Helper.applyExpandFPowI(*${root}, ${imm}.getCImm()->getSExtValue()); }])>;

def combine_shuffle_undef_rhs : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (G_IMPLICIT_DEF $undef),
         (G_SHUFFLE_VECTOR $root, $src1, $undef, $mask):$root,
        [{ return Helper.matchShuffleUndefRHS(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${matchinfo}); }])
>;

def combine_shuffle_disjoint_mask : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (G_SHUFFLE_VECTOR $dst, $src1, $src2, $mask):$root,
        [{ return Helper.matchShuffleDisjointMask(*${root}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${matchinfo}); }])
>;

// Fold (mul x, <0/1...>) -> (and x, (sub 0, <0/1...>)). Negating a vector of
// zeros and ones gives a mask of zeros and all-ones, which constant folds.
def mul_by_zero_one_vector : GICombineRule<
  (defs root:$dst),
  (match (G_MUL $dst, $x, $mask),
         [{ return Helper.isZeroOrOneVector(${mask}.getReg()); }]),
  (apply (G_SUB $neg, 0, $mask),
         (G_AND $dst, $x, $neg))>;

// match_extract_of_element and insert_vector_elt_oob must be the first!
def vector_ops_combines: GICombineGroup<[
extract_vector_element_undef,
insert_vector_element_idx_undef,
insert_vector_element_elt_undef,
match_extract_of_element,
insert_vector_elt_oob,
extract_vector_element_not_const,
extract_vector_element_different_indices,
extract_vector_element_build_vector,
extract_vector_element_build_vector_trunc2,
extract_vector_element_build_vector_trunc3,
extract_vector_element_build_vector_trunc4,
extract_vector_element_build_vector_trunc5,
extract_vector_element_build_vector_trunc6,
extract_vector_element_build_vector_trunc7,
extract_vector_element_build_vector_trunc8,
extract_vector_element_shuffle_vector,
insert_vector_element_extract_vector_element,
add_of_vscale,
mul_of_vscale,
shl_of_vscale,
sub_of_vscale,
mul_by_zero_one_vector
]>;

// fold ((A+(B-C))-B) -> A-C
def APlusBMinusCMinusB : GICombineRule<
   (defs root:$root),
   (match (G_SUB $sub1, $B, $C),
          (G_ADD $add1, $A, $sub1),
          (G_SUB $root, $add1, $B)),
   (apply (G_SUB $root, $A, $C))>;

// fold ((A-(B-C))-C) -> A-B
def AMinusBMinusCMinusC : GICombineRule<
    (defs root:$root),
    (match (G_SUB $sub1, $B, $C),
            (G_SUB $sub2, $A, $sub1),
            (G_SUB $root, $sub2, $C)),
    (apply (G_SUB $root, $A, $B))>;

// fold ((0-A) + B) -> B-A
def ZeroMinusAPlusB : GICombineRule<
   (defs root:$root),
   (match (G_SUB $sub, 0, $A),
          (G_ADD $root, $sub, $B)),
   (apply (G_SUB $root, $B, $A))>;

// fold (A + (0-B)) -> A-B
def APlusZeroMinusB : GICombineRule<
   (defs root:$root),
   (match (G_SUB $sub, 0, $B),
          (G_ADD $root, $A, $sub)),
   (apply (G_SUB $root, $A, $B))>;

 // fold (A+(B-A)) -> B
 def APlusBMinusB : GICombineRule<
   (defs root:$root),
   (match (G_SUB $sub, $B, $A),
          (G_ADD $root, $A, $sub)),
   (apply (GIReplaceReg $root, $B))>;

// fold ((B-A)+A) -> B
 def BMinusAPlusA : GICombineRule<
   (defs root:$root),
   (match (G_SUB $sub, $B, $A),
          (G_ADD $root, $sub, $A)),
   (apply (GIReplaceReg $root, $B))>;

// fold ((A-B)+(C-A)) -> (C-B)
def AMinusBPlusCMinusA : GICombineRule<
   (defs root:$root),
   (match (G_SUB $sub1, $A, $B),
          (G_SUB $sub2, $C, $A),
          (G_ADD $root, $sub1, $sub2)),
   (apply (G_SUB $root, $C, $B))>;

// fold ((A-B)+(B-C)) -> (A-C)
def AMinusBPlusBMinusC : GICombineRule<
   (defs root:$root),
   (match (G_SUB $sub1, $A, $B),
          (G_SUB $sub2, $B, $C),
          (G_ADD $root, $sub1, $sub2)),
   (apply (G_SUB $root, $A, $C))>;

// fold (A+(B-(A+C))) to (B-C)
def APlusBMinusAplusC : GICombineRule<
   (defs root:$root),
   (match (G_ADD $add1, $A, $C),
          (G_SUB $sub1, $B, $add1),
          (G_ADD $root, $A, $sub1)),
   (apply (G_SUB $root, $B, $C))>;

// fold (A-(B-C)) to A+(C-B)
def AMinusBMinusC : GICombineRule<
   (defs root:$root),
   (match (G_SUB $sub1, $B, $C),
          (G_SUB $root, $A, $sub1),
          [{ return MRI.hasOneNonDBGUse(${sub1}.getReg()); }]),
   (apply (G_SUB $add, $C, $B),
          (G_ADD $root, $A, $add))>;

// fold (A+(B-(C+A))) to (B-C)
def APlusBMinusCPlusA : GICombineRule<
   (defs root:$root),
   (match (G_ADD $add1, $C, $A),
          (G_SUB $sub1, $B, $add1),
          (G_ADD $root, $A, $sub1)),
   (apply (G_SUB $root, $B, $C))>;

// fold (A - (0 - B)) to (A + B)
def AMinusZeroMinusB : GICombineRule<
   (defs root:$root),
   (match (G_SUB $sub1, 0, $B),
          (G_SUB $root, $A, $sub1)),
   (apply (G_ADD $root, $A, $B))>;

// fold A - (A - B) -> B
def AMinusBMinusA: GICombineRule<
   (defs root:$root),
   (match (G_SUB $add, $A, $B),
          (G_SUB $root, $A, $add)),
   (apply (GIReplaceReg $root, $B))>;

// fold (not (add X, -1)) -> (sub 0, X)
def NotAPlusNegOne: GICombineRule<
   (defs root:$root),
   (match (G_ADD $add, $A, -1),
          (G_XOR $root, $add, -1),
          [{ return MRI.hasOneNonDBGUse(${add}.getReg()); }]),
   (apply (G_SUB $root, 0, $A))>;

// fold (A+C1)-C2 -> A+(C1-C2)
def APlusC1MinusC2: GICombineRule<
   (defs root:$root, build_fn_matchinfo:$matchinfo),
   (match (G_CONSTANT $c2, $imm2),
          (G_CONSTANT $c1, $imm1),
          (G_ADD $add, $A, $c1),
          (G_SUB $root, $add, $c2):$root,
   [{ return Helper.matchFoldAPlusC1MinusC2(*${root}, ${matchinfo}); }]),
   (apply [{ Helper.applyBuildFn(*${root}, ${matchinfo}); }])>;

// fold C2-(A+C1) -> (C2-C1)-A
def C2MinusAPlusC1: GICombineRule<
   (defs root:$root, build_fn_matchinfo:$matchinfo),
   (match (G_CONSTANT $c2, $imm2),
          (G_CONSTANT $c1, $imm1),
          (G_ADD $add, $A, $c1),
          (G_SUB $root, $c2, $add):$root,
   [{ return Helper.matchFoldC2MinusAPlusC1(*${root}, ${matchinfo}); }]),
   (apply [{ Helper.applyBuildFn(*${root}, ${matchinfo}); }])>;

// fold (A-C1)-C2 -> A-(C1+C2)
def AMinusC1MinusC2: GICombineRule<
   (defs root:$root, build_fn_matchinfo:$matchinfo),
   (match (G_CONSTANT $c2, $imm2),
          (G_CONSTANT $c1, $imm1),
          (G_SUB $sub1, $A, $c1),
          (G_SUB $root, $sub1, $c2):$root,
   [{ return Helper.matchFoldAMinusC1MinusC2(*${root}, ${matchinfo}); }]),
   (apply [{ Helper.applyBuildFn(*${root}, ${matchinfo}); }])>;

// fold (C1-A)-C2 -> (C1-C2)-A
def C1Minus2MinusC2: GICombineRule<
   (defs root:$root, build_fn_matchinfo:$matchinfo),
   (match (G_CONSTANT $c2, $imm2),
          (G_CONSTANT $c1, $imm1),
          (G_SUB $sub1, $c1, $A),
          (G_SUB $root, $sub1, $c2):$root,
   [{ return Helper.matchFoldC1Minus2MinusC2(*${root}, ${matchinfo}); }]),
   (apply [{ Helper.applyBuildFn(*${root}, ${matchinfo}); }])>;

// fold ((A-C1)+C2) -> (A+(C2-C1))
def AMinusC1PlusC2: GICombineRule<
   (defs root:$root, build_fn_matchinfo:$matchinfo),
   (match (G_CONSTANT $c2, $imm2),
          (G_CONSTANT $c1, $imm1),
          (G_SUB $sub, $A, $c1),
          (G_ADD $root, $sub, $c2):$root,
   [{ return Helper.matchFoldAMinusC1PlusC2(*${root}, ${matchinfo}); }]),
   (apply [{ Helper.applyBuildFn(*${root}, ${matchinfo}); }])>;

// (sub 0, (max X, (sub 0, X))) --> (min X, (sub 0, X))
def SubSmaxSub: GICombineRule<
   (defs root:$root),
   (match (G_SUB $sub, 0, $A),
          (G_SMAX $max, $A, $sub),
          (G_SUB $root, 0, $max),
          [{ return MRI.hasOneNonDBGUse(${sub}.getReg()) &&
                    MRI.hasOneNonDBGUse(${max}.getReg()); }]),
   (apply (G_SUB $sub1, 0, $A), 
          (G_SMIN $root, $A, $sub1))>;

// (sub 0, (max X, (sub 0, X))) --> (min X, (sub 0, X))
def SubUmaxSub: GICombineRule<
   (defs root:$root),
   (match (G_SUB $sub, 0, $A),
          (G_UMAX $max, $A, $sub),
          (G_SUB $root, 0, $max),
          [{ return MRI.hasOneNonDBGUse(${sub}.getReg()) &&
                    MRI.hasOneNonDBGUse(${max}.getReg()); }]),
   (apply (G_SUB $sub1, 0, $A), 
          (G_UMIN $root, $A, $sub1))>;
          
// (sub 0, (smin X, (sub 0, X))) --> (smax X, (sub 0, X))
def NegSminNeg: GICombineRule<
   (defs root:$root),
   (match (G_SUB $sub, 0, $A),
          (G_SMIN $max, $A, $sub),
          (G_SUB $root, 0, $max),
          [{ return MRI.hasOneNonDBGUse(${sub}.getReg()) &&
                    MRI.hasOneNonDBGUse(${max}.getReg()); }]),
   (apply (G_SUB $sub1, 0, $A), 
          (G_SMAX $root, $A, $sub1))>;

// (sub 0, (umin X, (sub 0, X))) --> (umax X, (sub 0, X))
def NegUminNeg: GICombineRule<
   (defs root:$root),
   (match (G_SUB $sub, 0, $A),
          (G_UMIN $max, $A, $sub),
          (G_SUB $root, 0, $max),
          [{ return MRI.hasOneNonDBGUse(${sub}.getReg()) &&
                    MRI.hasOneNonDBGUse(${max}.getReg()); }]),
   (apply (G_SUB $sub1, 0, $A), 
          (G_UMAX $root, $A, $sub1))>;
   
def integer_reassoc_combines: GICombineGroup<[
  APlusBMinusCMinusB,
  AMinusBMinusCMinusC,
  ZeroMinusAPlusB,
  APlusZeroMinusB,
  APlusBMinusB,
  BMinusAPlusA,
  AMinusBPlusCMinusA,
  AMinusBPlusBMinusC,
  APlusBMinusAplusC,
  AMinusBMinusC,
  APlusBMinusCPlusA,
  AMinusZeroMinusB,
  AMinusBMinusA,
  NotAPlusNegOne,
  APlusC1MinusC2,
  C2MinusAPlusC1,
  AMinusC1MinusC2,
  C1Minus2MinusC2,
  AMinusC1PlusC2
]>;

def max_min_combines: GICombineGroup<[
  SubSmaxSub, 
  SubUmaxSub,
  NegSminNeg, 
  NegUminNeg
]>;

// fold (A+(shl (0-B), C)) -> (A-(shl B, C))
// fold ((shl (0-B), C)+A) -> (A-(shl B, C))
def add_shl_neg_frags : GICombinePatFrag<
  (outs root:$dst), (ins $x, $y, $n),
  [
    (pattern (G_CONSTANT $zero, 0),
             (G_SUB $neg_y, $zero, $y),
             (G_SHL $shl_neg, $neg_y, $n),
             (G_ADD $dst, $x, $shl_neg),
             [{ return MRI.hasOneNonDBGUse(${shl_neg}.getReg()) &&
                       MRI.hasOneNonDBGUse(${neg_y}.getReg()); }]),
    (pattern (G_CONSTANT $zero, 0),
             (G_SUB $neg_y, $zero, $y),
             (G_SHL $shl_neg, $neg_y, $n),
             (G_ADD $dst, $shl_neg, $x),
             [{ return MRI.hasOneNonDBGUse(${shl_neg}.getReg()) &&
                       MRI.hasOneNonDBGUse(${neg_y}.getReg()); }])
  ]>;

def add_shift : GICombineRule<
  (defs root:$dst),
  (match (add_shl_neg_frags $dst, $x, $y, $n)),
  (apply (G_SHL $new_shl, $y, $n),
         (G_SUB $dst, $x, $new_shl))>;

// FIXME: Tablegen should be able to handle commutativity of G_AND and G_OR. 
//        Remove once commutativity is handled automatically.
def combine_or_of_and_frags : GICombinePatFrag<
  (outs root: $dst), (ins $x, $y),
  [
    (pattern (G_AND $and, $x, $y), (G_OR $dst, $and, $x)),
    (pattern (G_AND $and, $y, $x), (G_OR $dst, $and, $x)),
    (pattern (G_AND $and, $x, $y), (G_OR $dst, $x, $and)),
    (pattern (G_AND $and, $y, $x), (G_OR $dst, $x, $and))
  ]>;

// fold or (and x, y), x --> x
def combine_or_of_and: GICombineRule<
  (defs root:$dst),
  (match (combine_or_of_and_frags $dst, $x, $y)),
  (apply (GIReplaceReg $dst, $x))>;

def freeze_of_non_undef_non_poison : GICombineRule<
   (defs root:$root),
   (match (G_FREEZE $root, $src),
          [{ return isGuaranteedNotToBeUndefOrPoison(${src}.getReg(), MRI); }]),
   (apply (GIReplaceReg $root, $src))>;

def freeze_combines: GICombineGroup<[
  freeze_of_non_undef_non_poison,
  push_freeze_to_prevent_poison_from_propagating
]>;

/// Transform trunc ([asz]ext x) to x or ([asz]ext x) or (trunc x).
class truncate_of_opcode<Instruction extOpcode> : GICombineRule <
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (extOpcode $ext, $src):$ExtMI,
         (G_TRUNC $root, $ext):$root,
         [{ return Helper.matchTruncateOfExt(*${root}, *${ExtMI}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${root}, ${matchinfo}); }])>;

def truncate_of_zext : truncate_of_opcode<G_ZEXT>;
def truncate_of_sext : truncate_of_opcode<G_SEXT>;
def truncate_of_anyext : truncate_of_opcode<G_ANYEXT>;

// Push cast through select.
class select_of_opcode<Instruction castOpcode> : GICombineRule <
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (G_SELECT $select, $cond, $true, $false):$Select,
         (castOpcode $root, $select):$Cast,
         [{ return Helper.matchCastOfSelect(*${Cast}, *${Select}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${Cast}, ${matchinfo}); }])>;

def select_of_zext : select_of_opcode<G_ZEXT>;
def select_of_anyext : select_of_opcode<G_ANYEXT>;
def select_of_truncate : select_of_opcode<G_TRUNC>;

// Fold ([asz]ext ([asz]ext x)) -> ([asz]ext x).
class ext_of_ext_opcodes<Instruction ext1Opcode, Instruction ext2Opcode> : GICombineRule <
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (ext2Opcode $second, $src):$Second,
         (ext1Opcode $root, $second):$First,
         [{ return Helper.matchExtOfExt(*${First}, *${Second}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${First}, ${matchinfo}); }])>;

def zext_of_zext : ext_of_ext_opcodes<G_ZEXT, G_ZEXT>;
def zext_of_anyext : ext_of_ext_opcodes<G_ZEXT, G_ANYEXT>;
def sext_of_sext : ext_of_ext_opcodes<G_SEXT, G_SEXT>;
def sext_of_anyext : ext_of_ext_opcodes<G_SEXT, G_ANYEXT>;
def anyext_of_anyext : ext_of_ext_opcodes<G_ANYEXT, G_ANYEXT>;
def anyext_of_zext : ext_of_ext_opcodes<G_ANYEXT, G_ZEXT>;
def anyext_of_sext : ext_of_ext_opcodes<G_ANYEXT, G_SEXT>;

def sext_inreg_of_sext_inreg : GICombineRule<
   (defs root:$dst, build_fn_matchinfo:$matchinfo),
   (match (G_SEXT_INREG $x, $src, $a):$other,
          (G_SEXT_INREG $dst, $x, $b):$root,
          [{ return Helper.matchRedundantSextInReg(*${root}, *${other}, ${matchinfo}); }]),
   (apply [{ Helper.applyBuildFn(*${root}, ${matchinfo}); }])>;

// Push cast through build vector.
class buildvector_of_opcode<Instruction castOpcode> : GICombineRule <
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (G_BUILD_VECTOR $bv, GIVariadic<>:$unused):$Build,
         (castOpcode $root, $bv):$Cast,
         [{ return Helper.matchCastOfBuildVector(*${Cast}, *${Build}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${Cast}, ${matchinfo}); }])>;

def buildvector_of_truncate : buildvector_of_opcode<G_TRUNC>;

// narrow binop.
// trunc (binop X, C) --> binop (trunc X, trunc C)
class narrow_binop_opcode<Instruction binopOpcode> : GICombineRule <
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (G_CONSTANT $const, $imm),
         (binopOpcode $binop, $x, $const):$Binop,
         (G_TRUNC $root, $binop):$Trunc,
         [{ return Helper.matchNarrowBinop(*${Trunc}, *${Binop}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${Trunc}, ${matchinfo}); }])>;

// Fold (ctlz (xor x, (sra x, bitwidth-1))) -> (add (ctls x), 1).
// Fold (ctlz (or (shl (xor x, (sra x, bitwidth-1)), 1), 1) -> (ctls x)
class ctlz_to_ctls_op<Instruction ctlzOpcode> : GICombineRule <
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (ctlzOpcode $dst, $src):$root,
         [{ return Helper.matchCtls(*${root}, ${matchinfo}); }]),
  (apply [{Helper.applyBuildFn(*${root}, ${matchinfo});}])>;

def ctlz_to_ctls : ctlz_to_ctls_op<G_CTLZ>;
def ctlz_zero_poison_to_ctls : ctlz_to_ctls_op<G_CTLZ_ZERO_POISON>;

def ctls_combines : GICombineGroup<[
  ctlz_to_ctls,
  ctlz_zero_poison_to_ctls,
]>;

// Switch G_CTLZ / G_CTTZ to *_ZERO_POISON when the input is provably nonzero
// and the target supports the variant. The zero-poison variants compute the
// same result for nonzero inputs and can let targets skip zero-input fixups.
class count_zero_to_zero_poison<Instruction opc, Instruction zero_poison_opc>
    : GICombineRule<
  (defs root:$root),
  (match (opc $dst, $src):$root,
         [{ return Helper.matchCountZeroToZeroPoison(*${root},
                       TargetOpcode::}] # opc # [{, TargetOpcode::}] #
             zero_poison_opc # [{); }]),
  (apply (zero_poison_opc $dst, $src, (MIFlags $root)))>;

def ctlz_to_ctlz_zero_poison
    : count_zero_to_zero_poison<G_CTLZ, G_CTLZ_ZERO_POISON>;
def cttz_to_cttz_zero_poison
    : count_zero_to_zero_poison<G_CTTZ, G_CTTZ_ZERO_POISON>;

def count_zero_poison_combines : GICombineGroup<[
  ctlz_to_ctlz_zero_poison, cttz_to_cttz_zero_poison
]>;

def narrow_binop_add : narrow_binop_opcode<G_ADD>;
def narrow_binop_sub : narrow_binop_opcode<G_SUB>;
def narrow_binop_mul : narrow_binop_opcode<G_MUL>;
def narrow_binop_and : narrow_binop_opcode<G_AND>;
def narrow_binop_or  : narrow_binop_opcode<G_OR>;
def narrow_binop_xor : narrow_binop_opcode<G_XOR>;

// Cast of integer.
class integer_of_opcode<Instruction castOpcode> : GICombineRule <
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (G_CONSTANT $int, $imm),
         (castOpcode $root, $int):$Cast,
         [{ return Helper.matchCastOfInteger(*${Cast}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${Cast}, ${matchinfo}); }])>;

def integer_of_truncate : integer_of_opcode<G_TRUNC>;

def cast_of_cast_combines: GICombineGroup<[
  truncate_of_zext,
  truncate_of_sext,
  truncate_of_anyext,
  zext_of_zext,
  zext_of_anyext,
  sext_of_sext,
  sext_of_anyext,
  anyext_of_anyext,
  anyext_of_zext,
  anyext_of_sext,
  sext_inreg_of_sext_inreg,
]>;

def cast_combines: GICombineGroup<[
  cast_of_cast_combines,
  select_of_zext,
  select_of_anyext,
  select_of_truncate,
  buildvector_of_truncate,
  narrow_binop_add,
  narrow_binop_sub,
  narrow_binop_mul,
  narrow_binop_and,
  narrow_binop_or,
  narrow_binop_xor,
  integer_of_truncate
]>;

def canonicalize_icmp : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (G_ICMP $root, $pred, $lhs, $rhs):$cmp,
         [{ return Helper.matchCanonicalizeICmp(*${cmp}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${cmp}, ${matchinfo}); }])>;

def canonicalize_fcmp : GICombineRule<
  (defs root:$root, build_fn_matchinfo:$matchinfo),
  (match (G_FCMP $root, $pred, $lhs, $rhs):$cmp,
         [{ return Helper.matchCanonicalizeFCmp(*${cmp}, ${matchinfo}); }]),
  (apply [{ Helper.applyBuildFn(*${cmp}, ${matchinfo}); }])>;

def cmp_combines: GICombineGroup<[
  canonicalize_icmp,
  canonicalize_fcmp,
  icmp_to_true_false_known_bits,
  icmp_to_lhs_known_bits,
  double_icmp_zero_and_combine,
  double_icmp_zero_or_combine,
  redundant_binop_in_equality,
  canonicalize_icmp_bool
]>;


def overflow_combines: GICombineGroup<[
  match_addos,
  match_subo_no_overflow
]>;


def avgfloor_u_match : GICombineRule<
  (defs root:$dst),
  (match (G_ZEXT $ext1, $x),
         (G_ZEXT $ext2, $y),
         (G_ADD $sum, $ext1, $ext2),
         (G_LSHR $dst, $sum, 1):$mi,
         [{ return MRI.getType(${x}.getReg()) ==
                       MRI.getType(${y}.getReg()) &&
                   Helper.isLegal({TargetOpcode::G_UAVGFLOOR,
                                   {MRI.getType(${x}.getReg())}}); }]),
  (apply (G_UAVGFLOOR $tmp, $x, $y),
         (G_ZEXT $dst, $tmp))
>;

def avgfloor_s_match : GICombineRule<
  (defs root:$dst),
  (match (G_SEXT $ext1, $x),
         (G_SEXT $ext2, $y),
         (G_ADD $sum, $ext1, $ext2),
         (G_ASHR $dst, $sum, 1):$mi,
         [{ return MRI.getType(${x}.getReg()) ==
                       MRI.getType(${y}.getReg()) &&
                   Helper.isLegal({TargetOpcode::G_SAVGFLOOR,
                                   {MRI.getType(${x}.getReg())}}); }]),
  (apply (G_SAVGFLOOR $tmp, $x, $y),
         (G_SEXT $dst, $tmp))
>;

def avgceil_u_match : GICombineRule<
  (defs root:$dst),
  (match (G_ZEXT $ext1, $x),
         (G_ZEXT $ext2, $y),
         (G_ADD $inner, $ext1, $ext2),
         (G_ADD $sum, $inner, 1),
         (G_LSHR $dst, $sum, 1):$mi,
         [{ return MRI.getType(${x}.getReg()) ==
                       MRI.getType(${y}.getReg()) &&
                   Helper.isLegal({TargetOpcode::G_UAVGCEIL,
                                   {MRI.getType(${x}.getReg())}}); }]),
  (apply (G_UAVGCEIL $tmp, $x, $y),
         (G_ZEXT $dst, $tmp))
>;

def avgceil_s_match : GICombineRule<
  (defs root:$dst),
  (match (G_SEXT $ext1, $x),
         (G_SEXT $ext2, $y),
         (G_ADD $inner, $ext1, $ext2),
         (G_ADD $sum, $inner, 1),
         (G_ASHR $dst, $sum, 1):$mi,
         [{ return MRI.getType(${x}.getReg()) ==
                       MRI.getType(${y}.getReg()) &&
                   Helper.isLegal({TargetOpcode::G_SAVGCEIL,
                                   {MRI.getType(${x}.getReg())}}); }]),
  (apply (G_SAVGCEIL $tmp, $x, $y),
         (G_SEXT $dst, $tmp))
>;

// FIXME: These should use the custom predicate feature once it lands.
def undef_combines : GICombineGroup<[undef_to_fp_zero, undef_to_int_zero,
                                     undef_to_negative_one,
                                     binop_left_undef_to_zero,
                                     binop_right_undef_to_undef,
                                     unary_undef_to_zero,
                                     unary_undef_to_undef,
                                     propagate_undef_any_op,
                                     propagate_undef_all_ops,
                                     propagate_undef_shuffle_mask,
                                     erase_undef_store,
                                     insert_extract_vec_elt_out_of_bounds]>;

def identity_combines : GICombineGroup<[select_same_val, right_identity_zero,
                                        binop_same_val, same_val_zero, binop_left_to_zero,
                                        binop_right_to_zero, p2i_to_i2p,
                                        i2p_to_p2i, anyext_trunc_fold,
                                        fneg_fneg_fold, right_identity_one,
                                        add_sub_reg, buildvector_identity_fold,
                                        trunc_buildvector_fold,
                                        trunc_lshr_buildvector_fold,
                                        bitcast_bitcast_fold,
                                        bitcast_bitcast_to_bitcast,
                                        fptrunc_fpext_fold,
                                        right_identity_neg_zero_fp, right_identity_neg_zero_fp_nsz,
                                        right_identity_neg_one_fp]>;

def const_combines : GICombineGroup<[constant_fold_fp_ops, const_ptradd_to_i2p,
                                     overlapping_and, mulo_by_2, mulo_by_0,
                                     adde_to_addo,
                                     combine_minmax_nan, expand_const_fpowi]>;

def known_bits_simplifications : GICombineGroup<[
  redundant_sext_inreg, redundant_zext_sext_inreg, redundant_aext_sext_inreg,
  redundant_zext_unmerge_sext_inreg, redundant_aext_unmerge_sext_inreg,
  redundant_and, redundant_or, urem_pow2_to_mask, zext_trunc_fold,
  sext_inreg_to_zext_inreg, sdiv_to_unsigned, srem_to_unsigned]>;

def width_reduction_combines : GICombineGroup<[reduce_shl_of_extend,
                                               narrow_binop_feeding_and]>;

def phi_combines : GICombineGroup<[extend_through_phis]>;

def bitreverse_shift : GICombineGroup<[bitreverse_shl, bitreverse_lshr]>;

def select_combines : GICombineGroup<[select_undef_cmp, select_constant_cmp,
                                      select_to_iminmax, match_selects]>;

def trivial_combines : GICombineGroup<[copy_prop, mul_to_shl, sub_to_add,
                                       add_p2i_to_ptradd, mul_by_neg_one,
                                       idempotent_prop]>;

def fma_combines : GICombineGroup<[combine_fadd_fmul_to_fmad_or_fma,
  combine_fadd_fpext_fmul_to_fmad_or_fma, combine_fadd_fma_fmul_to_fmad_or_fma,
  combine_fadd_fpext_fma_fmul_to_fmad_or_fma, combine_fsub_fmul_to_fmad_or_fma,
  combine_fsub_fneg_fmul_to_fmad_or_fma, combine_fsub_fpext_fmul_to_fmad_or_fma,
  combine_fsub_fpext_fneg_fmul_to_fmad_or_fma]>;

def constant_fold_binops : GICombineGroup<[constant_fold_binop,
                                           constant_fold_fp_binop]>;

def prefer_sign_combines : GICombineGroup<[nneg_zext]>;

def shuffle_combines : GICombineGroup<[combine_shuffle_concat,
                                       combine_shuffle_undef_rhs,
                                       combine_shuffle_disjoint_mask]>;

def all_combines : GICombineGroup<[integer_reassoc_combines, trivial_combines,
    vector_ops_combines, freeze_combines, cast_combines,
    insert_vec_elt_combines, extract_vec_elt_combines, combines_for_extload,
    combine_extracted_vector_load,
    undef_combines, identity_combines, phi_combines,
    simplify_add_to_sub, hoist_logic_op_with_same_opcode_hands, shifts_too_big,
    reassocs, ptr_add_immed_chain, cmp_combines,
    shl_ashr_to_sext_inreg, neg_and_one_to_sext_inreg, sext_inreg_of_load,
    width_reduction_combines, select_combines, select_zero_false, select_not,
    known_bits_simplifications, trunc_shift,
    not_cmp_fold, opt_brcond_by_inverting_cond,
    const_combines, xor_of_and_with_same_reg, ptr_add_with_zero,
    shift_immed_chain, shift_of_shifted_logic_chain, load_or_combine,
    div_rem_to_divrem, funnel_shift_combines, bitreverse_shift, commute_shift,
    form_bitfield_extract, ubfx_lsb0_to_and, constant_fold_binops,
    constant_fold_fma, constant_fold_cast_op, constant_fold_unary_int_op,
    fabs_fneg_fold, mulh_combines, redundant_neg_operands,
    and_or_disjoint_mask, fma_combines, fold_binop_into_select,
    intrem_combines, intdiv_combines, fdiv_repeated_divison,
    sub_add_reg, select_to_minmax, combine_trunc_of_shuffle,
    fsub_to_fneg, commute_constant_to_rhs, match_ands, match_ors,
    or_and_xor_combines, simplify_neg_minmax, combine_concat_vector,
    sext_trunc, zext_trunc, prefer_sign_combines, shuffle_combines,
    combine_use_vector_truncate, merge_combines, overflow_combines,
    truncsat_combines, fptoui_ffloor_combines, lshr_of_trunc_of_lshr,
    ctls_combines, count_zero_poison_combines, add_shift, sub_one_from_sub,
    binop_with_neg, sub_minus_one, sub_of_mul_const, max_min_combines,
    extmultomull, avgfloor_u_match, avgfloor_s_match,
    avgceil_u_match, avgceil_s_match, combine_or_of_and]>;

// A combine group used to for prelegalizer combiners at -O0. The combines in
// this group have been selected based on experiments to balance code size and
// compile time performance.
def optnone_combines : GICombineGroup<[trivial_combines,
    ptr_add_immed_chain, combines_for_extload,
    not_cmp_fold, combine_concat_vector]>;
