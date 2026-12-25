//===-- RISCVInstrInfoA.td - RISC-V 'A' instructions -------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file describes the RISC-V instructions from the standard 'A', Atomic
// Instructions extension.
//
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// Operand and SDNode transformation definitions.
//===----------------------------------------------------------------------===//

def ordering : RISCVOp {
  let OperandType = "OPERAND_ATOMIC_ORDERING";
}

//===----------------------------------------------------------------------===//
// Instruction class templates
//===----------------------------------------------------------------------===//

let hasSideEffects = 0, mayLoad = 1, mayStore = 0 in
class LR_r<bit aq, bit rl, bits<3> funct3, string opcodestr,
           DAGOperand rdOp = GPR, RISCVOpcode opcode = OPC_AMO>
    : RVInstRAtomic<0b00010, aq, rl, funct3, opcode,
                    (outs rdOp:$rd), (ins BasePtrZeroOffset:$rs1),
                    opcodestr, "$rd, $rs1"> {
  let rs2 = 0;
}

multiclass LR_r_aq_rl<bits<3> funct3, string opcodestr,
                      DAGOperand rdOp = GPR, RISCVOpcode opcode = OPC_AMO> {
  def ""    : LR_r<0, 0, funct3, opcodestr, rdOp, opcode>;
  def _AQ   : LR_r<1, 0, funct3, opcodestr # ".aq", rdOp, opcode>;
  def _RL   : LR_r<0, 1, funct3, opcodestr # ".rl", rdOp, opcode>;
  def _AQRL : LR_r<1, 1, funct3, opcodestr # ".aqrl", rdOp, opcode>;
}

let hasSideEffects = 0, mayLoad = 0, mayStore = 1 in
class SC_r<bit aq, bit rl, bits<3> funct3, string opcodestr,
           DAGOperand rs2Op = GPR, RISCVOpcode opcode = OPC_AMO>
    : RVInstRAtomic<0b00011, aq, rl, funct3, opcode,
                    (outs GPR:$rd), (ins rs2Op:$rs2, BasePtrZeroOffset:$rs1),
                    opcodestr, "$rd, $rs2, $rs1">;

multiclass SC_r_aq_rl<bits<3> funct3, string opcodestr,
                      DAGOperand rs2Op = GPR, RISCVOpcode opcode = OPC_AMO> {
  def ""    : SC_r<0, 0, funct3, opcodestr, rs2Op, opcode>;
  def _AQ   : SC_r<1, 0, funct3, opcodestr # ".aq", rs2Op, opcode>;
  def _RL   : SC_r<0, 1, funct3, opcodestr # ".rl", rs2Op, opcode>;
  def _AQRL : SC_r<1, 1, funct3, opcodestr # ".aqrl", rs2Op, opcode>;
}

let hasSideEffects = 0, mayLoad = 1, mayStore = 1 in
class AMO_rr<bits<5> funct5, bit aq, bit rl, bits<3> funct3, string opcodestr,
             DAGOperand rty = GPR, RISCVOpcode opcode = OPC_AMO>
    : RVInstRAtomic<funct5, aq, rl, funct3, opcode,
                    (outs rty:$rd), (ins rty:$rs2, BasePtrZeroOffset:$rs1),
                    opcodestr, "$rd, $rs2, $rs1">;

multiclass AMO_rr_aq_rl<bits<5> funct5, bits<3> funct3, string opcodestr,
                        DAGOperand rty = GPR, RISCVOpcode opcode = OPC_AMO> {
  def ""    : AMO_rr<funct5, 0, 0, funct3, opcodestr, rty, opcode>;
  def _AQ   : AMO_rr<funct5, 1, 0, funct3, opcodestr # ".aq", rty, opcode>;
  def _RL   : AMO_rr<funct5, 0, 1, funct3, opcodestr # ".rl", rty, opcode>;
  def _AQRL : AMO_rr<funct5, 1, 1, funct3, opcodestr # ".aqrl", rty, opcode>;
}

//===----------------------------------------------------------------------===//
// Instructions
//===----------------------------------------------------------------------===//

let Predicates = [HasStdExtZalrsc], IsSignExtendingOpW = 1 in {
defm LR_W       : LR_r_aq_rl<0b010, "lr.w">, Sched<[WriteAtomicLDW, ReadAtomicLDW]>;
defm SC_W       : SC_r_aq_rl<0b010, "sc.w">,
                  Sched<[WriteAtomicSTW, ReadAtomicSTW, ReadAtomicSTW]>;
} // Predicates = [HasStdExtZalrsc], IsSignExtendingOpW = 1

let Predicates = [HasStdExtZaamo], IsSignExtendingOpW = 1 in {
defm AMOSWAP_W  : AMO_rr_aq_rl<0b00001, 0b010, "amoswap.w">,
                  Sched<[WriteAtomicW, ReadAtomicWA, ReadAtomicWD]>;
defm AMOADD_W   : AMO_rr_aq_rl<0b00000, 0b010, "amoadd.w">,
                  Sched<[WriteAtomicW, ReadAtomicWA, ReadAtomicWD]>;
defm AMOXOR_W   : AMO_rr_aq_rl<0b00100, 0b010, "amoxor.w">,
                  Sched<[WriteAtomicW, ReadAtomicWA, ReadAtomicWD]>;
defm AMOAND_W   : AMO_rr_aq_rl<0b01100, 0b010, "amoand.w">,
                  Sched<[WriteAtomicW, ReadAtomicWA, ReadAtomicWD]>;
defm AMOOR_W    : AMO_rr_aq_rl<0b01000, 0b010, "amoor.w">,
                  Sched<[WriteAtomicW, ReadAtomicWA, ReadAtomicWD]>;
defm AMOMIN_W   : AMO_rr_aq_rl<0b10000, 0b010, "amomin.w">,
                  Sched<[WriteAtomicW, ReadAtomicWA, ReadAtomicWD]>;
defm AMOMAX_W   : AMO_rr_aq_rl<0b10100, 0b010, "amomax.w">,
                  Sched<[WriteAtomicW, ReadAtomicWA, ReadAtomicWD]>;
defm AMOMINU_W  : AMO_rr_aq_rl<0b11000, 0b010, "amominu.w">,
                  Sched<[WriteAtomicW, ReadAtomicWA, ReadAtomicWD]>;
defm AMOMAXU_W  : AMO_rr_aq_rl<0b11100, 0b010, "amomaxu.w">,
                  Sched<[WriteAtomicW, ReadAtomicWA, ReadAtomicWD]>;
} // Predicates = [HasStdExtZaamo], IsSignExtendingOpW = 1

let Predicates = [HasStdExtZalrsc, IsRV64] in {
defm LR_D       : LR_r_aq_rl<0b011, "lr.d">, Sched<[WriteAtomicLDD, ReadAtomicLDD]>;
defm SC_D       : SC_r_aq_rl<0b011, "sc.d">,
                  Sched<[WriteAtomicSTD, ReadAtomicSTD, ReadAtomicSTD]>;
} // Predicates = [HasStdExtZalrsc, IsRV64]

let Predicates = [HasStdExtZaamo, IsRV64] in {
defm AMOSWAP_D  : AMO_rr_aq_rl<0b00001, 0b011, "amoswap.d">,
                  Sched<[WriteAtomicD, ReadAtomicDA, ReadAtomicDD]>;
defm AMOADD_D   : AMO_rr_aq_rl<0b00000, 0b011, "amoadd.d">,
                  Sched<[WriteAtomicD, ReadAtomicDA, ReadAtomicDD]>;
defm AMOXOR_D   : AMO_rr_aq_rl<0b00100, 0b011, "amoxor.d">,
                  Sched<[WriteAtomicD, ReadAtomicDA, ReadAtomicDD]>;
defm AMOAND_D   : AMO_rr_aq_rl<0b01100, 0b011, "amoand.d">,
                  Sched<[WriteAtomicD, ReadAtomicDA, ReadAtomicDD]>;
defm AMOOR_D    : AMO_rr_aq_rl<0b01000, 0b011, "amoor.d">,
                  Sched<[WriteAtomicD, ReadAtomicDA, ReadAtomicDD]>;
defm AMOMIN_D   : AMO_rr_aq_rl<0b10000, 0b011, "amomin.d">,
                  Sched<[WriteAtomicD, ReadAtomicDA, ReadAtomicDD]>;
defm AMOMAX_D   : AMO_rr_aq_rl<0b10100, 0b011, "amomax.d">,
                  Sched<[WriteAtomicD, ReadAtomicDA, ReadAtomicDD]>;
defm AMOMINU_D  : AMO_rr_aq_rl<0b11000, 0b011, "amominu.d">,
                  Sched<[WriteAtomicD, ReadAtomicDA, ReadAtomicDD]>;
defm AMOMAXU_D  : AMO_rr_aq_rl<0b11100, 0b011, "amomaxu.d">,
                  Sched<[WriteAtomicD, ReadAtomicDA, ReadAtomicDD]>;
} // Predicates = [HasStdExtZaamo, IsRV64]

//===----------------------------------------------------------------------===//
// Pseudo-instructions and codegen patterns
//===----------------------------------------------------------------------===//

let IsAtomic = 1 in {
// An atomic load operation that does not need either acquire or release
// semantics.
class relaxed_load<PatFrags base>
    : PatFrag<(ops node:$ptr), (base node:$ptr)> {
  let IsAtomicOrderingAcquireOrStronger = 0;
}

// A atomic load operation that actually needs acquire semantics.
class acquiring_load<PatFrags base>
    : PatFrag<(ops node:$ptr), (base node:$ptr)> {
  let IsAtomicOrderingAcquire = 1;
}

// An atomic load operation that needs sequential consistency.
class seq_cst_load<PatFrags base>
    : PatFrag<(ops node:$ptr), (base node:$ptr)> {
  let IsAtomicOrderingSequentiallyConsistent = 1;
}

// An atomic store operation that does not need either acquire or release
// semantics.
class relaxed_store<PatFrag base>
    : PatFrag<(ops node:$val, node:$ptr), (base node:$val, node:$ptr)> {
  let IsAtomicOrderingReleaseOrStronger = 0;
}

// A store operation that actually needs release semantics.
class releasing_store<PatFrag base>
    : PatFrag<(ops node:$val, node:$ptr), (base node:$val, node:$ptr)> {
  let IsAtomicOrderingRelease = 1;
}

// A store operation that actually needs sequential consistency.
class seq_cst_store<PatFrag base>
    : PatFrag<(ops node:$val, node:$ptr), (base node:$val, node:$ptr)> {
  let IsAtomicOrderingSequentiallyConsistent = 1;
}
} // IsAtomic = 1

// Atomic load/store are available under +zalrsc (thus also +a), +zacas and
// +force-atomics.  Fences will be inserted for atomic load/stores according to
// the logic in RISCVTargetLowering::{emitLeadingFence,emitTrailingFence}.
// The normal loads/stores are relaxed (unordered) loads/stores that don't have
// any ordering. This is necessary because AtomicExpandPass has added fences to
// atomic load/stores and changed them to unordered ones.
let Predicates = [HasAtomicLdSt] in {
  // Use unsigned for aext due to no c.lb in Zcb.
  def : LdPat<relaxed_load<atomic_load_sext_8>,   LB>;
  def : LdPat<relaxed_load<atomic_load_azext_8>,  LBU>;
  def : LdPat<relaxed_load<atomic_load_asext_16>, LH>;
  def : LdPat<relaxed_load<atomic_load_zext_16>,  LHU>;

  def : StPat<relaxed_store<atomic_store_8>,  SB, GPR, XLenVT>;
  def : StPat<relaxed_store<atomic_store_16>, SH, GPR, XLenVT>;
  def : StPat<relaxed_store<atomic_store_32>, SW, GPR, XLenVT>;
}

let Predicates = [HasAtomicLdSt, IsRV32] in {
  def : LdPat<relaxed_load<atomic_load_nonext_32>, LW, i32>;
}

let Predicates = [HasAtomicLdSt, IsRV64] in {
  def : LdPat<relaxed_load<atomic_load_asext_32>, LW, i64>;
  def : LdPat<relaxed_load<atomic_load_zext_32>, LWU, i64>;
  def : LdPat<relaxed_load<atomic_load_nonext_64>, LD, i64>;
  def : StPat<relaxed_store<atomic_store_64>, SD, GPR, i64>;
}

/// AMOs

class PatAMO<SDPatternOperator OpNode, RVInst Inst, ValueType vt = XLenVT>
    : Pat<(vt (OpNode (XLenVT GPR:$rs1), (vt GPR:$rs2))), (Inst GPR:$rs2, GPR:$rs1)>;

multiclass AMOPat<string AtomicOp, string BaseInst, ValueType vt = XLenVT,
                  list<Predicate> ExtraPreds = []> {
let Predicates = !listconcat([HasStdExtZaamo, NoStdExtZtso], ExtraPreds) in {
  def : PatAMO<!cast<PatFrag>(AtomicOp#"_monotonic"),
               !cast<RVInst>(BaseInst), vt>;
  def : PatAMO<!cast<PatFrag>(AtomicOp#"_acquire"),
               !cast<RVInst>(BaseInst#"_AQ"), vt>;
  def : PatAMO<!cast<PatFrag>(AtomicOp#"_release"),
               !cast<RVInst>(BaseInst#"_RL"), vt>;
  def : PatAMO<!cast<PatFrag>(AtomicOp#"_acq_rel"),
               !cast<RVInst>(BaseInst#"_AQRL"), vt>;
  def : PatAMO<!cast<PatFrag>(AtomicOp#"_seq_cst"),
               !cast<RVInst>(BaseInst#"_AQRL"), vt>;
}
let Predicates = !listconcat([HasStdExtZaamo, HasStdExtZtso], ExtraPreds) in {
  def : PatAMO<!cast<PatFrag>(AtomicOp#"_monotonic"),
               !cast<RVInst>(BaseInst), vt>;
  def : PatAMO<!cast<PatFrag>(AtomicOp#"_acquire"),
               !cast<RVInst>(BaseInst), vt>;
  def : PatAMO<!cast<PatFrag>(AtomicOp#"_release"),
               !cast<RVInst>(BaseInst), vt>;
  def : PatAMO<!cast<PatFrag>(AtomicOp#"_acq_rel"),
               !cast<RVInst>(BaseInst), vt>;
  def : PatAMO<!cast<PatFrag>(AtomicOp#"_seq_cst"),
               !cast<RVInst>(BaseInst), vt>;
}
}

defm : AMOPat<"atomic_swap_i32", "AMOSWAP_W">;
defm : AMOPat<"atomic_load_add_i32", "AMOADD_W">;
defm : AMOPat<"atomic_load_and_i32", "AMOAND_W">;
defm : AMOPat<"atomic_load_or_i32", "AMOOR_W">;
defm : AMOPat<"atomic_load_xor_i32", "AMOXOR_W">;
defm : AMOPat<"atomic_load_max_i32", "AMOMAX_W">;
defm : AMOPat<"atomic_load_min_i32", "AMOMIN_W">;
defm : AMOPat<"atomic_load_umax_i32", "AMOMAXU_W">;
defm : AMOPat<"atomic_load_umin_i32", "AMOMINU_W">;

defm : AMOPat<"atomic_swap_i64", "AMOSWAP_D", i64, [IsRV64]>;
defm : AMOPat<"atomic_load_add_i64", "AMOADD_D", i64, [IsRV64]>;
defm : AMOPat<"atomic_load_and_i64", "AMOAND_D", i64, [IsRV64]>;
defm : AMOPat<"atomic_load_or_i64", "AMOOR_D", i64, [IsRV64]>;
defm : AMOPat<"atomic_load_xor_i64", "AMOXOR_D", i64, [IsRV64]>;
defm : AMOPat<"atomic_load_max_i64", "AMOMAX_D", i64, [IsRV64]>;
defm : AMOPat<"atomic_load_min_i64", "AMOMIN_D", i64, [IsRV64]>;
defm : AMOPat<"atomic_load_umax_i64", "AMOMAXU_D", i64, [IsRV64]>;
defm : AMOPat<"atomic_load_umin_i64", "AMOMINU_D", i64, [IsRV64]>;


/// Pseudo AMOs

class PseudoAMO : Pseudo<(outs GPR:$res, GPR:$scratch),
                         (ins GPR:$addr, GPR:$incr, ordering:$ordering), []> {
  let Constraints = "@earlyclobber $res,@earlyclobber $scratch";
  let mayLoad = 1;
  let mayStore = 1;
  let hasSideEffects = 0;
}

class PseudoMaskedAMO
    : Pseudo<(outs GPR:$res, GPR:$scratch),
             (ins GPR:$addr, GPR:$incr, GPR:$mask, ordering:$ordering), []> {
  let Constraints = "@earlyclobber $res,@earlyclobber $scratch";
  let mayLoad = 1;
  let mayStore = 1;
  let hasSideEffects = 0;
}

class PseudoMaskedAMOMinMax
    : Pseudo<(outs GPR:$res, GPR:$scratch1, GPR:$scratch2),
             (ins GPR:$addr, GPR:$incr, GPR:$mask, GPR:$sextshamt,
                  ordering:$ordering), []> {
  let Constraints = "@earlyclobber $res,@earlyclobber $scratch1,"
                    "@earlyclobber $scratch2";
  let mayLoad = 1;
  let mayStore = 1;
  let hasSideEffects = 0;
}

class PseudoMaskedAMOUMinUMax
    : Pseudo<(outs GPR:$res, GPR:$scratch1, GPR:$scratch2),
             (ins GPR:$addr, GPR:$incr, GPR:$mask, ordering:$ordering), []> {
  let Constraints = "@earlyclobber $res,@earlyclobber $scratch1,"
                    "@earlyclobber $scratch2";
  let mayLoad = 1;
  let mayStore = 1;
  let hasSideEffects = 0;
}

// Ordering constants must be kept in sync with the AtomicOrdering enum in
// AtomicOrdering.h.
multiclass PseudoAMOPat<string AtomicOp, Pseudo AMOInst, ValueType vt = XLenVT> {
  def : Pat<(vt (!cast<PatFrag>(AtomicOp#"_monotonic") GPR:$addr, GPR:$incr)),
            (AMOInst GPR:$addr, GPR:$incr, 2)>;
  def : Pat<(vt (!cast<PatFrag>(AtomicOp#"_acquire") GPR:$addr, GPR:$incr)),
            (AMOInst GPR:$addr, GPR:$incr, 4)>;
  def : Pat<(vt (!cast<PatFrag>(AtomicOp#"_release") GPR:$addr, GPR:$incr)),
            (AMOInst GPR:$addr, GPR:$incr, 5)>;
  def : Pat<(vt (!cast<PatFrag>(AtomicOp#"_acq_rel") GPR:$addr, GPR:$incr)),
            (AMOInst GPR:$addr, GPR:$incr, 6)>;
  def : Pat<(vt (!cast<PatFrag>(AtomicOp#"_seq_cst") GPR:$addr, GPR:$incr)),
            (AMOInst GPR:$addr, GPR:$incr, 7)>;
}

class PseudoMaskedAMOPat<Intrinsic intrin, Pseudo AMOInst>
    : Pat<(XLenVT (intrin (XLenVT GPR:$addr), (XLenVT GPR:$incr),
                          (XLenVT GPR:$mask), (XLenVT timm:$ordering))),
          (AMOInst GPR:$addr, GPR:$incr, GPR:$mask, timm:$ordering)>;

class PseudoMaskedAMOMinMaxPat<Intrinsic intrin, Pseudo AMOInst>
    : Pat<(XLenVT (intrin (XLenVT GPR:$addr), (XLenVT GPR:$incr),
                          (XLenVT GPR:$mask), (XLenVT GPR:$shiftamt),
           (XLenVT timm:$ordering))),
          (AMOInst GPR:$addr, GPR:$incr, GPR:$mask, GPR:$shiftamt,
           timm:$ordering)>;

let Predicates = [HasStdExtZalrsc, NoStdExtZaamo] in {

let Size = 16 in {
def PseudoAtomicSwap32 : PseudoAMO;
def PseudoAtomicLoadAdd32 : PseudoAMO;
def PseudoAtomicLoadSub32 : PseudoAMO;
def PseudoAtomicLoadAnd32 : PseudoAMO;
def PseudoAtomicLoadOr32 : PseudoAMO;
def PseudoAtomicLoadXor32 : PseudoAMO;
} // Size = 16
let Size = 24 in {
def PseudoAtomicLoadMax32 : PseudoAMO;
def PseudoAtomicLoadMin32 : PseudoAMO;
def PseudoAtomicLoadUMax32 : PseudoAMO;
def PseudoAtomicLoadUMin32 : PseudoAMO;
} // Size = 24

defm : PseudoAMOPat<"atomic_swap_i32", PseudoAtomicSwap32>;
defm : PseudoAMOPat<"atomic_load_add_i32", PseudoAtomicLoadAdd32>;
defm : PseudoAMOPat<"atomic_load_sub_i32", PseudoAtomicLoadSub32>;
defm : PseudoAMOPat<"atomic_load_and_i32", PseudoAtomicLoadAnd32>;
defm : PseudoAMOPat<"atomic_load_or_i32", PseudoAtomicLoadOr32>;
defm : PseudoAMOPat<"atomic_load_xor_i32", PseudoAtomicLoadXor32>;
defm : PseudoAMOPat<"atomic_load_max_i32", PseudoAtomicLoadMax32>;
defm : PseudoAMOPat<"atomic_load_min_i32", PseudoAtomicLoadMin32>;
defm : PseudoAMOPat<"atomic_load_umax_i32", PseudoAtomicLoadUMax32>;
defm : PseudoAMOPat<"atomic_load_umin_i32", PseudoAtomicLoadUMin32>;
} // Predicates = [HasStdExtZalrsc, NoStdExtZaamo]

let Predicates = [HasStdExtZalrsc, NoStdExtZaamo, IsRV64] in {

let Size = 16 in {
def PseudoAtomicSwap64 : PseudoAMO;
def PseudoAtomicLoadAdd64 : PseudoAMO;
def PseudoAtomicLoadSub64 : PseudoAMO;
def PseudoAtomicLoadAnd64 : PseudoAMO;
def PseudoAtomicLoadOr64 : PseudoAMO;
def PseudoAtomicLoadXor64 : PseudoAMO;
} // Size = 16
let Size = 24 in {
def PseudoAtomicLoadMax64 : PseudoAMO;
def PseudoAtomicLoadMin64 : PseudoAMO;
def PseudoAtomicLoadUMax64 : PseudoAMO;
def PseudoAtomicLoadUMin64 : PseudoAMO;
} // Size = 24

defm : PseudoAMOPat<"atomic_swap_i64", PseudoAtomicSwap64, i64>;
defm : PseudoAMOPat<"atomic_load_add_i64", PseudoAtomicLoadAdd64, i64>;
defm : PseudoAMOPat<"atomic_load_sub_i64", PseudoAtomicLoadSub64, i64>;
defm : PseudoAMOPat<"atomic_load_and_i64", PseudoAtomicLoadAnd64, i64>;
defm : PseudoAMOPat<"atomic_load_or_i64", PseudoAtomicLoadOr64, i64>;
defm : PseudoAMOPat<"atomic_load_xor_i64", PseudoAtomicLoadXor64, i64>;
defm : PseudoAMOPat<"atomic_load_max_i64", PseudoAtomicLoadMax64, i64>;
defm : PseudoAMOPat<"atomic_load_min_i64", PseudoAtomicLoadMin64, i64>;
defm : PseudoAMOPat<"atomic_load_umax_i64", PseudoAtomicLoadUMax64, i64>;
defm : PseudoAMOPat<"atomic_load_umin_i64", PseudoAtomicLoadUMin64, i64>;
} // Predicates = [HasStdExtZalrsc, NoStdExtZaamo, IsRV64]

let Predicates = [HasStdExtZalrsc] in {

let Size = 20 in
def PseudoAtomicLoadNand32 : PseudoAMO;
defm : PseudoAMOPat<"atomic_load_nand_i32", PseudoAtomicLoadNand32>;

let Size = 28 in {
  def PseudoMaskedAtomicSwap32 : PseudoMaskedAMO;
  def PseudoMaskedAtomicLoadAdd32 : PseudoMaskedAMO;
  def PseudoMaskedAtomicLoadSub32 : PseudoMaskedAMO;
}
let Size = 32 in {
  def PseudoMaskedAtomicLoadNand32 : PseudoMaskedAMO;
}
let Size = 44 in {
  def PseudoMaskedAtomicLoadMax32 : PseudoMaskedAMOMinMax;
  def PseudoMaskedAtomicLoadMin32 : PseudoMaskedAMOMinMax;
}
let Size = 36 in {
 def PseudoMaskedAtomicLoadUMax32 : PseudoMaskedAMOUMinUMax;
 def PseudoMaskedAtomicLoadUMin32 : PseudoMaskedAMOUMinUMax;
}

def : PseudoMaskedAMOPat<int_riscv_masked_atomicrmw_xchg,
                         PseudoMaskedAtomicSwap32>;
def : PseudoMaskedAMOPat<int_riscv_masked_atomicrmw_add,
                         PseudoMaskedAtomicLoadAdd32>;
def : PseudoMaskedAMOPat<int_riscv_masked_atomicrmw_sub,
                         PseudoMaskedAtomicLoadSub32>;
def : PseudoMaskedAMOPat<int_riscv_masked_atomicrmw_nand,
                         PseudoMaskedAtomicLoadNand32>;
def : PseudoMaskedAMOMinMaxPat<int_riscv_masked_atomicrmw_max,
                               PseudoMaskedAtomicLoadMax32>;
def : PseudoMaskedAMOMinMaxPat<int_riscv_masked_atomicrmw_min,
                               PseudoMaskedAtomicLoadMin32>;
def : PseudoMaskedAMOPat<int_riscv_masked_atomicrmw_umax,
                         PseudoMaskedAtomicLoadUMax32>;
def : PseudoMaskedAMOPat<int_riscv_masked_atomicrmw_umin,
                         PseudoMaskedAtomicLoadUMin32>;
} // Predicates = [HasStdExtZalrsc]

let Predicates = [HasStdExtZalrsc, IsRV64] in {

let Size = 20 in
def PseudoAtomicLoadNand64 : PseudoAMO;
defm : PseudoAMOPat<"atomic_load_nand_i64", PseudoAtomicLoadNand64, i64>;
} // Predicates = [HasStdExtZalrsc, IsRV64]


/// Compare and exchange

class PseudoCmpXchg
    : Pseudo<(outs GPR:$res, GPR:$scratch),
             (ins GPR:$addr, GPR:$cmpval, GPR:$newval, ordering:$ordering), []> {
  let Constraints = "@earlyclobber $res,@earlyclobber $scratch";
  let mayLoad = 1;
  let mayStore = 1;
  let hasSideEffects = 0;
  let Size = 16;
}

// Ordering constants must be kept in sync with the AtomicOrdering enum in
// AtomicOrdering.h.
multiclass PseudoCmpXchgPat<string Op, Pseudo CmpXchgInst,
                            ValueType vt = XLenVT> {
  def : Pat<(vt (!cast<PatFrag>(Op#"_monotonic") GPR:$addr, GPR:$cmp, GPR:$new)),
            (CmpXchgInst GPR:$addr, GPR:$cmp, GPR:$new, 2)>;
  def : Pat<(vt (!cast<PatFrag>(Op#"_acquire") GPR:$addr, GPR:$cmp, GPR:$new)),
            (CmpXchgInst GPR:$addr, GPR:$cmp, GPR:$new, 4)>;
  def : Pat<(vt (!cast<PatFrag>(Op#"_release") GPR:$addr, GPR:$cmp, GPR:$new)),
            (CmpXchgInst GPR:$addr, GPR:$cmp, GPR:$new, 5)>;
  def : Pat<(vt (!cast<PatFrag>(Op#"_acq_rel") GPR:$addr, GPR:$cmp, GPR:$new)),
            (CmpXchgInst GPR:$addr, GPR:$cmp, GPR:$new, 6)>;
  def : Pat<(vt (!cast<PatFrag>(Op#"_seq_cst") GPR:$addr, GPR:$cmp, GPR:$new)),
            (CmpXchgInst GPR:$addr, GPR:$cmp, GPR:$new, 7)>;
}

let Predicates = [HasStdExtZalrsc, NoStdExtZacas] in {
def PseudoCmpXchg32 : PseudoCmpXchg;
defm : PseudoCmpXchgPat<"atomic_cmp_swap_i32", PseudoCmpXchg32>;
}

let Predicates = [HasStdExtZalrsc, NoStdExtZacas, IsRV64] in {
def PseudoCmpXchg64 : PseudoCmpXchg;
defm : PseudoCmpXchgPat<"atomic_cmp_swap_i64", PseudoCmpXchg64, i64>;
}

let Predicates = [HasStdExtZalrsc] in {
def PseudoMaskedCmpXchg32
    : Pseudo<(outs GPR:$res, GPR:$scratch),
             (ins GPR:$addr, GPR:$cmpval, GPR:$newval, GPR:$mask,
              ordering:$ordering), []> {
  let Constraints = "@earlyclobber $res,@earlyclobber $scratch";
  let mayLoad = 1;
  let mayStore = 1;
  let hasSideEffects = 0;
  let Size = 32;
}

def : Pat<(XLenVT (int_riscv_masked_cmpxchg
            (XLenVT GPR:$addr), (XLenVT GPR:$cmpval), (XLenVT GPR:$newval),
            (XLenVT GPR:$mask), (XLenVT timm:$ordering))),
          (PseudoMaskedCmpXchg32
            GPR:$addr, GPR:$cmpval, GPR:$newval, GPR:$mask, timm:$ordering)>;
} // Predicates = [HasStdExtZalrsc]
