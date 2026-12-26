//===- X86InstrGISel.td - X86 GISel target specific opcodes -*- tablegen -*===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// X86 GlobalISel target pseudo instruction definitions. This is kept
// separately from the other tablegen files for organizational purposes, but
// share the same infrastructure.
//
//===----------------------------------------------------------------------===//

class X86GenericInstruction : GenericInstruction { let Namespace = "X86"; }

def G_FILD : X86GenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins ptype1:$src);
  let hasSideEffects = false;
  let mayLoad = true;
}
def G_FIST : X86GenericInstruction {
  let OutOperandList = (outs);
  let InOperandList = (ins type0:$src1, ptype1:$src2);
  let hasSideEffects = false;
  let mayStore = true;
}

def G_FNSTCW16 : X86GenericInstruction {
  let OutOperandList = (outs);
  let InOperandList = (ins ptype0:$dst);
  let hasSideEffects = true;
  let mayStore = true;
}

def G_FLDCW16 : X86GenericInstruction {
  let OutOperandList = (outs);
  let InOperandList = (ins ptype0:$src);
  let hasSideEffects = true;
  let mayLoad = true;
}

// RIP-relative address wrapper for PIC mode global access.
// Equivalent to X86ISD::WrapperRIP in SelectionDAG.
def G_WRAPPER_RIP : X86GenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$src);
  let hasSideEffects = false;
}

def G_PEXTR : X86GenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type1:$vec, untyped_imm_0:$lane);
  let hasSideEffects = false;
}

def G_PINSR : X86GenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$vec, type1:$src, untyped_imm_0:$lane);
  let hasSideEffects = false;
}

def : GINodeEquiv<G_PINSR, X86pinsrb>;
def : GINodeEquiv<G_PINSR, X86pinsrw>;
def : GINodeEquiv<G_INSERT_VECTOR_ELT, insertelt>;

class X86PackedShiftImm : X86GenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$vec, untyped_imm_0:$shift);
  let hasSideEffects = false;
}

def G_VSHLI : X86PackedShiftImm;
def G_VSRLI : X86PackedShiftImm;
def : GINodeEquiv<G_VSHLI, X86vshli>;
def : GINodeEquiv<G_VSRLI, X86vsrli>;

def : GINodeEquiv<G_PEXTR, X86pextrb>;
def : GINodeEquiv<G_PEXTR, X86pextrw>;

def : GINodeEquiv<G_FILD, X86fild>;
def : GINodeEquiv<G_FIST, X86fp_to_mem>;
def : GINodeEquiv<G_FNSTCW16, X86fp_cwd_get16>;
def : GINodeEquiv<G_FLDCW16, X86fp_cwd_set16>;
def : GINodeEquiv<G_WRAPPER_RIP, X86WrapperRIP>;

def G_UNPCKL : X86GenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$lhs, type0:$rhs);
  let hasSideEffects = false;
}

def G_PACKUS : X86GenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type1:$lhs, type1:$rhs);
  let hasSideEffects = false;
}

def : GINodeEquiv<G_UNPCKL, X86Unpckl>;
def : GINodeEquiv<G_PACKUS, X86Packus>;

def G_PSHUFB : X86GenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$src, type0:$mask);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_PSHUFB, X86pshufb>;
