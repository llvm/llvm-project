//===-- RISCVInstrInfoXsfmm.td - SiFive matrix multiply ----*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file describes the Xsfmm* vendor extensions defined by SiFive.
//
//===----------------------------------------------------------------------===//

def XSfmmVTypeAsmOperand : AsmOperandClass {
  let Name = "XSfmmVType";
  let ParserMethod = "parseXSfmmVType";
  let RenderMethod = "addVTypeIOperands";
}

def XSfmmVTypeOp : RISCVOp {
  let ParserMatchClass = XSfmmVTypeAsmOperand;
  let PrintMethod = "printXSfmmVType";
  let OperandType = "OPERAND_XSFMM_VTYPE";
  let MCOperandPredicate = [{
    int64_t Imm;
    if (!MCOp.evaluateAsConstantImm(Imm))
      return false;
    if (!isUInt<32>(Imm))
      return false;
    return RISCVVType::isValidXSfmmVType(Imm);
  }];
}

// TWiden operand should be named $twiden for getNamedOperandIdx.
// ATK operand should be named $atk for getNamedOperandIdx.
// ATM operand should be named $atm for getNamedOperandIdx.
// ATN operand should be named $atn for getNamedOperandIdx.
def twiden : RISCVOp {
  let OperandType = "OPERAND_XSFMM_TWIDEN";
}

let hasSideEffects = 1, mayLoad = 0, mayStore = 0 in
class SFInstSetSingle<dag outs, dag ins, bits<5> rs2, string opcodestr,
                      string argstr>
    : RVInstIBase<OPCFG.Value, OPC_OP_V, outs, ins, opcodestr, argstr> {

  let Inst{31-25} = 0b1000010;
  let Inst{24-20} = rs2;

  let Defs = [VL, VTYPE];
}

class SFInstTileMemOp<dag outs, dag ins, bits<3> nf, RISCVOpcode opcode,
                      string opcodestr, string argstr>
    : RVInst<outs, ins, opcodestr, argstr, [], InstFormatR> {
  bits<5> rs2;
  bits<5> rs1;

  let Inst{31-29} = nf;
  let Inst{28} = 1;
  let Inst{27-26} = MOPLDUnitStride.Value;
  let Inst{25} = 1;
  let Inst{24-20} = rs2;
  let Inst{19-15} = rs1;
  let Inst{14-12} = 0b111;
  let Inst{11-7} = 0b00000;
  let Inst{6-0} = opcode.Value;

  let Uses = [VL, VTYPE];
  let ReadsPastVL = 1;
}

let hasSideEffects = 0, mayLoad = 1, mayStore = 0 in
class SFInstTileLoad<bits<3> nf, string opcodestr>
    : SFInstTileMemOp<(outs), (ins GPR:$rs2, GPRMemZeroOffset:$rs1), nf,
                      OPC_LOAD_FP, opcodestr, "$rs2, ${rs1}">;

let hasSideEffects = 0, mayLoad = 0, mayStore = 1 in
class SFInstTileStore<bits<3> nf, string opcodestr>
    : SFInstTileMemOp<(outs), (ins GPR:$rs2, GPRMemZeroOffset:$rs1), nf,
                      OPC_STORE_FP, opcodestr, "$rs2, ${rs1}">;

let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
class SFInstTileMoveOp<bits<6> funct6, dag outs, dag ins, string opcodestr,
                       string argstr>
    : RVInst<outs, ins, opcodestr, argstr, [], InstFormatR> {
  bits<5> rs2;
  bits<5> rs1;
  bits<5> vd;

  let Inst{31-26} = funct6;
  let Inst{25} = 1;
  let Inst{24-20} = rs2;
  let Inst{19-15} = rs1;
  let Inst{14-12} = OPMVX.Value;
  let Inst{11-7} = vd;
  let Inst{6-0} = OPC_OP_V.Value;

  let Uses = [VL, VTYPE];
  let ReadsPastVL = 1;
}

let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
class SFInstMatmulF<dag outs, dag ins, string opcodestr, string argstr>
    : RVInst<outs, ins, opcodestr, argstr, [], InstFormatR> {
  bits<5> vs2;
  bits<5> vs1;
  bits<4> rd;

  let Inst{31-26} = 0b111100;
  let Inst{25} = 1;
  let Inst{24-20} = vs2;
  let Inst{19-15} = vs1;
  let Inst{14-12} = OPFVV.Value;
  let Inst{11-9} = rd{3-1};
  let Inst{8-7} = 0b00;
  let Inst{6-0} = OPC_OP_VE.Value;

  let Uses = [VL, VTYPE];
  let ReadsPastVL = 1;
}

let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
class SFInstMatmulF8<bit a, bit b, dag outs, dag ins,
                     string opcodestr, string argstr>
    : RVInst<outs, ins, opcodestr, argstr, [], InstFormatR> {
  bits<5> vs2;
  bits<5> vs1;
  bits<4> rd;

  let Inst{31-27} = 0b11111;
  let Inst{26} = a;
  let Inst{25} = 1;
  let Inst{24-20} = vs2;
  let Inst{19-15} = vs1;
  let Inst{14-12} = OPFVV.Value;
  let Inst{11-10} = rd{3-2};
  let Inst{9-8} = 0b00;
  let Inst{7} = b;
  let Inst{6-0} = OPC_OP_VE.Value;

  let Uses = [VL, VTYPE];
  let ReadsPastVL = 1;
}


class F8Encode<bit encoding, string name> {
  bit Encoding = encoding;
  string Name = name;
}

defvar F8Encodes = [F8Encode<0b0, "e5m2">,
                    F8Encode<0b1, "e4m3">];

let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
class SFInstMatmulI8<bit funct6_1, bit a, bit b, dag outs, dag ins,
                     string opcodestr, string argstr>
    : RVInst<outs, ins, opcodestr, argstr, [], InstFormatR> {
  bits<5> vs2;
  bits<5> vs1;
  bits<4> rd;

  let Inst{31-28} = 0b1111;
  let Inst{27} = funct6_1;
  let Inst{26} = a;
  let Inst{25} = 1;
  let Inst{24-20} = vs2;
  let Inst{19-15} = vs1;
  let Inst{14-12} = OPIVV.Value;
  let Inst{11-10} = rd{3-2};
  let Inst{9-8} = 0b00;
  let Inst{7} = b;
  let Inst{6-0} = OPC_OP_VE.Value;

  let Uses = [VL, VTYPE];
  let ReadsPastVL = 1;
}

class I8Encode<bit encoding, string name> {
  bit Encoding = encoding;
  string Name = name;
}

defvar I8Encodes = [I8Encode<0, "u">,
                    I8Encode<1, "s">];

let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
class SFInstSetZero<dag outs, dag ins, string opcodestr, string argstr>
    : RVInst<outs, ins, opcodestr, argstr, [], InstFormatR> {
  bits<5> vs2;
  bits<5> vs1;
  bits<4> rd;

  let Inst{31-26} = 0b010000;
  let Inst{25} = 1;
  let Inst{24-20} = 0b11110;
  let Inst{19-15} = 0b00000;
  let Inst{14-12} = OPMVX.Value;
  let Inst{11-8} = rd;
  let Inst{7} = 0;
  let Inst{6-0} = OPC_OP_V.Value;

  let Uses = [VL, VTYPE];
}

let hasSideEffects = 1, mayLoad = 0, mayStore = 0 in
class SFInstVtDiscard<string opcodestr>
    : RVInst<(outs), (ins), opcodestr, "", [], InstFormatR> {
  let Inst{31-26} = 0b010000;
  let Inst{25} = 1;
  let Inst{24-20} = 0b11100;
  let Inst{19-15} = 0b00000;
  let Inst{14-12} = OPMVX.Value;
  let Inst{11-7} = 0b00000;
  let Inst{6-0} = OPC_OP_V.Value;
}

let Predicates = [HasVendorXSfmmbase] in
def : InstAlias<"sf.vsettnt $rd, $rs1, $vtypei",
                (VSETVLI GPR:$rd, GPR:$rs1, XSfmmVTypeOp:$vtypei)>;

let DecoderNamespace = "XSfvector" in {

let Predicates = [HasVendorXSfmmbase] in {
  def SF_VSETTN : SFInstSetSingle<(outs GPR:$rd), (ins GPR:$rs1), 0b00000,
                                  "sf.vsettn", "$rd, $rs1">;
  def SF_VSETTM : SFInstSetSingle<(outs GPR:$rd), (ins GPR:$rs1), 0b00001,
                                  "sf.vsettm", "$rd, $rs1">;
  def SF_VSETTK : SFInstSetSingle<(outs GPR:$rd), (ins GPR:$rs1), 0b00010,
                                  "sf.vsettk", "$rd, $rs1">;
  def SF_VTDISCARD : SFInstVtDiscard<"sf.vtdiscard">;

  def SF_VTMV_V_T : SFInstTileMoveOp<0b010000, (outs VR:$vd), (ins GPR:$rs1),
                                     "sf.vtmv.v.t", "$vd, $rs1"> {
    let rs2 = 0b11111;
  }
  def SF_VTMV_T_V : SFInstTileMoveOp<0b010111, (outs), (ins GPR:$rs1, VR:$rs2),
                                     "sf.vtmv.t.v", "$rs1, $rs2"> {
    let vd = 0b00000;
  }

  def SF_VTZERO_T : SFInstSetZero<(outs), (ins TR:$rd), "sf.vtzero.t", "$rd">;

  def SF_VLTE8  : SFInstTileLoad<0b000, "sf.vlte8">;
  def SF_VLTE16 : SFInstTileLoad<0b001, "sf.vlte16">;
  def SF_VLTE32 : SFInstTileLoad<0b010, "sf.vlte32">;
  def SF_VLTE64 : SFInstTileLoad<0b011, "sf.vlte64">;

  def SF_VSTE8  : SFInstTileStore<0b000, "sf.vste8">;
  def SF_VSTE16 : SFInstTileStore<0b001, "sf.vste16">;
  def SF_VSTE32 : SFInstTileStore<0b010, "sf.vste32">;
  def SF_VSTE64 : SFInstTileStore<0b011, "sf.vste64">;
} // Predicates = [HasVendorXSfmmbase]

let Predicates = [HasVendorXSfmm32a16fOrXSfmm32a32fOrXSfmm64a64f] in {
  let Uses = [FRM], mayRaiseFPException = true in
  def SF_MM_F_F   : SFInstMatmulF<(outs), (ins TRM2:$rd, VR:$vs2, VR:$vs1),
                                  "sf.mm.f.f", "$rd, $vs2, $vs1">;
} // Predicates = [HasVendorXSfmm32a16fOrXSfmm32a32fOrXSfmm64a64f]

let Predicates = [HasVendorXSfmm32a8i] in {
  foreach a = I8Encodes in
    foreach b = I8Encodes in
      def SF_MM_#!toupper(a.Name)#_#!toupper(b.Name)
          : SFInstMatmulI8<0, a.Encoding, b.Encoding,
                           (outs), (ins TRM4:$rd, VR:$vs2, VR:$vs1),
                           "sf.mm."#a.Name#"."#b.Name, "$rd, $vs2, $vs1">;
} // Predicates = [HasVendorXSfmm32a8i]

let Predicates = [HasVendorXSfmm32a8f] in {
let Uses = [FRM], mayRaiseFPException = true in {
  foreach a = F8Encodes in
    foreach b = F8Encodes in
      def SF_MM_#!toupper(a.Name)#_#!toupper(b.Name)
          : SFInstMatmulF8<a.Encoding, b.Encoding,
                           (outs), (ins TRM4:$rd, VR:$vs2, VR:$vs1),
                           "sf.mm."#a.Name#"."#b.Name, "$rd, $vs2, $vs1">;
}
} // Predicates = [HasVendorXSfmm32a8f]

} // DecoderNamespace = "XSfvector"

class VPseudoSF_VTileLoad
    : RISCVVPseudo<(outs), (ins GPR:$rs2, GPR:$rs1, GPRNoX0:$atn, sew:$sew,
                                twiden:$twiden)> {
  let mayLoad = 1;
  let mayStore = 0;
  let HasVLOp = 1; // Tn
  let HasSEWOp = 1;
  let HasTWidenOp = 1;
  let hasSideEffects = 1;
}

class VPseudoSF_VTileStore
    : RISCVVPseudo<(outs), (ins GPR:$rs2, GPR:$rs1, GPRNoX0:$atn, sew:$sew,
                                twiden:$twiden)> {
  let mayLoad = 0;
  let mayStore = 1;
  let HasVLOp = 1; // Tn
  let HasSEWOp = 1;
  let HasTWidenOp = 1;
  let hasSideEffects = 1;
}

class VPseudoSF_VTileMove_V_T<RegisterClass vreg_class>
    : RISCVVPseudo<(outs vreg_class:$vd), (ins GPR:$rs1, GPRNoX0:$atn, sew:$sew,
                                               twiden:$twiden)> {
  let mayLoad = 0;
  let mayStore = 0;
  let HasVLOp = 1; // Tn
  let HasSEWOp = 1;
  let HasTWidenOp = 1;
  let hasSideEffects = 1;
}

class VPseudoSF_VTileMove_T_V<RegisterClass vreg_class>
    : RISCVVPseudo<(outs), (ins GPR:$rs1, vreg_class:$vs2, GPRNoX0:$atn, sew:$sew,
                                twiden:$twiden)> {
  let mayLoad = 0;
  let mayStore = 0;
  let HasVLOp = 1; // Tn
  let HasSEWOp = 1;
  let HasTWidenOp = 1;
  let hasSideEffects = 1;
}

class VPseudoSF_MatMul<RegisterClass mtd_class,
                       RegisterClass vs_class = VRM8>
    : RISCVVPseudo<(outs),
                   (ins mtd_class:$rd, vs_class:$vs2, vs_class:$vs1, GPRNoX0:$atm,
                        GPRNoX0:$atn, GPRNoX0:$atk, sew:$sew,
                        twiden:$twiden)> {
  let mayLoad = 0;
  let mayStore = 0;
  let HasTmOp = 1;
  let HasVLOp = 1; // Tn
  let HasTkOp = 1;
  let HasSEWOp = 1;
  let HasTWidenOp = 1;
  let hasSideEffects = 1;
}

class VPseudoSF_MatMul_FRM<RegisterClass mtd_class,
                           RegisterClass vs_class = VRM8>
    : RISCVVPseudo<(outs),
                   (ins mtd_class:$rd, vs_class:$vs2, vs_class:$vs1, vec_rm:$rm,
                        GPRNoX0:$atm, GPRNoX0:$atn, GPRNoX0:$atk, sew:$sew,
                        twiden:$twiden), []> {
  let mayLoad = 0;
  let mayStore = 0;
  let HasTmOp = 1;
  let HasVLOp = 1; // Tn
  let HasTkOp = 1;
  let HasSEWOp = 1;
  let HasRoundModeOp = 1;
  let hasPostISelHook = 1;
  let HasTWidenOp = 1;
  let hasSideEffects = 1;
  let BaseInstr = !cast<Instruction>(PseudoToVInst<NAME>.VInst);
}

let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in {
let Defs = [VL, VTYPE] in {
  def PseudoSF_VSETTNT
      : Pseudo<(outs GPR:$rd),
               (ins GPRNoX0:$rs1, XSfmmVTypeOp:$vtypei), []>,
        PseudoInstExpansion<(VSETVLI GPR:$rd, GPR:$rs1, VTypeIOp11:$vtypei)>,
        Sched<[WriteVSETVLI, ReadVSETVLI]>;
  def PseudoSF_VSETTNTX0
      : Pseudo<(outs GPRNoX0:$rd),
               (ins GPRX0:$rs1, XSfmmVTypeOp:$vtypei), []>,
        PseudoInstExpansion<(VSETVLI GPR:$rd, GPR:$rs1, VTypeIOp11:$vtypei)>,
        Sched<[WriteVSETVLI, ReadVSETVLI]>;
  def PseudoSF_VSETTNTX0X0
      : Pseudo<(outs GPRX0:$rd),
               (ins GPRX0:$rs1, XSfmmVTypeOp:$vtypei), []>,
        PseudoInstExpansion<(VSETVLI GPR:$rd, GPR:$rs1, VTypeIOp11:$vtypei)>,
        Sched<[WriteVSETVLI, ReadVSETVLI]>;
}

let Defs = [VTYPE], Uses = [VTYPE], HasTWidenOp = 1, HasSEWOp = 1 in {
  def PseudoSF_VSETTM
      : Pseudo<(outs GPR:$rd),
               (ins GPR:$rs1, sew:$sew, twiden:$twiden), []>,
        PseudoInstExpansion<(SF_VSETTM GPR:$rd, GPR:$rs1)>,
        Sched<[WriteVSETVLI, ReadVSETVLI]>;
  def PseudoSF_VSETTK
      : Pseudo<(outs GPR:$rd),
               (ins GPR:$rs1, sew:$sew, twiden:$twiden), []>,
        PseudoInstExpansion<(SF_VSETTK GPR:$rd, GPR:$rs1)>,
        Sched<[WriteVSETVLI, ReadVSETVLI]>;
}
}

foreach eew = [8, 16, 32, 64] in {
  def PseudoSF_VLTE # eew : VPseudoSF_VTileLoad;
  def PseudoSF_VSTE # eew : VPseudoSF_VTileStore;
}

foreach lmul = [V_M1, V_M2, V_M4, V_M8] in {
  def PseudoSF_VTMV_T_V_ # lmul.MX : VPseudoSF_VTileMove_T_V<lmul.vrclass>;
  def PseudoSF_VTMV_V_T_ # lmul.MX : VPseudoSF_VTileMove_V_T<lmul.vrclass>;
}

foreach a = I8Encodes in
  foreach b = I8Encodes in
    def PseudoSF_MM_ # !toupper(a.Name) # _ # !toupper(b.Name)
        : VPseudoSF_MatMul<TRM4>;

let AltFmtType = IS_NOT_ALTFMT in
  def PseudoSF_MM_F_F : VPseudoSF_MatMul_FRM<TRM2>;
let AltFmtType = IS_ALTFMT in
  def PseudoSF_MM_F_F_ALT : VPseudoSF_MatMul_FRM<TRM2>;

foreach e1 = [5, 4] in
  foreach e2 = [5, 4] in
    def PseudoSF_MM_E # e1 # M # !sub(7, e1) # _E # e2 # M # !sub(7, e2)
        : VPseudoSF_MatMul_FRM<TRM4>;

// sf.mm.f.f with each matrix operand held in a single LMUL=1, LMUL=2 or LMUL=4
// register group.
let IncludeInInversePseudoTable = 0 in {
let AltFmtType = IS_NOT_ALTFMT in
  def PseudoSF_MM_F_F_M1 : VPseudoSF_MatMul_FRM<TRM2, VR>;
let AltFmtType = IS_ALTFMT in
  def PseudoSF_MM_F_F_ALT_M1 : VPseudoSF_MatMul_FRM<TRM2, VR>;
let AltFmtType = IS_NOT_ALTFMT in
  def PseudoSF_MM_F_F_M2 : VPseudoSF_MatMul_FRM<TRM2, VRM2>;
let AltFmtType = IS_ALTFMT in
  def PseudoSF_MM_F_F_ALT_M2 : VPseudoSF_MatMul_FRM<TRM2, VRM2>;
let AltFmtType = IS_NOT_ALTFMT in
  def PseudoSF_MM_F_F_M4 : VPseudoSF_MatMul_FRM<TRM2, VRM4>;
let AltFmtType = IS_ALTFMT in
  def PseudoSF_MM_F_F_ALT_M4 : VPseudoSF_MatMul_FRM<TRM2, VRM4>;
} // IncludeInInversePseudoTable = 0

// Variants taking the matrix operands as strided register tuples. The
// _M<n>_X2/_M1_X4 suffix is stripped by PseudoToVInst to find the real
// instruction.
// They are not added to the inverse table since the real instruction would be
// ambiguous with the non-tuple pseudo.
let IncludeInInversePseudoTable = 0 in {
let AltFmtType = IS_NOT_ALTFMT in
  def PseudoSF_MM_F_F_M2_X2 : VPseudoSF_MatMul_FRM<TRM2, VRN2M2Stride2>;
let AltFmtType = IS_ALTFMT in
  def PseudoSF_MM_F_F_ALT_M2_X2 : VPseudoSF_MatMul_FRM<TRM2, VRN2M2Stride2>;
// Two LMUL=1 vectors 4 registers apart.
let AltFmtType = IS_NOT_ALTFMT in
  def PseudoSF_MM_F_F_M1_X2 : VPseudoSF_MatMul_FRM<TRM2, VRN2M1Stride4>;
let AltFmtType = IS_ALTFMT in
  def PseudoSF_MM_F_F_ALT_M1_X2 : VPseudoSF_MatMul_FRM<TRM2, VRN2M1Stride4>;

foreach a = I8Encodes in
  foreach b = I8Encodes in
    def PseudoSF_MM_ # !toupper(a.Name) # _ # !toupper(b.Name) # _M1_X4
        : VPseudoSF_MatMul<TRM4, VRN4M1Stride2>;

foreach e1 = [5, 4] in
  foreach e2 = [5, 4] in
    def PseudoSF_MM_E # e1 # M # !sub(7, e1) # _E # e2 # M # !sub(7, e2)
        # _M1_X4 : VPseudoSF_MatMul_FRM<TRM4, VRN4M1Stride2>;
} // IncludeInInversePseudoTable = 0

let hasSideEffects = 1, mayLoad = 0, mayStore = 0 in {
  let HasVLOp = 1, HasTmOp = 1, HasTWidenOp = 1, HasSEWOp = 1 in
    def PseudoSF_VTZERO_T
        : RISCVVPseudo<(outs),
                       (ins TR:$rd, GPRNoX0:$atm, GPRNoX0:$atn, sew:$sew,
                            twiden:$twiden)>;
  def PseudoSF_VTDISCARD : RISCVVPseudo<(outs), (ins), []>;
}

class VPatXSfmmTileStore<string intrinsic_name,
                         string inst_name,
                         int log2sew> :
  Pat<(!cast<Intrinsic>(intrinsic_name)
       (XLenVT GPR:$rs2),
       (XLenVT GPR:$rs1),
       (XLenVT GPRNoX0:$tn)),
      (!cast<Instruction>(inst_name)
       (XLenVT GPR:$rs2),
       (XLenVT GPR:$rs1),
       GPR:$tn, log2sew, 1)>;

class VPatXSfmmTileMove_T_V<string intrinsic_name,
                            string inst_name,
                            ValueType reg_type,
                            RegisterClass vreg_class,
                            int log2sew> :
  Pat<(!cast<Intrinsic>(intrinsic_name)
                    (XLenVT GPR:$rs1),
                    (reg_type vreg_class:$vs2),
                    (XLenVT GPRNoX0:$atn)),
      (!cast<Instruction>(inst_name)
       (XLenVT GPR:$rs1),
       (reg_type vreg_class:$vs2),
       GPR:$atn, log2sew, 1)>;

class VPatXSfmmTileMove_V_T<string intrinsic_name,
                            string inst_name,
                            ValueType result_type,
                            int log2sew> :
  Pat<(result_type (!cast<Intrinsic>(intrinsic_name)
                    (XLenVT GPR:$rs1),
                    (XLenVT GPRNoX0:$atn))),
      (!cast<Instruction>(inst_name)
       (XLenVT GPR:$rs1),
       GPR:$atn, log2sew, 1)>;

class VPatXSfmmVTDiscard<string intrinsic_name,
                         string inst_name> :
  Pat<(!cast<Intrinsic>(intrinsic_name)),
      (!cast<Instruction>(inst_name))>;

foreach eew = [8, 16, 32, 64] in
  def : VPatXSfmmTileStore<"int_riscv_sf_vste" # eew, "PseudoSF_VSTE" # eew, !logtwo(eew)>;

// The largest LMUL allowed for tile moves depends on SEW (8/KMAX). Smaller
// LMULs are used when the tile is narrower than a vector register group.
foreach vti = [VI8M1, VI8M2, VI8M8,
               VI16M1, VI16M2, VI16M4, VI16M8,
               VF16M1, VF16M2, VF16M4, VF16M8,
               VBF16M1, VBF16M2, VBF16M4, VBF16M8,
               VI32M1, VI32M2, VI32M4, VI32M8,
               VF32M1, VF32M2, VF32M4, VF32M8,
               VI64M1, VI64M2, VI64M4, VI64M8,
               VF64M1, VF64M2, VF64M4, VF64M8] in {
  // The LMUL must be at least what the hardware will use for the largest TE.
  let Predicates = [Predicate<"Subtarget->getXSfmmMinRowLMUL(" # vti.Log2SEW #
                              ", 1) * 8 <= " # vti.LMul.octuple>] in {
    def : VPatXSfmmTileMove_T_V<"int_riscv_sf_vtmv_t_v",
                                "PseudoSF_VTMV_T_V_" # vti.LMul.MX, vti.Vector,
                                vti.LMul.vrclass, vti.Log2SEW>;
    def : VPatXSfmmTileMove_V_T<"int_riscv_sf_vtmv_v_t",
                                "PseudoSF_VTMV_V_T_" # vti.LMul.MX, vti.Vector,
                                vti.Log2SEW>;
  }
}

def : VPatXSfmmVTDiscard<"int_riscv_sf_vtdiscard", "PseudoSF_VTDISCARD">;
