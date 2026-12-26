//===- RISCVSystemOperands.td ------------------------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the symbolic operands permitted for various kinds of
// RISC-V system instruction.
//
//===----------------------------------------------------------------------===//

include "llvm/TableGen/SearchableTable.td"

//===----------------------------------------------------------------------===//
// CSR (control and status register read/write) instruction options.
//===----------------------------------------------------------------------===//

class SysReg<string name, bits<12> op, bit RV32Only = false> {
  string Name = name;
  // Custom vendor CSRs have a "<vendor>." prefix. Convert these to "<vendor>_"
  // before passing it to the SysRegEncodings GenericEnum below.
  string EnumName = !subst(".", "_", name);
  bits<12> Encoding = op;
  // FIXME: add these additional fields when needed.
  // Privilege Access: Read and Write = 0, 1, 2; Read-Only = 3.
  // Privilege Mode: User = 0, System = 1 or Machine = 3.
  // bits<2> ReadWrite = op{11 - 10};
  // bits<2> XMode = op{9 - 8};
  // Check Extra field name and what bits 7-6 correspond to.
  // bits<2> Extra = op{7 - 6};
  // Register number without the privilege bits.
  // bits<6> Number = op{5 - 0};
  code FeaturesRequired = [{ {} }];
  bit isRV32Only = RV32Only;
  bit isAltName = false;
  bit isDeprecatedName = false;
}

class AltSysRegName<string name, bits<12> op, bit RV32Only = false>
    : SysReg<name, op, RV32Only> {
  bit isAltName = true;
}

class DeprecatedSysRegName<string name, bits<12> op, bit RV32Only = false>
    : SysReg<name, op, RV32Only> {
  bit isDeprecatedName = true;
}

def SysRegsList : GenericTable {
  let FilterClass = "SysReg";
  // FIXME: add "ReadWrite", "Mode", "Extra", "Number" fields when needed.
  let Fields = [
    "Name", "Encoding", "FeaturesRequired",
    "isRV32Only", "isAltName", "isDeprecatedName"
  ];

  let PrimaryKey = [ "Encoding" ];
  let PrimaryKeyName = "lookupSysRegByEncoding";
  let PrimaryKeyReturnRange = true;
}

def SysRegEncodings : GenericEnum {
  let FilterClass = "SysReg";
  let NameField = "EnumName";
  let ValueField = "Encoding";
}

def lookupSysRegByName : SearchIndex {
  let Table = SysRegsList;
  let Key = [ "Name" ];
}

// The following CSR encodings match those given in Tables 2.2,
// 2.3, 2.4, 2.5 and 2.6 in the RISC-V Instruction Set Manual
// Volume II: Privileged Architecture.

//===----------------------------------------------------------------------===//
// Unprivileged Floating-Point CSRs
//===----------------------------------------------------------------------===//

def SysRegFFLAGS : SysReg<"fflags", 0x001>;
def SysRegFRM    : SysReg<"frm", 0x002>;
def SysRegFCSR   : SysReg<"fcsr", 0x003>;

//===----------------------------------------------------------------------===//
// Unprivileged Vector CSRs
//===----------------------------------------------------------------------===//
def : SysReg<"vstart", 0x008>;
def : SysReg<"vxsat", 0x009>;
def SysRegVXRM : SysReg<"vxrm", 0x00A>;
def : SysReg<"vcsr", 0x00F>;
def SysRegVL : SysReg<"vl", 0xC20>;
def : SysReg<"vtype", 0xC21>;
def SysRegVLENB: SysReg<"vlenb", 0xC22>;

//===----------------------------------------------------------------------===//
// Unprivileged Zicfiss extension CSR
//===----------------------------------------------------------------------===//

def : SysReg<"ssp", 0x011>;

//===-----------------------------------------------
// Unprivileged Entropy Source Extension CSR
//===-----------------------------------------------

def SEED : SysReg<"seed", 0x015>;

//===-----------------------------------------------
// Unprivileged Zcmt Extension CSR
//===-----------------------------------------------

def : SysReg<"jvt", 0x017>;

//===----------------------------------------------------------------------===//
// Unprivileged Counter/Timers
//===----------------------------------------------------------------------===//

def CYCLE   : SysReg<"cycle", 0xC00>;
def TIME    : SysReg<"time", 0xC01>;
def INSTRET : SysReg<"instret", 0xC02>;

// hpmcounter3-hpmcounter31 at 0xC03-0xC1F.
foreach i = 3...31 in
  def : SysReg<"hpmcounter"#i, !add(0xC03, !sub(i, 3))>;

def CYCLEH   : SysReg<"cycleh", 0xC80, RV32Only=true>;
def TIMEH    : SysReg<"timeh", 0xC81, RV32Only=true>;
def INSTRETH : SysReg<"instreth", 0xC82, RV32Only=true>;

// hpmcounter3h-hpmcounter31h at 0xC83-0xC9F.
foreach i = 3...31 in
  def : SysReg<"hpmcounter"#i#"h", !add(0xC83, !sub(i, 3)), RV32Only=true>;

//===----------------------------------------------------------------------===//
// Supervisor Trap Setup
//===----------------------------------------------------------------------===//

def : SysReg<"sstatus", 0x100>;
def : SysReg<"sie", 0x104>;
def : SysReg<"stvec", 0x105>;
def : SysReg<"scounteren", 0x106>;
def : SysReg<"sijt", 0x107>;
def : SysReg<"sieh", 0x114, RV32Only=true>;

//===----------------------------------------------------------------------===//
// Supervisor Configuration
//===----------------------------------------------------------------------===//

def : SysReg<"senvcfg", 0x10A>;

//===----------------------------------------------------------------------===//
// Supervisor Counter Setup
//===----------------------------------------------------------------------===//

def : SysReg<"scountinhibit", 0x120>;

//===----------------------------------------------------------------------===//
// Supervisor Trap Handling
//===----------------------------------------------------------------------===//

def : SysReg<"sscratch", 0x140>;
def : SysReg<"sepc", 0x141>;
def : SysReg<"scause", 0x142>;
def : SysReg<"stval", 0x143>;
def : DeprecatedSysRegName<"sbadaddr", 0x143>;
def : SysReg<"sip", 0x144>;
def : SysReg<"sistatus", 0x146>;
def : SysReg<"sithreshold", 0x147>;
def : SysReg<"stopsi", 0x148>;
def : SysReg<"sspcs", 0x149>;
def : SysReg<"siph", 0x154, RV32Only=true>;
def : SysReg<"stopei", 0x15C>;
def : SysReg<"scountovf", 0xDA0>;
def : SysReg<"stopi", 0xDB0>;

//===----------------------------------------------------------------------===//
// Supervisor Indirect
//===----------------------------------------------------------------------===//

// Supervisor-level CSRs
def : SysReg<"siselect", 0x150>;
def : SysReg<"sireg", 0x151>;
foreach i = 2...3 in {
  def : SysReg<"sireg"#i, !add(0x150, i)>;
}
foreach i = 4...6 in {
  def : SysReg<"sireg"#i, !add(0x151, i)>;
}

//===----------------------------------------------------------------------===//
// Supervisor Protection and Translation
//===----------------------------------------------------------------------===//

def : SysReg<"satp", 0x180>;
def : DeprecatedSysRegName<"sptbr", 0x180>;
def : SysReg<"spmpen", 0x183>;
def : SysReg<"spmpenh", 0x193, RV32Only=true>;

//===----------------------------------------------------------------------===//
// Supervisor Timer Compare
//===----------------------------------------------------------------------===//

def : SysReg<"stimecmp", 0x14D>;
def : SysReg<"stimecmph", 0x15D, RV32Only=true>;

//===----------------------------------------------------------------------===//
// Debug/Trace Registers
//===----------------------------------------------------------------------===//

def : SysReg<"scontext", 0x5A8>;

//===----------------------------------------------------------------------===//
// Supervisor Resource Management Configuration
//===----------------------------------------------------------------------===//

def : SysReg<"srmcfg", 0x181>;

//===----------------------------------------------------------------------===//
// Supervisor State Enable
//===----------------------------------------------------------------------===//

foreach i = 0...3 in {
  def : SysReg<"sstateen"#i, !add(0x10C, i)>;
}

//===----------------------------------------------------------------------===//
// Supervisor Worlds Registers
//===----------------------------------------------------------------------===//

def : SysReg<"slwid", 0x190>;

//===----------------------------------------------------------------------===//
// Supervisor Control Transfer Records Configuration
//===----------------------------------------------------------------------===//

def : SysReg<"sctrctl", 0x14e>;
def : SysReg<"sctrstatus", 0x14f>;
def : SysReg<"sctrdepth", 0x15f>;

//===----------------------------------------------------------------------===//
// Hypervisor Trap Setup
//===----------------------------------------------------------------------===//

def : SysReg<"hstatus", 0x600>;
def : SysReg<"hedeleg", 0x602>;
def : SysReg<"hideleg", 0x603>;
def : SysReg<"hie", 0x604>;
def : SysReg<"hcounteren", 0x606>;
def : SysReg<"hgeie", 0x607>;
def : SysReg<"hvien", 0x608>;
def : SysReg<"hvictl", 0x609>;
def : SysReg<"hedelegh", 0x612, RV32Only=true>;
def : SysReg<"hidelegh", 0x613, RV32Only=true>;
def : SysReg<"hvienh", 0x618, RV32Only=true>;
def : SysReg<"hviprio1", 0x646>;
def : SysReg<"hviprio2", 0x647>;
def : SysReg<"hviprio1h", 0x656, RV32Only=true>;
def : SysReg<"hviprio2h", 0x657, RV32Only=true>;

//===----------------------------------------------------------------------===//
// Hypervisor Trap Handling
//===----------------------------------------------------------------------===//

def : SysReg<"htval", 0x643>;
def : SysReg<"hip", 0x644>;
def : SysReg<"hvip", 0x645>;
def : SysReg<"htinst", 0x64A>;
def : SysReg<"hviph", 0x655, RV32Only=true>;
def : SysReg<"hgeip", 0xE12>;

//===----------------------------------------------------------------------===//
// Hypervisor Configuration
//===----------------------------------------------------------------------===//

def : SysReg<"henvcfg", 0x60A>;
def : SysReg<"henvcfgh", 0x61A, RV32Only=true>;

//===----------------------------------------------------------------------===//
// Hypervisor Protection and Translation
//===----------------------------------------------------------------------===//

def : SysReg<"hgatp", 0x680>;

//===----------------------------------------------------------------------===//
// Debug/Trace Registers
//===----------------------------------------------------------------------===//

def : SysReg<"hcontext", 0x6A8>;

//===----------------------------------------------------------------------===//
// Hypervisor Counter/Timer Virtualization Registers
//===----------------------------------------------------------------------===//

def : SysReg<"htimedelta", 0x605>;
def : SysReg<"htimedeltah", 0x615, RV32Only=true>;

//===----------------------------------------------------------------------===//
// Hypervisor State Enable Registers
//===----------------------------------------------------------------------===//

foreach i = 0...3 in {
  def : SysReg<"hstateen"#i, !add(0x60C, i)>;
  def : SysReg<"hstateen"#i#"h", !add(0x61C, i), RV32Only=true>;
}

//===----------------------------------------------------------------------===//
// Virtual Supervisor Registers
//===----------------------------------------------------------------------===//

def : SysReg<"vsstatus", 0x200>;
def : SysReg<"vsie", 0x204>;
def : SysReg<"vstvec", 0x205>;
def : SysReg<"vsieh", 0x214, RV32Only=true>;
def : SysReg<"vsscratch", 0x240>;
def : SysReg<"vsepc", 0x241>;
def : SysReg<"vscause", 0x242>;
def : SysReg<"vstval", 0x243>;
def : SysReg<"vsip", 0x244>;
def : SysReg<"vsiph", 0x254, RV32Only=true>;
def : SysReg<"vstopei", 0x25C>;
def : SysReg<"vsatp", 0x280>;
def : SysReg<"vstopi", 0xEB0>;

//===----------------------------------------------------------------------===//
// Virtual Supervisor Indirect
//===----------------------------------------------------------------------===//

def : SysReg<"vsiselect", 0x250>;
def : SysReg<"vsireg", 0x251>;
foreach i = 2...3 in {
  def : SysReg<"vsireg"#i, !add(0x250, i)>;
}
foreach i = 4...6 in {
  def : SysReg<"vsireg"#i, !add(0x251, i)>;
}

//===----------------------------------------------------------------------===//
// Virtual Supervisor Timer Compare
//===----------------------------------------------------------------------===//

def : SysReg<"vstimecmp", 0x24D>;
def : SysReg<"vstimecmph", 0x25D, RV32Only=true>;

//===----------------------------------------------------------------------===//
// Virtual Supervisor Control Transfer Recrods Configuration
//===----------------------------------------------------------------------===//

def : SysReg<"vsctrctl", 0x24e>;

//===----------------------------------------------------------------------===//
// Machine Information Registers
//===----------------------------------------------------------------------===//

def : SysReg<"mvendorid", 0xF11>;
def : SysReg<"marchid", 0xF12>;
def : SysReg<"mimpid", 0xF13>;
def : SysReg<"mhartid", 0xF14>;
def : SysReg<"mconfigptr", 0xF15>;

//===----------------------------------------------------------------------===//
// Machine Trap Setup
//===----------------------------------------------------------------------===//

def : SysReg<"mstatus", 0x300>;
def : SysReg<"misa", 0x301>;
def : SysReg<"medeleg", 0x302>;
def : SysReg<"mideleg", 0x303>;
def : SysReg<"mie", 0x304>;
def : SysReg<"mtvec", 0x305>;
def : SysReg<"mcounteren", 0x306>;
def : SysReg<"mijt", 0x307>;
def : SysReg<"mvien", 0x308>;
def : SysReg<"mvip", 0x309>;
def : SysReg<"mstatush", 0x310, RV32Only=true>;
def : SysReg<"medelegh", 0x312, RV32Only=true>;
def : SysReg<"midelegh", 0x313, RV32Only=true>;
def : SysReg<"mieh", 0x314, RV32Only=true>;
def : SysReg<"mvienh", 0x318, RV32Only=true>;
def : SysReg<"mviph", 0x319, RV32Only=true>;

//===----------------------------------------------------------------------===//
// Machine Trap Handling
//===----------------------------------------------------------------------===//

def : SysReg<"mscratch", 0x340>;
def : SysReg<"mepc", 0x341>;
def : SysReg<"mcause", 0x342>;
def : SysReg<"mtval", 0x343>;
def : DeprecatedSysRegName<"mbadaddr", 0x343>;
def : SysReg<"mip", 0x344>;
def : SysReg<"mistatus", 0x346>;
def : SysReg<"mithreshold", 0x347>;
def : SysReg<"mtopsi", 0x348>;
def : SysReg<"mspcs", 0x349>;
def : SysReg<"mtinst", 0x34A>;
def : SysReg<"mtval2", 0x34B>;
def : SysReg<"miph", 0x354, RV32Only=true>;
def : SysReg<"mtopei", 0x35C>;
def : SysReg<"mtopi", 0xFB0>;

//===----------------------------------------------------------------------===//
// Machine Indirect
//===----------------------------------------------------------------------===//

// Machine-level CSRs
def : SysReg<"miselect", 0x350>;
def : SysReg<"mireg", 0x351>;
foreach i = 2...3 in {
  def : SysReg<"mireg"#i, !add(0x350, i)>;
}
foreach i = 4...6 in {
  def : SysReg<"mireg"#i, !add(0x351, i)>;
}

//===----------------------------------------------------------------------===//
// Machine Configuration
//===----------------------------------------------------------------------===//

def : SysReg<"menvcfg", 0x30A>;
def : SysReg<"menvcfgh", 0x31A, RV32Only=true>;
def : SysReg<"mseccfg", 0x747>;
def : SysReg<"mseccfgh", 0x757, RV32Only=true>;

//===----------------------------------------------------------------------===//
// Machine Memory Protection
//===----------------------------------------------------------------------===//

def : SysReg<"mpmpdeleg", 0x316>;

// pmpcfg0-pmpcfg15 at 0x3A0-0x3AF. Odd-numbered registers are RV32-only.
foreach i = 0...15 in {
  def : SysReg<"pmpcfg"#i, !add(0x3A0, i), RV32Only=!and(i, 1)>;
}

// pmpaddr0-pmpaddr63 at 0x3B0-0x3EF.
foreach i = 0...63 in
  def : SysReg<"pmpaddr"#i, !add(0x3B0, i)>;

//===----------------------------------------------------------------------===//
// Machine Worlds Registers
//===----------------------------------------------------------------------===//

def : SysReg<"mlwid", 0x390>;
def : SysReg<"mwiddeleg", 0x748>;
def : SysReg<"mwid", 0x749>;
def : SysReg<"mlwidlist", 0x74A>;

//===----------------------------------------------------------------------===//
// Machine State Enable Registers
//===----------------------------------------------------------------------===//

foreach i = 0...3 in {
  def : SysReg<"mstateen"#i, !add(0x30C, i)>;
  def : SysReg<"mstateen"#i#"h", !add(0x31C, i), RV32Only=true>;
}

//===-----------------------------------------------
// Machine Non-Maskable Interrupt Handling
//===-----------------------------------------------

def : SysReg<"mnscratch", 0x740>;
def : SysReg<"mnepc", 0x741>;
def : SysReg<"mncause", 0x742>;
def : SysReg<"mnstatus", 0x744>;

//===----------------------------------------------------------------------===//
// Machine Counter/Timers
//===----------------------------------------------------------------------===//

def : SysReg<"mcycle", 0xB00>;
def : SysReg<"minstret", 0xB02>;

// mhpmcounter3-mhpmcounter31 at 0xB03-0xB1F.
foreach i = 3...31 in
  def : SysReg<"mhpmcounter"#i, !add(0xB03, !sub(i, 3))>;

def: SysReg<"mcycleh", 0xB80, RV32Only=true>;
def: SysReg<"minstreth", 0xB82, RV32Only=true>;

// mhpmcounter3h-mhpmcounter31h at 0xB83-0xB9F.
foreach i = 3...31 in
  def : SysReg<"mhpmcounter"#i#"h", !add(0xB83, !sub(i, 3)), RV32Only=true>;

//===----------------------------------------------------------------------===//
// Machine Counter Setup
//===----------------------------------------------------------------------===//

def : SysReg<"mcountinhibit", 0x320>;
def : SysReg<"mcyclecfg", 0x321>;
def : SysReg<"minstretcfg", 0x322>;

// mhpmevent3-mhpmevent31 at 0x323-0x33F.
foreach i = 3...31 in
  def : SysReg<"mhpmevent"#i, !add(0x323, !sub(i, 3))>;

def : SysReg<"mcyclecfgh", 0x721, RV32Only=true>;
def : SysReg<"minstretcfgh", 0x722, RV32Only=true>;

// mhpmevent3h-mhpmevent31h at 0x723-0x73F
foreach i = 3...31 in
  def : SysReg<"mhpmevent"#i#"h", !add(0x723, !sub(i, 3)), RV32Only=true>;

//===----------------------------------------------------------------------===//
// Machine Control Transfer Records Configuration
//===----------------------------------------------------------------------===//

def : SysReg<"mctrctl", 0x34e>;

//===----------------------------------------------------------------------===//
// Debug/Trace Registers (shared with Debug Mode)
//===----------------------------------------------------------------------===//

def : SysReg<"tselect", 0x7A0>;
def : SysReg<"tdata1", 0x7A1>;
def : AltSysRegName<"mcontrol", 0x7A1>;
def : AltSysRegName<"mcontrol6", 0x7A1>;
def : AltSysRegName<"icount", 0x7A1>;
def : AltSysRegName<"itrigger", 0x7A1>;
def : AltSysRegName<"etrigger", 0x7A1>;
def : AltSysRegName<"tmexttrigger", 0x7A1>;
def : SysReg<"tdata2", 0x7A2>;
def : SysReg<"tdata3", 0x7A3>;
def : AltSysRegName<"textra32", 0x7A3>;
def : AltSysRegName<"textra64", 0x7A3>;
def : SysReg<"tinfo", 0x7A4>;
def : SysReg<"tcontrol", 0x7A5>;
def : SysReg<"mcontext", 0x7A8>;
def : SysReg<"mscontext", 0x7AA>;

//===----------------------------------------------------------------------===//
// Debug Mode Registers
//===----------------------------------------------------------------------===//

def : SysReg<"dcsr", 0x7B0>;
def : SysReg<"dpc", 0x7B1>;

// "dscratch" is an alternative name for "dscratch0" which appeared in earlier
// drafts of the RISC-V debug spec
def : SysReg<"dscratch0", 0x7B2>;
def : AltSysRegName<"dscratch", 0x7B2>;
def : SysReg<"dscratch1", 0x7B3>;

//===-----------------------------------------------
// Vendor CSRs
//===-----------------------------------------------

// XSfmclic
let FeaturesRequired = [{ {RISCV::FeatureVendorXSfmclic} }] in {
def : SysReg<"sf.mtvt", 0x307>;
def : SysReg<"sf.mnxti", 0x345>;
def : SysReg<"sf.mintstatus", 0x346>;
def : SysReg<"sf.mscratchcsw", 0x348>;
def : SysReg<"sf.mscratchcswl", 0x349>;
}

// XSfsclic
let FeaturesRequired = [{ {RISCV::FeatureVendorXSfsclic} }] in {
def : SysReg<"sf.stvt", 0x107>;
def : SysReg<"sf.snxti", 0x145>;
def : SysReg<"sf.sintstatus", 0x146>;
def : SysReg<"sf.sscratchcsw", 0x148>;
def : SysReg<"sf.sscratchcswl", 0x149>;
}

// Xqciint
let FeaturesRequired = [{ {RISCV::FeatureVendorXqciint} }] in {
def : SysReg<"qc.mmcr", 0x7C0, RV32Only=true>;
def : SysReg<"qc.mntvec", 0x7C3, RV32Only=true>;
def : SysReg<"qc.mstktopaddr", 0x7C4, RV32Only=true>;
def : SysReg<"qc.mstkbottomaddr", 0x7C5, RV32Only=true>;
def : SysReg<"qc.mthreadptr", 0x7C8, RV32Only=true>;
def : SysReg<"qc.mcause", 0x7C9, RV32Only=true>;

foreach i = 0 - 7 in {
  def : SysReg<"qc.mclicip" # i, !add(0x7F0, i), RV32Only=true>;
  def : SysReg<"qc.mclicie" # i, !add(0x7F8, i), RV32Only=true>;
}

foreach i = 0 - 31 in {
  def : SysReg<"qc.mclicilvl" # !if(!lt(i, 10), "0", "") # i,
               !add(0xBC0, i), RV32Only=true>;
}

foreach i = 0 - 3 in {
  def : SysReg<"qc.mwpstartaddr" # i, !add(0x7D0, i), RV32Only=true>;
  def : SysReg<"qc.mwpendaddr" # i,   !add(0x7D4, i), RV32Only=true>;
}
} // FeatureVendorXqciint

// Xqccmi
let FeaturesRequired = [{ {RISCV::FeatureVendorXqccmi} }] in {
def : SysReg<"qc.itba", 0x800, RV32Only=true>;
def : SysReg<"qc.itdec", 0x801, RV32Only=true>;
}

// XAIFET
let FeaturesRequired = [{ {RISCV::FeatureVendorXAIFET} }] in {
  def : SysReg<"aif.cache_invalidate", 0x7d0>;
  def : SysReg<"aif.dcache_debug", 0xfc0>;
  def : SysReg<"aif.evict_sw", 0x7f9>;
  def : SysReg<"aif.evict_va", 0x89f>;
  def : SysReg<"aif.excl_mode", 0x7d3>;
  def : SysReg<"aif.fcc", 0x821>;
  def : SysReg<"aif.fccnb", 0xcc0>;
  def : SysReg<"aif.flb", 0x820>;
  def : SysReg<"aif.flush_sw", 0x7fb>;
  def : SysReg<"aif.flush_va", 0x8bf>;
  def : SysReg<"aif.gsc_progress", 0x840>;
  def : SysReg<"aif.hartid", 0xcd0>;
  def : SysReg<"aif.lock_sw", 0x7fd>;
  def : SysReg<"aif.lock_va", 0x8df>;
  def : SysReg<"aif.matp", 0x7c0>;
  def : SysReg<"aif.mbusaddr", 0x7d5>;
  def : SysReg<"aif.mcache_control", 0x7e0>;
  def : SysReg<"aif.menable_shadows", 0x7d2>;
  def : SysReg<"aif.minstmask", 0x7cd>;
  def : SysReg<"aif.minstmatch", 0x7ce>;
  def : SysReg<"aif.portctrl0", 0x9cc>;
  def : SysReg<"aif.portctrl1", 0x9cd>;
  def : SysReg<"aif.portctrl2", 0x9ce>;
  def : SysReg<"aif.portctrl3", 0x9cf>;
  def : SysReg<"aif.porthead0", 0xcc8>;
  def : SysReg<"aif.porthead1", 0xcc9>;
  def : SysReg<"aif.porthead2", 0xcca>;
  def : SysReg<"aif.porthead3", 0xccb>;
  def : SysReg<"aif.portheadnb0", 0xccc>;
  def : SysReg<"aif.portheadnb1", 0xccd>;
  def : SysReg<"aif.portheadnb2", 0xcce>;
  def : SysReg<"aif.portheadnb3", 0xccf>;
  def : SysReg<"aif.prefetch_va", 0x81f>;
  def : SysReg<"aif.stall", 0x822>;
  def : SysReg<"aif.tensor_conv_ctrl", 0x803>;
  def : SysReg<"aif.tensor_conv_size", 0x802>;
  def : SysReg<"aif.tensor_coop", 0x804>;
  def : SysReg<"aif.tensor_error", 0x808>;
  def : SysReg<"aif.tensor_fma", 0x801>;
  def : SysReg<"aif.tensor_load", 0x83f>;
  def : SysReg<"aif.tensor_load_l2", 0x85f>;
  def : SysReg<"aif.tensor_mask", 0x805>;
  def : SysReg<"aif.tensor_quant", 0x806>;
  def : SysReg<"aif.tensor_reduce", 0x800>;
  def : SysReg<"aif.tensor_store", 0x87f>;
  def : SysReg<"aif.tensor_wait", 0x830>;
  def : SysReg<"aif.tex_send", 0x807>;
  def : SysReg<"aif.ucache_control", 0x810>;
  def : SysReg<"aif.unlock_sw", 0x7ff>;
  def : SysReg<"aif.unlock_va", 0x8ff>;
  def : SysReg<"aif.validation0", 0x8d0>;
  def : SysReg<"aif.validation1", 0x8d1>;
  def : SysReg<"aif.validation2", 0x8d2>;
  def : SysReg<"aif.validation3", 0x8d3>;
} // FeatureVendorXAIFET
