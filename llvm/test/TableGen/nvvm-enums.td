// RUN: llvm-min-tblgen -gen-searchable-tables -DLLVM_ENUMS_GEN -I %p/../../include %s \
// RUN:   | FileCheck %s --check-prefix=ENUM
// RUN: llvm-tblgen -print-records -I %p/../../include %s \
// RUN:   | FileCheck %s --check-prefix=RECORDS --implicit-check-not=GenericEnum
// RUN: not llvm-tblgen -DLATE_CASE -I %p/../../include %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=LATE-CASE

// NVVMEnums.inc is generated from NVVMEnums.td with LLVM_ENUMS_GEN defined.
// Without it (as in IntrinsicsNVVM.td and MLIR) only the records are visible.
include "llvm/IR/NVVMEnums.td"

// Test the shared NVVM records and the C++ enum generated from them. The
// spellings are also tested by NVVMIntrinsicUtilsTest.
// ENUM-LABEL: #ifdef GET_TMAReductionOp_DECL
// ENUM-NEXT: enum class TMAReductionOp : uint8_t {
// ENUM-NEXT:   ADD = 0,
// ENUM-NEXT:   AND = 5,
// ENUM-NEXT:   DEC = 4,
// ENUM-NEXT:   INC = 3,
// ENUM-NEXT:   MAX = 2,
// ENUM-NEXT:   MIN = 1,
// ENUM-NEXT:   OR = 6,
// ENUM-NEXT:   XOR = 7,
// ENUM-NEXT: };

// ENUM-LABEL: #ifdef GET_TMAReductionOpTable_DECL
// ENUM: const TMAReductionOpInfo *lookupTMAReductionOp(uint64_t Value);
// ENUM: const TMAReductionOpInfo *lookupTMAReductionOpByAsmName(StringRef AsmName);
// ENUM-LABEL: #ifdef GET_TMAReductionOpTable_IMPL
// ENUM: constexpr TMAReductionOpInfo TMAReductionOpTable[] = {
// ENUM-NEXT: { 0x0, {{[0-9]+}} /* "add" */ },
// ENUM-NEXT: { 0x1, {{[0-9]+}} /* "min" */ },
// ENUM-NEXT: { 0x2, {{[0-9]+}} /* "max" */ },
// ENUM-NEXT: { 0x3, {{[0-9]+}} /* "inc" */ },
// ENUM-NEXT: { 0x4, {{[0-9]+}} /* "dec" */ },
// ENUM-NEXT: { 0x5, {{[0-9]+}} /* "and" */ },
// ENUM-NEXT: { 0x6, {{[0-9]+}} /* "or" */ },
// ENUM-NEXT: { 0x7, {{[0-9]+}} /* "xor" */ },
// ENUM: StringRef getTMAReductionOpInfoStr(StringTable::Offset Offset)
// ENUM: const TMAReductionOpInfo *lookupTMAReductionOp(uint64_t Value) {
// ENUM-NEXT: if ((uint64_t)Value != std::clamp<uint64_t>(Value, 0x0, 0x7))
// ENUM-NEXT: return nullptr;
// ENUM: return &Table[Idx];
// ENUM: const TMAReductionOpInfo *lookupTMAReductionOpByAsmName(StringRef AsmName) {
// ENUM: KeyType Key = {AsmName.upper()};

// RECORDS-LABEL: def NVVMTMARedOpAdd {
// RECORDS: string Name = "ADD";
// RECORDS-NEXT: bits<64> Value =
// RECORDS-NEXT: string AsmName = "add";

// The shared enum is available without LLVM_ENUMS_GEN, in encoding order.
// RECORDS-LABEL: def TMAReductionOp {
// RECORDS-NEXT: string Summary = "Element-wise reduction operation";
// RECORDS:      list<LLVMEnumCase> Cases = [NVVMTMARedOpAdd, NVVMTMARedOpMin,
// RECORDS-SAME: NVVMTMARedOpMax, NVVMTMARedOpInc, NVVMTMARedOpDec,
// RECORDS-SAME: NVVMTMARedOpAnd, NVVMTMARedOpOr, NVVMTMARedOpXor];

// A case defined after the enum would be missing in TMAReductionOp.Cases.
#ifdef LATE_CASE
def NVVMTMARedOpLate : NVVMTMARedOpCase<"LATE", 8, "Too late.">;
#endif
// LATE-CASE: error: assertion failed: TMA reduction cases must be defined before TMAReductionOp
