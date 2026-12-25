// RUN: llvm-tblgen -gen-searchable-tables -DLLVM_ENUMS_GEN -I %p/../../include %s \
// RUN:   | FileCheck %s --check-prefixes=ENUM,TABLE
// RUN: llvm-tblgen -print-records -I %p/../../include %s \
// RUN:   | FileCheck %s --check-prefix=RECORDS

// NVVMEnums.inc is generated from NVVMEnums.td with LLVM_ENUMS_GEN defined.
// Without it (as in IntrinsicsNVVM.td and MLIR) only the records are visible.
include "llvm/IR/NVVMEnums.td"

// Test the shared NVVM records and the C++ enum generated from them.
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

// TABLE-LABEL: #ifdef GET_TMAReductionOpTable_DECL
// TABLE: const TMAReductionOpInfo *lookupTMAReductionOp(uint64_t Value);
// TABLE: const TMAReductionOpInfo *lookupTMAReductionOpByAsmName(StringRef AsmName);
// TABLE-LABEL: #ifdef GET_TMAReductionOpTable_IMPL
// TABLE: constexpr TMAReductionOpInfo TMAReductionOpTable[] = {
// TABLE-NEXT: { 0x0, {{[0-9]+}} /* "add" */ },
// TABLE-NEXT: { 0x1, {{[0-9]+}} /* "min" */ },
// TABLE-NEXT: { 0x2, {{[0-9]+}} /* "max" */ },
// TABLE-NEXT: { 0x3, {{[0-9]+}} /* "inc" */ },
// TABLE-NEXT: { 0x4, {{[0-9]+}} /* "dec" */ },
// TABLE-NEXT: { 0x5, {{[0-9]+}} /* "and" */ },
// TABLE-NEXT: { 0x6, {{[0-9]+}} /* "or" */ },
// TABLE-NEXT: { 0x7, {{[0-9]+}} /* "xor" */ },
// TABLE: StringRef getTMAReductionOpInfoStr(StringTable::Offset Offset)
// TABLE: const TMAReductionOpInfo *lookupTMAReductionOp(uint64_t Value) {
// TABLE-NEXT: if ((uint64_t)Value != std::clamp<uint64_t>(Value, 0x0, 0x7))
// TABLE-NEXT: return nullptr;
// TABLE: return &Table[Idx];
// TABLE: const TMAReductionOpInfo *lookupTMAReductionOpByAsmName(StringRef AsmName) {
// TABLE: static const struct IndexType Index[] = {
// TABLE-NEXT: { {{[0-9]+}} /* "ADD" */, 0 },
// TABLE-NEXT: { {{[0-9]+}} /* "AND" */, 5 },
// TABLE-NEXT: { {{[0-9]+}} /* "DEC" */, 4 },
// TABLE-NEXT: { {{[0-9]+}} /* "INC" */, 3 },
// TABLE-NEXT: { {{[0-9]+}} /* "MAX" */, 2 },
// TABLE-NEXT: { {{[0-9]+}} /* "MIN" */, 1 },
// TABLE-NEXT: { {{[0-9]+}} /* "OR" */, 6 },
// TABLE-NEXT: { {{[0-9]+}} /* "XOR" */, 7 },
// TABLE: KeyType Key = {AsmName.upper()};
// TABLE: return &TMAReductionOpTable[Idx->_index];

// The shared case list is ordered by value, not by record name.
def TMAReductionOpOrder { list<string> Names = !foreach(op, NVVMTMAReductionOps, op.Name); }

// RECORDS-NOT: GenericEnum
// RECORDS-LABEL: def NVVMTMARedOpAdd {
// RECORDS: string Name = "ADD";
// RECORDS-NEXT: bits<64> Value =
// RECORDS-NEXT: string AsmName = "add";

// RECORDS-LABEL: def TMAReductionOpOrder {
// RECORDS-NEXT: list<string> Names = ["ADD", "MIN", "MAX", "INC", "DEC", "AND", "OR", "XOR"];
