/// Test i32 passing and returning on LoongArch64
/// LoongArch64 LP64D ABI requires unsigned 32 bit integers to be sign extended.

// RUN: fir-opt --target-rewrite="target=loongarch64-unknown-linux-gnu" %s | FileCheck %s --check-prefix=LOONGARCH64
// RUN: tco -target="loongarch64-unknown-linux-gnu" %s | FileCheck %s --check-prefix=LOONGARCH64_LLVM

module attributes {fir.defaultkind = "a1c4d8i4l4r4", fir.kindmap = "", dlti.dl_spec = #dlti.dl_spec<i128 = dense<128> : vector<2xi64>, i64 = dense<64> : vector<2xi64>, !llvm.ptr = dense<64> : vector<4xi64>, !llvm.struct<()> = dense<[8, 64]> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, "dlti.stack_alignment" = 128 : i64, "dlti.legal_int_widths" = array<i32: 32, 64>, "dlti.mangling_mode" = "e", "dlti.endianness" = "little">, llvm.target_triple = "loongarch64-unknown-linux-gnu"} {

// LOONGARCH64: func.func private @cfunc32(i32 {llvm.signext}) -> (i32 {llvm.signext}) attributes {fir.bindc_name = "cfunc32"}

// LOONGARCH64_LLVM: declare signext i32 @cfunc32(i32 signext)
func.func private @cfunc32(i32) -> i32 attributes {fir.bindc_name = "cfunc32"}

// LOONGARCH64-LABEL: func.func @foo(
// LOONGARCH64-SAME: %[[VAL_0:.*]]: i32 {llvm.signext}) -> (i32 {llvm.signext}) attributes {fir.bindc_name = "foo"} {
// LOONGARCH64: %[[VAL_1:.*]] = fir.call @cfunc32(%[[VAL_0]]) fastmath<contract> : (i32) -> i32
// LOONGARCH64: return %[[VAL_1]] : i32
// LOONGARCH64: }

// LOONGARCH64_LLVM-LABEL: define signext i32 @foo(
// LOONGARCH64_LLVM: i32 signext %[[VAL_0:.*]]) {
// LOONGARCH64_LLVM: %[[VAL_1:.*]] = call i32 @cfunc32(i32 %[[VAL_0]])
// LOONGARCH64_LLVM: ret i32 %[[VAL_1]]
// LOONGARCH64_LLVM: }
func.func @foo(%0: i32) -> i32 attributes {fir.bindc_name = "foo"} {
  %1 = fir.call @cfunc32(%0) fastmath<contract> : (i32) -> i32
  return %1 : i32
}
}
