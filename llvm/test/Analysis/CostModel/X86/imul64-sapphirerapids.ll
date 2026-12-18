; RUN: opt -passes='print<cost-model>' -mtriple=x86_64 -mcpu=sapphirerapids -cost-kind=latency -disable-output %s 2>&1 | FileCheck %s --check-prefixes=LATENCY,TUNE
; RUN: opt -passes='print<cost-model>' -mtriple=x86_64 -mcpu=emeraldrapids -cost-kind=latency -disable-output %s 2>&1 | FileCheck %s --check-prefixes=LATENCY,TUNE
; RUN: opt -passes='print<cost-model>' -mtriple=x86_64 -mcpu=graniterapids -cost-kind=latency -disable-output %s 2>&1 | FileCheck %s --check-prefixes=LATENCY,TUNE
; RUN: opt -passes='print<cost-model>' -mtriple=x86_64 -mcpu=skylake-avx512 -cost-kind=latency -disable-output %s 2>&1 | FileCheck %s --check-prefixes=GENERIC,TUNE
; RUN: opt -passes='print<cost-model>' -mtriple=x86_64 -mcpu=diamondrapids -cost-kind=latency -disable-output %s 2>&1 | FileCheck %s --check-prefixes=GENERIC,TUNE
; RUN: opt -passes='print<cost-model>' -mtriple=i686 -mcpu=sapphirerapids -cost-kind=latency -disable-output %s 2>&1 | FileCheck %s --check-prefix=I686
; RUN: opt -passes='print<cost-model>' -mtriple=x86_64 -mcpu=sapphirerapids -cost-kind=throughput -disable-output %s 2>&1 | FileCheck %s --check-prefix=THROUGHPUT
; RUN: opt -passes='print<cost-model>' -mtriple=x86_64 -mcpu=sapphirerapids -cost-kind=code-size -disable-output %s 2>&1 | FileCheck %s --check-prefix=CODESIZE
; RUN: opt -passes='print<cost-model>' -mtriple=x86_64 -mcpu=sapphirerapids -cost-kind=size-latency -disable-output %s 2>&1 | FileCheck %s --check-prefix=SIZE-LATENCY

define i64 @mul_i64(i64 %a, i64 %b) {
; LATENCY-LABEL: 'mul_i64'
; LATENCY: Found an estimated cost of 3 for instruction: %mul = mul i64
; GENERIC-LABEL: 'mul_i64'
; GENERIC: Found an estimated cost of 6 for instruction: %mul = mul i64
; I686-LABEL: 'mul_i64'
; I686: Found an estimated cost of 8 for instruction: %mul = mul i64
; THROUGHPUT-LABEL: 'mul_i64'
; THROUGHPUT: Found an estimated cost of 1 for instruction: %mul = mul i64
; CODESIZE-LABEL: 'mul_i64'
; CODESIZE: Found an estimated cost of 1 for instruction: %mul = mul i64
; SIZE-LATENCY-LABEL: 'mul_i64'
; SIZE-LATENCY: Found an estimated cost of 2 for instruction: %mul = mul i64
  %mul = mul i64 %a, %b
  ret i64 %mul
}

define i64 @mul_i64_immediate(i64 %a) {
; LATENCY-LABEL: 'mul_i64_immediate'
; LATENCY: Found an estimated cost of 3 for instruction: %mul = mul i64 %a, 77
; GENERIC-LABEL: 'mul_i64_immediate'
; GENERIC: Found an estimated cost of 6 for instruction: %mul = mul i64 %a, 77
  %mul = mul i64 %a, 77
  ret i64 %mul
}

define i32 @mul_i32(i32 %a, i32 %b) {
; LATENCY-LABEL: 'mul_i32'
; LATENCY: Found an estimated cost of 4 for instruction: %mul = mul i32
  %mul = mul i32 %a, %b
  ret i32 %mul
}

define <2 x i64> @mul_v2i64(<2 x i64> %a, <2 x i64> %b) {
; LATENCY-LABEL: 'mul_v2i64'
; LATENCY: Found an estimated cost of 15 for instruction: %mul = mul <2 x i64>
  %mul = mul <2 x i64> %a, %b
  ret <2 x i64> %mul
}

define i128 @mul_i128(i128 %a, i128 %b) {
; LATENCY-LABEL: 'mul_i128'
; LATENCY: Found an estimated cost of 12 for instruction: %mul = mul i128
  %mul = mul i128 %a, %b
  ret i128 %mul
}

define i64 @tune_spr(i64 %a, i64 %b) "target-cpu"="skylake-avx512" "tune-cpu"="sapphirerapids" {
; TUNE-LABEL: 'tune_spr'
; TUNE: Found an estimated cost of 3 for instruction: %mul = mul i64
  %mul = mul i64 %a, %b
  ret i64 %mul
}

define i64 @tune_generic(i64 %a, i64 %b) "target-cpu"="sapphirerapids" "tune-cpu"="generic" {
; TUNE-LABEL: 'tune_generic'
; TUNE: Found an estimated cost of 6 for instruction: %mul = mul i64
  %mul = mul i64 %a, %b
  ret i64 %mul
}
