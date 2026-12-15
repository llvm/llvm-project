; RUN: opt -passes='print<cost-model>' -mtriple=x86_64 -mcpu=sapphirerapids -cost-kind=latency -disable-output %s 2>&1 | FileCheck %s --check-prefix=LATENCY
; RUN: opt -passes='print<cost-model>' -mtriple=x86_64 -mcpu=graniterapids -cost-kind=latency -disable-output %s 2>&1 | FileCheck %s --check-prefix=LATENCY
; RUN: opt -passes='print<cost-model>' -mtriple=x86_64 -mcpu=sapphirerapids -cost-kind=throughput -disable-output %s 2>&1 | FileCheck %s --check-prefix=THROUGHPUT

define i64 @mul_i64(i64 %a, i64 %b) {
; LATENCY: Found an estimated cost of 3 for instruction: %mul = mul i64
; THROUGHPUT: Found an estimated cost of 1 for instruction: %mul = mul i64
  %mul = mul i64 %a, %b
  ret i64 %mul
}
