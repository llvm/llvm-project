; RUN: llc -mtriple=mipsel -mcpu=mips32r5 -mattr=+msa,+fp64,+nan2008 -global-isel -global-isel-abort=1 -filetype=obj %s -o %t.le
; RUN: llvm-objdump -d --mattr=+msa --no-print-imm-hex %t.le | FileCheck %s
; RUN: llc -mtriple=mips -mcpu=mips32r5 -mattr=+msa,+fp64,+nan2008 -global-isel -global-isel-abort=1 -filetype=obj %s -o %t.be
; RUN: llvm-objdump -d --mattr=+msa --no-print-imm-hex %t.be | FileCheck %s

define void @store_byte_vector(ptr %p, ptr %src) {
; CHECK-LABEL: <store_byte_vector>:
; CHECK: ori $[[OFFSET:[0-9]+]], $zero, 528
; CHECK: addu $[[ADDR:[0-9]+]], $4, $[[OFFSET]]
; CHECK: st.b $w{{[0-9]+}}, 0($[[ADDR]])
  %v = load <16 x i8>, ptr %src, align 16
  %addr = getelementptr i8, ptr %p, i32 528
  store volatile <16 x i8> %v, ptr %addr, align 16
  ret void
}
