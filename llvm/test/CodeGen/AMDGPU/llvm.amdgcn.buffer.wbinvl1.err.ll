; RUN: not llc -mtriple=amdgpu6.00 -filetype=null < %s 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefixes=NOVOL
; RUN: not llc -mtriple=amdgpu7.00 -filetype=null < %s 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefixes=NOSC
; RUN: not llc -mtriple=amdgpu9.0a -filetype=null < %s 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefixes=NOSC
; RUN: not llc -mtriple=amdgpu9.42 -filetype=null < %s 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefixes=NOWBINVL1,NOSC,NOVOL
; RUN: not llc -mtriple=amdgpu9.50 -filetype=null < %s 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefixes=NOWBINVL1,NOSC,NOVOL
; RUN: not llc -mtriple=amdgpu10.10 -filetype=null < %s 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefixes=NOWBINVL1,NOSC,NOVOL
; RUN: not llc -mtriple=amdgpu11.00 -filetype=null < %s 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefixes=NOWBINVL1,NOSC,NOVOL
; RUN: not llc -mtriple=amdgpu12.00 -filetype=null < %s 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefixes=NOWBINVL1,NOSC,NOVOL

; NOWBINVL1: error: {{.*}}in function @wbinvl1 {{.*}}: llvm.amdgcn.buffer.wbinvl1 requires target feature 'buffer-wbinvl1-insts'
define void @wbinvl1() {
  call void @llvm.amdgcn.buffer.wbinvl1()
  ret void
}

; NOSC: error: {{.*}}in function @wbinvl1_sc {{.*}}: llvm.amdgcn.buffer.wbinvl1.sc requires target feature 'buffer-wbinvl1-insts,-ci-insts'
define void @wbinvl1_sc() {
  call void @llvm.amdgcn.buffer.wbinvl1.sc()
  ret void
}

; NOVOL: error: {{.*}}in function @wbinvl1_vol {{.*}}: llvm.amdgcn.buffer.wbinvl1.vol requires target feature 'buffer-wbinvl1-insts,ci-insts'
define void @wbinvl1_vol() {
  call void @llvm.amdgcn.buffer.wbinvl1.vol()
  ret void
}
