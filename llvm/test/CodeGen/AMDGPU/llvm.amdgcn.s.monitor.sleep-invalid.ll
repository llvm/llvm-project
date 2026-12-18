; RUN: not llc -mtriple=amdgpu12.50 -filetype=null %s 2>&1 | FileCheck %s
; RUN: not llc -mtriple=amdgpu12.51 -filetype=null %s 2>&1 | FileCheck %s
; RUN: not llc -mtriple=amdgpu13 -filetype=null %s 2>&1 | FileCheck %s

; CHECK-DAG: error: {{.*}}in function invalid_duration void (): s_monitor_sleep duration must be in range [0, 127]
define void @invalid_duration() {
  call void @llvm.amdgcn.s.monitor.sleep(i16 128)
  ret void
}

; The sleep-forever fallback must not hide reserved duration bits.
; CHECK-DAG: error: {{.*}}in function invalid_forever void (): s_monitor_sleep duration must be in range [0, 127]
define void @invalid_forever() {
  call void @llvm.amdgcn.s.monitor.sleep(i16 32896)
  ret void
}
