; RUN: opt -passes=hotcoldsplit -hotcoldsplit-threshold=0 -S < %s | FileCheck %s

declare void @sink() cold
declare void @use(i64)
declare i64 @llvm.read_register.i64(metadata)
declare void @llvm.write_register.i64(metadata, i64)

; CHECK-LABEL: define void @read_reg(
; CHECK-NOT: call {{.*}}@read_reg.cold.1
define void @read_reg(i1 %cond) {
entry:
  br i1 %cond, label %cold, label %hot

cold:
  call void @sink()
  %sp = call i64 @llvm.read_register.i64(metadata !0)
  call void @use(i64 %sp)
  ret void

hot:
  ret void
}

; CHECK-LABEL: define void @write_reg(
; CHECK-NOT: call {{.*}}@write_reg.cold.1
define void @write_reg(i1 %cond, i64 %val) {
entry:
  br i1 %cond, label %cold, label %hot

cold:
  call void @sink()
  call void @llvm.write_register.i64(metadata !0, i64 %val)
  ret void

hot:
  ret void
}

!0 = !{!"rsp"}
