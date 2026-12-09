; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -global-isel=0 -verify-machineinstrs %s -o - | FileCheck %s
; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -global-isel=1 -verify-machineinstrs %s -o - | FileCheck %s

; Revisit the release on the backedge, before either wave reads its peer's tile.
; CHECK-LABEL: crosswave:
; CHECK: [[HEADER:\.LBB[0-9]+_[0-9]+]]:
; CHECK: s_waitcnt vmcnt(0)
; CHECK-NEXT: s_barrier
; CHECK: ds_read
; CHECK: buffer_load_dword {{.*}} lds
; CHECK: s_cbranch_scc1 [[HEADER]]
@b = internal addrspace(3) global [128 x i32] poison, align 16
@tile = internal addrspace(3) global [128 x i32] poison, align 16
define amdgpu_kernel void @crosswave(<4 x i32> %buf, ptr addrspace(1) %out, i32 %n) #0 {
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %off = shl i32 %id, 2
  %peer = xor i32 %id, 64
  %base = call i32 @llvm.amdgcn.readfirstlane.i32(i32 %id)
  %dst = getelementptr i32, ptr addrspace(3) @tile, i32 %base
  %own = getelementptr i32, ptr addrspace(3) @tile, i32 %id
  %p = getelementptr i32, ptr addrspace(3) @tile, i32 %peer
  %b = getelementptr i32, ptr addrspace(3) @b, i32 %id
  %bp = getelementptr i32, ptr addrspace(3) @b, i32 %peer
  store i32 0, ptr addrspace(3) %b
  store i32 0, ptr addrspace(3) %own
  br label %loop
loop:
  %i = phi i32 [0,%entry], [%j,%loop]
  %s = phi i32 [0,%entry], [%r,%loop]
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  %a = load i32, ptr addrspace(3) %p
  %bv = load i32, ptr addrspace(3) %bp
  %v = add i32 %a, %bv
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  %r = add i32 %s, %v
  %soff = shl i32 %i, 9
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %buf, ptr addrspace(3) %dst, i32 4, i32 %off, i32 %soff, i32 0, i32 0)
  store i32 %r, ptr addrspace(3) %b
  %j = add i32 %i, 1
  %go = icmp ult i32 %j, %n
  br i1 %go, label %loop, label %done, !llvm.loop !0
done:
  %q = getelementptr i32, ptr addrspace(1) %out, i32 %id
  store i32 %r, ptr addrspace(1) %q
  ret void
}
attributes #0 = { "amdgpu-flat-work-group-size"="128,128" }
!0 = distinct !{!0, !1}
!1 = !{!"llvm.loop.unroll.disable"}

; The inlined helper's scopes apply to a single loop iteration.
; CHECK-LABEL: pingpong:
; CHECK: [[LOOP:\.LBB[0-9]+_[0-9]+]]:
; CHECK: s_waitcnt vmcnt(0)
; CHECK: ds_read_b32
; CHECK: buffer_load_dword {{.*}} lds
; CHECK: s_cbranch_scc1 [[LOOP]]
define amdgpu_kernel void @pingpong(<4 x i32> %rsrc, i32 %n, ptr addrspace(3) %base, ptr addrspace(1) %out) #1 {
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %p0 = getelementptr i32, ptr addrspace(3) %base, i32 %id
  store i32 %id, ptr addrspace(3) %p0
  br label %loop
loop:
  %idx = phi i32 [0, %entry], [%next, %loop]
  %iter = phi i32 [%n, %entry], [%dec, %loop]
  %p = getelementptr i32, ptr addrspace(3) %p0, i32 %idx
  %next = xor i32 %idx, 64
  %q = getelementptr i32, ptr addrspace(3) %base, i32 %next
  call void @llvm.experimental.noalias.scope.decl(metadata !4)
  call void @llvm.experimental.noalias.scope.decl(metadata !7)
  %v = load i32, ptr addrspace(3) %p, !alias.scope !4
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %rsrc, ptr addrspace(3) %q, i32 4, i32 %v, i32 0, i32 0, i32 0), !alias.scope !7
  %dec = add i32 %iter, -1
  %go = icmp ne i32 %dec, 0
  br i1 %go, label %loop, label %done
done:
  %dst = getelementptr i32, ptr addrspace(1) %out, i32 %id
  store i32 %v, ptr addrspace(1) %dst
  ret void
}
!2 = distinct !{!2, i1 true}
!3 = distinct !{!3, !2}
!4 = !{!3}
!5 = distinct !{!5, i1 true}
!6 = distinct !{!6, !2}
!7 = !{!6}
attributes #1 = { "amdgpu-flat-work-group-size"="64,64" }

; Tail merging combines a scoped and an unknown destination.
; CHECK-LABEL: mixed:
; CHECK: buffer_load_dword {{.*}} lds
; CHECK: buffer_load_dword
; CHECK: s_waitcnt vmcnt(1)
; CHECK-NEXT: ds_read_b32
@D = internal addrspace(3) global [64 x i32] poison, align 16
@C = internal addrspace(3) global [64 x i32] poison, align 16
@A = internal addrspace(3) global [64 x i32] poison, align 16
@B = internal addrspace(3) global [64 x i32] poison, align 16
define amdgpu_kernel void @mixed(<4 x i32> %rsrc, ptr addrspace(1) %out, i1 %c, i1 %which) #2 {
entry:
  %alt = select i1 %which, ptr addrspace(3) @A, ptr addrspace(3) @D
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %off = shl i32 %id, 2
  %pa = getelementptr i32, ptr addrspace(3) @A, i32 %id
  %pb = getelementptr i32, ptr addrspace(3) @B, i32 %id
  %dp = getelementptr i32, ptr addrspace(1) %out, i32 %id
  %pc = getelementptr i32, ptr addrspace(3) @C, i32 %id
  br i1 %c, label %left, label %right
left:
  store i32 17, ptr addrspace(3) %pa
  store i32 7, ptr addrspace(3) %pb
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %rsrc, ptr addrspace(3) %alt, i32 4, i32 %off, i32 0, i32 0, i32 0)
  br label %done
right:
  store i32 8, ptr addrspace(3) %pa
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %rsrc, ptr addrspace(3) @B, i32 4, i32 %off, i32 0, i32 0, i32 0)
  br label %done
done:
  %z = call i32 @llvm.amdgcn.raw.buffer.load.i32(<4 x i32> %rsrc, i32 %off, i32 8192, i32 0)
  call void @llvm.amdgcn.wave.barrier()
  %a = load i32, ptr addrspace(3) %pa
  %v = add i32 %a, %z
  store i32 %v, ptr addrspace(1) %dp
  ret void
}
attributes #2 = { "amdgpu-flat-work-group-size"="64,64" }
