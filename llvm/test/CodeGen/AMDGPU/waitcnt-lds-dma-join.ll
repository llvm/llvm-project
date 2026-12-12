; RUN: llc -mtriple=amdgpu9.42 -verify-machineinstrs %s -o - | FileCheck %s
; RUN: llc -mtriple=amdgpu9.42 -global-isel -verify-machineinstrs %s -o - | FileCheck %s

; The first copy on one incoming edge and the second copy on the other
; both write A. Before reading A, wait for the second copy. The younger
; register load can still be outstanding.
; CHECK-LABEL: copyA:
; CHECK: %pre
; CHECK: s_waitcnt vmcnt(0)
; CHECK: ds_read_b32
; CHECK: %other
; CHECK: s_waitcnt vmcnt(0)
; CHECK: ds_read_b32
; CHECK: %exit
; CHECK: s_waitcnt vmcnt(1)
; CHECK-NEXT: ds_read_b32
@A = internal addrspace(3) global [64 x i32] poison, align 16
@B = internal addrspace(3) global [64 x i32] poison, align 16

define amdgpu_kernel void @copyA(<4 x i32> %rsrc, i32 %n, ptr addrspace(1) %out) #0 {
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = shl i32 %id, 2
  %noLoop = icmp eq i32 %n, 0
  br i1 %noLoop, label %other, label %pre
other:
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %rsrc, ptr addrspace(3) @B, i32 4, i32 %offset, i32 4096, i32 0, i32 0)
  %addrB = getelementptr i32, ptr addrspace(3) @B, i32 %id
  %valueB = load i32, ptr addrspace(3) %addrB
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %rsrc, ptr addrspace(3) @A, i32 4, i32 %valueB, i32 0, i32 0, i32 0)
  %val = call i32 @llvm.amdgcn.raw.buffer.load.i32(<4 x i32> %rsrc, i32 %offset, i32 8192, i32 0)
  br label %exit
pre:
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %rsrc, ptr addrspace(3) @A, i32 4, i32 %offset, i32 0, i32 0, i32 0)
  %addrI = getelementptr i32, ptr addrspace(3) @A, i32 %id
  %next = load i32, ptr addrspace(3) %addrI
  br label %exit
exit:
  %v = phi i32 [%next, %pre], [%val, %other]
  %addrA = getelementptr i32, ptr addrspace(3) @A, i32 %id
  %valueA = load i32, ptr addrspace(3) %addrA
  %sum = add i32 %valueA, %v
  %dest = getelementptr i32, ptr addrspace(1) %out, i32 %id
  store i32 %sum, ptr addrspace(1) %dest
  ret void
}

; An unscoped DMA may alias even a scoped LDS read.
; CHECK-LABEL: unscoped_then_scoped:
; CHECK: buffer_load_dword {{.*}}lds
; CHECK: s_waitcnt vmcnt(0)
; CHECK: ds_read_b32
define amdgpu_kernel void @unscoped_then_scoped(<4 x i32> %rsrc, ptr addrspace(3) %p, ptr addrspace(1) %out) {
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %off = shl i32 %id, 2
  %addrB = getelementptr i32, ptr addrspace(3) @B, i32 %id
  store i32 %id, ptr addrspace(3) %addrB
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %rsrc, ptr addrspace(3) %p, i32 4, i32 %off, i32 0, i32 0, i32 0)
  %addrA = getelementptr i32, ptr addrspace(3) @A, i32 %id
  %a = load i32, ptr addrspace(3) %addrA
  %dest = getelementptr i32, ptr addrspace(1) %out, i32 %id
  store i32 %a, ptr addrspace(1) %dest
  ret void
}

; Two copies to different offsets have the same alias scope. The first
; copy's byte range cannot be used to rule out a wait for the second.
; CHECK-LABEL: shared_scope:
; CHECK: global_load_lds_dword
; CHECK: global_load_lds_dword
; CHECK: s_waitcnt vmcnt(0)
; CHECK: ds_read_b32
@C = internal addrspace(3) global [128 x i32] poison, align 16
@D = internal addrspace(3) global [128 x i32] poison, align 16

define amdgpu_kernel void @shared_scope(ptr addrspace(1) %in, ptr addrspace(1) %out) #0 {
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = shl i32 %id, 2
  %src = getelementptr i8, ptr addrspace(1) %in, i32 %offset
  %src2 = getelementptr i8, ptr addrspace(1) %src, i32 4096
  call void @llvm.amdgcn.global.load.lds(ptr addrspace(1) %src, ptr addrspace(3) @C, i32 4, i32 0, i32 0)
  call void @llvm.amdgcn.global.load.lds(ptr addrspace(1) %src2, ptr addrspace(3) getelementptr (i32, ptr addrspace(3) @C, i32 64), i32 4, i32 0, i32 0)
  %keep = icmp eq i32 %id, 32
  br i1 %keep, label %read, label %done
read:
  %addrA = getelementptr i32, ptr addrspace(3) @C, i32 96
  %valueA = load i32, ptr addrspace(3) %addrA
  %addrB = getelementptr i32, ptr addrspace(3) @D, i32 %id
  store i32 %valueA, ptr addrspace(3) %addrB
  %dest = getelementptr i32, ptr addrspace(1) %out, i32 %id
  store i32 %valueA, ptr addrspace(1) %dest
  br label %done
done:
  ret void
}

; The loop-carried DMA writes the next iteration's LDS address.
; CHECK-LABEL: cyclic:
; CHECK: s_waitcnt vmcnt(1)
; CHECK-NEXT: ds_read_b32
; CHECK: %loop
; CHECK: s_waitcnt vmcnt(0)
; CHECK: ds_read_b32
; CHECK: buffer_load_dword {{.*}}lds
@E = internal addrspace(3) global [256 x i32] poison, align 16
@F = internal addrspace(3) global [64 x i32] poison, align 16

define amdgpu_kernel void @cyclic(<4 x i32> %rsrc, i32 %n, ptr addrspace(1) %out) #1 {
entry:
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %rsrc, ptr addrspace(3) @E, i32 4, i32 0, i32 0, i32 0, i32 0)
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %rsrc, ptr addrspace(3) @F, i32 4, i32 4, i32 0, i32 0, i32 0)
  %x = load i32, ptr addrspace(3) @E
  br label %loop
loop:
  %idx = phi i32 [0, %entry], [%next, %loop]
  %p = getelementptr i32, ptr addrspace(3) @E, i32 %idx
  %val = load i32, ptr addrspace(3) %p
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %rsrc, ptr addrspace(3) %p, i32 4, i32 %val, i32 0, i32 256, i32 0)
  %next = add i32 %idx, 64
  %go = icmp ne i32 %next, %n
  br i1 %go, label %loop, label %done
done:
  %result = add i32 %val, %x
  store i32 %result, ptr addrspace(1) %out
  ret void
}
attributes #1 = { "amdgpu-flat-work-group-size"="1,1" }

attributes #0 = { "amdgpu-flat-work-group-size"="64,64" }

; Within one iteration p and q are disjoint. Across the backedge the
; store to p must wait for the previous DMA to q.
; CHECK-LABEL: inloop:
; CHECK: %loop
; CHECK: s_waitcnt vmcnt(0)
; CHECK: ds_write_b32
; CHECK: buffer_load_dword {{.*}}lds
define amdgpu_kernel void @inloop(<4 x i32> %rsrc, i32 %n, ptr addrspace(3) %base, ptr addrspace(1) %out) #1 {
entry:
  br label %loop
loop:
  %idx = phi i32 [0, %entry], [%next, %loop]
  %p = getelementptr i32, ptr addrspace(3) %base, i32 %idx
  %next = add i32 %idx, 64
  %q = getelementptr i32, ptr addrspace(3) %base, i32 %next
  call void @llvm.experimental.noalias.scope.decl(metadata !2)
  store i32 %idx, ptr addrspace(3) %p, !noalias !2
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %rsrc, ptr addrspace(3) %q, i32 4, i32 %idx, i32 0, i32 0, i32 0), !alias.scope !2
  %go = icmp ne i32 %next, %n
  br i1 %go, label %loop, label %done
done:
  %old = load i32, ptr addrspace(3) %p
  store i32 %old, ptr addrspace(1) %out
  ret void
}

!0 = distinct !{!0, i1 false}
!1 = distinct !{!1, !0}
!2 = !{!1}

; A noalias tag for the output does not affect the static LDS scopes.
; CHECK-LABEL: independent_output:
; CHECK: buffer_load_dword {{.*}}lds
; CHECK: buffer_load_dword {{.*}}lds
; CHECK: s_waitcnt vmcnt(1)
; CHECK: ds_read_b32
define amdgpu_kernel void @independent_output(<4 x i32> %buf, ptr addrspace(1) %out, i1 %cond) #1 {
entry:
  br i1 %cond, label %work, label %exit
work:
  call void @llvm.experimental.noalias.scope.decl(metadata !5)
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %buf, ptr addrspace(3) @A, i32 4, i32 0, i32 0, i32 0, i32 0), !noalias !5
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %buf, ptr addrspace(3) @B, i32 4, i32 4, i32 0, i32 0, i32 0), !noalias !5
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %x = load i32, ptr addrspace(3) @A, !noalias !5
  store i32 %x, ptr addrspace(1) %out, !alias.scope !5
  br label %exit
exit:
  ret void
}

!3 = distinct !{!3, i1 false}
!4 = distinct !{!4, !3}
!5 = !{!4}

; The second incoming score for A must strengthen the first.
; CHECK-LABEL: opposite:
; CHECK: %exit
; CHECK: s_waitcnt vmcnt(0)
; CHECK-NEXT: ds_read_b32
define amdgpu_kernel void @opposite(<4 x i32> %rsrc, i32 %n, ptr addrspace(1) %out) #0 {
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = shl i32 %id, 2
  %noLoop = icmp eq i32 %n, 0
  br i1 %noLoop, label %pre, label %other
other:
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %rsrc, ptr addrspace(3) @B, i32 4, i32 %offset, i32 4096, i32 0, i32 0)
  %addrB = getelementptr i32, ptr addrspace(3) @B, i32 %id
  %valueB = load i32, ptr addrspace(3) %addrB
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %rsrc, ptr addrspace(3) @A, i32 4, i32 %valueB, i32 0, i32 0, i32 0)
  %val = call i32 @llvm.amdgcn.raw.buffer.load.i32(<4 x i32> %rsrc, i32 %offset, i32 8192, i32 0)
  br label %exit
pre:
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %rsrc, ptr addrspace(3) @A, i32 4, i32 %offset, i32 0, i32 0, i32 0)
  br label %exit
exit:
  %v = phi i32 [%id, %pre], [%val, %other]
  %addrA = getelementptr i32, ptr addrspace(3) @A, i32 %id
  %valueA = load i32, ptr addrspace(3) %addrA
  %sum = add i32 %valueA, %v
  %dest = getelementptr i32, ptr addrspace(1) %out, i32 %id
  store i32 %sum, ptr addrspace(1) %dest
  ret void
}

; Here the consumer, rather than the DMA, carries the local scope.
; On the backedge the two tiles switch roles.
; CHECK-LABEL: pingpong:
; CHECK: %loop
; CHECK: s_waitcnt vmcnt(0)
; CHECK-NEXT: ds_read_b32
; CHECK: buffer_load_dword {{.*}}lds
define amdgpu_kernel void @pingpong(<4 x i32> %rsrc, i32 %n, ptr addrspace(3) %base, ptr addrspace(1) %out) #0 {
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
  call void @llvm.experimental.noalias.scope.decl(metadata !2)
  %v = load i32, ptr addrspace(3) %p, !alias.scope !2
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %rsrc, ptr addrspace(3) %q, i32 4, i32 %v, i32 0, i32 0, i32 0), !alias.scope !5, !noalias !2
  %dec = add i32 %iter, -1
  %go = icmp ne i32 %dec, 0
  br i1 %go, label %loop, label %done
done:
  %dst = getelementptr i32, ptr addrspace(1) %out, i32 %id
  store i32 %v, ptr addrspace(1) %dst
  ret void
}

; Tail merging gives the younger DMA two possible destinations.
; Both are disjoint from C. The following read of A still needs both copies.
; CHECK-LABEL: mixed:
; CHECK: s_waitcnt vmcnt(1)
; CHECK-NEXT: ds_read_b32
; CHECK: s_waitcnt vmcnt(0)
; CHECK-NEXT: ds_read_b32
define amdgpu_kernel void @mixed(<4 x i32> %rsrc, ptr addrspace(1) %out, i1 %c) #0 {
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %off = shl i32 %id, 2
  %pa = getelementptr i32, ptr addrspace(3) @A, i32 %id
  %pb = getelementptr i32, ptr addrspace(3) @B, i32 %id
  %dp = getelementptr i32, ptr addrspace(1) %out, i32 %id
  %pc = getelementptr i32, ptr addrspace(3) @C, i32 %id
  br i1 %c, label %left, label %right
left:
  store i32 7, ptr addrspace(3) %pb
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %rsrc, ptr addrspace(3) @C, i32 4, i32 %off, i32 1024, i32 0, i32 0)
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %rsrc, ptr addrspace(3) @A, i32 4, i32 %off, i32 0, i32 0, i32 0)
  br label %done
right:
  store i32 8, ptr addrspace(3) %pa
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %rsrc, ptr addrspace(3) @C, i32 4, i32 %off, i32 1024, i32 0, i32 0)
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %rsrc, ptr addrspace(3) @B, i32 4, i32 %off, i32 0, i32 0, i32 0)
  br label %done
done:
  %z = load i32, ptr addrspace(3) %pc
  call void @llvm.amdgcn.wave.barrier()
  %a = load i32, ptr addrspace(3) %pa
  %v = add i32 %a, %z
  store i32 %v, ptr addrspace(1) %dp
  ret void
}

; The outer declaration executes only once, even though it is outside
; the entry block. Preserve that domain when the other one is local.
; The younger DMA carries only noalias.
; CHECK-LABEL: outer_domain:
; CHECK: s_waitcnt vmcnt(1)
; CHECK-NEXT: ds_read_b32
; CHECK: s_waitcnt vmcnt(0)
; CHECK-NEXT: ds_read_b32
define amdgpu_kernel void @outer_domain(ptr addrspace(1) %src, ptr addrspace(3) %a,
                                        ptr addrspace(3) %b, ptr addrspace(1) %out,
                                        i32 %n) #1 {
entry:
  %empty = icmp eq i32 %n, 0
  br i1 %empty, label %exit, label %pre
pre:
  call void @llvm.experimental.noalias.scope.decl(metadata !5)
  br label %loop
loop:
  %i = phi i32 [0, %pre], [%next, %loop]
  call void @llvm.experimental.noalias.scope.decl(metadata !2)
  call void @llvm.amdgcn.load.to.lds.p1(ptr addrspace(1) %src, ptr addrspace(3) %a, i32 4, i32 0, i32 0)
  call void @llvm.amdgcn.load.to.lds.p1(ptr addrspace(1) %src, ptr addrspace(3) %b, i32 4, i32 0, i32 0), !noalias !6
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %x = load i32, ptr addrspace(3) %a, !alias.scope !6
  call void @llvm.amdgcn.wave.barrier()
  %y = load i32, ptr addrspace(3) %b
  %z = add i32 %x, %y
  %dest = getelementptr i32, ptr addrspace(1) %out, i32 %i
  store i32 %z, ptr addrspace(1) %dest
  %next = add i32 %i, 1
  %again = icmp ult i32 %next, %n
  br i1 %again, label %loop, label %exit
exit:
  ret void
}

!6 = !{!1, !4}
