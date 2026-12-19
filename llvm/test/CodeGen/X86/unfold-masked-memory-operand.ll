; RUN: llc -mtriple=x86_64-linux-gnu -mcpu=znver5 -O3 -relocation-model=pic -stop-after=two-address-instruction -verify-machineinstrs -o - %s | FileCheck %s --check-prefix=TWOADDR
; RUN: llc -mtriple=x86_64-linux-gnu -mcpu=znver5 -O3 -relocation-model=pic -code-model=large -stop-after=early-machinelicm -verify-machineinstrs -o - %s | FileCheck %s --check-prefix=POOL
; RUN: llc -mtriple=i386-linux-gnu -mcpu=znver5 -O3 -relocation-model=pic -stop-after=early-machinelicm -verify-machineinstrs -o - %s | FileCheck %s --check-prefix=POOL

declare void @fill(ptr)
declare <16 x float> @llvm.fma.v16f32(<16 x float>, <16 x float>, <16 x float>)
declare <16 x float> @llvm.masked.load.v16f32.p0(ptr, <16 x i1>, <16 x float>)

; Both masked loads fold into FMAs with the same mask. Unfolding either one
; would read all sixteen lanes of %x or %y (LangRef, llvm.masked.load).
; TWOADDR-LABEL: name: masked
; TWOADDR-NOT: load unknown-size
; TWOADDR: VFMADD231PSZmkz {{.*}} :: (load unknown-size from %ir.x, align 4)
; TWOADDR-NOT: load unknown-size
; TWOADDR: VFMADD231PSZmkz {{.*}} :: (load unknown-size from %ir.y, align 4)
define void @masked(ptr %x, ptr %y, ptr %out, ptr %coeff, ptr %bias, i16 %bits) {
  %a = load <16 x float>, ptr %coeff, align 4
  %b = load <16 x float>, ptr %bias, align 4
  %mask = bitcast i16 %bits to <16 x i1>
  %v0 = call <16 x float> @llvm.masked.load.v16f32.p0(ptr align 4 %x, <16 x i1> %mask, <16 x float> zeroinitializer)
  %t0 = call <16 x float> @llvm.fma.v16f32(<16 x float> %a, <16 x float> %v0, <16 x float> %b)
  %s0 = select <16 x i1> %mask, <16 x float> %t0, <16 x float> zeroinitializer
  %v1 = call <16 x float> @llvm.masked.load.v16f32.p0(ptr align 4 %y, <16 x i1> %mask, <16 x float> zeroinitializer)
  %t1 = call <16 x float> @llvm.fma.v16f32(<16 x float> %a, <16 x float> %v1, <16 x float> %b)
  %s1 = select <16 x i1> %mask, <16 x float> %t1, <16 x float> zeroinitializer
  store <16 x float> %s0, ptr %out, align 4
  %q1 = getelementptr <16 x float>, ptr %out, i64 1
  store <16 x float> %s1, ptr %q1, align 4
  ret void
}

; An ordinary load can be unfolded even though the arithmetic is masked.
; TWOADDR-LABEL: name: stack
; TWOADDR: VMOVAPSZrm %stack.0.buf, 1, $noreg, 0, $noreg :: (dereferenceable load (s512) from %ir.buf)
; TWOADDR: VFMADD213PSZrkz
define void @stack(ptr %in, ptr %out, i16 %bits) {
  %buf = alloca <16 x float>, align 64
  call void @fill(ptr %buf)
  %mask = bitcast i16 %bits to <16 x i1>
  %a = load <16 x float>, ptr %in, align 4
  %bi = getelementptr <16 x float>, ptr %in, i64 1
  %b = load <16 x float>, ptr %bi, align 4
  %v = load <16 x float>, ptr %buf, align 64
  %t = call <16 x float> @llvm.fma.v16f32(<16 x float> %a, <16 x float> %v, <16 x float> %b)
  %s = select <16 x i1> %mask, <16 x float> %t, <16 x float> zeroinitializer
  store <16 x float> %s, ptr %out, align 4
  %q1 = getelementptr <16 x float>, ptr %out, i64 1
  store <16 x float> %a, ptr %q1, align 4
  %q2 = getelementptr <16 x float>, ptr %out, i64 2
  store <16 x float> %b, ptr %q2, align 4
  ret void
}

; The large code model materializes the pool address in registers. In 32-bit
; PIC the pool displacement is relative to the GOT base. Hoist both loads.
; POOL-LABEL: name: pool
; POOL: bb.0.entry:
; POOL: [[C:%[0-9]+]]:vr512 = VMOVAPSZrm {{.*}} :: (load (s512) from constant-pool)
; POOL: bb.1.loop:
; POOL: VADDPSZrrk {{.*}} [[C]],
define <16 x float> @pool(<16 x float> %init, i16 %bits, i32 %n) {
entry:
  %mask = bitcast i16 %bits to <16 x i1>
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %acc = phi <16 x float> [ %init, %entry ], [ %next, %loop ]
  %sum = fadd <16 x float> %acc, <float 1.0, float 2.0, float 3.0, float 4.0, float 5.0, float 6.0, float 7.0, float 8.0, float 9.0, float 10.0, float 11.0, float 12.0, float 13.0, float 14.0, float 15.0, float 16.0>
  %next = select <16 x i1> %mask, <16 x float> %sum, <16 x float> %acc
  %i.next = add nuw i32 %i, 1
  %c = icmp ult i32 %i.next, %n
  br i1 %c, label %loop, label %exit
exit:
  ret <16 x float> %next
}
