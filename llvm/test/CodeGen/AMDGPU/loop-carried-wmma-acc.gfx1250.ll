; RUN: llc -mtriple=amdgpu12.50 -stop-after=amdgpu-pre-ra-optimizations < %s | FileCheck %s --check-prefix=FLAGS
; RUN: llc -mtriple=amdgpu12.50 -amdgpu-loop-carried-acc=0 -stop-after=amdgpu-pre-ra-optimizations < %s | FileCheck %s --check-prefix=NOFLAGS
; RUN: llc -mtriple=amdgpu12.50 -amdgpu-stress-vgpr=40 -amdgpu-loop-carried-acc-spill-weight-scale=1000 < %s | FileCheck %s --check-prefix=HUGE
; RUN: not llc -mtriple=amdgpu12.50 -amdgpu-loop-carried-acc-spill-weight-scale=1001 < %s 2>&1 | FileCheck %s --check-prefix=BADSCALE

; WMMA accumulators carried around a loop that needs more than v0-v255 are
; flagged, so the allocator weights them up.

; Four accumulators are carried; the fifth WMMA's accumulator is reloaded every
; iteration. The live-through values push the header past 256 VGPRs.
; FLAGS-LABEL: name: carried_high_pressure
; FLAGS-COUNT-4: LOOP_CARRIED_ACC
; FLAGS-NOT:     LOOP_CARRIED_ACC

; 33 accumulators also push the header past 256 VGPRs, but keeping them all
; live next to a full v0-v255 would need a lower occupancy than the loop has.
; FLAGS-LABEL: name: carried_would_lower_occupancy
; FLAGS-NOT:     LOOP_CARRIED_ACC

; FLAGS-LABEL: name: carried_low_pressure
; FLAGS-NOT:     LOOP_CARRIED_ACC

; The flags are not set when the option is off.
; NOFLAGS-LABEL: name: carried_high_pressure
; NOFLAGS-NOT:   LOOP_CARRIED_ACC

; With only 40 VGPRs the accumulators must spill. The largest scale must not
; make them unspillable.
; HUGE-LABEL: carried_high_pressure:
; HUGE:       ; %loop
; HUGE:       Folded Spill
; HUGE:       v_wmma_f32_16x16x32_f16
; HUGE-LABEL: .Lfunc_end0:

; BADSCALE: amdgpu-loop-carried-acc-spill-weight-scale must be between 1 and 1000

define amdgpu_kernel void @carried_high_pressure(ptr addrspace(1) %in, ptr addrspace(1) %out, i32 %n) #0 {
entry:
  %lt.p0 = getelementptr <32 x i32>, ptr addrspace(1) %in, i32 0
  %lt0 = load volatile <32 x i32>, ptr addrspace(1) %lt.p0
  %lt.p1 = getelementptr <32 x i32>, ptr addrspace(1) %in, i32 1
  %lt1 = load volatile <32 x i32>, ptr addrspace(1) %lt.p1
  %lt.p2 = getelementptr <32 x i32>, ptr addrspace(1) %in, i32 2
  %lt2 = load volatile <32 x i32>, ptr addrspace(1) %lt.p2
  %lt.p3 = getelementptr <32 x i32>, ptr addrspace(1) %in, i32 3
  %lt3 = load volatile <32 x i32>, ptr addrspace(1) %lt.p3
  %lt.p4 = getelementptr <32 x i32>, ptr addrspace(1) %in, i32 4
  %lt4 = load volatile <32 x i32>, ptr addrspace(1) %lt.p4
  %lt.p5 = getelementptr <32 x i32>, ptr addrspace(1) %in, i32 5
  %lt5 = load volatile <32 x i32>, ptr addrspace(1) %lt.p5
  %lt.p6 = getelementptr <32 x i32>, ptr addrspace(1) %in, i32 6
  %lt6 = load volatile <32 x i32>, ptr addrspace(1) %lt.p6
  %lt.p7 = getelementptr <32 x i32>, ptr addrspace(1) %in, i32 7
  %lt7 = load volatile <32 x i32>, ptr addrspace(1) %lt.p7
  %lt.p8 = getelementptr <32 x i32>, ptr addrspace(1) %in, i32 8
  %lt8 = load volatile <32 x i32>, ptr addrspace(1) %lt.p8
  %lt.p9 = getelementptr <32 x i32>, ptr addrspace(1) %in, i32 9
  %lt9 = load volatile <32 x i32>, ptr addrspace(1) %lt.p9
  %lt.p10 = getelementptr <32 x i32>, ptr addrspace(1) %in, i32 10
  %lt10 = load volatile <32 x i32>, ptr addrspace(1) %lt.p10
  %lt.p11 = getelementptr <32 x i32>, ptr addrspace(1) %in, i32 11
  %lt11 = load volatile <32 x i32>, ptr addrspace(1) %lt.p11
  %lt.p12 = getelementptr <32 x i32>, ptr addrspace(1) %in, i32 12
  %lt12 = load volatile <32 x i32>, ptr addrspace(1) %lt.p12
  %lt.p13 = getelementptr <32 x i32>, ptr addrspace(1) %in, i32 13
  %lt13 = load volatile <32 x i32>, ptr addrspace(1) %lt.p13
  %lt.p14 = getelementptr <32 x i32>, ptr addrspace(1) %in, i32 14
  %lt14 = load volatile <32 x i32>, ptr addrspace(1) %lt.p14
  %lt.p15 = getelementptr <32 x i32>, ptr addrspace(1) %in, i32 15
  %lt15 = load volatile <32 x i32>, ptr addrspace(1) %lt.p15
  %init.p0 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 0
  %init0 = load <8 x float>, ptr addrspace(1) %init.p0
  %init.p1 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 1
  %init1 = load <8 x float>, ptr addrspace(1) %init.p1
  %init.p2 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 2
  %init2 = load <8 x float>, ptr addrspace(1) %init.p2
  %init.p3 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 3
  %init3 = load <8 x float>, ptr addrspace(1) %init.p3
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %acc0 = phi <8 x float> [ %init0, %entry ], [ %acc0.next, %loop ]
  %acc1 = phi <8 x float> [ %init1, %entry ], [ %acc1.next, %loop ]
  %acc2 = phi <8 x float> [ %init2, %entry ], [ %acc2.next, %loop ]
  %acc3 = phi <8 x float> [ %init3, %entry ], [ %acc3.next, %loop ]
  %a.p = getelementptr <16 x half>, ptr addrspace(1) %in, i32 %i
  %a = load <16 x half>, ptr addrspace(1) %a.p
  %i.b = add i32 %i, 4096
  %b.p = getelementptr <16 x half>, ptr addrspace(1) %in, i32 %i.b
  %b = load <16 x half>, ptr addrspace(1) %b.p
  %acc0.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc0, i1 false, i1 false)
  %acc1.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc1, i1 false, i1 false)
  %acc2.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc2, i1 false, i1 false)
  %acc3.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc3, i1 false, i1 false)
  %c.p = getelementptr <8 x float>, ptr addrspace(1) %out, i32 %i
  %c = load <8 x float>, ptr addrspace(1) %c.p
  %d = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %c, i1 false, i1 false)
  store <8 x float> %d, ptr addrspace(1) %c.p
  %i.next = add i32 %i, 1
  %cond = icmp slt i32 %i.next, %n
  br i1 %cond, label %loop, label %exit

exit:
  %res.p0 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 0
  store <8 x float> %acc0.next, ptr addrspace(1) %res.p0
  %res.p1 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 1
  store <8 x float> %acc1.next, ptr addrspace(1) %res.p1
  %res.p2 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 2
  store <8 x float> %acc2.next, ptr addrspace(1) %res.p2
  %res.p3 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 3
  store <8 x float> %acc3.next, ptr addrspace(1) %res.p3
  %lt.q0 = getelementptr <32 x i32>, ptr addrspace(1) %out, i32 0
  store volatile <32 x i32> %lt0, ptr addrspace(1) %lt.q0
  %lt.q1 = getelementptr <32 x i32>, ptr addrspace(1) %out, i32 1
  store volatile <32 x i32> %lt1, ptr addrspace(1) %lt.q1
  %lt.q2 = getelementptr <32 x i32>, ptr addrspace(1) %out, i32 2
  store volatile <32 x i32> %lt2, ptr addrspace(1) %lt.q2
  %lt.q3 = getelementptr <32 x i32>, ptr addrspace(1) %out, i32 3
  store volatile <32 x i32> %lt3, ptr addrspace(1) %lt.q3
  %lt.q4 = getelementptr <32 x i32>, ptr addrspace(1) %out, i32 4
  store volatile <32 x i32> %lt4, ptr addrspace(1) %lt.q4
  %lt.q5 = getelementptr <32 x i32>, ptr addrspace(1) %out, i32 5
  store volatile <32 x i32> %lt5, ptr addrspace(1) %lt.q5
  %lt.q6 = getelementptr <32 x i32>, ptr addrspace(1) %out, i32 6
  store volatile <32 x i32> %lt6, ptr addrspace(1) %lt.q6
  %lt.q7 = getelementptr <32 x i32>, ptr addrspace(1) %out, i32 7
  store volatile <32 x i32> %lt7, ptr addrspace(1) %lt.q7
  %lt.q8 = getelementptr <32 x i32>, ptr addrspace(1) %out, i32 8
  store volatile <32 x i32> %lt8, ptr addrspace(1) %lt.q8
  %lt.q9 = getelementptr <32 x i32>, ptr addrspace(1) %out, i32 9
  store volatile <32 x i32> %lt9, ptr addrspace(1) %lt.q9
  %lt.q10 = getelementptr <32 x i32>, ptr addrspace(1) %out, i32 10
  store volatile <32 x i32> %lt10, ptr addrspace(1) %lt.q10
  %lt.q11 = getelementptr <32 x i32>, ptr addrspace(1) %out, i32 11
  store volatile <32 x i32> %lt11, ptr addrspace(1) %lt.q11
  %lt.q12 = getelementptr <32 x i32>, ptr addrspace(1) %out, i32 12
  store volatile <32 x i32> %lt12, ptr addrspace(1) %lt.q12
  %lt.q13 = getelementptr <32 x i32>, ptr addrspace(1) %out, i32 13
  store volatile <32 x i32> %lt13, ptr addrspace(1) %lt.q13
  %lt.q14 = getelementptr <32 x i32>, ptr addrspace(1) %out, i32 14
  store volatile <32 x i32> %lt14, ptr addrspace(1) %lt.q14
  %lt.q15 = getelementptr <32 x i32>, ptr addrspace(1) %out, i32 15
  store volatile <32 x i32> %lt15, ptr addrspace(1) %lt.q15
  ret void
}

define amdgpu_kernel void @carried_would_lower_occupancy(ptr addrspace(1) %in, ptr addrspace(1) %out, i32 %n) #0 {
entry:
  %init.p0 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 0
  %init0 = load <8 x float>, ptr addrspace(1) %init.p0
  %init.p1 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 1
  %init1 = load <8 x float>, ptr addrspace(1) %init.p1
  %init.p2 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 2
  %init2 = load <8 x float>, ptr addrspace(1) %init.p2
  %init.p3 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 3
  %init3 = load <8 x float>, ptr addrspace(1) %init.p3
  %init.p4 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 4
  %init4 = load <8 x float>, ptr addrspace(1) %init.p4
  %init.p5 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 5
  %init5 = load <8 x float>, ptr addrspace(1) %init.p5
  %init.p6 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 6
  %init6 = load <8 x float>, ptr addrspace(1) %init.p6
  %init.p7 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 7
  %init7 = load <8 x float>, ptr addrspace(1) %init.p7
  %init.p8 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 8
  %init8 = load <8 x float>, ptr addrspace(1) %init.p8
  %init.p9 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 9
  %init9 = load <8 x float>, ptr addrspace(1) %init.p9
  %init.p10 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 10
  %init10 = load <8 x float>, ptr addrspace(1) %init.p10
  %init.p11 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 11
  %init11 = load <8 x float>, ptr addrspace(1) %init.p11
  %init.p12 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 12
  %init12 = load <8 x float>, ptr addrspace(1) %init.p12
  %init.p13 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 13
  %init13 = load <8 x float>, ptr addrspace(1) %init.p13
  %init.p14 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 14
  %init14 = load <8 x float>, ptr addrspace(1) %init.p14
  %init.p15 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 15
  %init15 = load <8 x float>, ptr addrspace(1) %init.p15
  %init.p16 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 16
  %init16 = load <8 x float>, ptr addrspace(1) %init.p16
  %init.p17 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 17
  %init17 = load <8 x float>, ptr addrspace(1) %init.p17
  %init.p18 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 18
  %init18 = load <8 x float>, ptr addrspace(1) %init.p18
  %init.p19 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 19
  %init19 = load <8 x float>, ptr addrspace(1) %init.p19
  %init.p20 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 20
  %init20 = load <8 x float>, ptr addrspace(1) %init.p20
  %init.p21 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 21
  %init21 = load <8 x float>, ptr addrspace(1) %init.p21
  %init.p22 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 22
  %init22 = load <8 x float>, ptr addrspace(1) %init.p22
  %init.p23 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 23
  %init23 = load <8 x float>, ptr addrspace(1) %init.p23
  %init.p24 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 24
  %init24 = load <8 x float>, ptr addrspace(1) %init.p24
  %init.p25 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 25
  %init25 = load <8 x float>, ptr addrspace(1) %init.p25
  %init.p26 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 26
  %init26 = load <8 x float>, ptr addrspace(1) %init.p26
  %init.p27 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 27
  %init27 = load <8 x float>, ptr addrspace(1) %init.p27
  %init.p28 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 28
  %init28 = load <8 x float>, ptr addrspace(1) %init.p28
  %init.p29 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 29
  %init29 = load <8 x float>, ptr addrspace(1) %init.p29
  %init.p30 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 30
  %init30 = load <8 x float>, ptr addrspace(1) %init.p30
  %init.p31 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 31
  %init31 = load <8 x float>, ptr addrspace(1) %init.p31
  %init.p32 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 32
  %init32 = load <8 x float>, ptr addrspace(1) %init.p32
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %acc0 = phi <8 x float> [ %init0, %entry ], [ %acc0.next, %loop ]
  %acc1 = phi <8 x float> [ %init1, %entry ], [ %acc1.next, %loop ]
  %acc2 = phi <8 x float> [ %init2, %entry ], [ %acc2.next, %loop ]
  %acc3 = phi <8 x float> [ %init3, %entry ], [ %acc3.next, %loop ]
  %acc4 = phi <8 x float> [ %init4, %entry ], [ %acc4.next, %loop ]
  %acc5 = phi <8 x float> [ %init5, %entry ], [ %acc5.next, %loop ]
  %acc6 = phi <8 x float> [ %init6, %entry ], [ %acc6.next, %loop ]
  %acc7 = phi <8 x float> [ %init7, %entry ], [ %acc7.next, %loop ]
  %acc8 = phi <8 x float> [ %init8, %entry ], [ %acc8.next, %loop ]
  %acc9 = phi <8 x float> [ %init9, %entry ], [ %acc9.next, %loop ]
  %acc10 = phi <8 x float> [ %init10, %entry ], [ %acc10.next, %loop ]
  %acc11 = phi <8 x float> [ %init11, %entry ], [ %acc11.next, %loop ]
  %acc12 = phi <8 x float> [ %init12, %entry ], [ %acc12.next, %loop ]
  %acc13 = phi <8 x float> [ %init13, %entry ], [ %acc13.next, %loop ]
  %acc14 = phi <8 x float> [ %init14, %entry ], [ %acc14.next, %loop ]
  %acc15 = phi <8 x float> [ %init15, %entry ], [ %acc15.next, %loop ]
  %acc16 = phi <8 x float> [ %init16, %entry ], [ %acc16.next, %loop ]
  %acc17 = phi <8 x float> [ %init17, %entry ], [ %acc17.next, %loop ]
  %acc18 = phi <8 x float> [ %init18, %entry ], [ %acc18.next, %loop ]
  %acc19 = phi <8 x float> [ %init19, %entry ], [ %acc19.next, %loop ]
  %acc20 = phi <8 x float> [ %init20, %entry ], [ %acc20.next, %loop ]
  %acc21 = phi <8 x float> [ %init21, %entry ], [ %acc21.next, %loop ]
  %acc22 = phi <8 x float> [ %init22, %entry ], [ %acc22.next, %loop ]
  %acc23 = phi <8 x float> [ %init23, %entry ], [ %acc23.next, %loop ]
  %acc24 = phi <8 x float> [ %init24, %entry ], [ %acc24.next, %loop ]
  %acc25 = phi <8 x float> [ %init25, %entry ], [ %acc25.next, %loop ]
  %acc26 = phi <8 x float> [ %init26, %entry ], [ %acc26.next, %loop ]
  %acc27 = phi <8 x float> [ %init27, %entry ], [ %acc27.next, %loop ]
  %acc28 = phi <8 x float> [ %init28, %entry ], [ %acc28.next, %loop ]
  %acc29 = phi <8 x float> [ %init29, %entry ], [ %acc29.next, %loop ]
  %acc30 = phi <8 x float> [ %init30, %entry ], [ %acc30.next, %loop ]
  %acc31 = phi <8 x float> [ %init31, %entry ], [ %acc31.next, %loop ]
  %acc32 = phi <8 x float> [ %init32, %entry ], [ %acc32.next, %loop ]
  %a.p = getelementptr <16 x half>, ptr addrspace(1) %in, i32 %i
  %a = load <16 x half>, ptr addrspace(1) %a.p
  %i.b = add i32 %i, 4096
  %b.p = getelementptr <16 x half>, ptr addrspace(1) %in, i32 %i.b
  %b = load <16 x half>, ptr addrspace(1) %b.p
  %acc0.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc0, i1 false, i1 false)
  %acc1.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc1, i1 false, i1 false)
  %acc2.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc2, i1 false, i1 false)
  %acc3.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc3, i1 false, i1 false)
  %acc4.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc4, i1 false, i1 false)
  %acc5.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc5, i1 false, i1 false)
  %acc6.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc6, i1 false, i1 false)
  %acc7.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc7, i1 false, i1 false)
  %acc8.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc8, i1 false, i1 false)
  %acc9.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc9, i1 false, i1 false)
  %acc10.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc10, i1 false, i1 false)
  %acc11.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc11, i1 false, i1 false)
  %acc12.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc12, i1 false, i1 false)
  %acc13.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc13, i1 false, i1 false)
  %acc14.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc14, i1 false, i1 false)
  %acc15.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc15, i1 false, i1 false)
  %acc16.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc16, i1 false, i1 false)
  %acc17.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc17, i1 false, i1 false)
  %acc18.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc18, i1 false, i1 false)
  %acc19.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc19, i1 false, i1 false)
  %acc20.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc20, i1 false, i1 false)
  %acc21.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc21, i1 false, i1 false)
  %acc22.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc22, i1 false, i1 false)
  %acc23.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc23, i1 false, i1 false)
  %acc24.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc24, i1 false, i1 false)
  %acc25.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc25, i1 false, i1 false)
  %acc26.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc26, i1 false, i1 false)
  %acc27.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc27, i1 false, i1 false)
  %acc28.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc28, i1 false, i1 false)
  %acc29.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc29, i1 false, i1 false)
  %acc30.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc30, i1 false, i1 false)
  %acc31.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc31, i1 false, i1 false)
  %acc32.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc32, i1 false, i1 false)
  %i.next = add i32 %i, 1
  %cond = icmp slt i32 %i.next, %n
  br i1 %cond, label %loop, label %exit

exit:
  %res.p0 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 0
  store <8 x float> %acc0.next, ptr addrspace(1) %res.p0
  %res.p1 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 1
  store <8 x float> %acc1.next, ptr addrspace(1) %res.p1
  %res.p2 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 2
  store <8 x float> %acc2.next, ptr addrspace(1) %res.p2
  %res.p3 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 3
  store <8 x float> %acc3.next, ptr addrspace(1) %res.p3
  %res.p4 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 4
  store <8 x float> %acc4.next, ptr addrspace(1) %res.p4
  %res.p5 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 5
  store <8 x float> %acc5.next, ptr addrspace(1) %res.p5
  %res.p6 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 6
  store <8 x float> %acc6.next, ptr addrspace(1) %res.p6
  %res.p7 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 7
  store <8 x float> %acc7.next, ptr addrspace(1) %res.p7
  %res.p8 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 8
  store <8 x float> %acc8.next, ptr addrspace(1) %res.p8
  %res.p9 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 9
  store <8 x float> %acc9.next, ptr addrspace(1) %res.p9
  %res.p10 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 10
  store <8 x float> %acc10.next, ptr addrspace(1) %res.p10
  %res.p11 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 11
  store <8 x float> %acc11.next, ptr addrspace(1) %res.p11
  %res.p12 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 12
  store <8 x float> %acc12.next, ptr addrspace(1) %res.p12
  %res.p13 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 13
  store <8 x float> %acc13.next, ptr addrspace(1) %res.p13
  %res.p14 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 14
  store <8 x float> %acc14.next, ptr addrspace(1) %res.p14
  %res.p15 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 15
  store <8 x float> %acc15.next, ptr addrspace(1) %res.p15
  %res.p16 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 16
  store <8 x float> %acc16.next, ptr addrspace(1) %res.p16
  %res.p17 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 17
  store <8 x float> %acc17.next, ptr addrspace(1) %res.p17
  %res.p18 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 18
  store <8 x float> %acc18.next, ptr addrspace(1) %res.p18
  %res.p19 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 19
  store <8 x float> %acc19.next, ptr addrspace(1) %res.p19
  %res.p20 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 20
  store <8 x float> %acc20.next, ptr addrspace(1) %res.p20
  %res.p21 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 21
  store <8 x float> %acc21.next, ptr addrspace(1) %res.p21
  %res.p22 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 22
  store <8 x float> %acc22.next, ptr addrspace(1) %res.p22
  %res.p23 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 23
  store <8 x float> %acc23.next, ptr addrspace(1) %res.p23
  %res.p24 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 24
  store <8 x float> %acc24.next, ptr addrspace(1) %res.p24
  %res.p25 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 25
  store <8 x float> %acc25.next, ptr addrspace(1) %res.p25
  %res.p26 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 26
  store <8 x float> %acc26.next, ptr addrspace(1) %res.p26
  %res.p27 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 27
  store <8 x float> %acc27.next, ptr addrspace(1) %res.p27
  %res.p28 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 28
  store <8 x float> %acc28.next, ptr addrspace(1) %res.p28
  %res.p29 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 29
  store <8 x float> %acc29.next, ptr addrspace(1) %res.p29
  %res.p30 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 30
  store <8 x float> %acc30.next, ptr addrspace(1) %res.p30
  %res.p31 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 31
  store <8 x float> %acc31.next, ptr addrspace(1) %res.p31
  %res.p32 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 32
  store <8 x float> %acc32.next, ptr addrspace(1) %res.p32
  ret void
}

define amdgpu_kernel void @carried_low_pressure(ptr addrspace(1) %in, ptr addrspace(1) %out, i32 %n) #0 {
entry:
  %init.p0 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 0
  %init0 = load <8 x float>, ptr addrspace(1) %init.p0
  %init.p1 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 1
  %init1 = load <8 x float>, ptr addrspace(1) %init.p1
  %init.p2 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 2
  %init2 = load <8 x float>, ptr addrspace(1) %init.p2
  %init.p3 = getelementptr <8 x float>, ptr addrspace(1) %in, i32 3
  %init3 = load <8 x float>, ptr addrspace(1) %init.p3
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %acc0 = phi <8 x float> [ %init0, %entry ], [ %acc0.next, %loop ]
  %acc1 = phi <8 x float> [ %init1, %entry ], [ %acc1.next, %loop ]
  %acc2 = phi <8 x float> [ %init2, %entry ], [ %acc2.next, %loop ]
  %acc3 = phi <8 x float> [ %init3, %entry ], [ %acc3.next, %loop ]
  %a.p = getelementptr <16 x half>, ptr addrspace(1) %in, i32 %i
  %a = load <16 x half>, ptr addrspace(1) %a.p
  %i.b = add i32 %i, 4096
  %b.p = getelementptr <16 x half>, ptr addrspace(1) %in, i32 %i.b
  %b = load <16 x half>, ptr addrspace(1) %b.p
  %acc0.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc0, i1 false, i1 false)
  %acc1.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc1, i1 false, i1 false)
  %acc2.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc2, i1 false, i1 false)
  %acc3.next = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc3, i1 false, i1 false)
  %i.next = add i32 %i, 1
  %cond = icmp slt i32 %i.next, %n
  br i1 %cond, label %loop, label %exit

exit:
  %res.p0 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 0
  store <8 x float> %acc0.next, ptr addrspace(1) %res.p0
  %res.p1 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 1
  store <8 x float> %acc1.next, ptr addrspace(1) %res.p1
  %res.p2 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 2
  store <8 x float> %acc2.next, ptr addrspace(1) %res.p2
  %res.p3 = getelementptr <8 x float>, ptr addrspace(1) %out, i32 3
  store <8 x float> %acc3.next, ptr addrspace(1) %res.p3
  ret void
}

declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half>, <16 x half>, i16, <8 x float>, i1, i1)

attributes #0 = { "amdgpu-flat-work-group-size"="32,32" "amdgpu-waves-per-eu"="1,1" }
