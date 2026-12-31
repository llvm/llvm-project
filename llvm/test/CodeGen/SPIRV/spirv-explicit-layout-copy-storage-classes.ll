; RUN: llc -O0 -mtriple=spirv1.6-vulkan1.3-library %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv1.6-vulkan1.3-library %s -o - -filetype=obj | spirv-val %}

; Copies between explicit-layout storage classes (StorageBuffer, Uniform,
; PushConstant) and plain storage classes need OpCopyLogical. Copies between two
; explicit-layout storage classes use the same SPIR-V type and stay OpCopyMemory.

%struct.T = type { i32, <3 x float> }
%struct.S = type { [4 x %struct.T] }
%struct.A = type { i32, float }
%struct.B = type { i32, float }
%struct.E = type {}
%struct.U = type { { i64, i32 }, i32, i32 }
%struct.V = type { <{ i64, i32 }>, i32, i32 }

; CHECK-DAG: OpName %[[#sb:]] "sb"
; CHECK-DAG: OpName %[[#u:]] "u"
; CHECK-DAG: OpName %[[#pc:]] "pc.1"
; CHECK-DAG: OpName %[[#p:]] "p"
; CHECK-DAG: OpName %[[#wg:]] "wg"
; CHECK-DAG: OpName %[[#sba:]] "sba"
; CHECK-DAG: OpName %[[#pa:]] "pa"
; CHECK-DAG: OpName %[[#na:]] "na"
; CHECK-DAG: OpName %[[#nb:]] "nb"
; CHECK-DAG: OpName %[[#sbe:]] "sbe"
; CHECK-DAG: OpName %[[#sbu:]] "sbu"
; CHECK-DAG: OpName %[[#sbv:]] "sbv"
; CHECK-DAG: OpDecorate %[[#arr_explicit:]] ArrayStride 4
; CHECK-DAG: OpDecorate %[[#arrT_explicit:]] ArrayStride 16
; CHECK-DAG: %[[#uint:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#four:]] = OpConstant %[[#uint]] 4
; CHECK-DAG: %[[#arr_explicit]] = OpTypeArray %[[#uint]] %[[#four]]
; CHECK-DAG: %[[#arr:]] = OpTypeArray %[[#uint]] %[[#four]]
; CHECK-DAG: %[[#S_explicit:]] = OpTypeStruct %[[#arrT_explicit]]
; CHECK-DAG: OpTypePointer Workgroup %[[#S:]]{{$}}

@sb = internal addrspace(11) global %struct.S poison
@u = internal addrspace(12) global %struct.S poison
@pc = external hidden addrspace(13) externally_initialized global %struct.S, align 4
@p = internal addrspace(10) global %struct.S poison
@wg = internal addrspace(3) global %struct.S poison
@sba = internal addrspace(11) global [4 x i32] poison
@pa = internal addrspace(10) global [4 x i32] poison
@na = internal addrspace(10) global %struct.A poison
@nb = internal addrspace(10) global %struct.B poison
@sbe = internal addrspace(11) global %struct.E poison
@pe = internal addrspace(10) global %struct.E poison
@sbu = internal addrspace(11) global %struct.U poison
@sbv = internal addrspace(11) global %struct.V poison

; CHECK: OpFunction %[[#]] None
define void @uniform_to_private() {
; CHECK: %[[#ld:]] = OpLoad %[[#S_explicit]] %[[#u]]
; CHECK-NEXT: %[[#cp:]] = OpCopyLogical %[[#S]] %[[#ld]]
; CHECK-NEXT: OpStore %[[#p]] %[[#cp]]
  call void @llvm.memcpy.p10.p12.i32(ptr addrspace(10) align 4 @p, ptr addrspace(12) align 4 @u, i32 64, i1 false)
  ret void
}

; CHECK: OpFunction %[[#]] None
define void @push_constant_to_private() {
; CHECK: %[[#ld:]] = OpLoad %[[#]] %[[#pc]]
; CHECK-NEXT: %[[#cp:]] = OpCopyLogical %[[#S]] %[[#ld]]
; CHECK-NEXT: OpStore %[[#p]] %[[#cp]]
  call void @llvm.memcpy.p10.p13.i32(ptr addrspace(10) align 4 @p, ptr addrspace(13) align 4 @pc, i32 64, i1 false)
  ret void
}

; CHECK: OpFunction %[[#]] None
define void @uniform_to_storage_buffer() {
; CHECK-NOT: OpCopyLogical
; CHECK: OpCopyMemory %[[#sb]] %[[#u]]
  call void @llvm.memcpy.p11.p12.i32(ptr addrspace(11) align 4 @sb, ptr addrspace(12) align 4 @u, i32 64, i1 false)
  ret void
}

; Both types have an explicit layout, but the packed member gives them
; different offsets, so they are distinct types.
; CHECK: OpFunction %[[#]] None
define void @storage_buffer_different_offsets() {
; CHECK: %[[#ld:]] = OpLoad %[[#]] %[[#sbv]]
; CHECK-NEXT: %[[#cp:]] = OpCopyLogical %[[#]] %[[#ld]]
; CHECK-NEXT: OpStore %[[#sbu]] %[[#cp]]
  call void @llvm.memcpy.p11.p11.i32(ptr addrspace(11) align 8 @sbu, ptr addrspace(11) align 8 @sbv, i32 24, i1 false)
  ret void
}

; Distinct named structs with the same body are merged into one SPIR-V type.
; CHECK: OpFunction %[[#]] None
define void @plain_to_plain_identical_bodies() {
; CHECK-NOT: OpCopyLogical
; CHECK: OpCopyMemory %[[#na]] %[[#nb]]
  call void @llvm.memcpy.p10.p10.i32(ptr addrspace(10) align 4 @na, ptr addrspace(10) align 4 @nb, i32 8, i1 false)
  ret void
}

; CHECK: OpFunction %[[#]] None
define void @memmove_storage_buffer_to_workgroup() {
; CHECK: %[[#ld:]] = OpLoad %[[#S_explicit]] %[[#sb]]
; CHECK-NEXT: %[[#cp:]] = OpCopyLogical %[[#S]] %[[#ld]]
; CHECK-NEXT: OpStore %[[#wg]] %[[#cp]]
  call void @llvm.memmove.p3.p11.i64(ptr addrspace(3) align 4 @wg, ptr addrspace(11) align 4 @sb, i64 64, i1 false)
  ret void
}

; CHECK: OpFunction %[[#]] None
define void @member_copy() {
; CHECK: %[[#a:]] = OpVariable %[[#]] Function
; CHECK: %[[#m:]] = OpInBoundsAccessChain %[[#]] %[[#sb]]
; CHECK-NEXT: %[[#ld:]] = OpLoad %[[#]] %[[#m]]
; CHECK-NEXT: %[[#cp:]] = OpCopyLogical %[[#]] %[[#ld]]
; CHECK-NEXT: OpStore %[[#a]] %[[#cp]]
  %a = alloca %struct.T, align 4
  %m = getelementptr inbounds %struct.S, ptr addrspace(11) @sb, i32 0, i32 0, i32 2
  call void @llvm.memcpy.p0.p11.i32(ptr align 4 %a, ptr addrspace(11) align 4 %m, i32 16, i1 false)
  ret void
}

; CHECK: OpFunction %[[#]] None
define void @array_copies() {
; CHECK: %[[#ld:]] = OpLoad %[[#arr_explicit]] %[[#sba]]
; CHECK-NEXT: %[[#cp:]] = OpCopyLogical %[[#arr]] %[[#ld]]
; CHECK-NEXT: OpStore %[[#pa]] %[[#cp]]
  call void @llvm.memcpy.p10.p11.i32(ptr addrspace(10) align 4 @pa, ptr addrspace(11) align 4 @sba, i32 16, i1 false)
; CHECK: %[[#ld:]] = OpLoad %[[#arr]] %[[#pa]]
; CHECK-NEXT: %[[#cp:]] = OpCopyLogical %[[#arr_explicit]] %[[#ld]]
; CHECK-NEXT: OpStore %[[#sba]] %[[#cp]]
  %v = load [4 x i32], ptr addrspace(10) @pa
  store [4 x i32] %v, ptr addrspace(11) @sba
  ret void
}

; CHECK: OpFunction %[[#]] None
define void @store_constant() {
; CHECK: %[[#cp:]] = OpCopyLogical %[[#S_explicit]] %[[#]]
; CHECK-NEXT: OpStore %[[#sb]] %[[#cp]]
  store %struct.S zeroinitializer, ptr addrspace(11) @sb, align 4
  ret void
}

; A value loaded from Uniform has the plain type, so it is copied to the
; explicit-layout type again before the store.
; CHECK: OpFunction %[[#]] None
define void @uniform_load_storage_buffer_store() {
; CHECK: %[[#ld:]] = OpLoad %[[#S_explicit]] %[[#u]]
; CHECK-NEXT: %[[#cp:]] = OpCopyLogical %[[#S]] %[[#ld]]
; CHECK-NEXT: %[[#cp2:]] = OpCopyLogical %[[#S_explicit]] %[[#cp]]
; CHECK-NEXT: OpStore %[[#sb]] %[[#cp2]]
  %v = load %struct.S, ptr addrspace(12) @u
  store %struct.S %v, ptr addrspace(11) @sb
  ret void
}

; An empty struct has a single type, so no OpCopyLogical is needed.
; CHECK: OpFunction %[[#]] None
define void @empty_struct_store() {
; CHECK-NOT: OpCopyLogical
; CHECK: %[[#ld:]] = OpLoad %[[#]] %[[#]]
; CHECK-NEXT: OpStore %[[#sbe]] %[[#ld]]
  %v = load %struct.E, ptr addrspace(10) @pe
  store %struct.E %v, ptr addrspace(11) @sbe
  ret void
}

; CHECK: OpFunction %[[#]] None
define void @volatile_memcpy() {
; CHECK: OpLoad %[[#S_explicit]] %[[#sb]] Volatile{{$}}
; CHECK-NEXT: OpCopyLogical
; CHECK-NEXT: OpStore %[[#p]] %[[#]] Volatile{{$}}
  call void @llvm.memcpy.p10.p11.i32(ptr addrspace(10) align 16 @p, ptr addrspace(11) align 4 @sb, i32 64, i1 true)
  ret void
}

; CHECK: OpFunction %[[#]] None
define void @volatile_store() {
; CHECK: OpCopyLogical %[[#S_explicit]]
; CHECK-NEXT: OpStore %[[#sb]] %[[#]] Volatile|Nontemporal{{$}}
  %v = load %struct.S, ptr addrspace(10) @p
  store volatile %struct.S %v, ptr addrspace(11) @sb, align 4, !nontemporal !0
  ret void
}

!0 = !{i32 1}
