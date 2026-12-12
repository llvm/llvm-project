; RUN: opt -S -mtriple=amdgpu9.50 -passes=amdgpu-lower-module-lds %s | FileCheck %s

@a = internal addrspace(3) global i32 poison, align 4
@b = internal addrspace(3) global i32 poison, align 4
@c = internal addrspace(3) global i32 poison, align 4

; The value being stored provides no information about the destination.
; Neither does the source of a transfer that can write another LDS field.
; A direct access to B should keep its own scope.
; CHECK-LABEL: define amdgpu_kernel void @selected(
; CHECK: store ptr addrspace(3) {{.*}}, ptr addrspace(3) %dst, align 4{{$}}
; CHECK: call void @llvm.memcpy.p3.p3.i64({{.*}}i1 false){{$}}
; CHECK: store i32 7, {{.*}}!alias.scope !{{[0-9]+}}, !noalias !
define amdgpu_kernel void @selected(i1 %cond) {
  %dst = select i1 %cond, ptr addrspace(3) @a, ptr addrspace(3) @c
  store ptr addrspace(3) @b, ptr addrspace(3) %dst, align 4
  call void @llvm.memcpy.p3.p3.i64(ptr addrspace(3) %dst, ptr addrspace(3) @b, i64 4, i1 false)
  store i32 7, ptr addrspace(3) @b
  ret void
}

declare void @opaque(ptr addrspace(3), ptr addrspace(3))

; Both copies access the same global location. Field-specific noalias
; tags on these calls could hide that dependency.
; CHECK-LABEL: define amdgpu_kernel void @transfers(
; CHECK: call void @llvm.memcpy.p1.p3.i64({{.*}}i1 false){{$}}
; CHECK: call void @llvm.memcpy.p3.p1.i64({{.*}}i1 false){{$}}
; CHECK: call void @opaque({{.*}}){{$}}
define amdgpu_kernel void @transfers(ptr addrspace(1) %g) {
  call void @llvm.memcpy.p1.p3.i64(ptr addrspace(1) %g, ptr addrspace(3) @a, i64 4, i1 false)
  call void @llvm.memcpy.p3.p1.i64(ptr addrspace(3) @b, ptr addrspace(1) %g, i64 4, i1 false)
  call void @opaque(ptr addrspace(3) @b, ptr addrspace(3) @a)
  ret void
}

@tile = internal addrspace(3) global [256 x i32] poison, align 16

; Single-address intrinsic loads retain their LDS field tags.
; CHECK-LABEL: define amdgpu_kernel void @vector_access(
; CHECK: @llvm.amdgcn.ds.read.tr8.b64.{{.*}}!alias.scope ![[TILE:[0-9]+]], !noalias
; CHECK: @llvm.masked.load.{{.*}}!alias.scope ![[TILE]], !noalias
; CHECK: @llvm.masked.store.{{.*}}!alias.scope ![[TILE]], !noalias
define amdgpu_kernel void @vector_access(<2 x i1> %mask) {
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %ix = shl i32 %lane, 4
  %p = getelementptr i8, ptr addrspace(3) @tile, i32 %ix
  %v = call <2 x i32> @llvm.amdgcn.ds.read.tr8.b64.v2i32.p3(ptr addrspace(3) %p)
  %w = call <2 x i32> @llvm.masked.load.v2i32.p3(ptr addrspace(3) align 8 %p, <2 x i1> %mask, <2 x i32> %v)
  call void @llvm.masked.store.v2i32.p3(<2 x i32> %w, ptr addrspace(3) align 8 %p, <2 x i1> %mask)
  store i32 7, ptr addrspace(3) @b
  ret void
}

; CHECK-LABEL: define amdgpu_kernel void @indexed_vector_access(
; CHECK: call {{.*}}@llvm.masked.gather.{{.*}}!alias.scope {{.*}}!noalias
; CHECK: call void @llvm.masked.scatter.{{.*}}!alias.scope {{.*}}!noalias
; CHECK: call i32 @llvm.amdgcn.ds.append.{{.*}}!alias.scope {{.*}}!noalias
; CHECK: call i32 @llvm.amdgcn.ds.consume.{{.*}}!alias.scope {{.*}}!noalias
define amdgpu_kernel void @indexed_vector_access(<2 x i32> %ix, <2 x i1> %mask) {
  %p = getelementptr i32, ptr addrspace(3) @tile, <2 x i32> %ix
  %x = call <2 x i32> @llvm.masked.gather.v2i32.v2p3(<2 x ptr addrspace(3)> align 4 %p, <2 x i1> %mask, <2 x i32> zeroinitializer)
  call void @llvm.masked.scatter.v2i32.v2p3(<2 x i32> %x, <2 x ptr addrspace(3)> align 4 %p, <2 x i1> %mask)
  %n = call i32 @llvm.amdgcn.ds.append.p3(ptr addrspace(3) @b, i1 false)
  %m = call i32 @llvm.amdgcn.ds.consume.p3(ptr addrspace(3) @b, i1 false)
  ret void
}
