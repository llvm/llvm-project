; RUN: not llc -global-isel=0 -mtriple=amdgpu12.00-- -filetype=null < %s 2>&1 | FileCheck %s --implicit-check-not=error:
; RUN: not llc -global-isel=1 -mtriple=amdgpu12.00-- -filetype=null < %s 2>&1 | FileCheck %s --implicit-check-not=error:
; RUN: not llc -global-isel=0 -mtriple=amdgpu9.42-- -filetype=null < %s 2>&1 | FileCheck -check-prefix=GFX942 %s

; Unimplemented accesses get a clean diagnostic on both selectors, not a
; selection or legalization failure, or wrong code.

; Sub-dword accesses are not implemented yet.
; CHECK: error: {{.*}}in function load_i8 {{.*}}: unsupported access of VGPR 'as memory' address space (13); only dword-aligned whole-dword loads and stores are implemented
define i8 @load_i8(ptr addrspace(13) inreg %p) {
  %x = load i8, ptr addrspace(13) %p
  ret i8 %x
}

; CHECK: error: {{.*}}in function load_i16 {{.*}}: unsupported access of VGPR 'as memory' address space (13); only dword-aligned whole-dword loads and stores are implemented
define i16 @load_i16(ptr addrspace(13) inreg %p) {
  %x = load i16, ptr addrspace(13) %p
  ret i16 %x
}

; CHECK: error: {{.*}}in function store_i8 {{.*}}: unsupported access of VGPR 'as memory' address space (13); only dword-aligned whole-dword loads and stores are implemented
define void @store_i8(ptr addrspace(13) inreg %p, i8 %v) {
  store i8 %v, ptr addrspace(13) %p
  ret void
}

; CHECK: error: {{.*}}in function store_i16 {{.*}}: unsupported access of VGPR 'as memory' address space (13); only dword-aligned whole-dword loads and stores are implemented
define void @store_i16(ptr addrspace(13) inreg %p, i16 %v) {
  store i16 %v, ptr addrspace(13) %p
  ret void
}

; So are accesses past a dword that are not whole dwords.
; CHECK: error: {{.*}}in function load_i48 {{.*}}: unsupported access of VGPR 'as memory' address space (13); only dword-aligned whole-dword loads and stores are implemented
define i48 @load_i48(ptr addrspace(13) inreg %p) {
  %x = load i48, ptr addrspace(13) %p, align 4
  ret i48 %x
}

; CHECK: error: {{.*}}in function store_v3i16 {{.*}}: unsupported access of VGPR 'as memory' address space (13); only dword-aligned whole-dword loads and stores are implemented
define void @store_v3i16(ptr addrspace(13) inreg %p, <3 x i16> %v) {
  store <3 x i16> %v, ptr addrspace(13) %p, align 4
  ret void
}

; So are the extending loads both combiners make of these.
; CHECK: error: {{.*}}in function zextload_i16 {{.*}}: unsupported access of VGPR 'as memory' address space (13); only dword-aligned whole-dword loads and stores are implemented
define i32 @zextload_i16(ptr addrspace(13) inreg %p) {
  %x = load i16, ptr addrspace(13) %p
  %z = zext i16 %x to i32
  ret i32 %z
}

; CHECK: error: {{.*}}in function sextload_i16 {{.*}}: unsupported access of VGPR 'as memory' address space (13); only dword-aligned whole-dword loads and stores are implemented
define i32 @sextload_i16(ptr addrspace(13) inreg %p) {
  %x = load i16, ptr addrspace(13) %p
  %s = sext i16 %x to i32
  ret i32 %s
}

; The index is the pointer >> 2, so an under-aligned access would silently reach
; the containing dword.
; CHECK: error: {{.*}}in function load_i32_align1 {{.*}}: unsupported access of VGPR 'as memory' address space (13); only dword-aligned whole-dword loads and stores are implemented
define i32 @load_i32_align1(ptr addrspace(13) inreg %p) {
  %x = load i32, ptr addrspace(13) %p, align 1
  ret i32 %x
}

; CHECK: error: {{.*}}in function store_i32_align1 {{.*}}: unsupported access of VGPR 'as memory' address space (13); only dword-aligned whole-dword loads and stores are implemented
define void @store_i32_align1(ptr addrspace(13) inreg %p, i32 %v) {
  store i32 %v, ptr addrspace(13) %p, align 1
  ret void
}

; An object that does not fit the registers the function can have is an
; error, like too much LDS.
; CHECK: error: {{.*}}vector registers for address space 13 objects (2049) exceeds limit (192) in function 'too_big'
define void @too_big(i32 inreg %i, i32 %v) {
  %obj = alloca [2048 x i32], align 4, addrspace(13)
  %p = getelementptr i32, ptr addrspace(13) %obj, i32 %i
  store i32 %v, ptr addrspace(13) %p
  ret void
}

; Sizes and offsets past 32 bits do not wrap around.
; CHECK: error: {{.*}}vector registers for address space 13 objects (1073741825) exceeds limit (192) in function 'huge_size'
define i32 @huge_size(i32 inreg %i, i32 %v) {
  %obj = alloca [1073741824 x i32], align 4, addrspace(13)
  %p = getelementptr i32, ptr addrspace(13) %obj, i32 %i
  store i32 7, ptr addrspace(13) %p
  %r = add i32 %v, 1
  ret i32 %r
}

; The only offset with this alignment that fits, 0, holds the argument.
; CHECK: error: {{.*}}vector registers for address space 13 objects (1073741825) exceeds limit (192) in function 'huge_align'
define void @huge_align(i32 %v) {
  %obj = alloca i32, align 4294967296, addrspace(13)
  store i32 %v, ptr addrspace(13) %obj
  ret void
}

; Without optimization the lifetime markers are dropped, so objects live through
; the whole function and cannot share registers. These two fit when optimized.
; CHECK: error: {{.*}}vector registers for address space 13 objects (241) exceeds limit (192) in function 'disjoint_lifetimes_optnone'
define void @disjoint_lifetimes_optnone(i32 inreg %i, i32 %v) noinline optnone {
  %a = alloca [120 x i32], align 4, addrspace(13)
  %b = alloca [120 x i32], align 4, addrspace(13)
  call void @llvm.lifetime.start.p13(ptr addrspace(13) %a)
  %pa = getelementptr i32, ptr addrspace(13) %a, i32 %i
  store i32 %v, ptr addrspace(13) %pa
  call void @llvm.lifetime.end.p13(ptr addrspace(13) %a)
  call void @llvm.lifetime.start.p13(ptr addrspace(13) %b)
  %pb = getelementptr i32, ptr addrspace(13) %b, i32 %i
  store i32 %v, ptr addrspace(13) %pb
  call void @llvm.lifetime.end.p13(ptr addrspace(13) %b)
  ret void
}

; The count covers every object, including those that do not fit.
; CHECK: error: {{.*}}vector registers for address space 13 objects (361) exceeds limit (192) in function 'three_too_many'
define void @three_too_many(i32 inreg %i, i32 %v) {
  %a = alloca [120 x i32], align 4, addrspace(13)
  %b = alloca [120 x i32], align 4, addrspace(13)
  %c = alloca [120 x i32], align 4, addrspace(13)
  %pa = getelementptr i32, ptr addrspace(13) %a, i32 %i
  store i32 %v, ptr addrspace(13) %pa
  %pb = getelementptr i32, ptr addrspace(13) %b, i32 %i
  store i32 %v, ptr addrspace(13) %pb
  %pc = getelementptr i32, ptr addrspace(13) %c, i32 %i
  store i32 %v, ptr addrspace(13) %pc
  ret void
}

; The callee's copy of a byval argument is on the stack, which a pointer in
; this address space cannot reach, on either side of the call.
; CHECK: error: {{.*}}in function pass_byval {{.*}}: unsupported byval argument in VGPR 'as memory' address space (13) in call to function take_byval
define void @pass_byval(i32 inreg %i, i32 %v) {
  %obj = alloca [4 x i32], align 4, addrspace(13)
  %p = getelementptr i32, ptr addrspace(13) %obj, i32 %i
  store i32 %v, ptr addrspace(13) %p
  call void @take_byval(ptr addrspace(13) byval([4 x i32]) %obj)
  ret void
}

; CHECK: error: {{.*}}in function receive_byval {{.*}}: unsupported byval argument in VGPR 'as memory' address space (13)
define i32 @receive_byval(ptr addrspace(13) byval([4 x i32]) %p, i32 inreg %i) {
  %q = getelementptr i32, ptr addrspace(13) %p, i32 %i
  %v = load i32, ptr addrspace(13) %q
  ret i32 %v
}

; Where the register file is shared with AGPRs, half of it is for VGPRs unless
; the function asks otherwise.
; GFX942: error: {{.*}}vector registers for address space 13 objects (65) exceeds limit (64) in function 'too_big_for_vgpr_half'
define amdgpu_kernel void @too_big_for_vgpr_half(i32 %v) {
  %obj = alloca [65 x i32], align 4, addrspace(13)
  store i32 %v, ptr addrspace(13) %obj
  ret void
}

declare void @take_byval(ptr addrspace(13) byval([4 x i32]))
