; RUN: not llc -global-isel=0 -mtriple=amdgpu13.10-- -filetype=obj -o /dev/null < %s 2>&1 | FileCheck %s --implicit-check-not=error: --implicit-check-not="LLVM ERROR"
; RUN: not llc -global-isel=1 -mtriple=amdgpu13.10-- -filetype=obj -o /dev/null < %s 2>&1 | FileCheck %s --implicit-check-not=error: --implicit-check-not="LLVM ERROR"

; CHECK: error: {{.*}}in function load {{.*}}: unsupported access of VGPR 'as memory' address space (13); indirect VGPR access is not implemented for this target
define i32 @load(ptr addrspace(13) inreg %p) {
  %x = load i32, ptr addrspace(13) %p
  ret i32 %x
}

; CHECK: error: {{.*}}in function store {{.*}}: unsupported access of VGPR 'as memory' address space (13); indirect VGPR access is not implemented for this target
define void @store(ptr addrspace(13) inreg %p, i32 %v) {
  store i32 %v, ptr addrspace(13) %p
  ret void
}

; CHECK: error: {{.*}}in function load_v13p3 {{.*}}: unsupported access of VGPR 'as memory' address space (13); indirect VGPR access is not implemented for this target
define <13 x ptr addrspace(3)> @load_v13p3(ptr addrspace(13) inreg %p) {
  %v = load <13 x ptr addrspace(3)>, ptr addrspace(13) %p, align 4
  ret <13 x ptr addrspace(3)> %v
}

; CHECK: error: {{.*}}in function load_v2i1056 {{.*}}: unsupported access of VGPR 'as memory' address space (13); indirect VGPR access is not implemented for this target
define <2 x i1056> @load_v2i1056(ptr addrspace(13) inreg %p) {
  %x = load <2 x i1056>, ptr addrspace(13) %p, align 4
  ret <2 x i1056> %x
}
