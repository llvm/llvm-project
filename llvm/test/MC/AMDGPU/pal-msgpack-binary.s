// Check that binary values in PAL metadata survive assembly, including base64
// containing "//", which is a comment outside of a quoted string.

// RUN: llvm-mc -triple=amdgcn--amdpal -mcpu=gfx1100 %s | FileCheck %s
// RUN: llvm-mc -triple=amdgcn--amdpal -mcpu=gfx1100 %s | llvm-mc -triple=amdgcn--amdpal -mcpu=gfx1100 | FileCheck %s
// RUN: llvm-mc -filetype=obj -triple=amdgcn--amdpal -mcpu=gfx1100 %s | llvm-readobj --notes - | FileCheck %s

// CHECK:      amdpal.pipelines:
// CHECK-NEXT:   - .api_create_info: !!binary "AA=="
// CHECK-NEXT:     .empty: !!binary ''
// CHECK-NEXT:     .name: !!binary "AAAA//8="

	.amdgpu_pal_metadata
---
amdpal.pipelines:
  - .api_create_info: !!binary "AA=="
    .empty: !!binary ''
    .name: !!binary "AAAA//8="
...
	.end_amdgpu_pal_metadata
