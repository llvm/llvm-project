; RUN: llc -filetype=asm -mtriple=dxil-pc-shadermodel6.3-library -O0 -debug-pass=Structure < %s -o /dev/null 2>&1 | grep -v "Verify generated machine code" | FileCheck %s --check-prefixes=CHECK,CHECK-SCALAR,CHECK-ASM
; RUN: llc -filetype=asm -mtriple=dxil-pc-shadermodel6.3-library -O1 -debug-pass=Structure < %s -o /dev/null 2>&1 | grep -v "Verify generated machine code" | FileCheck %s --check-prefixes=CHECK,CHECK-SCALAR,CHECK-O1,CHECK-ASM
; RUN: llc -filetype=asm -mtriple=dxil-pc-shadermodel6.9-library -O0 -debug-pass=Structure < %s -o /dev/null 2>&1 | grep -v "Verify generated machine code" | FileCheck %s --check-prefixes=CHECK,CHECK-VECTOR,CHECK-ASM
; RUN: llc -filetype=obj -mtriple=dxil-pc-shadermodel6.3-library -O0 -debug-pass=Structure < %s -o /dev/null 2>&1 | grep -v "Verify generated machine code" | FileCheck %s --check-prefixes=CHECK,CHECK-SCALAR,CHECK-OBJ
; RUN: llc -filetype=obj -mtriple=dxil-pc-shadermodel6.3-library -O1 -debug-pass=Structure < %s -o /dev/null 2>&1 | grep -v "Verify generated machine code" | FileCheck %s --check-prefixes=CHECK,CHECK-SCALAR,CHECK-O1,CHECK-OBJ

; REQUIRES: asserts

; CHECK-LABEL: Pass Arguments:
; CHECK-NEXT: Target Library Information
; CHECK-NEXT: Runtime Library Function Analysis
; CHECK-NEXT: Target Pass Configuration
; CHECK-NEXT: Machine Module Information
; CHECK-NEXT: Target Transform Information
; CHECK-NEXT: DXIL Resource Type Analysis
; CHECK-O1-NEXT: Assumption Cache Tracker
; CHECK-OBJ-NEXT: Machine Branch Probability Analysis
; CHECK-OBJ-NEXT: Create Garbage Collector Module Metadata

; CHECK-NEXT: ModulePass Manager
; CHECK-NEXT:   FunctionPass Manager
; CHECK-NEXT:     Strip convergence intrinsics and operand bundles
; CHECK-NEXT:   DXIL Finalize Linkage
; CHECK-O1-NEXT: Dead Global Elimination
; CHECK-NEXT:   DXIL Memory Intrinsic Elimination
; CHECK-NEXT:   DXIL CBuffer Access
; CHECK-NEXT:   FunctionPass Manager
; CHECK-NEXT:     DXIL Remove Unused Resources
; CHECK-NEXT:     DXIL Resource Access
; CHECK-NEXT:   DXIL Intrinsic Expansion
; CHECK-SCALAR-NEXT:   DXIL Data Scalarization
; CHECK-SCALAR-NEXT: FunctionPass Manager
; CHECK-SCALAR-NEXT:   Dominator Tree Construction
; CHECK-SCALAR-NEXT:   Scalarize vector operations
; CHECK-VECTOR-NOT:  Scalarize vector operations
; CHECK-NEXT:   DXIL Array Flattener
; CHECK-NEXT:   FunctionPass Manager
; CHECK-NEXT:     Dominator Tree Construction
; CHECK-NEXT:     DXIL Forward Handle Accesses
; CHECK-O1-NEXT:  Dominator Tree Construction
; CHECK-O1-NEXT:  Basic Alias Analysis (stateless AA impl)
; CHECK-O1-NEXT:  Function Alias Analysis Results
; CHECK-O1-NEXT:  Post-Dominator Tree Construction
; CHECK-O1-NEXT:  Memory SSA
; CHECK-O1-NEXT:  Cycle Info Analysis
; CHECK-O1-NEXT:  Dead Store Elimination
; CHECK-NEXT:     DXIL Legalizer
; CHECK-NEXT:   DXIL Resource Binding Analysis
; CHECK-NEXT:   DXIL Resource Implicit Binding
; CHECK-NEXT:   DXIL Resources Analysis
; CHECK-NEXT:   DXIL Module Metadata analysis
; CHECK-NEXT:   DXIL Semantic Signature Analysis
; CHECK-NEXT:   DXIL Shader Flag Analysis
; CHECK-NEXT:   DXIL Root Signature Analysis
; CHECK-NEXT:   DXIL Translate Metadata
; CHECK-NEXT:   DXIL Post Optimization Validation
; CHECK-NEXT:   DXIL Op Lowering
; CHECK-NEXT:   DXIL Prepare Module
; CHECK-NEXT:   DXIL Debug Info

; CHECK-ASM-NEXT: DXIL Pretty Printer

; CHECK-OBJ-NEXT: DXIL Embedder
; CHECK-OBJ-NEXT: DXContainer Global Emitter
; CHECK-OBJ-NEXT: DirectX PDB Emitter
; CHECK-OBJ-NEXT: FunctionPass Manager
; CHECK-OBJ-NEXT:   Lazy Machine Block Frequency Analysis
; CHECK-OBJ-NEXT:   Machine Optimization Remark Emitter
; CHECK-OBJ-NEXT:   DXIL Assembly Printer
