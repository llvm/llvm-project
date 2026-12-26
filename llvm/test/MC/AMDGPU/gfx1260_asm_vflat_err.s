// RUN: not llvm-mc -triple=amdgpu12.60 -filetype=null %s 2>&1 | FileCheck --check-prefix=GFX1260-ERR --implicit-check-not=error: --strict-whitespace %s

global_load_b32 v1, v[2:3], off th:TH_PREFETCH_RT_SPEC_512B
// GFX1260-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for non-prefetch instructions

global_load_b32 v1, v[2:3], off th:TH_PREFETCH_HT_NONSPEC_256B
// GFX1260-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for non-prefetch instructions

global_store_b32 v[2:3], v1, off th:TH_PREFETCH_RT_NONSPEC_512B
// GFX1260-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for non-prefetch instructions

flat_load_b32 v1, v[2:3] th:TH_PREFETCH_HT_SPEC_512B
// GFX1260-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for non-prefetch instructions

global_prefetch_b8 v[2:3], off th:TH_PREFETCH_BAD
// GFX1260-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value

global_prefetch_b8 v[2:3], off th:TH_PREFETCH_NT_RT_SPEC_512B
// GFX1260-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value

global_prefetch_b8 v[2:3], off th:TH_PREFETCH_RT_SPEC_1024B
// GFX1260-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value

flat_prefetch_b8 v[2:3] th:TH_PREFETCH_HT_NONSPEC_128B
// GFX1260-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value

global_prefetch_b8 v[2:3], off th:TH_LOAD_WB
// GFX1260-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value

global_prefetch_b8 v[2:3], off th:TH_LOAD_NT_WB
// GFX1260-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value

global_prefetch_b8 v[2:3], off th:TH_STORE_NT
// GFX1260-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for load instructions

global_prefetch_b8 v[2:3], off th:TH_STORE_LU
// GFX1260-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value

global_prefetch_b8 v[2:3], off th:TH_ATOMIC_NT
// GFX1260-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for load instructions

global_load_b32 v1, v[2:3], off th:TH_PREFETCH_RT_SPEC
// GFX1260-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for non-prefetch instructions

global_store_b32 v[2:3], v1, off th:TH_PREFETCH_NT_HT_SPEC
// GFX1260-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for non-prefetch instructions
