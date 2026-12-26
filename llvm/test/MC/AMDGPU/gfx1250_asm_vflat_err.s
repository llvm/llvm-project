// RUN: not llvm-mc -triple=amdgpu12.50 -filetype=null %s 2>&1 | FileCheck --check-prefix=GFX1250-ERR --implicit-check-not=error: --strict-whitespace %s

global_load_b96 v[1:3], v[0:1], off
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid operand for instruction

flat_load_b32 v5, v[2:3] scale_offset
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: scale_offset is not supported for this instruction
// GFX1250-ERR-NEXT:{{^}}flat_load_b32 v5, v[2:3] scale_offset
// GFX1250-ERR-NEXT:{{^}}                         ^

flat_load_b32 v5, v[2:3] offset:32 scale_offset
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: scale_offset is not supported for this instruction
// GFX1250-ERR-NEXT:{{^}}flat_load_b32 v5, v[2:3] offset:32 scale_offset
// GFX1250-ERR-NEXT:{{^}}                                   ^

flat_store_b32 v[2:3], v5 scale_offset
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: scale_offset is not supported for this instruction
// GFX1250-ERR-NEXT:{{^}}flat_store_b32 v[2:3], v5 scale_offset
// GFX1250-ERR-NEXT:{{^}}                          ^

flat_atomic_add v[2:3], v2 scale_offset
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: scale_offset is not supported for this instruction
// GFX1250-ERR-NEXT:{{^}}flat_atomic_add v[2:3], v2 scale_offset
// GFX1250-ERR-NEXT:{{^}}                           ^

global_load_b32 v5, v[2:3], off offset:32 scale_offset
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: scale_offset is not supported for this instruction
// GFX1250-ERR-NEXT:{{^}}global_load_b32 v5, v[2:3], off offset:32 scale_offset
// GFX1250-ERR-NEXT:{{^}}                                          ^

global_store_b32 v[2:3], v5, off offset:32 scale_offset
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: scale_offset is not supported for this instruction
// GFX1250-ERR-NEXT:{{^}}global_store_b32 v[2:3], v5, off offset:32 scale_offset
// GFX1250-ERR-NEXT:{{^}}                                           ^

global_atomic_add v[2:3], v2, off scale_offset
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: scale_offset is not supported for this instruction
// GFX1250-ERR-NEXT:{{^}}global_atomic_add v[2:3], v2, off scale_offset
// GFX1250-ERR-NEXT:{{^}}                                  ^

global_load_addtid_b32 v5, s[2:3] scale_offset
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: scale_offset is not supported for this instruction
// GFX1250-ERR-NEXT:{{^}}global_load_addtid_b32 v5, s[2:3] scale_offset
// GFX1250-ERR-NEXT:{{^}}                                  ^

global_store_addtid_b32 v5, s[2:3] scale_offset
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: scale_offset is not supported for this instruction
// GFX1250-ERR-NEXT:{{^}}global_store_addtid_b32 v5, s[2:3] scale_offset
// GFX1250-ERR-NEXT:{{^}}                                   ^

scratch_load_b32 v5, off, s1 scale_offset
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: scale_offset is not supported for this instruction
// GFX1250-ERR-NEXT:{{^}}scratch_load_b32 v5, off, s1 scale_offset
// GFX1250-ERR-NEXT:{{^}}                             ^

scratch_load_b32 v5, off, off offset:32 scale_offset
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: scale_offset is not supported for this instruction
// GFX1250-ERR-NEXT:{{^}}scratch_load_b32 v5, off, off offset:32 scale_offset
// GFX1250-ERR-NEXT:{{^}}                                        ^

global_store_async_from_lds_b8 v[2:3], v1, off th:TH_LOAD_BYPASS scope:SCOPE_SYS
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for store instructions

global_store_async_from_lds_b8 v1, v2, s[2:3] th:TH_LOAD_NT_HT scope:SCOPE_DEV
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for store instructions

global_store_async_from_lds_b32 v[2:3], v1, off th:TH_LOAD_BYPASS scope:SCOPE_SYS
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for store instructions

global_store_async_from_lds_b32 v1, v2, s[2:3] th:TH_LOAD_NT_HT scope:SCOPE_DEV
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for store instructions

global_store_async_from_lds_b64 v[2:3], v1, off th:TH_LOAD_BYPASS scope:SCOPE_SYS
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for store instructions

global_store_async_from_lds_b64 v1, v2, s[2:3] th:TH_LOAD_NT_HT scope:SCOPE_DEV
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for store instructions

global_store_async_from_lds_b128 v[2:3], v1, off th:TH_LOAD_BYPASS scope:SCOPE_SYS
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for store instructions

global_store_async_from_lds_b128 v1, v2, s[2:3] th:TH_LOAD_NT_HT scope:SCOPE_DEV
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for store instructions

global_load_async_to_lds_b8 v1, v[2:3], off th:TH_STORE_BYPASS scope:SCOPE_SYS
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for load instructions

global_load_async_to_lds_b8 v1, v2, s[2:3] th:TH_STORE_NT_HT scope:SCOPE_DEV
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for load instructions

global_load_async_to_lds_b32 v1, v[2:3], off th:TH_STORE_BYPASS scope:SCOPE_SYS
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for load instructions

global_load_async_to_lds_b32 v1, v2, s[2:3] th:TH_STORE_NT_HT scope:SCOPE_DEV
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for load instructions

global_load_async_to_lds_b64 v1, v[2:3], off th:TH_STORE_BYPASS scope:SCOPE_SYS
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for load instructions

global_load_async_to_lds_b64 v1, v2, s[2:3] th:TH_STORE_NT_HT scope:SCOPE_DEV
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for load instructions

global_load_async_to_lds_b128 v1, v[2:3], off th:TH_STORE_BYPASS scope:SCOPE_SYS
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for load instructions

global_load_async_to_lds_b128 v1, v2, s[2:3] th:TH_STORE_NT_HT scope:SCOPE_DEV
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for load instructions

cluster_load_async_to_lds_b8 v1, v[2:3], off th:TH_STORE_BYPASS scope:SCOPE_SYS
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for load instructions

cluster_load_async_to_lds_b8 v1, v2, s[2:3] th:TH_STORE_NT_HT scope:SCOPE_DEV
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for load instructions

cluster_load_async_to_lds_b32 v1, v[2:3], off th:TH_STORE_BYPASS scope:SCOPE_SYS
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for load instructions

cluster_load_async_to_lds_b32 v1, v2, s[2:3] th:TH_STORE_NT_HT scope:SCOPE_DEV
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for load instructions

cluster_load_async_to_lds_b64 v1, v[2:3], off th:TH_STORE_BYPASS scope:SCOPE_SYS
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for load instructions

cluster_load_async_to_lds_b64 v1, v2, s[2:3] th:TH_STORE_NT_HT scope:SCOPE_DEV
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for load instructions

cluster_load_async_to_lds_b128 v1, v[2:3], off th:TH_STORE_BYPASS scope:SCOPE_SYS
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for load instructions

cluster_load_async_to_lds_b128 v1, v2, s[2:3] th:TH_STORE_NT_HT scope:SCOPE_DEV
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for load instructions

flat_atomic_swap_b32 v1, v2, s[2:3] scale_offset th:TH_ATOMIC_RETURN
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: th:TH_ATOMIC_RETURN requires a destination operand

flat_atomic_swap_b32 v0, v1, v2, s[2:3] scale_offset
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: instruction must use th:TH_ATOMIC_RETURN

global_load_b32 v1, v[2:3], off th:TH_PREFETCH_RT_SPEC
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for non-prefetch instructions

global_load_b32 v1, v[2:3], off th:TH_PREFETCH_HT_NONSPEC
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for non-prefetch instructions

global_store_b32 v[2:3], v1, off th:TH_PREFETCH_RT_NONSPEC
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for non-prefetch instructions

global_prefetch_b8 v[2:3], off th:TH_PREFETCH_RT_SPEC_256B
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: th value is not supported on this GPU

global_prefetch_b8 v[2:3], off th:TH_PREFETCH_RT_NONSPEC_256B
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: th value is not supported on this GPU

global_prefetch_b8 v[2:3], off th:TH_PREFETCH_HT_SPEC_256B
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: th value is not supported on this GPU

global_prefetch_b8 v[2:3], off th:TH_PREFETCH_HT_NONSPEC_256B
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: th value is not supported on this GPU

global_prefetch_b8 v[2:3], off th:TH_PREFETCH_RT_SPEC_512B
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: th value is not supported on this GPU

global_prefetch_b8 v[2:3], off th:TH_PREFETCH_RT_NONSPEC_512B
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: th value is not supported on this GPU

global_prefetch_b8 v[2:3], off th:TH_PREFETCH_HT_SPEC_512B
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: th value is not supported on this GPU

global_prefetch_b8 v[2:3], off th:TH_PREFETCH_HT_NONSPEC_512B
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: th value is not supported on this GPU

flat_prefetch_b8 v[2:3] th:TH_PREFETCH_RT_SPEC_256B
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: th value is not supported on this GPU

flat_prefetch_b8 v[2:3] th:TH_PREFETCH_RT_NONSPEC_256B
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: th value is not supported on this GPU

flat_prefetch_b8 v[2:3] th:TH_PREFETCH_HT_SPEC_256B
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: th value is not supported on this GPU

flat_prefetch_b8 v[2:3] th:TH_PREFETCH_HT_NONSPEC_256B
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: th value is not supported on this GPU

flat_prefetch_b8 v[2:3] th:TH_PREFETCH_RT_SPEC_512B
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: th value is not supported on this GPU

flat_prefetch_b8 v[2:3] th:TH_PREFETCH_RT_NONSPEC_512B
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: th value is not supported on this GPU

flat_prefetch_b8 v[2:3] th:TH_PREFETCH_HT_SPEC_512B
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: th value is not supported on this GPU

flat_prefetch_b8 v[2:3] th:TH_PREFETCH_HT_NONSPEC_512B
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: th value is not supported on this GPU

global_prefetch_b8 v[2:3], off th:TH_LOAD_WB
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value

global_prefetch_b8 v[2:3], off th:TH_LOAD_NT_WB
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value

global_prefetch_b8 v[2:3], off th:TH_STORE_NT
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for load instructions

global_prefetch_b8 v[2:3], off th:TH_STORE_LU
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value

global_prefetch_b8 v[2:3], off th:TH_ATOMIC_NT
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value for load instructions

global_prefetch_b8 v[2:3], off th:TH_PREFETCH_BAD
// GFX1250-ERR: :[[@LINE-1]]:{{[0-9]+}}: error: invalid th value
