// xUN: %clang_cc1 -fsyntax-only -triple amdgpu11.00-- -verify=ALL,GFX11 %s
// RUN: %clang_cc1 -fsyntax-only -triple amdgpu12.00-- -verify=ALL,GFX12,GFX1200 %s
// RUN: %clang_cc1 -fsyntax-only -triple amdgpu12.60-- -verify=ALL,GFX12,GFX1260 %s

void test(int x) {
  // ALL-error@+1 {{argument to '__builtin_amdgcn_s_wait_event' must be a constant integer}}
  __builtin_amdgcn_s_wait_event(x);

  // GFX11-expected-no-diagnostics
  // GFX12-warning@+3 {{event mask has no effect for target}}
  // GFX1200-note@+2 {{valid mask value is 2 for export_ready}}
  // GFX1260-note@+1 {{valid mask values are 2 for export_ready, 4 for early_dispatch_released, or 6 for both events}}
  __builtin_amdgcn_s_wait_event(0); // 0 does nothing on gfx12

  // GFX11-expected-no-diagnostics
  // GFX12-warning@+3 {{event mask has no effect for target}}
  // GFX1200-note@+2 {{valid mask value is 2 for export_ready}}
  // GFX1260-note@+1 {{valid mask values are 2 for export_ready, 4 for early_dispatch_released, or 6 for both events}}
  __builtin_amdgcn_s_wait_event(1); // 1 does nothing on gfx11

  __builtin_amdgcn_s_wait_event(2); // expected-no-diagnostics

  // ALL-warning@+3 {{event mask has no effect for target}}
  // GFX1200-note@+2 {{valid mask value is 2 for export_ready}}
  // GFX1260-note@+1 {{valid mask values are 2 for export_ready, 4 for early_dispatch_released, or 6 for both events}}
  __builtin_amdgcn_s_wait_event(3);

  // GFX1200-warning@+2 {{event mask has no effect for target}}
  // GFX1200-note@+1 {{valid mask value is 2 for export_ready}}
  __builtin_amdgcn_s_wait_event(4);

  // ALL-warning@+3 {{event mask has no effect for target}}
  // GFX1200-note@+2 {{valid mask value is 2 for export_ready}}
  // GFX1260-note@+1 {{valid mask values are 2 for export_ready, 4 for early_dispatch_released, or 6 for both events}}
  __builtin_amdgcn_s_wait_event(5);

  // GFX1200-warning@+2 {{event mask has no effect for target}}
  // GFX1200-note@+1 {{valid mask value is 2 for export_ready}}
  __builtin_amdgcn_s_wait_event(6);

  // ALL-warning@+3 {{event mask has no effect for target}}
  // GFX1200-note@+2 {{valid mask value is 2 for export_ready}}
  // GFX1260-note@+1 {{valid mask values are 2 for export_ready, 4 for early_dispatch_released, or 6 for both events}}
  __builtin_amdgcn_s_wait_event(7);

  // ALL-warning@+3 {{event mask has no effect for target}}
  // GFX1200-note@+2 {{valid mask value is 2 for export_ready}}
  // GFX1260-note@+1 {{valid mask values are 2 for export_ready, 4 for early_dispatch_released, or 6 for both events}}
  __builtin_amdgcn_s_wait_event(-1);
}
