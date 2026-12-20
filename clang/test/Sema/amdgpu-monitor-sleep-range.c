// REQUIRES: amdgpu-registered-target
// RUN: %clang_cc1 -triple amdgpu12.50-amd-amdhsa -x c -fsyntax-only -verify=range,forever %s
// RUN: %clang_cc1 -triple amdgpu12.50-amd-amdhsa -x cl -fsyntax-only -verify=range,forever %s
// RUN: %clang_cc1 -triple amdgpu12.5-amd-amdhsa -x c -fsyntax-only -verify=range %s
// RUN: %clang_cc1 -triple amdgpu12.5-amd-amdhsa -x cl -fsyntax-only -verify=range %s
// RUN: %clang_cc1 -triple amdgpu13-amd-amdhsa -x c -fsyntax-only -verify=range %s
// RUN: %clang_cc1 -triple amdgpu13-amd-amdhsa -x cl -fsyntax-only -verify=range %s

void monitor_sleep_range(void) {
  __builtin_amdgcn_s_monitor_sleep(0);
  __builtin_amdgcn_s_monitor_sleep(127);
  __builtin_amdgcn_s_monitor_sleep(128); // range-error {{argument value 128 is outside the valid range [0, 127]}}
  __builtin_amdgcn_s_monitor_sleep(200); // range-error {{argument value 200 is outside the valid range [0, 127]}}
  __builtin_amdgcn_s_monitor_sleep(32767); // range-error {{argument value 32767 is outside the valid range [0, 127]}}
  __builtin_amdgcn_s_monitor_sleep(0x8000); // forever-error {{sleep forever is not supported on this target}}
  __builtin_amdgcn_s_monitor_sleep(0x807f); // forever-error {{sleep forever is not supported on this target}}
  __builtin_amdgcn_s_monitor_sleep(0x8080); // range-error {{argument value 32896 is outside the valid range [32768, 32895]}}
  __builtin_amdgcn_s_monitor_sleep(0xffff); // range-error {{argument value 65535 is outside the valid range [32768, 32895]}}
}
