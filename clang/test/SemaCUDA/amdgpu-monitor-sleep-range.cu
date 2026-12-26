// REQUIRES: amdgpu-registered-target
// RUN: %clang_cc1 -triple amdgpu12.50-amd-amdhsa -fcuda-is-device -x hip -fsyntax-only -verify=range,forever %s
// RUN: %clang_cc1 -triple amdgpu12.50s-amd-amdhsa -fcuda-is-device -x hip -fsyntax-only -verify=range,forever %s
// RUN: %clang_cc1 -triple amdgpu12.51-amd-amdhsa -fcuda-is-device -x hip -fsyntax-only -verify=range %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -aux-triple amdgpu12.50-amd-amdhsa -x hip -fsyntax-only -verify=range %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -aux-triple amdgpu13-amd-amdhsa -x hip -fsyntax-only -verify=range %s
// RUN: %clang_cc1 -triple amdgpu12.5-amd-amdhsa -fcuda-is-device -x hip -fsyntax-only -verify=range %s
// RUN: %clang_cc1 -triple amdgpu13-amd-amdhsa -fcuda-is-device -x hip -fsyntax-only -verify=range %s
// RUN: %clang_cc1 -triple amdgpu13.10-amd-amdhsa -fcuda-is-device -x hip -fsyntax-only -verify=range %s

#include "Inputs/cuda.h"

__device__ void monitor_sleep_range() {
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

template <unsigned short Duration> __device__ void monitor_sleep_template() {
  __builtin_amdgcn_s_monitor_sleep(Duration); // range-error {{argument value 128 is outside the valid range [0, 127]}}
}
template __device__ void monitor_sleep_template<127>();
template __device__ void monitor_sleep_template<128>(); // range-note {{in instantiation of function template specialization 'monitor_sleep_template<(unsigned short)128>' requested here}}
