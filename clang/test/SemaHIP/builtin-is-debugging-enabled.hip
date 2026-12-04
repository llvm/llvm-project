// REQUIRES: amdgpu-registered-target
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -aux-triple amdgpu11.00-amd-amdhsa -fsyntax-only -verify=host %s
// RUN: %clang_cc1 -triple amdgpu11.00-amd-amdhsa -aux-triple x86_64-unknown-linux-gnu -fcuda-is-device -fsyntax-only -verify=device %s

// device-no-diagnostics

bool enabled = __builtin_is_debugging_enabled(); // host-error {{builtin is not supported on this target}}
