// REQUIRES: amdgpu-registered-target, x86-registered-target, symlinks
//
// The driver sees a symlink, but the frontend overlay gives the two spellings
// different headers.
// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: ln -s %t/sdk/include/hipccl %t/sdk/include/libhipcxx
// RUN: sed -e 's|TEST_DIR|%/t|g' %t/overlay.in > %t/overlay.yaml
// RUN: %clang -fsyntax-only --target=x86_64-unknown-linux-gnu --rocm-path=%t/sdk -nogpulib -ivfsoverlay %t/overlay.yaml %t/kernel.hip

//--- kernel.hip
#include <hipccl-only.h>
#include <legacy-only.h>

//--- sdk/include/hipccl/hipccl-only.h
// Present only in the HIPCCL layout.

//--- remapped-legacy/legacy-only.h
// Present only in the remapped legacy layout.

//--- overlay.in
{
  'version': 0,
  'redirecting-with': 'redirect-only',
  'roots': [
    {
      'name': 'TEST_DIR/sdk/include/libhipcxx',
      'type': 'directory-remap',
      'external-contents': 'TEST_DIR/remapped-legacy'
    },
    {
      'name': 'TEST_DIR/sdk/include/hipccl',
      'type': 'directory-remap',
      'external-contents': 'TEST_DIR/sdk/include/hipccl'
    },
    {
      'name': 'TEST_DIR/kernel.hip',
      'type': 'file',
      'external-contents': 'TEST_DIR/kernel.hip'
    }
  ]
}
