// Pointer + pointee mapping with the `close` map-type modifier under unified
// shared memory, where the pointer `p` and its pointee `p[0:10]` are mapped on
// SEPARATE, nested `target data` directives.
//
// Under USM the `close` modifier forces a real device allocation for the list
// item even though the memory is shared. Whenever the pointer is (newly) mapped
// alongside a device-resident pointee, it must be pointer-attached to that
// device pointee, and its original host value must be restored at the end of
// the region via shadow-pointer tracking -- otherwise the host pointer would be
// left pointing at the device allocation, and (for a close pointee) the device
// buffer would diverge from the host storage the kernel writes through the
// unattached host pointer.
//
// The pointer-attachment bookkeeping is not checked here: no attachment is
// performed for these shapes yet, so there is nothing in the debug output to look
// for. A later change in this series adds those checks along with the attachment.
//
// RUN: %libomptarget-compile-generic -DV1=1
// RUN: %libomptarget-run-generic 2>&1 \
// RUN: | %fcheck-generic -check-prefixes=V1,ALL
//
// RUN: %libomptarget-compile-generic -DV2=1
// RUN: %libomptarget-run-generic 2>&1 \
// RUN: | %fcheck-generic -check-prefixes=V2,ALL
//
// RUN: %libomptarget-compile-generic
// RUN: %libomptarget-run-generic 2>&1 \
// RUN: | %fcheck-generic -check-prefixes=V3,ALL
//
// REQUIRES: unified_shared_memory
//
// UNSUPPORTED: clang-6, clang-7, clang-8, clang-9
// UNSUPPORTED: amdgcn-amd-amdhsa
// UNSUPPORTED: nvptx64-nvidia-cuda
// UNSUPPORTED: nvptx64-nvidia-cuda-LTO
// UNSUPPORTED: intelgpu

#include <omp.h>
#include <stdio.h>

#pragma omp requires unified_shared_memory

int x[10] = {0};
int *p = &x[0];
int *p_device = NULL;
int **paddr_device = NULL;

int main() {
  printf("Before tgt: p %s p_host\n", p == &x[0] ? "==" : "!=");

#if V1
#pragma omp target data map(tofrom : p)
#elif V2
#pragma omp target data map(close, tofrom : p)
#else // V3
#pragma omp target data map(close, tofrom : p[0 : 10])
#endif
  {
#if V1
#pragma omp target data map(close, tofrom : p[0 : 10])
#elif V2
#pragma omp target data map(tofrom : p[0 : 10])
#else // V3
#pragma omp target data map(tofrom : p) map(tofrom : p[0 : 10])
#endif
    {
#pragma omp target map(present, alloc : p) map(from : p_device, paddr_device)
      {
        p_device = p;
        paddr_device = &p;
        p[0] = 111;
      }
    }
  }

  printf("In tgt: p_device %s p_host\n", p_device == &x[0] ? "==" : "!=");
  printf("In tgt: paddr_device %s &p_host\n", paddr_device == &p ? "==" : "!=");
  printf("After tgt: p %s p_host\n", p == &x[0] ? "==" : "!=");
  printf("p[0] = %d\n", x[0]);

  // When the pointee has a device allocation of its own, the pointer is
  // attached to it and its original host value is restored at the end of the
  // region.
  //
  // ALL: Before tgt: p == p_host

  // The pointer has no device storage of its own, so the pointee is kept on the
  // host path and the pointer designates it there.
  // V1: In tgt: p_device == p_host
  // V1: In tgt: paddr_device == &p_host

  // p itself is close-allocated, giving the pointer variable its own device
  // storage (so &p differs on the device); the pointee stays on the USM host
  // path, so the device pointer value equals the host address.
  // V2: In tgt: p_device == p_host
  // V2: In tgt: paddr_device != &p_host

  // The close pointee (mapped by the enclosing region) has a device allocation,
  // and p is newly mapped by the inner region. Attaching p to that allocation
  // would assign a device address to the original p, since USM otherwise shares
  // its storage; the pointee cannot give the allocation up, because it was made
  // by the enclosing region and may already have been handed to the program. So
  // p, whose mapping this construct did create, is given device storage of its
  // own (&p differs), and the attachment writes into that.
  // FIXME: expected "p_device != p_host" and "paddr_device != &p_host": p is newly
  // mapped here and the enclosing close pointee is device-resident, so p should be
  // attached to it and given storage of its own. A later change in this series
  // does that.
  // V3: In tgt: p_device == p_host
  // V3: In tgt: paddr_device == &p_host

  // The host pointer must be intact afterwards and the kernel's write must be
  // visible on the host.
  // ALL: After tgt: p == p_host

  // The kernel writes through p. Where p reaches a close allocation that nothing
  // copies back, the write is lost.
  //
  // FIXME: expected 111 in every variation. V1 and V3 lose it today, for the
  // reason above; a later change in this series keeps the pointee on the host path
  // or attaches p properly, after which all three agree.
  // V1: p[0] = 0
  // V2: p[0] = 111
  // V3: p[0] = 0
}
