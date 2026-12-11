// RUN: %libomptarget-compile-generic
// RUN: env LIBOMPTARGET_INFO=1 %libomptarget-run-generic 2>&1 | \
// RUN:   %fcheck-generic -check-prefix=ARGS
// RUN: env LIBOMPTARGET_DEBUG=DumpTable %libomptarget-run-generic 2>&1 | \
// RUN:   %fcheck-generic -check-prefix=OTHER --allow-empty

// An information category has the LIBOMPTARGET_DEBUG name of the debug messages
// of the same events, so the name selects both. Debug messages are only built
// with OMPTARGET_DEBUG, so without it no "-->" debug line may be printed.
// RUN: env LIBOMPTARGET_DEBUG=Kernel %libomptarget-run-generic > %t.kernel 2>&1
// RUN: env LIBOMPTARGET_DEBUG=Mapping %libomptarget-run-generic > %t.map 2>&1
// RUN: env LIBOMPTARGET_DEBUG=DataTransfer %libomptarget-run-generic \
// RUN:   > %t.xfer 2>&1
// RUN: %fcheck-generic -check-prefixes=ARGS,KERNEL --input-file=%t.kernel
// RUN: %fcheck-generic -check-prefix=MAP --input-file=%t.map
// RUN: %fcheck-generic -check-prefix=XFER --input-file=%t.xfer
// RUN: %if libomptarget-debug %{ \
// RUN:   %fcheck-generic -check-prefix=KERNEL-DBG --input-file=%t.kernel && \
// RUN:   %fcheck-generic -check-prefix=MAP-DBG --input-file=%t.map && \
// RUN:   %fcheck-generic -check-prefix=XFER-DBG --input-file=%t.xfer %}
// RUN: %if !libomptarget-debug %{ cat %t.kernel %t.map %t.xfer | \
// RUN:   %fcheck-generic -check-prefix=REL --implicit-check-not='-->' %}

#include <stdio.h>

int main() {
  int A[64];
  int S = 3;
#pragma omp target map(tofrom : A) firstprivate(S)
  {
    A[0] = S;
  }
  return 0;
}

// ARGS: with {{[0-9]+}} arguments:
// OTHER-NOT: with {{[0-9]+}} arguments:

// KERNEL: Launching kernel {{.*}} blocks and
// KERNEL-DBG: --> Launching target execution

// MAP: Creating new map entry with
// MAP: Mapping exists with
// MAP: Removing map entry with
// MAP-DBG: --> Looking up mapping(HstPtrBegin=

// XFER: Copying data from host to device
// XFER: Copying data from device to host
// XFER-DBG: --> Synchronization complete, running post-processing

// REL: info:
