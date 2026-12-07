// RUN: %libomptarget-compile-generic -fopenmp-version=60 && \
// RUN: env LIBOMPTARGET_TASKGRAPH_TRACE=1 \
// RUN:   %libomptarget-run-generic 2>&1 | %fcheck-generic

// REQUIRES: omp_taskgraph_experimental

// The data plan of a graph whose target region maps an array section through a
// pointer member, as dumped when the graph is finalized.  The struct and the
// section are separate ranges, and the attach entry names both: the pointer's
// place in the struct's range and the pointee's in the section's.  The attach
// operation follows the leaf's copies in and precedes its launch.

#include <stdio.h>
#include <stdlib.h>

struct Vec {
  int Len;
  int *Data;
};

int main(void) {
  struct Vec V;
  V.Len = 16;
  V.Data = (int *)malloc(V.Len * sizeof(int));
  for (int I = 0; I < V.Len; ++I)
    V.Data[I] = I;

  for (int It = 0; It < 3; ++It) {
#pragma omp taskgraph
    {
#pragma omp target map(to : V) map(tofrom : V.Data[0 : V.Len])
      V.Data[1] += V.Len;
    }
  }

  // CHECK-LABEL: Target graph plan:
  // CHECK: Ranges:
  // CHECK-NEXT: Id: 0, Host addr: 0x{{[0-9a-f]+}}, Size: 64{{$}}
  // CHECK-NEXT: Id: 1, Host addr: 0x{{[0-9a-f]+}}, Size: 16{{$}}
  // CHECK: attach staging buffer size: 8{{$}}
  // CHECK: Graph 0x{{[0-9a-f]+}}:
  // CHECK-NEXT: target {
  // CHECK-NEXT: args {
  // CHECK-NEXT: 0/0: mapped (range: 1, offset: 0, size: 16, in (perimeter))
  // CHECK-NEXT: 1/1: mapped (range: 0, offset: 0, size: 64, in (perimeter), out (perimeter))
  // CHECK-NEXT: 2/2: attach (ptr-range: 1, offset: 8, size: 8, ptee-range: 0, ptee-offset: 0, staging-offset: 0)
  // CHECK-NEXT: 3/3: literal (0)
  // CHECK-NEXT: }
  // CHECK-NEXT: ops {
  // CHECK-NEXT: 0: copy-in (arg: 0)
  // CHECK-NEXT: 1: copy-in (arg: 1)
  // CHECK-NEXT: 2: attach (arg: 2)
  // CHECK-NEXT: 3: launch
  // CHECK-NEXT: 4: copy-out (arg: 1)
  // CHECK-NEXT: }
  // CHECK-NEXT: }
  //
  // CHECK: Data[1] = 49
  printf("Data[1] = %d\n", V.Data[1]);
  free(V.Data);
  return 0;
}
