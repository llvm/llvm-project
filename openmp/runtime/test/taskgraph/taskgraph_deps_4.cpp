// clang-format off
// RUN: %clangXX %flags %openmp_flags -fopenmp-version=60 %s -o %t && env KMP_TASKGRAPH_TRACE=1 %libomp-run 2>&1 | FileCheck %s

// REQUIRES: omp_taskgraph_experimental

int main()
{
  int deps[4];
  #pragma omp parallel
  {
    #pragma omp single
    {
      for (int i = 0; i < 2; i++)
      {
        #pragma omp taskgraph
        {
          #pragma omp task depend(out: deps[0], deps[1])
          { }
          #pragma omp task depend(out: deps[2], deps[3])
          { }
          #pragma omp task depend(inout: deps[0])
          { }
          #pragma omp task depend(inout: deps[1])
          { }
          #pragma omp task depend(inout: deps[2])
          { }
          #pragma omp task depend(inout: deps[3])
          { }
          #pragma omp task depend(in: deps[0], deps[2], deps[3])
          { }
          #pragma omp task depend(in: deps[0], deps[1])
          { }
          #pragma omp task depend(in: deps[3])
          { }
        }
      }
    }
  }
  return 0;
}

// This dependence graph is irreducible (it has no series-parallel
// decomposition), so the whole residual tangle is carved into a single
// TASKGRAPH_REGION_IRREDUCIBLE container whose children (the nine task arms)
// carry explicit intra edges rather than being nested into parallel/sequential
// regions.
// CHECK:      Processed taskgraph 0x[[#%x,GRAPHPTR:]] (graph_id 0):
// CHECK-NEXT: irreducible {
// CHECK-NEXT: {{^ +}}3 -> [0] node: 0x{{[[:xdigit:]]+}} -> 1{{$}}
// CHECK-NEXT: {{^ +}}0, 2 -> [1] node: 0x{{[[:xdigit:]]+}}{{$}}
// CHECK-NEXT: {{^ +}}3 -> [2] node: 0x{{[[:xdigit:]]+}} -> 6, 1{{$}}
// CHECK-NEXT: {{^ +}}[3] node: 0x{{[[:xdigit:]]+}} -> 2, 0{{$}}
// CHECK-NEXT: {{^ +}}5 -> [4] node: 0x{{[[:xdigit:]]+}}{{$}}
// CHECK-NEXT: {{^ +}}8 -> [5] node: 0x{{[[:xdigit:]]+}} -> 6, 4{{$}}
// CHECK-NEXT: {{^ +}}5, 7, 2 -> [6] node: 0x{{[[:xdigit:]]+}}{{$}}
// CHECK-NEXT: {{^ +}}8 -> [7] node: 0x{{[[:xdigit:]]+}} -> 6{{$}}
// CHECK-NEXT: {{^ +}}[8] node: 0x{{[[:xdigit:]]+}} -> 7, 5{{$}}
// CHECK-NEXT: }
// CHECK-NEXT: Replay taskgraph 0x[[#GRAPHPTR]] from task 0x{{[[:xdigit:]]+}}
