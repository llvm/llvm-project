// RUN: %clang_cc1 -emit-llvm -fopenmp -fopenmp-version=60 -disable-llvm-passes %s -o /dev/null -verify=expected

// expected-error@+2 {{cannot compile this OpenMP taskgraph directive yet}}
void a(){
  #pragma omp taskgraph
  {}
}
