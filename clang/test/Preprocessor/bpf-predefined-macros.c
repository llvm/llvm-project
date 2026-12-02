// RUN: %clang -E -target bpfel -mcpu=v1 -x c -o - %s | FileCheck -check-prefix=CHECK -check-prefix=CPU_NO %s
// RUN: %clang -E -target bpfeb -mcpu=v1 -x c -o - %s | FileCheck -check-prefix=CHECK -check-prefix=CPU_NO %s
// RUN: %clang -E -target bpfel -mcpu=v1 -x c -o - %s | FileCheck -check-prefix=CHECK -check-prefix=CPU_V1 %s
// RUN: %clang -E -target bpfel -mcpu=v2 -x c -o - %s | FileCheck -check-prefix=CHECK -check-prefix=CPU_V2 %s
// RUN: %clang -E -target bpfel -mcpu=v3 -x c -o - %s | FileCheck -check-prefix=CHECK -check-prefix=CPU_V3 %s
// RUN: %clang -E -target bpfel -mcpu=v4 -x c -o - %s | FileCheck -check-prefix=CHECK -check-prefix=CPU_V4 %s
// RUN: %clang -E -target bpfel -mcpu=v5 -x c -o - %s | FileCheck -check-prefix=CHECK -check-prefix=CPU_V5 %s
// RUN: %clang -E -target bpfel -mcpu=generic -x c -o - %s | FileCheck -check-prefix=CHECK -check-prefix=CPU_GENERIC %s
// RUN: %clang -E -target bpfel -mcpu=probe -x c -o - %s | FileCheck -check-prefix=CHECK -check-prefix=CPU_PROBE %s

#ifdef __bpf__
int b;
#endif
#ifdef __BPF__
int c;
#endif
#ifdef bpf
int d;
#endif
#ifdef __BPF_CPU_VERSION__
int e;
#endif
#if __BPF_CPU_VERSION__ == 0
int f;
#endif
#if __BPF_CPU_VERSION__ == 1
int g;
#endif
#if __BPF_CPU_VERSION__ == 2
int h;
#endif
#if __BPF_CPU_VERSION__ == 3
int i;
#endif
#if __BPF_CPU_VERSION__ == 4
int j;
#endif
#if __BPF_CPU_VERSION__ == 5
int aa;
#endif
#ifdef __BPF_FEATURE_JMP_EXT
int k;
#endif
#ifdef __BPF_FEATURE_JMP32
int l;
#endif
#ifdef __BPF_FEATURE_ALU32
int m;
#endif
#ifdef __BPF_FEATURE_LDSX
int n;
#endif
#ifdef __BPF_FEATURE_MOVSX
int o;
#endif
#ifdef __BPF_FEATURE_BSWAP
int p;
#endif
#ifdef __BPF_FEATURE_SDIV_SMOD
int q;
#endif
#ifdef __BPF_FEATURE_GOTOL
int r;
#endif
#ifdef __BPF_FEATURE_ST
int s;
#endif
#ifdef __BPF_FEATURE_ADDR_SPACE_CAST
int t;
#endif
#ifdef __BPF_FEATURE_MAY_GOTO
int u;
#endif
#ifdef __BPF_FEATURE_LOAD_ACQ_STORE_REL
int v;
#endif
#ifdef __BPF_FEATURE_GOTOX
int w;
#endif
#ifdef __BPF_FEATURE_ATOMIC_MEM_ORDERING
int x;
#endif
#ifdef __BPF_FEATURE_STACK_ARGUMENT
int y;
#endif
#ifdef __BPF_FEATURE_UNWIND
int z;
#endif
#ifdef __BPF_FEATURE_HMUL
int ab;
#endif
#if __BPF_CPU_VERSION__ < 5 && defined(__BPF_FEATURE_HMUL)
#error HMUL requires CPU v5 or later
#endif
#ifdef __BPF_FEATURE_ENUM_PRESERVE_ACCESS_INDEX
int ac;
#endif
#ifdef __BPF_FEATURE_PSO_CORE
int ad;
#endif

// CHECK: int b;
// CHECK: int c;
// CHECK-NOT: int d;
// CHECK: int e;

// CPU_NO: int g;

// CPU_V1: int g;

// CPU_V2: int h;
// CPU_V2: int k;

// CPU_V3: int i;
// CPU_V3: int k;
// CPU_V3: int l;
// CPU_V3: int m;

// CPU_V4: int j;
// CPU_V4: int k;
// CPU_V4: int l;
// CPU_V4: int m;
// CPU_V4: int n;
// CPU_V4: int o;
// CPU_V4: int p;
// CPU_V4: int q;
// CPU_V4: int r;
// CPU_V4: int s;

// CPU_V5: int aa;
// CPU_V5: int k;
// CPU_V5: int l;
// CPU_V5: int m;
// CPU_V5: int n;
// CPU_V5: int o;
// CPU_V5: int p;
// CPU_V5: int q;
// CPU_V5: int r;
// CPU_V5: int s;

// CPU_V1: int t;
// CPU_V2: int t;
// CPU_V3: int t;
// CPU_V4: int t;
// CPU_V5: int t;

// CPU_V1: int u;
// CPU_V2: int u;
// CPU_V3: int u;
// CPU_V4: int u;
// CPU_V5: int u;

// CPU_V4: int v;
// CPU_V4: int w;
// CPU_V5: int v;
// CPU_V5: int w;

// CPU_V1: int x;
// CPU_V2: int x;
// CPU_V3: int x;
// CPU_V4: int x;
// CPU_V5: int x;

// CPU_V1: int y;
// CPU_V2: int y;
// CPU_V3: int y;
// CPU_V4: int y;
// CPU_V5: int y;

// CPU_V1: int z;
// CPU_V2: int z;
// CPU_V3: int z;
// CPU_V4: int z;
// CPU_V5: int z;

// CPU_V5: int ab;

// CPU_V1: int ac;
// CPU_V2: int ac;
// CPU_V3: int ac;
// CPU_V4: int ac;
// CPU_V5: int ac;

// CPU_V1: int ad;
// CPU_V2: int ad;
// CPU_V3: int ad;
// CPU_V4: int ad;
// CPU_V5: int ad;

// CPU_GENERIC: int g;
// CPU_GENERIC: int ac;
// CPU_GENERIC: int ad;

// CPU_PROBE: int f;
// CPU_PROBE: int ac;
// CPU_PROBE: int ad;
