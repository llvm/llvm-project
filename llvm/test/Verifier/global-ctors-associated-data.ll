; RUN: llvm-as %s -o /dev/null

target datalayout = "P1"

@g = global i8 0
@h = addrspace(3) global i8 0

define void @ctor() addrspace(1) {
  ret void
}

@llvm.global_ctors = appending global [4 x { i32, ptr addrspace(1), ptr }] [
  { i32, ptr addrspace(1), ptr } { i32 1, ptr addrspace(1) @ctor, ptr null },
  { i32, ptr addrspace(1), ptr } { i32 2, ptr addrspace(1) @ctor, ptr @g },
  { i32, ptr addrspace(1), ptr } { i32 3, ptr addrspace(1) @ctor, ptr addrspacecast (ptr addrspace(3) @h to ptr) },
  { i32, ptr addrspace(1), ptr } { i32 4, ptr addrspace(1) @ctor, ptr addrspacecast (ptr addrspace(1) @ctor to ptr) }
]
