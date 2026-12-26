// RUN: %clangxx_host -gdwarf-5 -o %t %s
// RUN: %lldb %t \
// RUN:   -o "expr alignof(MemberAligned)" \
// RUN:   -o "expr alignof(AlignedInt)" \
// RUN:   -o exit | FileCheck %s

// Check DW_AT_alignment of a member.
struct MemberAligned {
  char c;
  alignas(32) char d;
} g_member_aligned;
static_assert(alignof(MemberAligned) == 32);

// CHECK:      (lldb) expr alignof(MemberAligned)
// CHECK-NEXT: ${{.*}} = 32

// Check DW_AT_alignment of a typedef.
typedef int AlignedInt __attribute__((aligned(16)));
AlignedInt g_aligned_int;
static_assert(alignof(AlignedInt) == 16);

// CHECK:      (lldb) expr alignof(AlignedInt)
// CHECK-NEXT: ${{.*}} = 16

int main() {}
