// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fpack-struct=1 \
// RUN:   -DEXPECTED_STRUCT_SIZE=5 -DEXPECTED_ALIGNED_OFFSET=1 -verify=max %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fpack-struct=2 \
// RUN:   -DEXPECTED_STRUCT_SIZE=6 -DEXPECTED_ALIGNED_OFFSET=2 -verify=max %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fpack-struct -DPACK_ALL \
// RUN:   -DEXPECTED_STRUCT_SIZE=5 -DEXPECTED_ALIGNED_OFFSET=4 -verify=all %s

// max-no-diagnostics

struct s0 {
       int x;
       char c;
};

int t0[sizeof(struct s0) == EXPECTED_STRUCT_SIZE ?: -1];

// -fpack-struct=N limits the alignment of every field, even an aligned one.
// -fpack-struct packs every struct and union, as if declared with
// __attribute__((packed)), so an aligned field keeps its alignment. Both are
// what GCC does.
struct aligned_field {
  char c;
  int i __attribute__((aligned(4)));
};

_Static_assert(__builtin_offsetof(struct aligned_field, i) ==
                   EXPECTED_ALIGNED_OFFSET, "");

#ifdef PACK_ALL
union u {
  char c;
  int i;
};

_Static_assert(_Alignof(union u) == 1, "");

// As in GCC, #pragma pack has no effect with -fpack-struct.
#pragma pack(push, 2) // all-warning {{#pragma pack has no effect with -fpack-struct; ignored}}
struct pragma_pack {
  char c;
  int i;
};
#pragma pack(pop) // all-warning {{#pragma pack has no effect with -fpack-struct; ignored}}

_Static_assert(sizeof(struct pragma_pack) == 5, "");
#endif
