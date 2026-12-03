// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -DARRAY_ALIGN=8 -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple nvptx64-nvidia-cuda -aux-triple x86_64-pc-windows-msvc -DARRAY_ALIGN=8 -fcuda-is-device -fsyntax-only -verify %s
// RUN: %clang_cc1 -fexperimental-new-constant-interpreter -triple x86_64-pc-windows-msvc -DARRAY_ALIGN=8 -fsyntax-only -verify %s
// RUN: %clang_cc1 -fexperimental-new-constant-interpreter -triple nvptx64-nvidia-cuda -aux-triple x86_64-pc-windows-msvc -DARRAY_ALIGN=8 -fcuda-is-device -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple amdgpu11.00-amd-amdhsa -aux-triple x86_64-pc-windows-msvc -DARRAY_ALIGN=8 -fcuda-is-device -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fclang-abi-compat=22 -DARRAY_ALIGN=16 -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple amdgpu11.00-amd-amdhsa -aux-triple x86_64-pc-windows-msvc -fclang-abi-compat=22 -DARRAY_ALIGN=16 -fcuda-is-device -fsyntax-only -verify=stack %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -DARRAY_ALIGN=16 -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple nvptx64-nvidia-cuda -aux-triple x86_64-unknown-linux-gnu -DARRAY_ALIGN=16 -fcuda-is-device -fsyntax-only -verify=stack %s

// expected-no-diagnostics

#define DEVICE __attribute__((device))

extern DEVICE char external[16];
extern DEVICE char forward[16];
DEVICE char defined[16];
static DEVICE char local_definition[16];
__attribute__((constant)) char constant_array[16];
alignas(16) DEVICE char explicitly_aligned[16];

// The host alignment rule applies to a declaration and to its definition.
template <auto Ptr> struct KernelArg {
  int tag;
  char payload[__builtin_is_aligned(Ptr, ARRAY_ALIGN) ? 32 : 8];
  int tail;
};
static_assert(sizeof(KernelArg<external>) == 40);
static_assert(__builtin_offsetof(KernelArg<defined>, tail) == 36);
static_assert(__builtin_is_aligned(constant_array, ARRAY_ALIGN));
static_assert(__builtin_is_aligned(local_definition, ARRAY_ALIGN));
static_assert(__builtin_is_aligned(explicitly_aligned, 16));
static_assert(__builtin_is_aligned(forward, ARRAY_ALIGN));
DEVICE char forward[16];
static_assert(__builtin_is_aligned(forward, ARRAY_ALIGN));

DEVICE short scalar;
static_assert(__builtin_is_aligned(&scalar, alignof(short)));

__attribute__((global)) void kernel(KernelArg<defined>) {
  __attribute__((shared)) char shared_array[16];
  static_assert(__builtin_is_aligned(shared_array, ARRAY_ALIGN));
  static_assert(!__builtin_constant_p(
      __builtin_is_aligned(shared_array, ARRAY_ALIGN * 2)));
  alignas(4) __attribute__((shared)) char explicit_shared[16];
  static_assert(__builtin_is_aligned(explicit_shared, 4));
}

constexpr char constexpr_array[16] = {};
static_assert(__builtin_is_aligned(constexpr_array, ARRAY_ALIGN));

struct WithConstexprArray {
  static constexpr char member_array[16] = {};
};
static_assert(__builtin_is_aligned(WithConstexprArray::member_array, ARRAY_ALIGN));

char host_array[16];
static_assert(__builtin_is_aligned(host_array, ARRAY_ALIGN));

__attribute__((host, device)) void hd_fn() {
  static constexpr char local_static_array[16] = {};
  static_assert(__builtin_is_aligned(local_static_array, ARRAY_ALIGN));

#if ARRAY_ALIGN == 16
  // Automatic arrays follow the current target's alignment rules.
  char local_array[16];
  // stack-error@+2 {{static assertion expression is not an integral constant expression}}
  // stack-note@+1 {{cannot constant evaluate whether run-time alignment is at least 16}}
  static_assert(__builtin_is_aligned(local_array, ARRAY_ALIGN));
#endif
}
