add_libc_fuzzer(
  uint_fuzz
  SRCS
    uint_fuzz.cpp
  DEPENDS
    libc.src.__support.big_int
)

add_libc_fuzzer(
  hashtable_fuzz
  SRCS
    hashtable_fuzz.cpp
  DEPENDS
    libc.src.__support.HashTable.table
)

add_libc_fuzzer(
  hashtable_opt_fuzz
  SRCS
    hashtable_fuzz.cpp
  DEPENDS
    libc.hdr.types.ENTRY
    libc.src.__support.HashTable.table
  COMPILE_OPTIONS
    -D__LIBC_EXPLICIT_SIMD_OPT
)

add_libc_fuzzer(
  scalable_simd_fuzz
  SRCS
    scalable_simd_fuzz.cpp
  DEPENDS
    libc.hdr.func.free
    libc.hdr.func.malloc
    libc.hdr.stdint_proxy
    libc.hdr.types.size_t
    libc.src.__support.CPP.algorithm
    libc.src.__support.CPP.bit
    libc.src.__support.CPP.scalable_simd
)

add_libc_fuzzer(
  weak_avl_fuzz
  SRCS
    weak_avl_fuzz.cpp
  DEPENDS
    libc.src.__support.weak_avl
    libc.src.__support.CPP.optional
)

# TODO: FreeListHeap uses the _end symbol which conflicts with the _end symbol
# defined by GPU start.cpp files so for now we exclude this fuzzer on GPU.
if(LLVM_LIBC_FULL_BUILD AND NOT LIBC_TARGET_OS_IS_GPU)
  add_libc_fuzzer(
    freelist_heap_fuzz
    SRCS
      freelist_heap_fuzz.cpp
    DEPENDS
      libc.src.__support.freelist_heap
  )
  # Same fuzzer, but with the heap rotating between several free stores, so
  # that both configurations get covered by a single build.
  add_libc_fuzzer(
    freelist_heap_rotation_fuzz
    SRCS
      freelist_heap_fuzz.cpp
    COMPILE_OPTIONS
      -DLIBC_COPT_BAREMETAL_HEAP_ENABLE_FREESTORE_ROTATION
    DEPENDS
      libc.src.__support.freelist_heap
  )
  # TODO(#119995): Remove this once sccache on Windows no longer requires
  # the use of -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded.
  get_fq_target_name(freelist_heap_fuzz freelist_heap_fuzz_target_name)
  get_fq_target_name(freelist_heap_rotation_fuzz
    freelist_heap_rotation_fuzz_target_name)
  set_target_properties(
    ${freelist_heap_fuzz_target_name}
    ${freelist_heap_rotation_fuzz_target_name}
    PROPERTIES
      MSVC_DEBUG_INFORMATION_FORMAT ""
  )
endif()
