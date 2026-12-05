// RUN: clang-tblgen -I %p/../../include/ %s --gen-clang-builtins | FileCheck %s
// RUN: not clang-tblgen -I %p/../../include/ %s --gen-clang-builtins -DERROR_OPTIMIZING 2>&1 | FileCheck %s --check-prefix=ERROR_OPTIMIZING
// RUN: not clang-tblgen -I %p/../../include/ %s --gen-clang-builtins -DERROR_INDEX 2>&1 | FileCheck %s --check-prefix=ERROR_INDEX
// RUN: not clang-tblgen -I %p/../../include/ %s --gen-clang-builtins -DERROR_NEGATIVE_INDEX 2>&1 | FileCheck %s --check-prefix=ERROR_NEGATIVE_INDEX
// RUN: not clang-tblgen -I %p/../../include/ %s --gen-clang-builtins -DERROR_VARIADIC 2>&1 | FileCheck %s --check-prefix=ERROR_VARIADIC
// RUN: not clang-tblgen -I %p/../../include/ %s --gen-clang-builtins -DERROR_NOT_POINTER 2>&1 | FileCheck %s --check-prefix=ERROR_NOT_POINTER
// RUN: not clang-tblgen -I %p/../../include/ %s --gen-clang-builtins -DERROR_NOT_INTEGER 2>&1 | FileCheck %s --check-prefix=ERROR_NOT_INTEGER
// RUN: not clang-tblgen -I %p/../../include/ %s --gen-clang-builtins -DERROR_DUPLICATE 2>&1 | FileCheck %s --check-prefix=ERROR_DUPLICATE

include "clang/Basic/BuiltinsBase.td"

// CHECK-LABEL: static constexpr char BuiltinStringsStorage[] =
// CHECK-NEXT:    "\0"
// CHECK-NEXT:    "__builtin_one_pointer\0"
// CHECK-NEXT:    "ic*zcC*.\0"
// CHECK-NEXT:    "nN:0:<2>Z<0:1>\0"
// CHECK-NEXT:    "__builtin_two_pointers\0"
// CHECK-NEXT:    "v*v*vC*z\0"
// CHECK-NEXT:    "nZ<0:2,1:2>\0"
// CHECK-NEXT:    ;

def : Builtin {
// CHECK-LABEL: #ifdef GET_BUILTIN_INFOS
// CHECK-NEXT: Builtin::Info{Builtin::Info::StrOffsets{1 /* __builtin_one_pointer */, 23 /* ic*zcC*. */, 32 /* nN:0:<2>Z<0:1> */, 0}, HeaderDesc::NO_HEADER, ALL_LANGUAGES},
  let Prototype = "int(char*, size_t, const char*, ...)";
  let Spellings = ["__builtin_one_pointer"];
  let Attributes = [NoThrow, NonNull<NonOptimizing, [2]>,
                    NonNullIfNonZero<NonOptimizing, 0, 1>];
}

def : Builtin {
// CHECK-NEXT: Builtin::Info{Builtin::Info::StrOffsets{47 /* __builtin_two_pointers */, 70 /* v*v*vC*z */, 79 /* nZ<0:2,1:2> */, 0}, HeaderDesc::NO_HEADER, ALL_LANGUAGES},
  let Prototype = "void*(void*, const void*, size_t)";
  let Spellings = ["__builtin_two_pointers"];
  let Attributes = [NoThrow, NonNullIfNonZero<NonOptimizing, 0, 2>,
                    NonNullIfNonZero<NonOptimizing, 1, 2>];
}

#ifdef ERROR_OPTIMIZING
def : Builtin {
// ERROR_OPTIMIZING: :[[# @LINE - 1]]:1: error: NonNullIfNonZero only supports NonOptimizing
  let Prototype = "int(char*, size_t)";
  let Spellings = ["__builtin_error_optimizing"];
  let Attributes = [NonNullIfNonZero<Optimizing, 0, 1>];
}
#endif

#ifdef ERROR_INDEX
def : Builtin {
// ERROR_INDEX: :[[# @LINE - 1]]:1: error: NonNullIfNonZero index 2 out of bounds
  let Prototype = "int(char*, size_t)";
  let Spellings = ["__builtin_error_index"];
  let Attributes = [NonNullIfNonZero<NonOptimizing, 0, 2>];
}
#endif

#ifdef ERROR_NEGATIVE_INDEX
def : Builtin {
// ERROR_NEGATIVE_INDEX: :[[# @LINE - 1]]:1: error: NonNullIfNonZero index -1 out of bounds
  let Prototype = "int(char*, size_t)";
  let Spellings = ["__builtin_error_negative_index"];
  let Attributes = [NonNullIfNonZero<NonOptimizing, -1, 1>];
}
#endif

#ifdef ERROR_VARIADIC
def : Builtin {
// ERROR_VARIADIC: :[[# @LINE - 1]]:1: error: NonNullIfNonZero index 2 out of bounds
  let Prototype = "int(char*, size_t, ...)";
  let Spellings = ["__builtin_error_variadic"];
  let Attributes = [NonNullIfNonZero<NonOptimizing, 0, 2>];
}
#endif

#ifdef ERROR_NOT_POINTER
def : Builtin {
// ERROR_NOT_POINTER: :[[# @LINE - 1]]:1: error: NonNullIfNonZero argument 1 must be a pointer
  let Prototype = "int(char*, size_t)";
  let Spellings = ["__builtin_error_not_pointer"];
  let Attributes = [NonNullIfNonZero<NonOptimizing, 1, 0>];
}
#endif

#ifdef ERROR_NOT_INTEGER
def : Builtin {
// ERROR_NOT_INTEGER: :[[# @LINE - 1]]:1: error: NonNullIfNonZero argument 1 must be an integer
  let Prototype = "void*(void*, const void*, size_t)";
  let Spellings = ["__builtin_error_not_integer"];
  let Attributes = [NonNullIfNonZero<NonOptimizing, 0, 1>];
}
#endif

#ifdef ERROR_DUPLICATE
def : Builtin {
// ERROR_DUPLICATE: :[[# @LINE - 1]]:1: error: duplicate NonNullIfNonZero for argument 0
  let Prototype = "int(char*, size_t, size_t)";
  let Spellings = ["__builtin_error_duplicate"];
  let Attributes = [NonNullIfNonZero<NonOptimizing, 0, 1>,
                    NonNullIfNonZero<NonOptimizing, 0, 2>];
}
#endif
