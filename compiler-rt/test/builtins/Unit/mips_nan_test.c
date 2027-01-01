// RUN: %clang_builtins %s %librt -o %t && %run %t
// REQUIRES: target=mips{{.*}}
// REQUIRES: librt_has_addsf3, librt_has_adddf3, librt_has_mulsf3
// REQUIRES: librt_has_muldf3, librt_has_divdf3, librt_has_truncdfsf2

// Check the NaNs produced by the soft-float routines for both MIPS NaN
// encodings. Without -mnan=2008 the leading significand bit is clear for a
// quiet NaN, and the results must match libgcc.

#include <inttypes.h>
#include <stdio.h>

#include "fp_test.h"
#include "int_lib.h"

COMPILER_RT_ABI float __addsf3(float a, float b);
COMPILER_RT_ABI double __adddf3(double a, double b);
COMPILER_RT_ABI float __mulsf3(float a, float b);
COMPILER_RT_ABI double __muldf3(double a, double b);
COMPILER_RT_ABI double __divdf3(double a, double b);
COMPILER_RT_ABI float __truncdfsf2(double a);
#if defined(CRT_HAS_TF_MODE) && defined(CRT_HAS_IEEE_TF)
COMPILER_RT_ABI tf_float __addtf3(tf_float a, tf_float b);
COMPILER_RT_ABI double __trunctfdf2(tf_float a);
#endif

#if defined(CRT_HAS_LEGACY_NAN)
#  define NAN32 0x7fbfffffU
#  define NAN64 UINT64_C(0x7ff7ffffffffffff)
#else
#  define NAN32 0x7fc00000U
#  define NAN64 UINT64_C(0x7ff8000000000000)
#endif

static int check32(const char *what, float x, uint32_t expected) {
  uint32_t rep = toRep32(x);
  if (rep == expected)
    return 0;
  printf("error: %s = %08" PRIx32 ", expected %08" PRIx32 "\n", what, rep,
         expected);
  return 1;
}

static int check64(const char *what, double x, uint64_t expected) {
  uint64_t rep = toRep64(x);
  if (rep == expected)
    return 0;
  printf("error: %s = %016" PRIx64 ", expected %016" PRIx64 "\n", what, rep,
         expected);
  return 1;
}

int main(void) {
  int status = 0;
  const float inf32 = fromRep32(0x7f800000U);
  const float one32 = fromRep32(0x3f800000U);
  const double one64 = fromRep64(UINT64_C(0x3ff0000000000000));

  // Invalid operations produce the default NaN.
  status |=
      check32("inf + -inf", __addsf3(inf32, fromRep32(0xff800000U)), NAN32);
  status |= check32("0 * inf", __mulsf3(fromRep32(0), inf32), NAN32);
  status |= check64("0 / 0", __divdf3(fromRep64(0), fromRep64(0)), NAN64);

#if defined(CRT_HAS_LEGACY_NAN)
  // A quiet NaN is returned unchanged.
  status |=
      check32("qnan + 1", __addsf3(fromRep32(0x7f800001U), one32), 0x7f800001U);
  // A signaling NaN is quieted by clearing the leading bit, keeping the sign
  // and payload.
  status |=
      check32("snan + 1", __addsf3(fromRep32(0xffc00001U), one32), 0xff800001U);
  status |= check64("1 * snan",
                    __muldf3(one64, fromRep64(UINT64_C(0x7ff8000000000001))),
                    UINT64_C(0x7ff0000000000001));
  // A signaling NaN with no payload becomes the default NaN.
  status |=
      check32("-snan + 1", __addsf3(fromRep32(0xffc00000U), one32), NAN32);
  status |=
      check64("snan + 1",
              __adddf3(fromRep64(UINT64_C(0x7ff8000000000000)), one64), NAN64);
  // Truncation keeps the payload when some is left.
  status |= check32("trunc qnan",
                    __truncdfsf2(fromRep64(UINT64_C(0xfff4000000000000))),
                    0xffa00000U);
  status |= check32("trunc snan",
                    __truncdfsf2(fromRep64(UINT64_C(0x7ffc000000000000))),
                    0x7fa00000U);
  status |=
      check32("trunc snan no payload",
              __truncdfsf2(fromRep64(UINT64_C(0xfff8000000000000))), NAN32);
  status |=
      check32("trunc qnan low payload",
              __truncdfsf2(fromRep64(UINT64_C(0x7ff0000000000001))), NAN32);
  // With two NaN operands, the result is the default NaN if either is
  // signaling, or else the first one.
  status |=
      check32("qnan + snan",
              __addsf3(fromRep32(0x7f800001U), fromRep32(0x7fc00005U)), NAN32);
  status |=
      check32("snan + qnan",
              __addsf3(fromRep32(0xffc00005U), fromRep32(0x7f800001U)), NAN32);
  status |= check32("qnan + qnan",
                    __addsf3(fromRep32(0xff800001U), fromRep32(0x7f800002U)),
                    0xff800001U);
  status |= check64("qnan * snan",
                    __muldf3(fromRep64(UINT64_C(0x7ff0000000000001)),
                             fromRep64(UINT64_C(0x7ff8000000000005))),
                    NAN64);
  status |= check64("qnan / qnan",
                    __divdf3(fromRep64(UINT64_C(0x7ff0000000000003)),
                             fromRep64(UINT64_C(0x7ff0000000000002))),
                    UINT64_C(0x7ff0000000000003));
#else
  status |=
      check32("qnan + 1", __addsf3(fromRep32(0x7fc00001U), one32), 0x7fc00001U);
  status |=
      check32("snan + 1", __addsf3(fromRep32(0xff800001U), one32), 0xffc00001U);
  status |= check64("1 * snan",
                    __muldf3(one64, fromRep64(UINT64_C(0x7ff0000000000001))),
                    UINT64_C(0x7ff8000000000001));
  status |= check32("trunc nan",
                    __truncdfsf2(fromRep64(UINT64_C(0xfff4000000000000))),
                    0xffe00000U);
  // With two NaN operands, the result is the first one, quieted.
  status |= check32("qnan + snan",
                    __addsf3(fromRep32(0x7fc00001U), fromRep32(0x7f800005U)),
                    0x7fc00001U);
  status |= check32("snan + qnan",
                    __addsf3(fromRep32(0xff800005U), fromRep32(0x7fc00001U)),
                    0xffc00005U);
  status |= check64("snan * qnan",
                    __muldf3(fromRep64(UINT64_C(0x7ff0000000000005)),
                             fromRep64(UINT64_C(0x7ff8000000000001))),
                    UINT64_C(0x7ff8000000000005));
#endif

#if defined(CRT_HAS_TF_MODE) && defined(CRT_HAS_IEEE_TF)
  {
    const tf_float inf128 = fromRep128(UINT64_C(0x7fff000000000000), 0);
    const tf_float ninf128 = fromRep128(UINT64_C(0xffff000000000000), 0);
    __uint128_t rep = toRep128(__addtf3(inf128, ninf128));
#  if defined(CRT_HAS_LEGACY_NAN)
    __uint128_t expected =
        ((__uint128_t)UINT64_C(0x7fff7fffffffffff) << 64) | ~UINT64_C(0);
#  else
    __uint128_t expected = (__uint128_t)UINT64_C(0x7fff800000000000) << 64;
#  endif
    if (rep != expected) {
      printf("error: tf inf + -inf = %016" PRIx64 "%016" PRIx64 "\n",
             (uint64_t)(rep >> 64), (uint64_t)rep);
      status |= 1;
    }
#  if defined(CRT_HAS_LEGACY_NAN)
    status |= check64("trunctfdf2 snan",
                      __trunctfdf2(fromRep128(UINT64_C(0x7fff800000000000), 0)),
                      NAN64);
    rep = toRep128(__addtf3(fromRep128(UINT64_C(0x7fff000000000000), 1),
                            fromRep128(UINT64_C(0x7fff800000000000), 5)));
    if (rep != expected) {
      printf("error: tf qnan + snan = %016" PRIx64 "%016" PRIx64 "\n",
             (uint64_t)(rep >> 64), (uint64_t)rep);
      status |= 1;
    }
#  endif
  }
#endif

  return status;
}
