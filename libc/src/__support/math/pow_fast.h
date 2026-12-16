//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Fast implementation header for double-precision pow(x, y).
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_POW_FAST_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_POW_FAST_H

#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/double_double.h"
#include "src/__support/FPUtil/except_value_utils.h"
#include "src/__support/FPUtil/multiply_add.h"
#include "src/__support/FPUtil/nearest_integer.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/macros/properties/cpu_features.h"
#include "src/__support/math/common_constants.h"
#include "src/__support/math/exp_constants.h"
#include "src/__support/math/pow_utils.h"
#include "src/__support/sign.h"

namespace LIBC_NAMESPACE_DECL {

namespace math {
namespace double_eval {

LIBC_INLINE_VAR constexpr fputil::DoubleDouble LOG2_R_DD[128] = {
    {0.0, 0.0},
    {-0x1.19b14945cf6bap-44, 0x1.72c7ba21p-7},
    {-0x1.95539356f93dcp-43, 0x1.743ee862p-6},
    {0x1.abe0a48f83604p-43, 0x1.184b8e4c5p-5},
    {0x1.635577970e04p-43, 0x1.77394c9d9p-5},
    {-0x1.401fbaaa67e3cp-45, 0x1.d6ebd1f2p-5},
    {-0x1.5b1799ceaeb51p-43, 0x1.1bb32a6008p-4},
    {0x1.7c407050799bfp-43, 0x1.4c560fe688p-4},
    {0x1.da6339da288fcp-43, 0x1.7d60496cf8p-4},
    {0x1.be4f6f22dbbadp-43, 0x1.960caf9ab8p-4},
    {-0x1.c760bc9b188c4p-45, 0x1.c7b528b71p-4},
    {0x1.164e932b2d51cp-44, 0x1.f9c95dc1dp-4},
    {0x1.924ae921f7ecap-45, 0x1.097e38ce6p-3},
    {-0x1.6d25a5b8a19b2p-44, 0x1.22dadc2ab4p-3},
    {0x1.e50a1644ac794p-43, 0x1.3c6fb650ccp-3},
    {0x1.f34baa74a7942p-43, 0x1.494f863b8cp-3},
    {-0x1.8f7aac147fdc1p-46, 0x1.633a8bf438p-3},
    {0x1.f84be19cb9578p-43, 0x1.7046031c78p-3},
    {-0x1.66cccab240e9p-46, 0x1.8a8980abfcp-3},
    {-0x1.3f7a55cd2af4cp-47, 0x1.97c1cb13c8p-3},
    {0x1.3458cde69308cp-43, 0x1.b2602497d4p-3},
    {-0x1.667f21fa8423fp-44, 0x1.bfc67a8p-3},
    {0x1.d2fe4574e09b9p-47, 0x1.dac22d3e44p-3},
    {0x1.367bde40c5e6dp-43, 0x1.e857d3d36p-3},
    {0x1.d45da26510033p-46, 0x1.01d9bbcfa6p-2},
    {-0x1.7204f55bbf90dp-44, 0x1.08bce0d96p-2},
    {-0x1.d4f1b95e0ff45p-43, 0x1.169c05364p-2},
    {0x1.c20d74c0211bfp-44, 0x1.1d982c9d52p-2},
    {0x1.ad89a083e072ap-43, 0x1.249cd2b13cp-2},
    {0x1.cd0cb4492f1bcp-43, 0x1.32bfee370ep-2},
    {-0x1.2101a9685c779p-47, 0x1.39de8e155ap-2},
    {0x1.9451cd394fe8dp-43, 0x1.4106017c3ep-2},
    {0x1.661e393a16b95p-44, 0x1.4f6fbb2cecp-2},
    {-0x1.c6d8d86531d56p-44, 0x1.56b22e6b58p-2},
    {0x1.c1c885adb21d3p-43, 0x1.5dfdcf1eeap-2},
    {0x1.3bb5921006679p-45, 0x1.6552b49986p-2},
    {0x1.1d406db502403p-43, 0x1.6cb0f6865cp-2},
    {0x1.55a63e278bad5p-43, 0x1.7b89f02cf2p-2},
    {-0x1.66ae2a7ada553p-49, 0x1.8304d90c12p-2},
    {-0x1.66cccab240e9p-45, 0x1.8a8980abfcp-2},
    {-0x1.62404772a151dp-45, 0x1.921800924ep-2},
    {0x1.ac9bca36fd02ep-44, 0x1.99b072a96cp-2},
    {0x1.4bc302ffa76fbp-43, 0x1.a8ff97181p-2},
    {0x1.01fea1ec47c71p-43, 0x1.b0b67f4f46p-2},
    {-0x1.f20203b3186a6p-43, 0x1.b877c57b1cp-2},
    {-0x1.2642415d47384p-45, 0x1.c043859e3p-2},
    {-0x1.bc76a2753b99bp-50, 0x1.c819dc2d46p-2},
    {-0x1.da93ae3a5f451p-43, 0x1.cffae611aep-2},
    {-0x1.50e785694a8c6p-43, 0x1.d7e6c0abc4p-2},
    {0x1.c56138c894641p-43, 0x1.dfdd89d586p-2},
    {0x1.5669df6a2b592p-43, 0x1.e7df5fe538p-2},
    {-0x1.ea92d9e0e8ac2p-48, 0x1.efec61b012p-2},
    {0x1.a0331af2e6feap-43, 0x1.f804ae8d0cp-2},
    {0x1.9518ce032f41dp-48, 0x1.0014332bep-1},
    {-0x1.b3b3864c60011p-44, 0x1.042bd4b9a8p-1},
    {-0x1.103e8f00d41c8p-45, 0x1.08494c66b9p-1},
    {0x1.65be75cc3da17p-43, 0x1.0c6caaf0c5p-1},
    {0x1.3676289cd3dd4p-43, 0x1.1096015deep-1},
    {-0x1.41dfc7d7c3321p-43, 0x1.14c560fe69p-1},
    {0x1.e0cda8bd74461p-44, 0x1.18fadb6e2dp-1},
    {0x1.2a606046ad444p-44, 0x1.1d368296b5p-1},
    {0x1.f9ea977a639cp-43, 0x1.217868b0c3p-1},
    {-0x1.50520a377c7ecp-45, 0x1.25c0a0463cp-1},
    {0x1.6e3cb71b554e7p-47, 0x1.2a0f3c3407p-1},
    {-0x1.4275f1035e5e8p-48, 0x1.2e644fac05p-1},
    {-0x1.4275f1035e5e8p-48, 0x1.2e644fac05p-1},
    {-0x1.979a5db68721dp-45, 0x1.32bfee370fp-1},
    {0x1.1ee969a95f529p-43, 0x1.37222bb707p-1},
    {0x1.bb4b69336b66ep-43, 0x1.3b8b1c68fap-1},
    {0x1.d5e6a8a4fb059p-45, 0x1.3ffad4e74fp-1},
    {0x1.3106e404cabb7p-44, 0x1.44716a2c08p-1},
    {0x1.3106e404cabb7p-44, 0x1.44716a2c08p-1},
    {-0x1.9bcaf1aa4168ap-43, 0x1.48eef19318p-1},
    {0x1.1646b761c48dep-44, 0x1.4d7380dcc4p-1},
    {0x1.2f0c0bfe9dbecp-43, 0x1.51ff2e3021p-1},
    {0x1.29904613e33cp-43, 0x1.5692101d9bp-1},
    {0x1.1d406db502403p-44, 0x1.5b2c3da197p-1},
    {0x1.1d406db502403p-44, 0x1.5b2c3da197p-1},
    {-0x1.125d6cbcd1095p-44, 0x1.5fcdce2728p-1},
    {-0x1.bd9b32266d92cp-43, 0x1.6476d98adap-1},
    {0x1.54243b21709cep-44, 0x1.6927781d93p-1},
    {0x1.54243b21709cep-44, 0x1.6927781d93p-1},
    {-0x1.ce60916e52e91p-44, 0x1.6ddfc2a79p-1},
    {0x1.f1f5ae718f241p-43, 0x1.729fd26b7p-1},
    {-0x1.6eb9612e0b4f3p-43, 0x1.7767c12968p-1},
    {-0x1.6eb9612e0b4f3p-43, 0x1.7767c12968p-1},
    {0x1.fed21f9cb2cc5p-43, 0x1.7c37a9227ep-1},
    {0x1.7f5dc57266758p-43, 0x1.810fa51bf6p-1},
    {0x1.7f5dc57266758p-43, 0x1.810fa51bf6p-1},
    {0x1.5b338360c2ae2p-43, 0x1.85efd062c6p-1},
    {-0x1.96fc8f4b56502p-43, 0x1.8ad846cf37p-1},
    {-0x1.96fc8f4b56502p-43, 0x1.8ad846cf37p-1},
    {-0x1.bdc81c4db3134p-44, 0x1.8fc924c89bp-1},
    {0x1.36c101ee1344p-43, 0x1.94c287492cp-1},
    {0x1.36c101ee1344p-43, 0x1.94c287492cp-1},
    {0x1.e41fa0a62e6aep-44, 0x1.99c48be206p-1},
    {-0x1.d97ee9124773bp-46, 0x1.9ecf50bf44p-1},
    {-0x1.d97ee9124773bp-46, 0x1.9ecf50bf44p-1},
    {-0x1.3f94e00e7d6bcp-46, 0x1.a3e2f4ac44p-1},
    {-0x1.6879fa00b120ap-43, 0x1.a8ff971811p-1},
    {-0x1.6879fa00b120ap-43, 0x1.a8ff971811p-1},
    {0x1.1659d8e2d7d38p-44, 0x1.ae255819fp-1},
    {0x1.1e5e0ae0d3f8ap-43, 0x1.b35458761dp-1},
    {0x1.1e5e0ae0d3f8ap-43, 0x1.b35458761dp-1},
    {0x1.484a15babcf88p-43, 0x1.b88cb9a2abp-1},
    {0x1.484a15babcf88p-43, 0x1.b88cb9a2abp-1},
    {0x1.871a7610e40bdp-45, 0x1.bdce9dcc96p-1},
    {-0x1.2d90e5edaeceep-43, 0x1.c31a27dd01p-1},
    {-0x1.2d90e5edaeceep-43, 0x1.c31a27dd01p-1},
    {-0x1.5dd31d962d373p-43, 0x1.c86f7b7ea5p-1},
    {-0x1.5dd31d962d373p-43, 0x1.c86f7b7ea5p-1},
    {-0x1.9ad57391924a7p-43, 0x1.cdcebd2374p-1},
    {-0x1.3167ccc538261p-44, 0x1.d338120a6ep-1},
    {-0x1.3167ccc538261p-44, 0x1.d338120a6ep-1},
    {0x1.c7a4ff65ddbc9p-45, 0x1.d8aba045bp-1},
    {0x1.c7a4ff65ddbc9p-45, 0x1.d8aba045bp-1},
    {-0x1.f9ab3cf74babap-44, 0x1.de298ec0bbp-1},
    {-0x1.f9ab3cf74babap-44, 0x1.de298ec0bbp-1},
    {0x1.52842c1c1e586p-43, 0x1.e3b20546f5p-1},
    {0x1.52842c1c1e586p-43, 0x1.e3b20546f5p-1},
    {0x1.3c6764fc87b4ap-48, 0x1.e9452c8a71p-1},
    {0x1.3c6764fc87b4ap-48, 0x1.e9452c8a71p-1},
    {-0x1.a0976c0a2827dp-44, 0x1.eee32e2aedp-1},
    {-0x1.a0976c0a2827dp-44, 0x1.eee32e2aedp-1},
    {-0x1.a45314dc4fc42p-43, 0x1.f48c34bd1fp-1},
    {-0x1.a45314dc4fc42p-43, 0x1.f48c34bd1fp-1},
    {0x1.ef5d00e390ap-44, 0x1.fa406bd244p-1},
    {0.0, 1.0},
};

LIBC_INLINE double pow(double x, double y) {
  using namespace common_constants_internal;
  using namespace pow_internal;
  using FPBits = fputil::FPBits<double>;

  FPBits xbits(x), ybits(y);
  uint64_t x_u = xbits.uintval();
  uint64_t y_a = ybits.abs().uintval();

  double e_x = static_cast<double>(xbits.get_exponent());
  uint64_t x_mant = xbits.get_mantissa();
  bool is_neg = false;
  double sign_d = 1.0;

  if (LIBC_UNLIKELY(y_a <= Y_LOWER_BOUND || y_a >= Y_UPPER_BOUND ||
                    x_u == FPBits::one().uintval() ||
                    x_u >= FPBits::inf().uintval() ||
                    x_u < FPBits::min_normal().uintval())) {
    ExceptionalResult r = check_exceptional_cases(x, y);
    if (LIBC_LIKELY(r.state == 0))
      return r.val;
    e_x = r.val;
    x_mant = r.state & FPBits::FRACTION_MASK;
    is_neg = (r.state & EXCEPTIONAL_NEG_BIT) != 0;
    sign_d = is_neg ? -1.0 : 1.0;
  }

  // x^y = 2^( y * log2(x) )
  //     = 2^( y * ( e_x + log2(m_x) ) )
  // First we compute log2(x) = e_x + log2(m_x)

  // Extract exponent field of x.

  // Use the highest 7 fractional bits of m_x as the index for look up tables.
  unsigned idx_x = static_cast<unsigned>(x_mant >> (FPBits::FRACTION_LEN - 7));
  // Add the hidden bit to the mantissa.
  // 1 <= m_x < 2
  FPBits m_x = FPBits(x_mant | 0x3ff0'0000'0000'0000);

  // Reduced argument for log2(m_x):
  //   dx = r * m_x - 1.
  // The computation is exact, and -2^-8 <= dx < 2^-7.
  // Then m_x = (1 + dx) / r, and
  //   log2(m_x) = log2( (1 + dx) / r )
  //             = log2(1 + dx) - log2(r).

  // See the overview comment in pow.h for the detailed error analysis.
  // To ensure the relative error is strictly < 1 ULP across the entire double
  // precision range, we evaluate the prefix log2(e) * (dx - dx^2/2) accurately
  // using DoubleDouble (n = 2), and approximate higher terms with dx^3 * P(dx).

  // Constants for C_k = (-1)^(k-1) / (k * log(2)) in DoubleDouble:
  // C1 = 1 / log(2) = log2(e)
  constexpr DoubleDouble C1 = {0x1.777d0ffda0d24p-56, 0x1.71547652b82fep0};
  // C2 = -1 / (2 * log(2)) = -log2(e) / 2
  constexpr DoubleDouble C2 = {-0x1.777d0ffda0d24p-57, -0x1.71547652b82fep-1};

  // Degree-5 polynomial approximation for:
  //   P(dx) ~ (log2(1 + dx) - (dx - dx^2/2) / log(2)) / dx^3
  // Generated by Sollya with:
  // > P = fpminimax((log2(1 + x) - (x - x^2/2)/log(2))/x^3, 5, [|D...|],
  //                 [-2^-8, 2^-7]);
  // > dirtyinfnorm((log2(1 + x) - (x - x^2/2)/log(2))/x - x^2*P,
  //                [-2^-8, 2^-7]);
  //   0x1.cfc09...p-67
  constexpr double COEFFS[] = {
      0x1.ec709dc3a03fcp-2,  -0x1.71547652b7546p-2, 0x1.2776c50fc020bp-2,
      -0x1.ec70a327cae39p-3, 0x1.a616f87d961abp-3,  -0x1.6d89893e348ddp-3,
  };

  // Perform exact range reduction.
#ifdef LIBC_TARGET_CPU_HAS_FMA_DOUBLE
  double dx = fputil::multiply_sub(RD[idx_x], m_x.get_val(), 1.0); // Exact
#else
  double c = FPBits(m_x.uintval() & 0x3fff'e000'0000'0000).get_val();
  double dx =
      fputil::multiply_add(RD[idx_x], m_x.get_val() - c, CD[idx_x]); // Exact
#endif // LIBC_TARGET_CPU_HAS_FMA_DOUBLE

  // Error-free transformation for r = C1 + dx * C2:
#ifdef LIBC_TARGET_CPU_HAS_FMA_DOUBLE
  double r_hi = fputil::multiply_add(dx, C2.hi, C1.hi);
  double r_lo = fputil::multiply_add(dx, C2.hi, C1.hi - r_hi);
#else
  DoubleDouble dx_c2 = fputil::exact_mult(dx, C2.hi);
  DoubleDouble r_sum = fputil::exact_add(C1.hi, dx_c2.hi);
  double r_hi = r_sum.hi;
  double r_lo = r_sum.lo + dx_c2.lo;
#endif // LIBC_TARGET_CPU_HAS_FMA_DOUBLE
  r_lo = fputil::multiply_add(dx, C2.lo, r_lo + C1.lo);

  // dx * (r_hi + r_lo) = dx * C1 + dx^2 * C2
  DoubleDouble dx_r = fputil::exact_mult(dx, r_hi);
  dx_r.lo = fputil::multiply_add(dx, r_lo, dx_r.lo);

  // Evaluate polynomial tail P(dx) using Estrin's scheme:
  double dx2 = dx * dx;
  double c0 = fputil::multiply_add(dx, COEFFS[1], COEFFS[0]);
  double c1 = fputil::multiply_add(dx, COEFFS[3], COEFFS[2]);
  double c2 = fputil::multiply_add(dx, COEFFS[5], COEFFS[4]);

  double dx4 = dx2 * dx2;
  double d0 = fputil::multiply_add(dx2, c1, c0);
  double p = fputil::multiply_add(dx4, c2, d0);

  double dx3 = dx2 * dx;
  double log2_x_lo =
      fputil::multiply_add(dx3, p, dx_r.lo + LOG2_R_DD[idx_x].lo);

  DoubleDouble log2_x_hi =
      fputil::exact_add(e_x + LOG2_R_DD[idx_x].hi, dx_r.hi);

  DoubleDouble log2_x = fputil::exact_add(log2_x_hi.hi, log2_x_lo);
  log2_x.lo += log2_x_hi.lo;

  // To compute 2^(y * log2(x)), we break the exponent into 3 parts:
  //   y * log2(x) = hi + mid + lo, where
  //   hi is an integer
  //   mid * 2^6 is an integer
  //   |lo| <= 2^-7
  // Then:
  //   x^y = 2^(y * log2(x)) = 2^hi * 2^mid * 2^lo,
  // In which 2^mid is obtained from a look-up table of size 2^6 = 64 elements,
  // and 2^lo ~ 1 + lo * P(lo).
  // Thus, we have:
  //   hi + mid = 2^-6 * round( 2^6 * y * log2(x) )
  // If we restrict the output such that |hi| < 512, (hi + mid) uses (9 + 6)
  // bits, hence, if we use double precision to perform
  //   round( 2^6 * y * log2(x))
  // the lo part is bounded by 2^-7 + 2^(-(52 - 15)) = 2^-7 + 2^-37

  // In the following computations:
  //   y6  = 2^6 * y
  //   hm  = 2^6 * (hi + mid) = round(2^6 * y * log2(x)) ~ round(y6 * s)
  //   lo6 = 2^6 * lo = 2^6 * (y - (hi + mid)) = y6 * log2(x) - hm.
  constexpr double SCALE = 0x1.0p6;
  double y6 = y * SCALE; // Exact.

  DoubleDouble y6_log2_x = fputil::exact_mult(y6, log2_x.hi);
  y6_log2_x.lo = fputil::multiply_add(y6, log2_x.lo, y6_log2_x.lo);

  // Check overflow/underflow.
  double scale = 1.0;

  // |2^(hi + mid) - exp2_hi_mid| <= ulp(exp2_hi_mid) / 2

  // The fast computation for 2^hi below requires that:
  //   |hi| < 512, or equivalently, |hm| < 512 * 2^6.
  // This guarantees that the biased exponent:
  //   exp_biased = (hm_i >> 6) + EXP_BIAS = hi + 1023
  // is strictly within the normal double range:
  //   1023 - 511 <= exp_biased <= 1023 + 511, or 512 <= exp_biased <= 1534.
  // Hence, 2^hi is always a normal, non-zero, finite power of 2, and the
  // multiplication upper * exp2_hi is exact and never underflows or overflows.
  //
  // From the edge case checks above:
  //   2^(-54) / 1074       <= |y|       <= 1075 * 2^53, and
  //   |log_2(1 - 2^(-53))| <= |log2(x)| <= 1074.
  // So their product is bounded by:
  //   2^-117 < |y * log2(x)| < 2^74.
  //
  // The meaningful range for y * log2(x) in double precision is:
  //   -1075 <= y * log2(x) <= 1024.
  // Any value > 1024 overflows, and any value < -1075 underflows.
  //
  // When |y * log2(x)| >= 511, we shift the exponent by an offset S:
  //   y * log2(x) = (y * log2(x) - S) + S
  // and multiply by scale = 2^S at the end.
  // To ensure the shifted exponent (y * log2(x) - S) stays within [-511, 511]:
  // - For positive range [511, 1024]:
  //     511 - S > -511  ==>  S < 1022
  //    1024 - S <  511  ==>  S > 513
  // - For negative range [-1076, -511]:
  //    -511 + S <  511  ==>  S <= 1022
  //   -1076 + S > -511  ==>  S >= 565
  // Combined, the shift must satisfy: 565 <= S <= 1022.
  // We choose S = 600, which yields:
  //   y * log2(x) - 600 in [-89, 424] for the positive range, and
  //   y * log2(x) + 600 in [-476, 89] for the negative range,
  // both fitting well within [-511, 511].
  //
  // For exponents that are completely out of range:
  //   y * log2(x) > 1024  or  y * log2(x) < -1076,
  // the product can be as large as 2^74, so subtracting or adding 600 * 64
  // would still overflow a 32-bit int when computing hm_i.
  // We return early with overflow or underflow in these cases.
  //
  // Alternatively, for less branching or in SIMD / vector implementations, one
  // could clamp y6_log2_x.hi to:
  // - UPPER_EXP_BOUND (511 * 64) for overflow, which when multiplied by
  //   scale = 2^600 yields 2^1111 and correctly overflows.
  // - -500 * 64 for underflow, which when multiplied by scale = 2^-600 yields
  //   2^-1100 and correctly underflows.
  // Note that in a correctly rounded version, such clamping can cause the
  // Ziv accuracy test to fail on the clamped exponent, unnecessarily
  // triggering the slow accurate paths for overflow or underflow cases.

  constexpr double UPPER_EXP_BOUND = 511.0 * SCALE;
  if (LIBC_UNLIKELY(FPBits(y6_log2_x.hi).abs().get_val() >= UPPER_EXP_BOUND)) {
    if (FPBits(y6_log2_x.hi).sign() == Sign::POS) {
      if (y6_log2_x.hi > 1024.0 * SCALE)
        return fputil::set_overflow<double>(is_neg ? Sign::NEG : Sign::POS);
      scale = 0x1.0p600;
      y6_log2_x.hi -= 600.0 * SCALE;
    } else {
      if (y6_log2_x.hi < -1076.0 * SCALE)
        return fputil::set_underflow<double>(is_neg ? Sign::NEG : Sign::POS);
      scale = 0x1.0p-600;
      y6_log2_x.hi += 600.0 * SCALE;
    }
  }

  double hm = fputil::nearest_integer(y6_log2_x.hi);

  // lo6 = 2^6 * lo.
  DoubleDouble lo6 = fputil::exact_add(y6_log2_x.hi - hm, y6_log2_x.lo);

  int hm_i = static_cast<int>(hm);
  unsigned idx_y = static_cast<unsigned>(hm_i) & 0x3f;

  // 2^hi
  int64_t exp2_hi_i =
      static_cast<int64_t>(static_cast<uint64_t>((hm_i >> 6) + FPBits::EXP_BIAS)
                           << FPBits::FRACTION_LEN);
  double exp2_hi = FPBits(static_cast<uint64_t>(exp2_hi_i)).get_val();

  // 2^mid
  DoubleDouble exp2_mid{EXP2_MID1[idx_y].mid * sign_d,
                        EXP2_MID1[idx_y].hi * sign_d};

  // Polynomial expansion for 2^(lo6/64):
  //   2^(lo6/64) ~ 1 + lo6 * (log(2)/64) + lo6^2 * P(lo6)
  // The linear term is computed in DoubleDouble, and the degree-3 polynomial
  // P(lo6) is evaluated with standard double precision.
  //
  // hi and lo parts of log(2)/64, generated by Sollya with:
  // > a = D(log(2)/64);
  // > b = D(log(2)/64 - a);
  constexpr DoubleDouble LOG_2_OVER_64 = {0x1.abc9e3b39803fp-62,
                                          0x1.62e42fefa39efp-7};

  // Degree-3 polynomial approximation for (2^(lo6/64) - 1 - lo6*log(2)/64) /
  // lo6^2: Generated by Sollya with:
  // > f = (2^(x/64) - 1 - x*log(2)/64) / x^2;
  // > P = fpminimax(f, 3, [|D...|], [-0.5, 0.5]);
  // > dirtyinfnorm((f - P) * x^2, [-0.5, 0.5]);
  //   0x1.439a...p-58
  constexpr double EXP2_COEFFS[] = {
      0x1.ebfbdff82bb76p-15, 0x1.c6b08d704acbep-23, 0x1.3b2acb2c56647p-31,
      0x1.5d8803cdafb8ep-40};

  DoubleDouble lo_log_2 = fputil::quick_mult(lo6, LOG_2_OVER_64);
  DoubleDouble lo_log_2_p1 = fputil::exact_add(1.0, lo_log_2.hi);
  lo_log_2_p1.lo += lo_log_2.lo;

  double lo6_sq = lo6.hi * lo6.hi;
  double e0 = fputil::multiply_add(lo6.hi, EXP2_COEFFS[1], EXP2_COEFFS[0]);
  double e1 = fputil::multiply_add(lo6.hi, EXP2_COEFFS[3], EXP2_COEFFS[2]);
  double pp = fputil::multiply_add(lo6_sq, e1, e0);

  lo_log_2_p1.lo = fputil::multiply_add(lo6_sq, pp, lo_log_2_p1.lo);
  DoubleDouble r = fputil::quick_mult(exp2_mid, lo_log_2_p1);

  double tmp1 = (r.hi + r.lo) * exp2_hi;
  return tmp1 * scale;
}

} // namespace double_eval
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_POW_FAST_H
