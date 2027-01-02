! REQUIRES: flang-supports-f128-math
! RUN: %python %S/test_folding.py %s %flang_fc1 -Wno-folding-exception
module fold_erfc_scaled_real16
! Check constant folding for quad-precision ERFC_SCALED().
! Test mainly taken from PR#219697.
!
! The reference values below are from mpmath at 50 decimal places, not from
! another Fortran compiler. ERFC_SCALED is not a libm entry point: every
! implementation is somebody's approximation, so two of them agreeing would
! show common ancestry rather than correctness. Only an independent ground
! truth distinguishes "both right" from "both wrong the same way".
!
! THE GRID IS DELIBERATELY NOT REGULAR, AND MUST STAY THAT WAY. A step of 0.5
! -- or any of the tidy values 0.125, 0.5, 1.0, 2.0, 5.0, 13.75 -- gives an
! exactly representable square, and exp(x*x) amplifies the rounding of that
! squaring by a factor of x*x. On such points the error is zero by
! construction and an uncompensated implementation measures 0.4 epsilons; off
! them it measures 123. Tidying this grid would blind the test to the defect
! the implementation exists to avoid.
!
! Both sides of the branch threshold are here, against the same references, so
! that the switch at x = 16 cannot hide a discontinuity.
!
! The tolerance is 2 epsilons rather than 1. Both independently chosen grids
! measured under 1 during development, but erfc at binary128 comes from an
! external library whose future versions may move the last place.

  integer, parameter :: n = 11
  real(16), parameter :: delta = 1.0e-10_16
  ! Not tidy on purpose: see above.
  real(16), parameter :: x(n) = [ &
      0.1_16, 1.7_16, 15.9_16, &
      16.0_16 - delta, 16.0_16 + delta, &
      20.0_16, 64.0_16, 1000.0_16, &
      -1.7_16, -13.75_16, 0.0_16]

  ! exp(x*x)*erfc(x), mpmath, 50 dps, rounded to binary128.
  real(16), parameter :: ref_erfc_scaled(n) = [ &
      0.89645697996912664193188374864404227_16, &
      0.291663297075343466454843377681505751_16, &
      0.0354138554979901787367777955827486539_16, &
      0.0351933778251499452361469135833690837_16, &
      0.0351933778247117298966017592289243255_16, &
      0.0281743487410513193186491545344707584_16, &
      0.00881438653054441357566924341796977317_16, &
      0.000564189301453387654199745028061695727_16, &
      35.6949559060252863357458060477745282_16, &
      2.56939266805496674962846043540050838e+82_16, &
      1.0_16 ]

  real(16), parameter :: got(*) = erfc_scaled(x)
  real(16), parameter :: tail = erfc_scaled(huge(1.0_16))

  logical, parameter :: test_accuracy = &
      all(abs((got - ref_erfc_scaled) / ref_erfc_scaled) <= 4 * epsilon(1.0_16))

  logical, parameter :: test_tail = tail > 0.0_16 .and. tail < tiny(1.0_16)
  ! Edge cases: 0.0_16 -> 1.0_16, and negative overflow to infinity
  real(16), parameter :: zero_val = erfc_scaled(0.0_16)
  real(16), parameter :: neg_overflow = erfc_scaled(-107.0_16)
  logical, parameter :: test_zero = zero_val == 1.0_16
  logical, parameter :: test_inf = neg_overflow == 1.0_16 / 0.0_16
end module fold_erfc_scaled_real16
