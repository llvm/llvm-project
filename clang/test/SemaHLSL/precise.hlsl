// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -fsyntax-only -verify=expected %s
// RUN: %clang_dxc -T lib_6_3 -Gis -fsyntax-only -Wno-unused-command-line-argument -Xclang -verify=rounding,exceptions %s

// DXIL currently disables strict rounding and exception handling, even with -Gis.
// rounding-warning@* {{overriding currently unsupported rounding mode on this target}}
// exceptions-warning@* {{overriding currently unsupported use of floating point exceptions on this target}}

precise float value; // expected-error {{'precise' currently requires IEEE-strict floating-point mode as a temporary implementation limitation; enable it with '-Gis'}}
