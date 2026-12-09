// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -fsyntax-only -verify=expected %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -ffp-contract=off -ffp-exception-behavior=strict -fsyntax-only -verify=expected %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -ffp-contract=off -frounding-math -fsyntax-only -verify=expected %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -ffp-contract=fast -frounding-math -ffp-exception-behavior=strict -fsyntax-only -verify=expected %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -ffp-contract=off -frounding-math -ffp-exception-behavior=strict -fsyntax-only -verify=strict %s

// strict-no-diagnostics

precise float value; // expected-error {{'precise' currently requires IEEE-strict floating-point mode as a temporary implementation limitation; enable it with '-Gis'}}
