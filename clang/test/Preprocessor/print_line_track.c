/* RUN: %clang_cc1 -E %s | FileCheck --implicit-check-not='# 0 ' %s
 * RUN: %clang_cc1 -E -P %s | FileCheck %s
 * RUN: %clang_cc1 -E -P %s | count 2
 *
 * CHECK: a 3
 * CHECK: b 16
 * PR1848 PR3437 PR7360
*/

#define t(x) x

t(
  a 3)

t(
  b __LINE__)
