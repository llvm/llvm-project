// REQUIRES: x86-registered-target
// RUN: %clang_cc1 -ffreestanding -triple x86_64-- -target-feature +avx10v1aux -DAUX -emit-llvm -o - %s | FileCheck %s --check-prefix=AUX
// RUN: %clang_cc1 -ffreestanding -triple x86_64-- -target-feature +avx10.2 -DAUX -DDPPH -emit-llvm -o - %s | FileCheck %s --check-prefixes=AUX,DPPH
// RUN: %clang_cc1 -ffreestanding -triple x86_64-- -target-cpu diamondrapids -DAUX -DDPPH -emit-llvm -o - %s | FileCheck %s --check-prefixes=AUX,DPPH
// RUN: %clang_cc1 -ffreestanding -triple x86_64-- -DATTR -emit-llvm -o - %s | FileCheck %s --check-prefix=ATTR
// RUN: not %clang_cc1 -ffreestanding -triple x86_64-- -target-feature +avx10.1 -DAUX -emit-llvm -o /dev/null %s 2>&1 | FileCheck %s --check-prefix=NOAUX
// RUN: not %clang_cc1 -ffreestanding -triple x86_64-- -target-feature +avx10.2 -target-feature -avx10v1aux -DAUX -emit-llvm -o /dev/null %s 2>&1 | FileCheck %s --check-prefix=NOAUX
// RUN: not %clang_cc1 -ffreestanding -triple x86_64-- -target-feature +avx10v1aux -DDPPH -emit-llvm -o /dev/null %s 2>&1 | FileCheck %s --check-prefix=NODPPH

#include <immintrin.h>

#ifdef AUX
// AUX-LABEL: define {{.*}} @vnni128
// AUX: call <4 x i32> @llvm.x86.avx2.vpdpbssd.128
__m128i vnni128(__m128i s, __m128i a, __m128i b) { return _mm_dpbssd_epi32(s, a, b); }
// AUX-LABEL: define {{.*}} @vnni512
// AUX: call <16 x i32> @llvm.x86.avx10.vpdpbssd.512
__m512i vnni512(__m512i s, __m512i a, __m512i b) { return _mm512_dpbssd_epi32(s, a, b); }
// AUX-LABEL: define {{.*}} @cvt
// AUX: call <8 x half> @llvm.x86.avx10.mask.vcvt2ps2phx.128
__m128h cvt(__m128 a, __m128 b) { return _mm_cvtx2ps_ph(a, b); }
// NOAUX: error: {{.*}}needs target feature avxvnniint8|avx10v1aux
#endif

#ifdef DPPH
// DPPH-LABEL: define {{.*}} @dpph
// DPPH: call <4 x float> @llvm.x86.avx10.vdpphps.128
__m128 dpph(__m128 s, __m128h a, __m128h b) { return _mm_dpph_ps(s, a, b); }
// NODPPH: error: always_inline function '_mm_dpph_ps' requires target feature 'avx10.2'
#endif

#ifdef ATTR
// ATTR-LABEL: define {{.*}} @attr_avx10_2
// ATTR: call <16 x i32> @llvm.x86.avx10.vpdpbssd.512
__attribute__((target("avx10.2")))
__m512i attr_avx10_2(__m512i s, __m512i a, __m512i b) { return _mm512_dpbssd_epi32(s, a, b); }
// ATTR-LABEL: define {{.*}} @attr_avx10v1aux
// ATTR: call <16 x i32> @llvm.x86.avx10.vpdpbssd.512
__attribute__((target("avx10v1aux")))
__m512i attr_avx10v1aux(__m512i s, __m512i a, __m512i b) { return _mm512_dpbssd_epi32(s, a, b); }
// ATTR-LABEL: define {{.*}} @attr_avxvnniint8
// ATTR: call <4 x i32> @llvm.x86.avx2.vpdpbssd.128
__attribute__((target("avxvnniint8")))
__m128i attr_avxvnniint8(__m128i s, __m128i a, __m128i b) { return _mm_dpbssd_epi32(s, a, b); }
#endif
