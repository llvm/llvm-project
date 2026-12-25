; RUN: llc < %s -mtriple=x86_64 -mattr=+avx512bw | FileCheck %s --check-prefix=BW --implicit-check-not=vpmulhuw
; RUN: llc < %s -mtriple=x86_64 -mattr=+avx512bw,+avx512vbmi | FileCheck %s --check-prefix=VBMI --implicit-check-not=vdivps

define <64 x i8> @udiv_v64i8(<64 x i8> %x, <64 x i8> %y) {
; BW-LABEL: udiv_v64i8:
; BW: vdivps
;
; VBMI-LABEL: udiv_v64i8:
; VBMI: vperm{{[it]}}2b
; VBMI-COUNT-2: vpmulhuw
; VBMI: vpackuswb
  %q = udiv <64 x i8> %x, %y
  ret <64 x i8> %q
}

define <64 x i8> @urem_v64i8(<64 x i8> %x, <64 x i8> %y) {
; BW-LABEL: urem_v64i8:
; BW: vdivps
;
; VBMI-LABEL: urem_v64i8:
; VBMI: vperm{{[it]}}2b
; VBMI-COUNT-2: vpmulhuw
; VBMI: vpackuswb
; VBMI: vpmullw
; VBMI: vpsubb
  %r = urem <64 x i8> %x, %y
  ret <64 x i8> %r
}
