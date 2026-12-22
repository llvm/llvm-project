; RUN: llc -mtriple=amdgpu9.00 -global-isel=0 -combiner-disabled < %s | FileCheck %s

; Disable generic combines to keep the byte extraction for the target combine.
define float @cvt_byte0_of_zext_lshr(i16 %x) {
; CHECK-LABEL: cvt_byte0_of_zext_lshr:
; CHECK:       v_cvt_f32_ubyte1_e32 v0, v0
  %narrow = lshr i16 %x, 8
  %wide = zext i16 %narrow to i32
  %converted = uitofp i32 %wide to float
  ret float %converted
}

define float @cvt_byte1_of_zext_shl(i16 %x) {
; CHECK-LABEL: cvt_byte1_of_zext_shl:
; CHECK:       v_cvt_f32_ubyte0_e32 v0, v0
  %narrow = shl i16 %x, 8
  %wide = zext i16 %narrow to i32
  %byte = lshr i32 %wide, 8
  %converted = uitofp i32 %byte to float
  ret float %converted
}

define float @cvt_byte2_of_zext_shl(i16 %x) {
; CHECK-LABEL: cvt_byte2_of_zext_shl:
; CHECK:       v_cvt_f32_ubyte2_e32 v0, 0
  %narrow = shl i16 %x, 8
  %wide = zext i16 %narrow to i32
  %byte = lshr i32 %wide, 16
  %converted = uitofp i32 %byte to float
  ret float %converted
}

define float @cvt_byte3_of_zext_shl(i16 %x) {
; CHECK-LABEL: cvt_byte3_of_zext_shl:
; CHECK:       v_cvt_f32_ubyte3_e32 v0, 0
  %narrow = shl i16 %x, 8
  %wide = zext i16 %narrow to i32
  %byte = lshr i32 %wide, 24
  %converted = uitofp i32 %byte to float
  ret float %converted
}
