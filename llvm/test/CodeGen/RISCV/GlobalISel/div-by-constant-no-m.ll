; RUN: llc -mtriple=riscv64 -mattr=-m,-zmmul -O2 -global-isel -global-isel-abort=1 -verify-machineinstrs < %s -o /dev/null
; RUN: llc -mtriple=riscv32 -mattr=-m,-zmmul -O2 -global-isel -global-isel-abort=1 -verify-machineinstrs < %s -o /dev/null

; These constant division and remainder cases used to fail legalization when
; neither the M nor Zmmul extension was enabled.

define i7 @sdiv_i7(i7 %x) {
  %r = sdiv i7 %x, 3
  ret i7 %r
}

define i7 @udiv_i7(i7 %x) {
  %r = udiv i7 %x, 3
  ret i7 %r
}

define i7 @srem_i7(i7 %x) {
  %r = srem i7 %x, 3
  ret i7 %r
}

define i7 @urem_i7(i7 %x) {
  %r = urem i7 %x, 3
  ret i7 %r
}

define i8 @sdiv_i8(i8 %x) {
  %r = sdiv i8 %x, 3
  ret i8 %r
}

define i8 @udiv_i8(i8 %x) {
  %r = udiv i8 %x, 3
  ret i8 %r
}

define i8 @srem_i8(i8 %x) {
  %r = srem i8 %x, 3
  ret i8 %r
}

define i8 @urem_i8(i8 %x) {
  %r = urem i8 %x, 3
  ret i8 %r
}

define i16 @sdiv_i16(i16 %x) {
  %r = sdiv i16 %x, 3
  ret i16 %r
}

define i16 @udiv_i16(i16 %x) {
  %r = udiv i16 %x, 3
  ret i16 %r
}

define i16 @srem_i16(i16 %x) {
  %r = srem i16 %x, 3
  ret i16 %r
}

define i16 @urem_i16(i16 %x) {
  %r = urem i16 %x, 3
  ret i16 %r
}

define i32 @sdiv_i32(i32 %x) {
  %r = sdiv i32 %x, 3
  ret i32 %r
}

define i32 @udiv_i32(i32 %x) {
  %r = udiv i32 %x, 3
  ret i32 %r
}

define i32 @srem_i32(i32 %x) {
  %r = srem i32 %x, 3
  ret i32 %r
}

define i32 @urem_i32(i32 %x) {
  %r = urem i32 %x, 3
  ret i32 %r
}
