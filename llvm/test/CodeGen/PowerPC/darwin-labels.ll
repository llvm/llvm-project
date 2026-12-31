; RUN: llc -verify-machineinstrs < %s | FileCheck %s

; CHECK: foo bar":

target datalayout = "E-p:32:32"
target triple = "powerpc-unknown-linux-gnu.2.0"
@"foo bar" = global i32 4               ; <ptr> [#uses=0]

