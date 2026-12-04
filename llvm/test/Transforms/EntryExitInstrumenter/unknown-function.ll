; RUN: not opt -passes='function(ee-instrument)' -disable-output %s 2>&1 | FileCheck --check-prefix=ENTRY %s
; RUN: not opt -passes='function(ee-instrument<post-inline>)' -disable-output %s 2>&1 | FileCheck --check-prefix=EXIT %s

; ENTRY: error: unknown instrumentation function 'not_a_hook'
; EXIT: error: unknown instrumentation function 'not_an_exit_hook'

define void @entry() "instrument-function-entry"="not_a_hook" {
  ret void
}

define void @exit() "instrument-function-exit-inlined"="not_an_exit_hook" {
  ret void
}
