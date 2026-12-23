; DEFINE: %{pass} = instsimplify
; DEFINE: %{check} = %python -c "import os, sys; \
; DEFINE:   p, fwd, base, stem, lit_pct = sys.argv[1:]; \
; DEFINE:   assert (fwd, base, stem, lit_pct) == (p.replace(os.sep, '/'), os.path.basename(p), os.path.splitext(os.path.basename(p))[0], '%%s'), sys.argv[1:]; \
; DEFINE:   sys.stdout.write(open(p).read())"
; RUN: %{check} %s %/s %{s:basename} %{s:stem} %%s | opt -passes=%{pass} -S | FileCheck %s
; REDEFINE: %{pass} = instcombine
; RUN: %python -c "import os, sys; \
; RUN:   p, t, bt, ts, err = sys.argv[1:]; \
; RUN:   assert (bt, ts) == (os.path.basename(t)[:-4],) * 2 and err and err != '%%errc_ENOENT', sys.argv[1:]; \
; RUN:   sys.stdout.write(open(p).read())" \
; RUN:   %s %t %basename_t %{t:stem} %errc_ENOENT | opt -passes=%{pass} -S | FileCheck %s --check-prefix=REDEF

define i32 @foo(i32 %x) {
  %y = add i32 %x, 0
  ret i32 %y
}
