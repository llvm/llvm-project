; REQUIRES: x86-registered-target
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=x86_64-unknown-linux-gnu < %s | FileCheck -check-prefixes=ROUNDEVEN,MINMAX,EXP10 %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=x86_64-pc-cygwin < %s | FileCheck -check-prefixes=ROUNDEVEN,MINMAX,EXP10 %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=x86_64-unknown-freebsd15.2 < %s | FileCheck -check-prefixes=MINMAX,NOEXP10 --implicit-check-not=roundeven %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=x86_64-unknown-freebsd < %s | FileCheck -check-prefixes=NONE,NOEXP10 %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=x86_64-unknown-freebsd15.1 < %s | FileCheck -check-prefixes=NONE,NOEXP10 %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=x86_64-unknown-netbsd < %s | FileCheck -check-prefixes=NONE,NOEXP10 %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=x86_64-unknown-openbsd < %s | FileCheck -check-prefixes=NONE,NOEXP10 %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=x86_64-unknown-dragonfly < %s | FileCheck -check-prefixes=NONE,NOEXP10 %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=x86_64-scei-ps5 < %s | FileCheck -check-prefixes=NONE,EXP10 %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=x86_64-unknown-linux-musl < %s | FileCheck -check-prefixes=NONE,EXP10 %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=x86_64-unknown-linux-android < %s | FileCheck -check-prefixes=NONE,NOEXP10 %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=x86_64-pc-windows-msvc < %s | FileCheck -check-prefixes=NONE,NOEXP10 %s

; NOEXP10-NOT: exp10

; EXP10-DAG: declare double @exp10(double) {{.*}}
; EXP10-DAG: declare float @exp10f(float) {{.*}}

; NONE-NOT: fmaximum
; NONE-NOT: fminimum
; NONE: declare double @round(double) {{.*}}
; NONE-NOT: roundeven

; MINMAX-DAG: declare double @fmaximum(double, double) {{.*}}
; MINMAX-DAG: declare float @fmaximumf(float, float) {{.*}}
; MINMAX-DAG: declare x86_fp80 @fmaximuml(x86_fp80, x86_fp80) {{.*}}
; MINMAX-DAG: declare double @fmaximum_num(double, double) {{.*}}
; MINMAX-DAG: declare float @fmaximum_numf(float, float) {{.*}}
; MINMAX-DAG: declare x86_fp80 @fmaximum_numl(x86_fp80, x86_fp80) {{.*}}
; MINMAX-DAG: declare double @fminimum(double, double) {{.*}}
; MINMAX-DAG: declare float @fminimumf(float, float) {{.*}}
; MINMAX-DAG: declare x86_fp80 @fminimuml(x86_fp80, x86_fp80) {{.*}}
; MINMAX-DAG: declare double @fminimum_num(double, double) {{.*}}
; MINMAX-DAG: declare float @fminimum_numf(float, float) {{.*}}
; MINMAX-DAG: declare x86_fp80 @fminimum_numl(x86_fp80, x86_fp80) {{.*}}

; ROUNDEVEN-DAG: declare double @roundeven(double) {{.*}}
; ROUNDEVEN-DAG: declare float @roundevenf(float) {{.*}}
; ROUNDEVEN-DAG: declare x86_fp80 @roundevenl(x86_fp80) {{.*}}
