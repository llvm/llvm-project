// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Av7 2>&1 | \
// RUN:   FileCheck -check-prefix=V7 %s
// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Av6 2>&1 | \
// RUN:   FileCheck -check-prefix=V7 %s
// V7: -cc1as
// V7: "-target-feature" "-v8plus"
// V7: "-target-feature" "-v8"
// V7: "-target-feature" "-mul"

// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Av8 2>&1 | \
// RUN:   FileCheck -check-prefix=V8 %s
// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Asparclite 2>&1 | \
// RUN:   FileCheck -check-prefixes=V8,SPARCLITE %s
// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Asparclet 2>&1 | \
// RUN:   FileCheck -check-prefixes=V8,SPARCLET %s
// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Av8a 2>&1 | \
// RUN:   FileCheck -check-prefix=V8 %s
// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Asparc86x 2>&1 | \
// RUN:   FileCheck -check-prefixes=V8,SPARCLITE %s
// V8: -cc1as
// V8: "-target-feature" "-v8plus"
// V8: "-target-feature" "-v9"
// V8: "-target-feature" "+v8"
// SPARCLITE: "-target-feature" "+sparclite"
// SPARCLET: "-target-feature" "+sparclet"

// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Aleon 2>&1 | \
// RUN:   FileCheck -check-prefix=LEON %s
// LEON: -cc1as
// LEON: "-target-feature" "-v8plus"
// LEON: "-target-feature" "-v9"
// LEON: "-target-feature" "+v8"
// LEON: "-target-feature" "+leon"
// LEON: "-target-feature" "+hasleoncasa"
// LEON: "-target-feature" "+leonpwrpsr"
// LEON-NOT: "+leonstbar"

// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Av8plus 2>&1 | \
// RUN:   FileCheck -check-prefix=V8PLUS %s
// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Asparc 2>&1 | \
// RUN:   FileCheck -check-prefix=V8PLUS %s
// V8PLUS: -cc1as
// V8PLUS: "-target-feature" "+v8plus"
// V8PLUS: "-target-feature" "+v9"

// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Av8plusa 2>&1 | \
// RUN:   FileCheck -check-prefix=V8PLUSA %s
// V8PLUSA: -cc1as
// V8PLUSA: "-target-feature" "+v8plus"
// V8PLUSA: "-target-feature" "+v9"
// V8PLUSA: "-target-feature" "+vis"

// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Av8plusb 2>&1 | \
// RUN:   FileCheck -check-prefix=V8PLUSB %s
// V8PLUSB: -cc1as
// V8PLUSB: "-target-feature" "+v8plus"
// V8PLUSB: "-target-feature" "+v9"
// V8PLUSB: "-target-feature" "+vis"
// V8PLUSB: "-target-feature" "+vis2"

// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Av8plusc 2>&1 | \
// RUN:   FileCheck -check-prefix=V8PLUSC %s
// V8PLUSC: -cc1as
// V8PLUSC: "-target-feature" "+v8plus"
// V8PLUSC: "-target-feature" "+v9"
// V8PLUSC: "-target-feature" "+vis"
// V8PLUSC: "-target-feature" "+vis2"
// V8PLUSC: "-target-feature" "+ua2005"

// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Av8plusd 2>&1 | \
// RUN:   FileCheck -check-prefix=V8PLUSD %s
// V8PLUSD: -cc1as
// V8PLUSD: "-target-feature" "+v8plus"
// V8PLUSD: "-target-feature" "+v9"
// V8PLUSD: "-target-feature" "+vis"
// V8PLUSD: "-target-feature" "+vis2"
// V8PLUSD: "-target-feature" "+vis3"
// V8PLUSD: "-target-feature" "+ua2005"
// V8PLUSD: "-target-feature" "+ua2007"

// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Av8pluse 2>&1 | \
// RUN:   FileCheck -check-prefix=V8PLUSE --implicit-check-not='"+ima"' %s
// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Av8plusv 2>&1 | \
// RUN:   FileCheck -check-prefixes=V8PLUSE,V8PLUSV --implicit-check-not='"+osa2015"' %s
// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Av8plusm 2>&1 | \
// RUN:   FileCheck -check-prefixes=V8PLUSE,V8PLUSV,V8PLUSM --implicit-check-not='"+osa2017"' %s
// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Av8plusm8 2>&1 | \
// RUN:   FileCheck -check-prefixes=V8PLUSE,V8PLUSV,V8PLUSM,V8PLUSM8 %s
// V8PLUSE: -cc1as
// V8PLUSE: "-target-feature" "+v8plus"
// V8PLUSE: "-target-feature" "+v9"
// V8PLUSE: "-target-feature" "+vis"
// V8PLUSE: "-target-feature" "+vis2"
// V8PLUSE: "-target-feature" "+vis3"
// V8PLUSE: "-target-feature" "+ua2005"
// V8PLUSE: "-target-feature" "+ua2007"
// V8PLUSE: "-target-feature" "+osa2011"
// V8PLUSE: "-target-feature" "+crypto"
// V8PLUSV: "-target-feature" "+ima"
// V8PLUSV: "-target-feature" "+fjfmau"
// V8PLUSM: "-target-feature" "+osa2015"
// V8PLUSM: "-target-feature" "+vis4"
// V8PLUSM: "-target-feature" "+subxc"
// V8PLUSM: "-target-feature" "+mwait"
// V8PLUSM: "-target-feature" "+xmpmul"
// V8PLUSM: "-target-feature" "+xmont"
// V8PLUSM8: "-target-feature" "+osa2017"
// V8PLUSM8: "-target-feature" "+onaddsub"
// V8PLUSM8: "-target-feature" "+onmul"
// V8PLUSM8: "-target-feature" "+ondiv"
// V8PLUSM8: "-target-feature" "+dictunp"
// V8PLUSM8: "-target-feature" "+fpcmpshl"
// V8PLUSM8: "-target-feature" "+rle"
// V8PLUSM8: "-target-feature" "+sha3"

// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Av9 2>&1 | \
// RUN:   FileCheck -check-prefix=V9 %s
// RUN: %clang --target=sparc64-linux-gnu -### -fintegrated-as -c %s -Wa,-Asparc 2>&1 | \
// RUN:   FileCheck -check-prefix=V9 --implicit-check-not='"+v8plus"' %s
// V9: -cc1as
// V9: "-target-feature" "+v9"

// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Av9a 2>&1 | \
// RUN:   FileCheck -check-prefix=V9A %s
// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Asparcvis 2>&1 | \
// RUN:   FileCheck -check-prefix=V8PLUSA %s
// RUN: %clang --target=sparc64-linux-gnu -### -fintegrated-as -c %s -Wa,-Asparcvis 2>&1 | \
// RUN:   FileCheck -check-prefix=V9A --implicit-check-not='"+v8plus"' %s
// V9A: -cc1as
// V9A: "-target-feature" "+v9"
// V9A: "-target-feature" "+vis"

// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Av9b 2>&1 | \
// RUN:   FileCheck -check-prefix=V9B %s
// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Asparcvis2 2>&1 | \
// RUN:   FileCheck -check-prefix=V8PLUSB %s
// RUN: %clang --target=sparc64-linux-gnu -### -fintegrated-as -c %s -Wa,-Asparcvis2 2>&1 | \
// RUN:   FileCheck -check-prefix=V9B --implicit-check-not='"+v8plus"' %s
// V9B: -cc1as
// V9B: "-target-feature" "+v9"
// V9B: "-target-feature" "+vis"
// V9B: "-target-feature" "+vis2"

// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Av9c 2>&1 | \
// RUN:   FileCheck -check-prefix=V9C %s
// V9C: -cc1as
// V9C: "-target-feature" "+v9"
// V9C: "-target-feature" "+vis"
// V9C: "-target-feature" "+vis2"
// V9C: "-target-feature" "+ua2005"

// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Av9d 2>&1 | \
// RUN:   FileCheck -check-prefix=V9D %s
// V9D: -cc1as
// V9D: "-target-feature" "+v9"
// V9D: "-target-feature" "+vis"
// V9D: "-target-feature" "+vis2"
// V9D: "-target-feature" "+vis3"
// V9D: "-target-feature" "+ua2005"
// V9D: "-target-feature" "+ua2007"

// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Av9e 2>&1 | \
// RUN:   FileCheck -check-prefix=V9E --implicit-check-not='"+ima"' %s
// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Av9v 2>&1 | \
// RUN:   FileCheck -check-prefixes=V9E,V9V --implicit-check-not='"+osa2015"' %s
// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Av9m 2>&1 | \
// RUN:   FileCheck -check-prefixes=V9E,V9V,V9M --implicit-check-not='"+osa2017"' %s
// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Av9m8 2>&1 | \
// RUN:   FileCheck -check-prefixes=V9E,V9V,V9M,V9M8 %s
// V9E: -cc1as
// V9E: "-target-feature" "+v9"
// V9E: "-target-feature" "+vis"
// V9E: "-target-feature" "+vis2"
// V9E: "-target-feature" "+vis3"
// V9E: "-target-feature" "+ua2005"
// V9E: "-target-feature" "+ua2007"
// V9E: "-target-feature" "+osa2011"
// V9E: "-target-feature" "+crypto"
// V9V: "-target-feature" "+ima"
// V9V: "-target-feature" "+fjfmau"
// V9M: "-target-feature" "+osa2015"
// V9M: "-target-feature" "+vis4"
// V9M: "-target-feature" "+subxc"
// V9M: "-target-feature" "+mwait"
// V9M: "-target-feature" "+xmpmul"
// V9M: "-target-feature" "+xmont"
// V9M8: "-target-feature" "+osa2017"
// V9M8: "-target-feature" "+onaddsub"
// V9M8: "-target-feature" "+onmul"
// V9M8: "-target-feature" "+ondiv"
// V9M8: "-target-feature" "+dictunp"
// V9M8: "-target-feature" "+fpcmpshl"
// V9M8: "-target-feature" "+rle"
// V9M8: "-target-feature" "+sha3"

// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Asparc4 2>&1 | \
// RUN:   FileCheck -check-prefixes=SPARC4,SPARC4V --implicit-check-not='"+osa2015"' %s
// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Asparc5 2>&1 | \
// RUN:   FileCheck -check-prefixes=SPARC4,SPARC4V,SPARC4M --implicit-check-not='"+osa2017"' %s
// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Asparc6 2>&1 | \
// RUN:   FileCheck -check-prefixes=SPARC4,SPARC4V,SPARC4M,SPARC4M8 %s
// RUN: %clang --target=sparc64-linux-gnu -### -fintegrated-as -c %s -Wa,-Asparc4 2>&1 | \
// RUN:   FileCheck -check-prefixes=V9E,V9V --implicit-check-not='"+v8plus"' %s
// RUN: %clang --target=sparc64-linux-gnu -### -fintegrated-as -c %s -Wa,-Asparc5 2>&1 | \
// RUN:   FileCheck -check-prefixes=V9E,V9V,V9M --implicit-check-not='"+v8plus"' %s
// RUN: %clang --target=sparc64-linux-gnu -### -fintegrated-as -c %s -Wa,-Asparc6 2>&1 | \
// RUN:   FileCheck -check-prefixes=V9E,V9V,V9M,V9M8 --implicit-check-not='"+v8plus"' %s
// SPARC4: -cc1as
// SPARC4: "-target-feature" "+v8plus"
// SPARC4: "-target-feature" "+v9"
// SPARC4: "-target-feature" "+vis"
// SPARC4: "-target-feature" "+vis2"
// SPARC4: "-target-feature" "+vis3"
// SPARC4: "-target-feature" "+ua2005"
// SPARC4: "-target-feature" "+ua2007"
// SPARC4: "-target-feature" "+osa2011"
// SPARC4: "-target-feature" "+crypto"
// SPARC4V: "-target-feature" "+ima"
// SPARC4V: "-target-feature" "+fjfmau"
// SPARC4M: "-target-feature" "+osa2015"
// SPARC4M: "-target-feature" "+vis4"
// SPARC4M: "-target-feature" "+subxc"
// SPARC4M: "-target-feature" "+mwait"
// SPARC4M: "-target-feature" "+xmpmul"
// SPARC4M: "-target-feature" "+xmont"
// SPARC4M8: "-target-feature" "+osa2017"
// SPARC4M8: "-target-feature" "+onaddsub"
// SPARC4M8: "-target-feature" "+onmul"
// SPARC4M8: "-target-feature" "+ondiv"
// SPARC4M8: "-target-feature" "+dictunp"
// SPARC4M8: "-target-feature" "+fpcmpshl"
// SPARC4M8: "-target-feature" "+rle"
// SPARC4M8: "-target-feature" "+sha3"

// GNU as accepts only the -Av9b instructions for these.
// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Asparcfmaf 2>&1 | \
// RUN:   FileCheck -check-prefix=V8PLUSB --implicit-check-not='"+ua2007"' %s
// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Asparcima 2>&1 | \
// RUN:   FileCheck -check-prefix=V8PLUSB --implicit-check-not='"+ima"' %s
// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Asparcvis3 2>&1 | \
// RUN:   FileCheck -check-prefix=V8PLUSB --implicit-check-not='"+vis3"' %s
// RUN: %clang --target=sparc-linux-gnu -### -fintegrated-as -c %s -Wa,-Asparcvis3r 2>&1 | \
// RUN:   FileCheck -check-prefix=V8PLUSB --implicit-check-not='"+fjfmau"' %s
// RUN: %clang --target=sparc64-linux-gnu -### -fintegrated-as -c %s -Wa,-Asparcvis3r 2>&1 | \
// RUN:   FileCheck -check-prefix=V9B --implicit-check-not='"+v8plus"' --implicit-check-not='"+vis3"' %s

// RUN: %clang --target=sparc64-linux-gnu -### -fintegrated-as -c %s 2>&1 | \
// RUN:   FileCheck -check-prefix=VIS-DEFAULT %s
// RUN: %clang --target=sparc64-freebsd -### -fintegrated-as -c %s 2>&1 | \
// RUN:   FileCheck -check-prefix=VIS-DEFAULT %s
// RUN: %clang --target=sparc64-openbsd -### -fintegrated-as -c %s 2>&1 | \
// RUN:   FileCheck -check-prefix=VIS-DEFAULT %s
// VIS-DEFAULT: -cc1as
// VIS-DEFAULT: "-target-feature" "+vis"
