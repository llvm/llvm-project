// This test uses '<prefix>-SAME: {{^}}' to start matching immediately where the
// previous check finished matching (specifically, caret is not treated as
// matching a start of line when used like this in FileCheck).

// RUN: not %clang_cc1 -triple riscv32 -target-cpu not-a-cpu -fsyntax-only %s 2>&1 | FileCheck %s --check-prefix RISCV32
// RISCV32: error: unknown target CPU 'not-a-cpu'
// RISCV32-NEXT: note: valid target CPU values are:
// RISCV32-SAME: {{^}} andes-a25
// RISCV32-SAME: {{^}}, andes-a45
// RISCV32-SAME: {{^}}, andes-n45
// RISCV32-SAME: {{^}}, chipsalliance-veer-eh1
// RISCV32-SAME: {{^}}, generic-rv32
// RISCV32-SAME: {{^}}, rocket-rv32
// RISCV32-SAME: {{^}}, rp2350-hazard3
// RISCV32-SAME: {{^}}, sifive-e20
// RISCV32-SAME: {{^}}, sifive-e21
// RISCV32-SAME: {{^}}, sifive-e24
// RISCV32-SAME: {{^}}, sifive-e31
// RISCV32-SAME: {{^}}, sifive-e34
// RISCV32-SAME: {{^}}, sifive-e76
// RISCV32-SAME: {{^}}, sifive-x160
// RISCV32-SAME: {{^}}, syntacore-scr1-base
// RISCV32-SAME: {{^}}, syntacore-scr1-max
// RISCV32-SAME: {{^}}, syntacore-scr3-rv32
// RISCV32-SAME: {{^}}, syntacore-scr4-rv32
// RISCV32-SAME: {{^}}, syntacore-scr5-rv32
// RISCV32-SAME: {{^}}, xt-c9071fdt-rv32
// RISCV32-SAME: {{^}}, xt-c9071fdvt-rv32
// RISCV32-SAME: {{^}}, xt-c9071t-rv32
// RISCV32-SAME: {{^}}, xt-c9081fdt-rv32
// RISCV32-SAME: {{^}}, xt-c9081fdvt-rv32
// RISCV32-SAME: {{^}}, xt-c9082fd-rv32
// RISCV32-SAME: {{^}}, xt-c9082fdt-rv32
// RISCV32-SAME: {{^}}, xt-c9082fdv-rv32
// RISCV32-SAME: {{^}}, xt-c9082fdvk-rv32
// RISCV32-SAME: {{^}}, xt-c9082fdvkt-rv32
// RISCV32-SAME: {{^}}, xt-c9082fdvt-rv32
// RISCV32-SAME: {{$}}

// RUN: not %clang_cc1 -triple riscv64 -target-cpu not-a-cpu -fsyntax-only %s 2>&1 | FileCheck %s --check-prefix RISCV64
// RISCV64: error: unknown target CPU 'not-a-cpu'
// RISCV64-NEXT: note: valid target CPU values are:
// RISCV64-SAME: {{^}} an-erbium
// RISCV64-SAME: {{^}}, andes-ax25
// RISCV64-SAME: {{^}}, andes-ax45
// RISCV64-SAME: {{^}}, andes-ax45mpv
// RISCV64-SAME: {{^}}, andes-nx45
// RISCV64-SAME: {{^}}, et-soc1
// RISCV64-SAME: {{^}}, gaisler-gr765
// RISCV64-SAME: {{^}}, generic-rv64
// RISCV64-SAME: {{^}}, mips-p8700
// RISCV64-SAME: {{^}}, rocket-rv64
// RISCV64-SAME: {{^}}, sifive-p450
// RISCV64-SAME: {{^}}, sifive-p470
// RISCV64-SAME: {{^}}, sifive-p550
// RISCV64-SAME: {{^}}, sifive-p670
// RISCV64-SAME: {{^}}, sifive-p870-d
// RISCV64-SAME: {{^}}, sifive-s21
// RISCV64-SAME: {{^}}, sifive-s51
// RISCV64-SAME: {{^}}, sifive-s54
// RISCV64-SAME: {{^}}, sifive-s76
// RISCV64-SAME: {{^}}, sifive-u54
// RISCV64-SAME: {{^}}, sifive-u74
// RISCV64-SAME: {{^}}, sifive-x180
// RISCV64-SAME: {{^}}, sifive-x280
// RISCV64-SAME: {{^}}, sifive-x390
// RISCV64-SAME: {{^}}, spacemit-a100
// RISCV64-SAME: {{^}}, spacemit-x60
// RISCV64-SAME: {{^}}, spacemit-x100
// RISCV64-SAME: {{^}}, syntacore-scr3-rv64
// RISCV64-SAME: {{^}}, syntacore-scr4-rv64
// RISCV64-SAME: {{^}}, syntacore-scr5-rv64
// RISCV64-SAME: {{^}}, syntacore-scr7
// RISCV64-SAME: {{^}}, tt-ascalon-x
// RISCV64-SAME: {{^}}, tt-ascalon-xg
// RISCV64-SAME: {{^}}, xiangshan-kunminghu
// RISCV64-SAME: {{^}}, xiangshan-nanhu
// RISCV64-SAME: {{^}}, xt-c908x1fdv
// RISCV64-SAME: {{^}}, xt-c908x1fdvt
// RISCV64-SAME: {{^}}, xt-c910v2
// RISCV64-SAME: {{^}}, xt-c920v2
// RISCV64-SAME: {{^}}, xt-c9061fdt
// RISCV64-SAME: {{^}}, xt-c9061t
// RISCV64-SAME: {{^}}, xt-c9071fdt
// RISCV64-SAME: {{^}}, xt-c9071fdvt
// RISCV64-SAME: {{^}}, xt-c9071t
// RISCV64-SAME: {{^}}, xt-c9081fdt
// RISCV64-SAME: {{^}}, xt-c9081fdvt
// RISCV64-SAME: {{^}}, xt-c9081t
// RISCV64-SAME: {{^}}, xt-c9082
// RISCV64-SAME: {{^}}, xt-c9082fd
// RISCV64-SAME: {{^}}, xt-c9082fdt
// RISCV64-SAME: {{^}}, xt-c9082fdv
// RISCV64-SAME: {{^}}, xt-c9082fdvk
// RISCV64-SAME: {{^}}, xt-c9082fdvkt
// RISCV64-SAME: {{^}}, xt-c9082fdvt
// RISCV64-SAME: {{^}}, xt-c9082t
// RISCV64-SAME: {{^}}, xt-c9101fdt
// RISCV64-SAME: {{^}}, xt-c9202fdt
// RISCV64-SAME: {{^}}, xt-c9202fdvt
// RISCV64-SAME: {{^}}, xt-c9203fd
// RISCV64-SAME: {{^}}, xt-c9203fdt
// RISCV64-SAME: {{^}}, xt-c9203fdv
// RISCV64-SAME: {{^}}, xt-c9203fdvt
// RISCV64-SAME: {{^}}, xt-c9251fdt
// RISCV64-SAME: {{^}}, xt-c9251fdvkt
// RISCV64-SAME: {{^}}, xt-c9251fdvt
// RISCV64-SAME: {{^}}, xt-c9301fdt
// RISCV64-SAME: {{^}}, xt-c9301fdvkt
// RISCV64-SAME: {{^}}, xt-c9501fdvkt
// RISCV64-SAME: {{^}}, xt-c9501fdvt
// RISCV64-SAME: {{$}}

// RUN: not %clang_cc1 -triple riscv32 -tune-cpu not-a-cpu -fsyntax-only %s 2>&1 | FileCheck %s --check-prefix TUNE-RISCV32
// TUNE-RISCV32: error: unknown target CPU 'not-a-cpu'
// TUNE-RISCV32-NEXT: note: valid target CPU values are:
// TUNE-RISCV32-SAME: {{^}} andes-45-series
// TUNE-RISCV32-SAME: {{^}}, andes-a25
// TUNE-RISCV32-SAME: {{^}}, andes-a45
// TUNE-RISCV32-SAME: {{^}}, andes-n45
// TUNE-RISCV32-SAME: {{^}}, chipsalliance-veer-eh1
// TUNE-RISCV32-SAME: {{^}}, generic
// TUNE-RISCV32-SAME: {{^}}, generic-ooo
// TUNE-RISCV32-SAME: {{^}}, generic-rv32
// TUNE-RISCV32-SAME: {{^}}, rocket
// TUNE-RISCV32-SAME: {{^}}, rocket-rv32
// TUNE-RISCV32-SAME: {{^}}, rp2350-hazard3
// TUNE-RISCV32-SAME: {{^}}, sifive-7-series
// TUNE-RISCV32-SAME: {{^}}, sifive-e20
// TUNE-RISCV32-SAME: {{^}}, sifive-e21
// TUNE-RISCV32-SAME: {{^}}, sifive-e24
// TUNE-RISCV32-SAME: {{^}}, sifive-e31
// TUNE-RISCV32-SAME: {{^}}, sifive-e34
// TUNE-RISCV32-SAME: {{^}}, sifive-e76
// TUNE-RISCV32-SAME: {{^}}, sifive-x160
// TUNE-RISCV32-SAME: {{^}}, syntacore-scr1-base
// TUNE-RISCV32-SAME: {{^}}, syntacore-scr1-max
// TUNE-RISCV32-SAME: {{^}}, syntacore-scr3-rv32
// TUNE-RISCV32-SAME: {{^}}, syntacore-scr4-rv32
// TUNE-RISCV32-SAME: {{^}}, syntacore-scr5-rv32
// TUNE-RISCV32-SAME: {{^}}, xt-c9071fdt-rv32
// TUNE-RISCV32-SAME: {{^}}, xt-c9071fdvt-rv32
// TUNE-RISCV32-SAME: {{^}}, xt-c9071t-rv32
// TUNE-RISCV32-SAME: {{^}}, xt-c9081fdt-rv32
// TUNE-RISCV32-SAME: {{^}}, xt-c9081fdvt-rv32
// TUNE-RISCV32-SAME: {{^}}, xt-c9082fd-rv32
// TUNE-RISCV32-SAME: {{^}}, xt-c9082fdt-rv32
// TUNE-RISCV32-SAME: {{^}}, xt-c9082fdv-rv32
// TUNE-RISCV32-SAME: {{^}}, xt-c9082fdvk-rv32
// TUNE-RISCV32-SAME: {{^}}, xt-c9082fdvkt-rv32
// TUNE-RISCV32-SAME: {{^}}, xt-c9082fdvt-rv32
// TUNE-RISCV32-SAME: {{$}}

// RUN: not %clang_cc1 -triple riscv64 -tune-cpu not-a-cpu -fsyntax-only %s 2>&1 | FileCheck %s --check-prefix TUNE-RISCV64
// TUNE-RISCV64: error: unknown target CPU 'not-a-cpu'
// TUNE-RISCV64-NEXT: note: valid target CPU values are:
// TUNE-RISCV64-SAME: {{^}} an-erbium
// TUNE-RISCV64-SAME: {{^}}, andes-45-series
// TUNE-RISCV64-SAME: {{^}}, andes-ax25
// TUNE-RISCV64-SAME: {{^}}, andes-ax45
// TUNE-RISCV64-SAME: {{^}}, andes-ax45mpv
// TUNE-RISCV64-SAME: {{^}}, andes-nx45
// TUNE-RISCV64-SAME: {{^}}, et-soc1
// TUNE-RISCV64-SAME: {{^}}, gaisler-gr765
// TUNE-RISCV64-SAME: {{^}}, generic
// TUNE-RISCV64-SAME: {{^}}, generic-ooo
// TUNE-RISCV64-SAME: {{^}}, generic-rv64
// TUNE-RISCV64-SAME: {{^}}, mips-p8700
// TUNE-RISCV64-SAME: {{^}}, rocket
// TUNE-RISCV64-SAME: {{^}}, rocket-rv64
// TUNE-RISCV64-SAME: {{^}}, sifive-7-series
// TUNE-RISCV64-SAME: {{^}}, sifive-p450
// TUNE-RISCV64-SAME: {{^}}, sifive-p470
// TUNE-RISCV64-SAME: {{^}}, sifive-p550
// TUNE-RISCV64-SAME: {{^}}, sifive-p670
// TUNE-RISCV64-SAME: {{^}}, sifive-p870-d
// TUNE-RISCV64-SAME: {{^}}, sifive-s21
// TUNE-RISCV64-SAME: {{^}}, sifive-s51
// TUNE-RISCV64-SAME: {{^}}, sifive-s54
// TUNE-RISCV64-SAME: {{^}}, sifive-s76
// TUNE-RISCV64-SAME: {{^}}, sifive-u54
// TUNE-RISCV64-SAME: {{^}}, sifive-u74
// TUNE-RISCV64-SAME: {{^}}, sifive-x180
// TUNE-RISCV64-SAME: {{^}}, sifive-x280
// TUNE-RISCV64-SAME: {{^}}, sifive-x390
// TUNE-RISCV64-SAME: {{^}}, spacemit-a100
// TUNE-RISCV64-SAME: {{^}}, spacemit-x60
// TUNE-RISCV64-SAME: {{^}}, spacemit-x100
// TUNE-RISCV64-SAME: {{^}}, syntacore-scr3-rv64
// TUNE-RISCV64-SAME: {{^}}, syntacore-scr4-rv64
// TUNE-RISCV64-SAME: {{^}}, syntacore-scr5-rv64
// TUNE-RISCV64-SAME: {{^}}, syntacore-scr7
// TUNE-RISCV64-SAME: {{^}}, tt-ascalon-x
// TUNE-RISCV64-SAME: {{^}}, tt-ascalon-xg
// TUNE-RISCV64-SAME: {{^}}, xiangshan-kunminghu
// TUNE-RISCV64-SAME: {{^}}, xiangshan-nanhu
// TUNE-RISCV64-SAME: {{^}}, xt-c908x1fdv
// TUNE-RISCV64-SAME: {{^}}, xt-c908x1fdvt
// TUNE-RISCV64-SAME: {{^}}, xt-c910v2
// TUNE-RISCV64-SAME: {{^}}, xt-c920v2
// TUNE-RISCV64-SAME: {{^}}, xt-c9061fdt
// TUNE-RISCV64-SAME: {{^}}, xt-c9061t
// TUNE-RISCV64-SAME: {{^}}, xt-c9071fdt
// TUNE-RISCV64-SAME: {{^}}, xt-c9071fdvt
// TUNE-RISCV64-SAME: {{^}}, xt-c9071t
// TUNE-RISCV64-SAME: {{^}}, xt-c9081fdt
// TUNE-RISCV64-SAME: {{^}}, xt-c9081fdvt
// TUNE-RISCV64-SAME: {{^}}, xt-c9081t
// TUNE-RISCV64-SAME: {{^}}, xt-c9082
// TUNE-RISCV64-SAME: {{^}}, xt-c9082fd
// TUNE-RISCV64-SAME: {{^}}, xt-c9082fdt
// TUNE-RISCV64-SAME: {{^}}, xt-c9082fdv
// TUNE-RISCV64-SAME: {{^}}, xt-c9082fdvk
// TUNE-RISCV64-SAME: {{^}}, xt-c9082fdvkt
// TUNE-RISCV64-SAME: {{^}}, xt-c9082fdvt
// TUNE-RISCV64-SAME: {{^}}, xt-c9082t
// TUNE-RISCV64-SAME: {{^}}, xt-c9101fdt
// TUNE-RISCV64-SAME: {{^}}, xt-c9202fdt
// TUNE-RISCV64-SAME: {{^}}, xt-c9202fdvt
// TUNE-RISCV64-SAME: {{^}}, xt-c9203fd
// TUNE-RISCV64-SAME: {{^}}, xt-c9203fdt
// TUNE-RISCV64-SAME: {{^}}, xt-c9203fdv
// TUNE-RISCV64-SAME: {{^}}, xt-c9203fdvt
// TUNE-RISCV64-SAME: {{^}}, xt-c9251fdt
// TUNE-RISCV64-SAME: {{^}}, xt-c9251fdvkt
// TUNE-RISCV64-SAME: {{^}}, xt-c9251fdvt
// TUNE-RISCV64-SAME: {{^}}, xt-c9301fdt
// TUNE-RISCV64-SAME: {{^}}, xt-c9301fdvkt
// TUNE-RISCV64-SAME: {{^}}, xt-c9501fdvkt
// TUNE-RISCV64-SAME: {{^}}, xt-c9501fdvt
// TUNE-RISCV64-SAME: {{$}}
