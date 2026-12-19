! Test that flang forwards Flang frontend
! options to flang -fc1 as expected.

! RUN: %flang -fsyntax-only -### %s -o %t 2>&1 \
! RUN:     -finput-charset=utf-8 \
! RUN:     -fdefault-integer-4 \
! RUN:     -fdefault-real-4 \
! RUN:     -fdefault-double-8 \
! RUN:     -fdefault-integer-8 \
! RUN:     -fdefault-real-8 \
! RUN:     -fdisable-real-3 \
! RUN:     -fdisable-real-10 \
! RUN:     -fdisable-real-16 \
! RUN:     -fdisable-integer-2 \
! RUN:     -fdisable-integer-16 \
! RUN:     -flarge-sizes \
! RUN:     -fconvert=little-endian \
! RUN:     -ffp-contract=fast \
! RUN:     -fno-honor-nans \
! RUN:     -fapprox-func \
! RUN:     -fno-signed-zeros \
! RUN:     -fassociative-math \
! RUN:     -freciprocal-math \
! RUN:     -fno-strict-overflow \
! RUN:     -fomit-frame-pointer \
! RUN:     -fpass-plugin=Bye%pluginext \
! RUN:     -fpass-plugin-arg=Bye,-wave-goodbye \
! RUN:     -fversion-loops-for-stride \
! RUN:     -fno-ppc-native-vector-element-order \
! RUN:     -fppc-native-vector-element-order \
! RUN:     -mllvm -print-before-all \
! RUN:     -save-temps=obj \
! RUN:     -Rpass \
! RUN:     -Rpass-missed \
! RUN:     -Rpass-analysis \
! RUN:     -Rno-pass \
! RUN:     -Reverything \
! RUN:     -Rno-everything \
! RUN:     -Rpass=inline \
! RUN:     -P \
! RUN:   | FileCheck %s

! CHECK: "-P"
! CHECK: "-finput-charset=utf-8"
! CHECK: "-fdefault-integer-4"
! CHECK: "-fdefault-real-4"
! CHECK: "-fdefault-double-8"
! CHECK: "-fdefault-integer-8"
! CHECK: "-fdefault-real-8"
! CHECK: "-fdisable-real-3"
! CHECK: "-fdisable-real-10"
! CHECK: "-fdisable-real-16"
! CHECK: "-fdisable-integer-2"
! CHECK: "-fdisable-integer-16"
! CHECK: "-flarge-sizes"
! CHECK: "-ffp-contract=fast"
! CHECK: "-menable-no-nans"
! CHECK: "-fapprox-func"
! CHECK: "-fno-signed-zeros"
! CHECK: "-mreassociate"
! CHECK: "-freciprocal-math"
! CHECK: "-fconvert=little-endian"
! CHECK: "-fpass-plugin=Bye
! CHECK: "-fpass-plugin-arg=Bye,-wave-goodbye"
! CHECK: "-fversion-loops-for-stride"
! CHECK: "-fno-ppc-native-vector-element-order"
! CHECK: "-fppc-native-vector-element-order"
! CHECK: "-Rpass"
! CHECK: "-Rpass-missed"
! CHECK: "-Rpass-analysis"
! CHECK: "-Rno-pass"
! CHECK: "-Reverything"
! CHECK: "-Rno-everything"
! CHECK: "-Rpass=inline"
! CHECK: "-mllvm" "-print-before-all"
! CHECK: "-fwrapv"
! CHECK: "-save-temps=obj"
