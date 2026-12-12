! Note: character comparison is different: at -O0, flang-rt function is called,
! at -O1, inline character comparison is used.
! RUN: %flang_fc1 -emit-fir -O0 -o - %s | FileCheck %s --check-prefixes=CHECK,CHECK-O0
! RUN: %flang_fc1 -emit-fir -O1 -o - %s | FileCheck %s --check-prefixes=CHECK,CHECK-O1

  !CHECK-LABEL: sinteger
  function sinteger(n)
    integer sinteger
    nn = -88
    ! A SELECT CASE that does not branch out of its blocks is a fir.if nest,
    ! with one fir.if per CASE in source order and CASE DEFAULT in the last
    ! else region.
    ! CHECK: %[[N:.*]] = fir.load %{{.*}} : !fir.ref<i32>
    ! CHECK: %[[C1:.*]] = arith.cmpi sle, %[[N]], %c1_i32 : i32
    ! CHECK-NEXT: fir.if %[[C1]] {
    ! CHECK-NEXT: fir.store %c1_i32
    ! CHECK-NEXT: } else {
    ! CHECK-NEXT: %[[C2:.*]] = arith.cmpi eq, %[[N]], %c2_i32 : i32
    ! CHECK-NEXT: fir.if %[[C2]] {
    ! CHECK-NEXT: fir.store %c2_i32
    ! CHECK-NEXT: } else {
    ! CHECK-NEXT: %[[C3:.*]] = arith.cmpi eq, %[[N]], %c3_i32 : i32
    ! CHECK-NEXT: fir.if %[[C3]] {
    ! CHECK-NEXT: fir.store %c3_i32
    ! CHECK-NEXT: } else {
    ! CHECK-NEXT: %[[C4L:.*]] = arith.cmpi sge, %[[N]], %c4_i32 : i32
    ! CHECK-NEXT: %[[C4U:.*]] = arith.cmpi sle, %[[N]], %c5_i32 : i32
    ! CHECK-NEXT: %[[C4:.*]] = arith.andi %[[C4L]], %[[C4U]] : i1
    ! CHECK-NEXT: fir.if %[[C4]] {
    ! CHECK-NEXT: fir.store %c4_i32
    ! CHECK-NEXT: } else {
    ! CHECK-NEXT: %[[C6:.*]] = arith.cmpi eq, %[[N]], %c6_i32 : i32
    ! CHECK-NEXT: fir.if %[[C6]] {
    ! CHECK-NEXT: fir.store %c6_i32
    ! CHECK-NEXT: } else {
    ! CHECK-NEXT: %[[C7A:.*]] = arith.cmpi eq, %[[N]], %c7_i32 : i32
    ! CHECK-NEXT: %[[C7BL:.*]] = arith.cmpi sge, %[[N]], %c8_i32 : i32
    ! CHECK-NEXT: %[[C7BU:.*]] = arith.cmpi sle, %[[N]], %c15_i32 : i32
    ! CHECK-NEXT: %[[C7B:.*]] = arith.andi %[[C7BL]], %[[C7BU]] : i1
    ! CHECK-NEXT: %[[C7AB:.*]] = arith.ori %[[C7A]], %[[C7B]] : i1
    ! CHECK-NEXT: %[[C7C:.*]] = arith.cmpi sge, %[[N]], %c21_i32 : i32
    ! CHECK-NEXT: %[[C7:.*]] = arith.ori %[[C7AB]], %[[C7C]] : i1
    ! CHECK-NEXT: fir.if %[[C7]] {
    ! CHECK-NEXT: fir.store %c7_i32
    ! CHECK-NEXT: } else {
    ! CHECK-NEXT: fir.store %c0_i32
    select case(n)
    case (:1)
      nn = 1
    case (2)
      nn = 2
    case default
      nn = 0
    case (3)
      nn = 3
    case (4:5+1-1)
      nn = 4
    case (6)
      nn = 6
    case (7,8:15,21:)
      nn = 7
    end select
    sinteger = nn
  end

  ! CHECK-LABEL: slogical
  ! CHECK-NOT: arith.constant 888
  subroutine slogical(L)
    logical :: L
    n1 = 0
    n2 = 0
    n3 = 0
    n4 = 0
    n5 = 0
    n6 = 0
    n7 = 0
    n8 = 0
    n9 = 0

    select case (L)
    end select

    select case (L)
      ! CHECK: %[[L2:.*]] = fir.convert %{{.*}} : (!fir.logical<4>) -> i1
      ! CHECK-NEXT: %[[F2:.*]] = arith.cmpi eq, %[[L2]], %false : i1
      ! CHECK-NEXT: fir.if %[[F2]] {
      ! CHECK-NEXT: fir.store %c1_i32
      ! CHECK-NEXT: }
      case (.false.)
        n2 = 1
    end select

    select case (L)
      ! CHECK: %[[L3:.*]] = fir.convert %{{.*}} : (!fir.logical<4>) -> i1
      ! CHECK-NEXT: fir.if %[[L3]] {
      ! CHECK-NEXT: fir.store %c2_i32
      ! CHECK-NEXT: }
      case (.true.)
        n3 = 2
    end select

    select case (L)
      ! CHECK-NOT: fir.if
      ! CHECK: fir.store %c3_i32
      case default
        n4 = 3
    end select

    ! With both a .false. and a .true. CASE, the second one needs no test.
    select case (L)
      ! CHECK: %[[L5:.*]] = fir.convert %{{.*}} : (!fir.logical<4>) -> i1
      ! CHECK-NEXT: %[[F5:.*]] = arith.cmpi eq, %[[L5]], %false : i1
      ! CHECK-NEXT: fir.if %[[F5]] {
      ! CHECK-NEXT: fir.store %c1_i32
      ! CHECK-NEXT: } else {
      ! CHECK-NEXT: fir.store %c2_i32
      ! CHECK-NEXT: }
      case (.false.)
        n5 = 1
      case (.true.)
        n5 = 2
    end select

    select case (L)
      ! CHECK: %[[L6:.*]] = fir.convert %{{.*}} : (!fir.logical<4>) -> i1
      ! CHECK-NEXT: %[[F6:.*]] = arith.cmpi eq, %[[L6]], %false : i1
      ! CHECK-NEXT: fir.if %[[F6]] {
      ! CHECK-NEXT: fir.store %c1_i32
      ! CHECK-NEXT: } else {
      ! CHECK-NEXT: fir.store %c3_i32
      ! CHECK-NEXT: }
      case (.false.)
        n6 = 1
      case default
        n6 = 3
    end select

    select case (L)
      ! CHECK: %[[L7:.*]] = fir.convert %{{.*}} : (!fir.logical<4>) -> i1
      ! CHECK-NEXT: fir.if %[[L7]] {
      ! CHECK-NEXT: fir.store %c2_i32
      ! CHECK-NEXT: } else {
      ! CHECK-NEXT: fir.store %c3_i32
      ! CHECK-NEXT: }
      case (.true.)
        n7 = 2
      case default
        n7 = 3
    end select

    ! CASE DEFAULT can never be selected, and is not generated.
    select case (L)
      ! CHECK: %[[L8:.*]] = fir.convert %{{.*}} : (!fir.logical<4>) -> i1
      ! CHECK-NEXT: %[[F8:.*]] = arith.cmpi eq, %[[L8]], %false : i1
      ! CHECK-NEXT: fir.if %[[F8]] {
      ! CHECK-NEXT: fir.store %c1_i32
      ! CHECK-NEXT: } else {
      ! CHECK-NEXT: fir.store %c2_i32
      ! CHECK-NEXT: }
      case (.false.)
        n8 = 1
      case (.true.)
        n8 = 2
      case default ! dead
        n8 = 888
    end select

    ! A single CASE with both values is always selected, so it needs no test.
    ! CASE DEFAULT can never be selected, and is not generated.
    select case (L)
      ! CHECK-NOT: fir.if
      ! CHECK: fir.store %c4_i32
      ! CHECK-NOT: arith.constant 999
      ! CHECK: fir.call @_FortranAioBeginExternalListOutput
      case (.true., .false.)
        n9 = 4
      case default ! dead
        n9 = 999
    end select

    print*, n1, n2, n3, n4, n5, n6, n7, n8, n9
  end

  ! CHECK-LABEL: scharacter
  subroutine scharacter(c)
    character(*) :: c
    nn = 0
    select case (c)
      case default
        nn = -1
      ! NOTE: common pattern of character comparison: at -O0, runtime function
      ! is called, followed by comparison of i32 values. At -O1 and above, 
      ! inline comparison code is done using loops. The comparison code ends
      ! with comparison of i8 values. At either -O0 or -O1, the comparison
      ! result is the condition of a fir.if, possibly combined with the
      ! results of other comparisons. This comparison pattern is used
      ! throughout this file.
      !
      ! <= 'd'
      ! CHECK-O0: CharacterCompareScalar1
      ! CHECK-O0-NEXT: arith.cmpi sle, %{{[0-9]+}}, %c{{[0-9]+}}_i32 : i32
      ! CHECK-O1: fir.do_loop {{.*}} -> (i8) {
      ! CHECK-O1: arith.cmpi sle, %{{[0-9]+}}, %c{{[0-9]+}}_i8 : i8
      ! CHECK-NEXT: fir.if
      case (:'d')
        nn = 10
      ! 'ff' <= ... <= 'ffff'
      ! CHECK-O0: CharacterCompareScalar1
      ! CHECK-O0-NEXT: arith.cmpi sge, %{{[0-9]+}}, %c{{[0-9]+}}_i32 : i32
      ! CHECK-O1: fir.do_loop {{.*}} -> (i8) {
      ! CHECK-O1: arith.cmpi sge, %{{[0-9]+}}, %c{{[0-9]+}}_i8 : i8
      ! CHECK-O0: CharacterCompareScalar1
      ! CHECK-O0-NEXT: arith.cmpi sle, %{{[0-9]+}}, %c{{[0-9]+}}_i32 : i32
      ! CHECK-O1: fir.do_loop {{.*}} -> (i8) {
      ! CHECK-O1: arith.cmpi sle, %{{[0-9]+}}, %c{{[0-9]+}}_i8 : i8
      ! CHECK-NEXT: arith.andi
      ! CHECK-NEXT: fir.if
      case ('ff':'ffff')
        nn = 20
      ! == 'm'
      ! CHECK-O0: CharacterCompareScalar1
      ! CHECK-O0-NEXT: arith.cmpi eq, %{{[0-9]+}}, %c{{[0-9]+}}_i32 : i32
      ! CHECK-O1: fir.do_loop {{.*}} -> (i8) {
      ! CHECK-O1: arith.cmpi eq, %{{[0-9]+}}, %c{{[0-9]+}}_i8 : i8
      ! CHECK-NEXT: fir.if
      case ('m')
        nn = 30
      ! == 'qq'
      ! CHECK-O0: CharacterCompareScalar1
      ! CHECK-O0-NEXT: arith.cmpi eq, %{{[0-9]+}}, %c{{[0-9]+}}_i32 : i32
      ! CHECK-O1: fir.do_loop {{.*}} -> (i8) {
      ! CHECK-O1: arith.cmpi eq, %{{[0-9]+}}, %c{{[0-9]+}}_i8 : i8
      ! CHECK-NEXT: fir.if
      case ('qq')
        nn = 40
      ! >= 'x'
      ! CHECK-O0: CharacterCompareScalar1
      ! CHECK-O0-NEXT: arith.cmpi sge, %{{[0-9]+}}, %c{{[0-9]+}}_i32 : i32
      ! CHECK-O1: fir.do_loop {{.*}} -> (i8) {
      ! CHECK-O1: arith.cmpi sge, %{{[0-9]+}}, %c{{[0-9]+}}_i8 : i8
      ! CHECK-NEXT: fir.if
      case ('x':)
        nn = 50
    end select
    print*, nn
  end

  ! CHECK-LABEL: func.func @_QPscharacter1
  subroutine scharacter1(s)
    character(len=3) :: s
    n = 0

    ! CHECK: %[[STR00:[0-9]+]] = fir.declare {{.*}} uniq_name("_QQclX3030")
    ! CHECK: %[[STR00_CONV:[0-9]+]] = fir.convert %[[STR00]]

    ! CHECK-O0: fir.call @_FortranACharacterCompareScalar1({{.*}}, %[[STR00_CONV]]
    ! CHECK-O0-NEXT: arith.cmpi sge, {{.*}}, %c0_i32 : i32
    ! CHECK-O1: fir.do_loop {{.*}} -> (i8) {
    ! CHECK-O1: arith.cmpi sge, %{{[0-9]+}}, %c{{[0-9]+}}_i8 : i8
    ! CHECK-NEXT: fir.if
    if (lge(s,'00')) then

      ! CHECK-O0: fir.call @_FortranATrim
      ! CHECK-O1-NOT: fir.call @_FortranATrim
      ! CHECK-O1: fir.iterate_while

      ! == '11'
      ! CHECK: %[[STR11:[0-9]+]] = fir.declare {{.*}} uniq_name("_QQclX3131")
      ! CHECK-O0: %[[STR11_CONV:[0-9]+]] = fir.convert %[[STR11]]
      ! CHECK-O0: fir.call @_FortranACharacterCompareScalar1({{.*}}, %[[STR11_CONV]]
      ! CHECK-O0-NEXT: arith.cmpi eq,{{.*}}, %c0_i32 : i32
      ! CHECK-O1: fir.do_loop {{.*}} -> (i8) {
      ! CHECK-O1: arith.cmpi eq, %{{[0-9]+}}, %c{{[0-9]+}}_i8 : i8
      ! CHECK-NEXT: fir.if
      select case(trim(s))
      case('11')
        n = 1

      case default
        continue

      ! == '22'
      ! CHECK: %[[STR22:[0-9]+]] = fir.declare {{.*}} uniq_name("_QQclX3232")
      ! CHECK-O0: %[[STR22_CONV:[0-9]+]] = fir.convert %[[STR22]]
      ! CHECK-O0: fir.call @_FortranACharacterCompareScalar1({{.*}}, %[[STR22_CONV]]
      ! CHECK-O0-NEXT: arith.cmpi eq,{{.*}}, %c0_i32 : i32
      ! CHECK-O1: fir.do_loop {{.*}} -> (i8) {
      ! CHECK-O1: arith.cmpi eq, %{{[0-9]+}}, %c{{[0-9]+}}_i8 : i8
      ! CHECK-NEXT: fir.if
      case('22')
        n = 2

      ! == '33'
      ! CHECK: %[[STR33:[0-9]+]] = fir.declare {{.*}} uniq_name("_QQclX3333")
      ! CHECK-O0: %[[STR33_CONV:[0-9]+]] = fir.convert %[[STR33]]
      ! CHECK-O0: fir.call @_FortranACharacterCompareScalar1({{.*}}, %[[STR33_CONV]]
      ! CHECK-O0-NEXT: arith.cmpi eq,{{.*}}, %c0_i32 : i32
      ! CHECK-O1: fir.do_loop {{.*}} -> (i8) {
      ! CHECK-O1: arith.cmpi eq, %{{[0-9]+}}, %c{{[0-9]+}}_i8 : i8
      ! CHECK-NEXT: fir.if
      case('33')
        n = 3

      ! >= '44'
      ! CHECK: %[[STR44:[0-9]+]] = fir.declare {{.*}} uniq_name("_QQclX3434")
      ! CHECK-O0: %[[STR44_CONV:[0-9]+]] = fir.convert %[[STR44]]
      ! CHECK-O0: fir.call @_FortranACharacterCompareScalar1({{.*}}, %[[STR44_CONV]]
      ! CHECK-O0-NEXT: arith.cmpi sge,{{.*}}, %c0_i32 : i32
      ! CHECK-O1: fir.do_loop {{.*}} -> (i8) {
      ! CHECK-O1: arith.cmpi sge, %{{[0-9]+}}, %c{{[0-9]+}}_i8 : i8
      ! <= '55'
      ! CHECK: %[[STR55:[0-9]+]] = fir.declare {{.*}} uniq_name("_QQclX3535")
      ! CHECK-O0: %[[STR55_CONV:[0-9]+]] = fir.convert %[[STR55]]
      ! CHECK-O0: fir.call @_FortranACharacterCompareScalar1({{.*}}, %[[STR55_CONV]]
      ! CHECK-O0-NEXT: arith.cmpi sle,{{.*}}, %c0_i32 : i32
      ! CHECK-O1: fir.do_loop {{.*}} -> (i8) {
      ! CHECK-O1: arith.cmpi sle, %{{[0-9]+}}, %c{{[0-9]+}}_i8 : i8
      ! CHECK-NEXT: arith.andi
      ! >= '66'
      ! CHECK: %[[STR66:[0-9]+]] = fir.declare {{.*}} uniq_name("_QQclX3636")
      ! CHECK-O0: %[[STR66_CONV:[0-9]+]] = fir.convert %[[STR66]]
      ! CHECK-O0: fir.call @_FortranACharacterCompareScalar1({{.*}}, %[[STR66_CONV]]
      ! CHECK-O0-NEXT: arith.cmpi sge,{{.*}}, %c0_i32 : i32
      ! CHECK-O1: fir.do_loop {{.*}} -> (i8) {
      ! CHECK-O1: arith.cmpi sge, %{{[0-9]+}}, %c{{[0-9]+}}_i8 : i8
      ! <= '77'
      ! CHECK: %[[STR77:[0-9]+]] = fir.declare {{.*}} uniq_name("_QQclX3737")
      ! CHECK-O0: %[[STR77_CONV:[0-9]+]] = fir.convert %[[STR77]]
      ! CHECK-O0: fir.call @_FortranACharacterCompareScalar1({{.*}}, %[[STR77_CONV]]
      ! CHECK-O0-NEXT: arith.cmpi sle,{{.*}}, %c0_i32 : i32
      ! CHECK-O1: fir.do_loop {{.*}} -> (i8) {
      ! CHECK-O1: arith.cmpi sle, %{{[0-9]+}}, %c{{[0-9]+}}_i8 : i8
      ! CHECK-NEXT: arith.andi
      ! CHECK-NEXT: arith.ori
      ! >= '88'
      ! CHECK: %[[STR88:[0-9]+]] = fir.declare {{.*}} uniq_name("_QQclX3838")
      ! CHECK-O0: %[[STR88_CONV:[0-9]+]] = fir.convert %[[STR88]]
      ! CHECK-O0: fir.call @_FortranACharacterCompareScalar1({{.*}}, %[[STR88_CONV]]
      ! CHECK-O0-NEXT: arith.cmpi sge,{{.*}}, %c0_i32 : i32
      ! CHECK-O1: fir.do_loop {{.*}} -> (i8) {
      ! CHECK-O1: arith.cmpi sge, %{{[0-9]+}}, %c{{[0-9]+}}_i8 : i8
      ! CHECK-NEXT: arith.ori
      ! CHECK-NEXT: fir.if
      case('44':'55','66':'77','88':)
        n = 4
      end select
    end if
    print*, n
  end subroutine

  ! CHECK-LABEL: func @_QPscharacter2
  subroutine scharacter2(s)
    character(len=3) :: s
    ! CHECK: %[[N:[0-9]+]] = fir.declare {{.*}} uniq_name("_QFscharacter2En")
    ! CHECK: fir.store %c-10_i32 to %[[N]] : !fir.ref<i32>
    n = -10
    ! CHECK-O0: fir.call @_FortranATrim(
    ! CHECK-O1-NOT: fir.call @_FortranATrim(
    ! CHECK-O1: fir.iterate_while
    select case(trim(s))
    case default
      ! CHECK: fir.store %c9_i32 to %[[N]] : !fir.ref<i32>
      n = 9
    end select

    ! CHECK: fir.call @_FortranAioBeginExternalListOutput(
    print*, n

    ! CHECK:  fir.store %c-2_i32 to %[[N]] : !fir.ref<i32>
    n = -2

    ! CHECK-O0: fir.call @_FortranATrim(
    ! CHECK-O1-NOT: fir.call @_FortranATrim(
    ! CHECK-O1: fir.iterate_while
    select case(trim(s))
    end select
    ! CHECK: fir.call @_FortranAioBeginExternalListOutput(
    print*, n
  end subroutine

  ! CHECK-LABEL: func @_QPsempty
  ! empty select case blocks
  subroutine sempty(n)
    !CHECK: %[[C1:.*]] = arith.cmpi eq, %{{.*}}, %c1_i32 : i32
    !CHECK-NEXT: fir.if %[[C1]] {
    select case (n)
      case (1)
        !CHECK: fir.call @_FortranAioBeginExternalListOutput(
        !CHECK: } else {
        !CHECK-NEXT: %[[C2:.*]] = arith.cmpi eq, %{{.*}}, %c2_i32 : i32
        !CHECK-NEXT: fir.if %[[C2]] {
        !CHECK-NEXT: } else {
        print*, n, 'i:case 1'
      case (2)
      ! (empty) print*, n, 'i:case 2'
      case default
        print*, n, 'i:case default'
    end select
    select case (char(ichar('0')+n))
    ! == '1'
    ! CHECK-O0: fir.call @_FortranACharacterCompareScalar1(
    ! CHECK-O0-NEXT: arith.cmpi eq, {{.*}}, %c0_i32 : i32
    ! CHECK-O1: fir.do_loop {{.*}} -> (i8) {
    ! CHECK-O1: arith.cmpi eq, %{{[0-9]+}}, %c{{[0-9]+}}_i8 : i8
    ! CHECK-NEXT: fir.if
      case ('1')
        print*, n, 'c:case 1'
      case ('2')
    ! == '2'
    ! CHECK-O0: fir.call @_FortranACharacterCompareScalar1(
    ! CHECK-O0-NEXT: arith.cmpi eq, {{.*}}, %c0_i32 : i32
    ! CHECK-O1: fir.do_loop {{.*}} -> (i8) {
    ! CHECK-O1: arith.cmpi eq, %{{[0-9]+}}, %c{{[0-9]+}}_i8 : i8
    ! CHECK-NEXT: fir.if
      ! (empty) print*, n, 'c:case 2'
      case default
        print*, n, 'c:case default'
    end select
    ! CHECK: return
  end subroutine

  ! CHECK-LABEL: func @_QPsgoto
  ! select case with goto exit
  subroutine sgoto
    n = 0
    ! The SELECT CASE and its GOTOs branch only within the loop body, so the
    ! loop keeps its structured form and the raw blocks are confined to a wrap.
    ! CHECK: fir.do_loop
    ! CHECK: scf.execute_region no_inline {
    do i=1,8
      ! CHECK: fir.select_case %{{[0-9]+}} : i32 [#fir.upper, %c2_i32, ^bb{{.*}}, #fir.lower, %c5_i32, ^bb{{.*}}, unit, ^bb{{.*}}]
      select case(i)
      case (:2)
        ! CHECK-DAG: arith.muli {{.*}}, %c10_i32 : i32
        n = i * 10
      case (5:)
        ! CHECK-DAG: arith.muli {{.*}}, %c1000_i32 : i32
        n = i * 1000
        ! CHECK-DAG: arith.cmpi sle, {{.*}}, %c6_i32 : i32
        ! CHECK-NEXT: cf.cond_br
        if (i <= 6) goto 9
        ! CHECK-DAG: arith.muli {{.*}}, %c10000_i32 : i32
        n = i * 10000
      case default
        ! CHECK-DAG: arith.muli {{.*}}, %c100_i32 : i32
        n = i * 100
  9   end select
      print*, n
    enddo
    ! CHECK: return
  end

  ! CHECK-LABEL: func @_QPswhere
  subroutine swhere(num)
    implicit none

    integer, intent(in) :: num
    real, dimension(1) :: array

    array = 0.0

    ! CHECK: %[[C1:.*]] = arith.cmpi eq, %{{.*}}, %c1_i32 : i32
    ! CHECK-NEXT: fir.if %[[C1]] {
    select case (num)
    case (1)
      ! CHECK: fir.do_loop
      where (array >= 0.0)
        array = 42
      end where
    case default
      ! CHECK: } else {
      ! CHECK: fir.do_loop
      array = -1
    end select
    ! CHECK-NOT: cf.br
    ! CHECK: fir.call @_FortranAioBeginExternalListOutput(
    print*, array(1)
  end subroutine swhere

  ! CHECK-LABEL: func @_QPsforall
  subroutine sforall(num)
    implicit none

    integer, intent(in) :: num
    real, dimension(1) :: array
    integer :: i

    array = 0.0

    ! CHECK: %[[C1:.*]] = arith.cmpi eq, %{{.*}}, %c1_i32 : i32
    ! CHECK-NEXT: fir.if %[[C1]] {
    select case (num)
    case (1)
      ! CHECK: fir.do_loop
      forall (i = 1:size(array)) array(i) = 42
    case default
      ! CHECK: } else {
      ! CHECK: fir.do_loop
      array = -1
    end select
    ! CHECK-NOT: cf.br
    ! CHECK: fir.call @_FortranAioBeginExternalListOutput(
    print*, array(1)
  end subroutine sforall

  ! CHECK-LABEL: func @_QPsnested
  subroutine snested(str)
    character(*), optional :: str
    integer :: num

    ! CHECK: fir.is_present
    if (present(str)) then
      ! CHECK-O0: fir.call @_FortranATrim
      ! CHECK-O1-NOT: fir.call @_FortranATrim
      ! CHECK-O1: fir.iterate_while
      select case (trim(str))
        ! == 'a'
        ! CHECK-O0: fir.call @_FortranACharacterCompareScalar1
        ! CHECK-O0-NEXT: arith.cmpi eq, {{.*}}, %c0_i32 : i32
        ! CHECK-O1: fir.do_loop {{.*}} -> (i8) {
        ! CHECK-O1: arith.cmpi eq, %{{[0-9]+}}, %c{{[0-9]+}}_i8 : i8
        case ('a')
          ! CHECK-DAG: fir.store %c10_i32 to {{.*}} : !fir.ref<i32>
          num = 10
        case default
          ! CHECK-DAG: fir.store %c20_i32 to {{.*}} : !fir.ref<i32>
          num = 20
      end select
    else
      ! CHECK-DAG: fir.store %c30_i32 to {{.*}} : !fir.ref<i32>
      num = 30
    end if
  end subroutine snested

  ! CHECK-LABEL: main
  program p
    integer sinteger, v(10)

    n = -10
    do j = 1, 4
      do k = 1, 10
        n = n + 1
        v(k) = sinteger(n)
      enddo
      ! expected output:  1 1 1 1 1 1 1 1 1 1
      !                   1 2 3 4 4 6 7 7 7 7
      !                   7 7 7 7 7 0 0 0 0 0
      !                   7 7 7 7 7 7 7 7 7 7
      print*, v
    enddo

    print*
    call slogical(.false.)    ! expected output:  0 1 0 3 1 1 3 1
    call slogical(.true.)     ! expected output:  0 0 2 3 2 3 2 2

    print*
    call scharacter('aa')     ! expected output: 10
    call scharacter('d')      ! expected output: 10
    call scharacter('f')      ! expected output: -1
    call scharacter('ff')     ! expected output: 20
    call scharacter('fff')    ! expected output: 20
    call scharacter('ffff')   ! expected output: 20
    call scharacter('fffff')  ! expected output: -1
    call scharacter('jj')     ! expected output: -1
    call scharacter('m')      ! expected output: 30
    call scharacter('q')      ! expected output: -1
    call scharacter('qq')     ! expected output: 40
    call scharacter('qqq')    ! expected output: -1
    call scharacter('vv')     ! expected output: -1
    call scharacter('xx')     ! expected output: 50
    call scharacter('zz')     ! expected output: 50

    print*
    call scharacter1('99 ')   ! expected output:  4
    call scharacter1('88 ')   ! expected output:  4
    call scharacter1('77 ')   ! expected output:  4
    call scharacter1('66 ')   ! expected output:  4
    call scharacter1('55 ')   ! expected output:  4
    call scharacter1('44 ')   ! expected output:  4
    call scharacter1('33 ')   ! expected output:  3
    call scharacter1('22 ')   ! expected output:  2
    call scharacter1('11 ')   ! expected output:  1
    call scharacter1('00 ')   ! expected output:  0
    call scharacter1('.  ')   ! expected output:  0
    call scharacter1('   ')   ! expected output:  0

    print*
    call scharacter2('99 ')   ! expected output:  9 -2
    call scharacter2('22 ')   ! expected output:  9 -2
    call scharacter2('.  ')   ! expected output:  9 -2
    call scharacter2('   ')   ! expected output:  9 -2

    print*
    call sempty(0)            ! expected output: 0 i:case default 0; c:case default
    call sempty(1)            ! expected output: 1 i:case 1; 1 c:case 1
    call sempty(2)            ! no output
    call sempty(3)            ! expected output: 3 i:case default; 3 c:case default

    print*
    call sgoto                ! expected output:  10 20 300 400 5000 6000 70000 80000

    print*
    call swhere(1)            ! expected output: 42.
    call sforall(1)           ! expected output: 42.
  end

  ! The CASE blocks are empty, so the fir.if nests fold away.
  ! sinteger16body checks the comparisons with these constants.
  ! CHECK-LABEL: func.func @_QPsinteger16()
  ! CHECK-NOT: arith.cmpi
  ! CHECK-NOT: fir.if
  ! CHECK-NOT: fir.select_case
  ! CHECK: return
  subroutine sinteger16()
    integer(16) :: i

    ! Test negative INTEGER(16) constant.
    i = -3_16
    select case (i)
    case (-3_16)
      continue
    case default
      continue
    end select

    ! Test INTEGER(16) constant greater than INT64_MAX.
    i = 2_16**70
    select case (i)
    case (2_16**70)
      continue
    case default
      continue
    end select

    ! Test negative INTEGER(16) constant less than INT64_MIN.
    i = -2_16**70
    select case (i)
    case (-2_16**70)
      continue
    case default
      continue
    end select

    ! Test ordinary INTEGER(16) constant.
    i = 3_16
    select case (i)
    case (3_16)
      continue
    case default
      continue
    end select
  end subroutine sinteger16

  ! sinteger16rangebody checks the comparisons with these constants.
  ! CHECK-LABEL: func.func @_QPsinteger16range(
  ! CHECK-NOT: arith.cmpi
  ! CHECK-NOT: fir.if
  ! CHECK-NOT: fir.select_case
  ! CHECK: return
  subroutine sinteger16range(i)
    integer(16) :: i
    select case (i)
    case (:-2_16**70 - 1_16)
      continue
    case (-2_16**70:-3_16)
      continue
    case (2_16**70:)
      continue
    end select
  end subroutine sinteger16range

  ! CHECK-LABEL: func.func @_QPsinteger16body()
  subroutine sinteger16body()
    integer(16) :: i

    ! Test negative INTEGER(16) constant.
    i = -3_16
    ! CHECK: %[[EQ1:.*]] = arith.cmpi eq, %{{.*}}, %c-3_i128 : i128
    ! CHECK-NEXT: fir.if %[[EQ1]] {
    select case (i)
    case (-3_16)
      call sink(1)
    case default
      call sink(2)
    end select

    ! Test INTEGER(16) constant greater than INT64_MAX.
    i = 2_16**70
    ! CHECK: %[[EQ2:.*]] = arith.cmpi eq, %{{.*}}, %c1180591620717411303424_i128 : i128
    ! CHECK-NEXT: fir.if %[[EQ2]] {
    select case (i)
    case (2_16**70)
      call sink(3)
    case default
      call sink(4)
    end select

    ! Test negative INTEGER(16) constant less than INT64_MIN.
    i = -2_16**70
    ! CHECK: %[[EQ3:.*]] = arith.cmpi eq, %{{.*}}, %c-1180591620717411303424_i128 : i128
    ! CHECK-NEXT: fir.if %[[EQ3]] {
    select case (i)
    case (-2_16**70)
      call sink(5)
    case default
      call sink(6)
    end select

    ! Test ordinary INTEGER(16) constant.
    i = 3_16
    ! CHECK: %[[EQ4:.*]] = arith.cmpi eq, %{{.*}}, %c3_i128 : i128
    ! CHECK-NEXT: fir.if %[[EQ4]] {
    select case (i)
    case (3_16)
      call sink(7)
    case default
      call sink(8)
    end select
  end subroutine sinteger16body

  ! CHECK-LABEL: func.func @_QPsinteger16rangebody(
  subroutine sinteger16rangebody(i)
    integer(16) :: i
    ! CHECK: %[[I:.*]] = fir.load %{{.*}} : !fir.ref<i128>
    ! CHECK: %[[UP:.*]] = arith.cmpi sle, %[[I]], %c-1180591620717411303425_i128{{[_0-9]*}} : i128
    ! CHECK-NEXT: fir.if %[[UP]] {
    ! CHECK: } else {
    ! CHECK-NEXT: %[[LO2:.*]] = arith.cmpi sge, %[[I]], %c-1180591620717411303424_i128{{[_0-9]*}} : i128
    ! CHECK-NEXT: %[[UP2:.*]] = arith.cmpi sle, %[[I]], %c-3_i128{{[_0-9]*}} : i128
    ! CHECK-NEXT: %[[IN2:.*]] = arith.andi %[[LO2]], %[[UP2]] : i1
    ! CHECK-NEXT: fir.if %[[IN2]] {
    ! CHECK: } else {
    ! CHECK-NEXT: %[[LO3:.*]] = arith.cmpi sge, %[[I]], %c1180591620717411303424_i128{{[_0-9]*}} : i128
    ! CHECK-NEXT: fir.if %[[LO3]] {
    select case (i)
    case (:-2_16**70 - 1_16)
      call sink(1)
    case (-2_16**70:-3_16)
      call sink(2)
    case (2_16**70:)
      call sink(3)
    end select
  end subroutine sinteger16rangebody

  ! A SELECT CASE in a DO CONCURRENT body is a fir.if nest, so the body needs
  ! no scf.execute_region.
  ! CHECK-LABEL: func.func @_QPsdoconcurrent(
  subroutine sdoconcurrent(n, a, tag)
    integer :: n, tag, i
    real :: a(n)
    ! CHECK: fir.do_concurrent {
    ! CHECK: fir.do_concurrent.loop
    ! CHECK-NOT: scf.execute_region
    ! CHECK: %[[CASE1:.*]] = arith.cmpi eq, %{{.*}}, %c1_i32 : i32
    ! CHECK-NEXT: fir.if %[[CASE1]] {
    ! CHECK: } else {
    ! CHECK-NOT: fir.select_case
    ! CHECK: return
    do concurrent (i = 1:n)
      select case (tag)
      case (1)
        a(i) = 1
      case default
        a(i) = 0
      end select
    end do
  end subroutine sdoconcurrent

  module select_case_final
    type :: t
      integer :: i
    contains
      final :: t_final
    end type
  contains
    subroutine t_final(x)
      type(t) :: x
    end subroutine
    function make_t(i)
      integer :: i
      type(t) :: make_t
      make_t%i = i
    end function
    integer function get_i(x)
      type(t) :: x
      get_i = x%i
    end function
    logical function is_one(x)
      type(t) :: x
      is_one = x%i == 1
    end function
    character(3) function name_of(x)
      type(t) :: x
      name_of = 'one'
      if (x%i /= 1) name_of = 'two'
    end function
  end module

  ! As in the unstructured lowering, the function result in an INTEGER
  ! selector is finalized before any CASE block runs.
  ! CHECK-LABEL: func.func @_QPsfinalselector(
  subroutine sfinalselector(i)
    use select_case_final
    integer :: i
    ! CHECK: %[[TMP:.*]] = fir.alloca !fir.type<_QMselect_case_finalTt{i:i32}> <{bindc_name = ".result"}>
    ! CHECK: %[[RESULT:.*]] = fir.call @_QMselect_case_finalPmake_t(
    ! CHECK: %[[SELECTOR:.*]] = fir.call @_QMselect_case_finalPget_i(
    ! CHECK-NEXT: %[[BOX:.*]] = fir.embox %[[TMP]] : (!fir.ref<!fir.type<_QMselect_case_finalTt{i:i32}>>) -> !fir.box<!fir.type<_QMselect_case_finalTt{i:i32}>>
    ! CHECK-NEXT: %[[BOX_NONE:.*]] = fir.convert %[[BOX]] : (!fir.box<!fir.type<_QMselect_case_finalTt{i:i32}>>) -> !fir.box<none>
    ! CHECK-NEXT: fir.call @_FortranADestroy(%[[BOX_NONE]])
    ! CHECK-NEXT: %[[CASE1:.*]] = arith.cmpi eq, %[[SELECTOR]], %c1_i32 : i32
    ! CHECK-NEXT: fir.if %[[CASE1]] {
    ! CHECK: fir.call @_QPsink(
    ! CHECK: } else {
    ! CHECK: fir.call @_QPsink(
    ! CHECK: }
    ! CHECK-NOT: _FortranADestroy
    ! CHECK: return
    select case (get_i(make_t(i)))
    case (1)
      call sink(1)
    case default
      call sink(2)
    end select
  end subroutine sfinalselector

  ! As in the unstructured lowering, the function result in a LOGICAL
  ! selector is finalized after the construct.
  ! CHECK-LABEL: func.func @_QPsfinallogicalselector(
  subroutine sfinallogicalselector(i)
    use select_case_final
    integer :: i
    ! CHECK: %[[TMP:.*]] = fir.alloca !fir.type<_QMselect_case_finalTt{i:i32}> <{bindc_name = ".result"}>
    ! CHECK: %[[RESULT:.*]] = fir.call @_QMselect_case_finalPis_one(
    ! CHECK-NEXT: %[[SELECTOR:.*]] = fir.convert %[[RESULT]] : (!fir.logical<4>) -> i1
    ! CHECK-NOT: _FortranADestroy
    ! CHECK: fir.if %[[SELECTOR]] {
    ! CHECK: fir.call @_QPsink(
    ! CHECK: } else {
    ! CHECK: fir.call @_QPsink(
    ! CHECK: }
    ! CHECK-NEXT: %[[BOX:.*]] = fir.embox %[[TMP]]
    ! CHECK-NEXT: %[[BOX_NONE:.*]] = fir.convert %[[BOX]]
    ! CHECK-NEXT: fir.call @_FortranADestroy(%[[BOX_NONE]])
    ! CHECK-NEXT: return
    select case (is_one(make_t(i)))
    case (.true.)
      call sink(1)
    case default
      call sink(2)
    end select
  end subroutine sfinallogicalselector

  ! Same for a CHARACTER selector.
  ! CHECK-LABEL: func.func @_QPsfinalcharselector(
  subroutine sfinalcharselector(i)
    use select_case_final
    integer :: i
    ! CHECK: fir.call @_QMselect_case_finalPname_of(
    ! CHECK-NOT: _FortranADestroy
    ! CHECK: fir.if %{{[0-9]+}} {
    ! CHECK: fir.call @_QPsink(
    ! CHECK: } else {
    ! CHECK: fir.call @_QPsink(
    ! CHECK: }
    ! CHECK: fir.call @_FortranADestroy(
    ! CHECK-NEXT: return
    select case (name_of(make_t(i)))
    case ('one')
      call sink(1)
    case default
      call sink(2)
    end select
  end subroutine sfinalcharselector

  ! The unstructured lowering finalizes the function result in a LOGICAL
  ! selector after the CASE blocks, on each of the two exits from the
  ! construct: the GOTO and the END SELECT.
  ! CHECK-LABEL: func.func @_QPsfinallogicalunstructured(
  subroutine sfinallogicalunstructured(i)
    use select_case_final
    integer :: i
    ! CHECK: %[[TMP:.*]] = fir.alloca !fir.type<_QMselect_case_finalTt{i:i32}> <{bindc_name = ".result"}>
    ! CHECK: %[[RESULT:.*]] = fir.call @_QMselect_case_finalPis_one(
    ! CHECK-NEXT: %[[SELECTOR:.*]] = fir.convert %[[RESULT]] : (!fir.logical<4>) -> i1
    ! CHECK-NEXT: cf.cond_br %[[SELECTOR]]
    ! CHECK: %[[BOX1:.*]] = fir.embox %[[TMP]]
    ! CHECK-NEXT: %[[BOX_NONE1:.*]] = fir.convert %[[BOX1]]
    ! CHECK-NEXT: fir.call @_FortranADestroy(%[[BOX_NONE1]])
    ! CHECK-NEXT: cf.br
    ! CHECK: %[[BOX2:.*]] = fir.embox %[[TMP]]
    ! CHECK-NEXT: %[[BOX_NONE2:.*]] = fir.convert %[[BOX2]]
    ! CHECK-NEXT: fir.call @_FortranADestroy(%[[BOX_NONE2]])
    ! CHECK-NEXT: cf.br
    ! CHECK-NOT: _FortranADestroy
    ! CHECK: return
    select case (is_one(make_t(i)))
    case (.true.)
      call sink(1)
      if (i > 2) goto 10
      call sink(2)
    case default
      call sink(3)
    end select
10  continue
  end subroutine sfinallogicalunstructured

  ! A branch from outside into a CASE block is prohibited (F2023 11.1.1), and
  ! accepted with a warning. The construct is unstructured, so the branch can
  ! reach the CASE block.
  ! CHECK-LABEL: func.func @_QPsgotointoblock(
  ! CHECK-NOT: fir.if
  ! CHECK: fir.select_case %{{.*}} : i32 [#fir.point, %c1_i32, ^[[CASE1:bb[0-9]+]], unit, ^{{bb[0-9]+}}]
  ! CHECK: ^[[CASE1]]:
  ! CHECK-NEXT: cf.br ^[[LABEL20:bb[0-9]+]]
  ! CHECK: ^[[LABEL20]]:  // 2 preds:
  ! CHECK-NEXT: fir.store %c1_i32
  ! CHECK-NOT: fir.if
  ! CHECK: return
  subroutine sgotointoblock(tag, n)
    integer :: tag, n
    if (n > 5) goto 20
    select case (tag)
    case (1)
20    call sink(1)
    case default
      call sink(2)
    end select
  end subroutine sgotointoblock

  ! A branch to the SELECT CASE statement from outside the construct is
  ! allowed. The construct stays structured, and the branch re-evaluates the
  ! selector.
  ! CHECK-LABEL: func.func @_QPsgotoselectstmt(
  ! CHECK: cf.br ^[[SELECT:bb[0-9]+]]
  ! CHECK: ^[[SELECT]]:  // 2 preds:
  ! CHECK-NEXT: %[[TAG:.*]] = fir.load
  ! CHECK-NEXT: %[[CASE1:.*]] = arith.cmpi eq, %[[TAG]], %c1_i32 : i32
  ! CHECK-NEXT: fir.if %[[CASE1]] {
  ! CHECK: } else {
  ! CHECK: }
  ! CHECK-NOT: fir.select_case
  ! CHECK: return
  subroutine sgotoselectstmt(tag, n)
    integer :: tag, n
30  select case (tag)
    case (1)
      n = n + 1
    case default
      n = 0
    end select
    if (n < 5) goto 30
  end subroutine sgotoselectstmt

  ! The unstructured counterpart of the last construct of slogical: the
  ! CASE DEFAULT that can never be selected is not generated either.
  ! CHECK-LABEL: func.func @_QPslogicalbothunstructured(
  ! CHECK-NOT: arith.constant 999
  ! CHECK-O0: cf.cond_br
  ! CHECK: fir.call @_QPsink
  ! CHECK-NOT: arith.constant 999
  ! CHECK: return
  subroutine slogicalbothunstructured(L)
    logical :: L
    select case (L)
    case (.true., .false.)
      call sink(1)
      goto 10
    case default ! dead
      call sink(999)
    end select
10  continue
  end subroutine slogicalbothunstructured
