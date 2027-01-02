! Character literals in the type parameter values of declarations keep their
! case in a module file, and a separate compilation that uses the module reads
! them back.

! RUN: rm -rf %t && split-file %s %t
! RUN: %flang_fc1 -fsyntax-only -J%t %t/m.f90
! RUN: FileCheck --input-file=%t/modfile_type_param_literal.mod %s
! RUN: %flang_fc1 -fdebug-dump-symbols -J%t %t/use.f90 | FileCheck --check-prefix=USE %s

! CHECK: character(1_8,{{.*}}achar({{.*}})=="D"{{.*}})::s
! CHECK: integer({{.*}}achar({{.*}})=="D"{{.*}})::i
! CHECK: character(index("ABC",c),1)::r
! CHECK: character(index("A""B",c)+scan(c,"""")+index(c,"")+index("C'D",c),1)::r
! CHECK: character(index("A\\B",c)+index("C\\""D",c)+index("EF\\",c),1)::r
! CHECK: character(index("A\tB\nD\001\177E",c),1)::r
! CHECK: character(index("\303\204B",c)+index(2_"AB",c2)+index(4_"\303\204B",c4),1)::r
! CHECK: character(findloc([character(kind=1,len=2)::"AB","CD"],c,1_4),1)::r
! CHECK: type(t(n=index("PQ",c)))::r
! CHECK: character(index("ABC",c),1)::d
! CHECK: class(t(n=index("PQ",c))),intent(in)::x
! CHECK: procedure(character(index("AB",c)+findloc([character(kind=1,len=2)::"CD","EF"],c,1_4),1))::fp

! USE: kd, PARAMETER {{.*}} init:4_4
! USE: ki, PARAMETER {{.*}} init:8_4
! USE: f1, PUBLIC (Function): Subprogram result:CHARACTER(index("ABC",c),1) r
! USE: f2, PUBLIC (Function): Subprogram result:CHARACTER(index("A""B",c)+scan(c,"""")+index(c,"")+index("C'D",c),1) r
! USE: f3, PUBLIC (Function): Subprogram result:CHARACTER(index("A\\B",c)+index("C\\""D",c)+index("EF\\",c),1) r
! USE: f4, PUBLIC (Function): Subprogram result:CHARACTER(index("A\tB\nD\001\177E",c),1) r
! USE: f5, PUBLIC (Function): Subprogram result:CHARACTER(index("\303\204B",c)+index(2_"AB",c2)+index(4_"\303\204B",c4),1) r
! USE: f6, PUBLIC (Function): Subprogram result:CHARACTER(findloc([CHARACTER(KIND=1,LEN=2)::"AB","CD"],c,1_4),1) r
! USE: g, PUBLIC (Function): Subprogram result:TYPE(t(n=index("PQ",c))) r
! USE: s, PUBLIC (Subroutine): Subprogram (CHARACTER(1_8,1) c,CHARACTER(index("ABC",c),1) d,CLASS(t(n=index("PQ",c))) x)
! USE: s2, PUBLIC (Subroutine): Subprogram (CHARACTER(2_4,1) c,CHARACTER(index("AB",c)+findloc([CHARACTER(KIND=1,LEN=2)::"CD","EF"],c,1_4),1) fp)

!--- m.f90
module modfile_type_param_literal
  type :: t(n)
    integer, len :: n
    character(n) :: s
  end type
  type :: tk(k)
    integer, kind :: k
    character(kind=merge(4, 1, achar(64 + k) == 'D')) :: s
    integer(kind=merge(8, 4, achar(64 + k) == 'D')) :: i
  end type
contains
  function f1(c) result(r)
    character, intent(in) :: c
    character(len=index('ABC', c)) :: r
    r = ''
  end function
  function f2(c) result(r)
    character, intent(in) :: c
    character(len=index('A"B', c) + scan(c, '"') + index(c, '') + &
      index("C'D", c)) :: r
    r = ''
  end function
  function f3(c) result(r)
    character, intent(in) :: c
    character(len=index('A\B', c) + index('C\"D', c) + index('EF\', c)) :: r
    r = ''
  end function
  function f4(c) result(r)
    character, intent(in) :: c
    character(len=index('A'//achar(9)//'B'//new_line('C')//'D'//achar(1)// &
      achar(127)//'E', c)) :: r
    r = ''
  end function
  function f5(c, c2, c4) result(r)
    character, intent(in) :: c
    character(kind=2), intent(in) :: c2
    character(kind=4), intent(in) :: c4
    character(len=index('ÄB', c) + index(2_'AB', c2) + index(4_'ÄB', c4)) :: r
    r = ''
  end function
  function f6(c) result(r)
    character(len=2), intent(in) :: c
    character(len=findloc(['AB', 'CD'], c, 1)) :: r
    r = ''
  end function
  function g(c) result(r)
    character, intent(in) :: c
    type(t(n=index('PQ', c))) :: r
    r%s = ''
  end function
  subroutine s(c, d, x)
    character, intent(in) :: c
    character(len=index('ABC', c)) :: d
    class(t(n=index('PQ', c))), intent(in) :: x
  end subroutine
  subroutine s2(c, fp)
    character(len=2), intent(in) :: c
    procedure(character(len=index('AB', c) + findloc(['CD', 'EF'], c, 1))) :: fp
  end subroutine
end module

!--- use.f90
subroutine u
  use modfile_type_param_literal
  type(tk(4)) :: v
  integer, parameter :: kd = kind(v%s)
  integer, parameter :: ki = kind(v%i)
end subroutine
