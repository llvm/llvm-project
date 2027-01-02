! RUN: %python %S/test_errors.py %s %flang_fc1
! Do not crash in statement semantics after a module USE cycle error.
!ERROR: Some modules in this compilation unit form one or more cycles of dependence
module m1
  use m3
end
module m3
  use m1
end
subroutine s1()
  allocate(x1, source = [1, 2, 3, 4, 5])
end
subroutine s2()
  print *, [1, 2, 3]
end
subroutine s3()
  return 1
end
subroutine s4()
  nullify(p)
end
