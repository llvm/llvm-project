program frameVariable
  implicit none

  real(KIND=4)  :: num_real
  integer(KIND=2)  :: num_int
  logical(KIND=1)  :: num_logical
  complex(KIND=8)  :: num_complex


  num_int    = 152
  num_real   = 2.718281828459045
  num_logical = .TRUE.
  num_complex = (1.3_8, 2.25_8)

  print *, "Done" ! Breakpoint here

end program frameVariable
