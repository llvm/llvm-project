program Complex
  implicit none

  complex(4) :: complex_four
  complex(8) :: complex_eight

  complex_four = (4.5_4, 5.5_4)

  complex_eight = (6.5_8, 7.5_8)

  print *, "Done" ! Breakpoint here

end program Complex
