! Unformatted I/O of enumeration type items: the ordinal round-trips, and input
! values out of range are I/O errors, as for formatted input (F2023
! 12.6.4.5.2 p6, 13.7.2.2 p6).

! RUN: %flang %isysroot -L"%libdir" %s -o %t
! RUN: env LD_LIBRARY_PATH="$LD_LIBRARY_PATH:%libdir" %t | FileCheck %s

program enumeration_unformatted_io
  enumeration type :: color
    enumerator :: red, green, blue
  end enumeration type
  type :: holder
    integer :: n
    type(color) :: c
  end type
  type(color) :: c, a(3)
  type(holder) :: h
  character(100) :: msg
  integer :: ios, len, alen

  ! CHECK: iolength: 4 12
  inquire(iolength=len) c
  inquire(iolength=alen) a
  print '(a,i0,1x,i0)', 'iolength: ', len, alen

  ! CHECK: round trip: 2 1 2 3 7 3
  open(10, form='unformatted', status='scratch')
  c = green
  a = [red, green, blue]
  h = holder(7, blue)
  write(10) c, a
  write(10) h
  rewind(10)
  c = red
  a = red
  h = holder(0, red)
  read(10) c, a
  read(10) h
  close(10)
  print '(a,i0,3(1x,i0),1x,i0,1x,i0)', 'round trip: ', int(c), int(a), h%n, &
      int(h%c)

  ! Each error case reads its own record, since the file position is
  ! indeterminate after an error.
  open(10, form='unformatted', access='direct', recl=alen, status='scratch')
  write(10, rec=1) 4
  write(10, rec=2) 0
  write(10, rec=3) 3, 9, 1
  write(10, rec=4) 7, 5

  ! CHECK: too big: T 2 Input value 4 is out of range for enumeration type 'color' (must be from 1 to 3)
  c = green
  read(10, rec=1, iostat=ios, iomsg=msg) c
  print '(a,l1,1x,i0,1x,a)', 'too big: ', ios /= 0, int(c), trim(msg)

  ! CHECK: zero: T 2
  read(10, rec=2, iostat=ios) c
  print '(a,l1,1x,i0)', 'zero: ', ios /= 0, int(c)

  ! CHECK: array: T 3 1 1
  a = red
  read(10, rec=3, iostat=ios) a
  print '(a,l1,3(1x,i0))', 'array: ', ios /= 0, int(a)

  ! CHECK: component: T 7 2
  h = holder(1, green)
  read(10, rec=4, iostat=ios) h
  print '(a,l1,1x,i0,1x,i0)', 'component: ', ios /= 0, h%n, int(h%c)
  close(10)

  ! The ordinal is byte-swapped before it is range checked.
  ! CHECK: swapped: 0 2
  open(10, form='unformatted', status='scratch', convert='swap')
  write(10) 2
  rewind(10)
  c = red
  read(10, iostat=ios) c
  print '(a,i0,1x,i0)', 'swapped: ', ios, int(c)
  close(10)
end program
