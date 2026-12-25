! RUN: %python %S/test_errors.py %s %flang_fc1 -pedantic -Werror

  write(*, '(B0)')
  write(*, '(B3)')

  !WARNING: Expected 'B' edit descriptor 'w' value [-Werror]
  write(*, '(B)')

  !WARNING: Expected 'EN' edit descriptor 'w' value [-Werror]
  !WARNING: Non-standard '$' edit descriptor [-Werror]
  write(*, '(EN,$)')

  !WARNING: Expected 'G' edit descriptor 'w' value [-Werror]
  write(*, '(3G)')

  !WARNING: Non-standard '\' edit descriptor [-Werror]
  write(*,'(A, \)') 'Hello'

  !WARNING: 'X' edit descriptor must have a positive position value [-Werror]
  write(*, '(X)')

  !WARNING: Legacy 'H' edit descriptor [-Werror]
  write(*, '(3Habc)')

  !WARNING: 'X' edit descriptor must have a positive position value [-Werror]
  !WARNING: Expected ',' or ')' in format expression [-Werror]
  !WARNING: 'X' edit descriptor must have a positive position value [-Werror]
  write(*,'(XX)')

  !WARNING: Expected ',' or ')' in format expression [-Werror]
  write(*,'(RZEN8.2)')

  !WARNING: Expected ',' or ')' in format expression [-Werror]
  write(*,'(3P7I2)')

  !WARNING: Expected ',' or ')' in format expression [-Werror]
  write(*,'(5X i3)')
end
