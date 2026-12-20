! Test that the openacc module resolves every form of every routine of the
! OpenACC 3.4 runtime API: with and without a byte count, for scalars, arrays,
! sections, allocatables and pointers, the asynchronous variants and the older
! spellings. The calls are never executed, this checks that the program
! compiles and links.

! RUN: %libacctarget-compile-fortran-run-and-check-generic
! REQUIRES: flang, libacctarget, nvidiagpu
! UNSUPPORTED: nvptx64-nvidia-cuda-LTO

! CHECK: PASS

program t
  use openacc
  use iso_c_binding
  implicit none
  integer(acc_handle_kind) :: q, w(2)
  real, target :: a(8), m(2, 2), x
  real, allocatable :: al(:)
  real, pointer :: p(:)
  type(c_ptr) :: d
  character(32) :: s
  integer :: i
  logical :: l
  integer(c_size_t) :: v

  ! Never true: the module has to compile, not to run.
  if (openacc_version < 0) then
    ! copyin, create, copyout, delete: with a byte count, and for arrays.
    call acc_copyin(x, 4_8); call acc_copyin(a, 32_8); call acc_copyin(a)
    call acc_copyin(m); call acc_copyin(al); call acc_copyin(p)
    call acc_copyin(a(2:4)); call acc_copyin(m(:, 2))
    call acc_copyin_async(a, 32_8, q); call acc_copyin_async(a, q)
    call acc_create(x, 4_8); call acc_create(a, 32_8); call acc_create(a)
    call acc_create(m); call acc_create(al); call acc_create(p)
    call acc_create_async(a, 32_8, q); call acc_create_async(a, q)
    call acc_copyout(x, 4_8); call acc_copyout(a, 32_8); call acc_copyout(a)
    call acc_copyout(m); call acc_copyout(al); call acc_copyout(p)
    call acc_copyout_async(a, 32_8, q); call acc_copyout_async(a, q)
    call acc_copyout_finalize(a, 32_8); call acc_copyout_finalize(a)
    call acc_copyout_finalize_async(a, 32_8, q)
    call acc_copyout_finalize_async(a, q)
    call acc_delete(x, 4_8); call acc_delete(a, 32_8); call acc_delete(a)
    call acc_delete(m); call acc_delete(al); call acc_delete(p)
    call acc_delete_async(a, 32_8, q); call acc_delete_async(a, q)
    call acc_delete_finalize(a, 32_8); call acc_delete_finalize(a)
    call acc_delete_finalize_async(a, 32_8, q)
    call acc_delete_finalize_async(a, q)
    call acc_update_device(x, 4_8); call acc_update_device(a, 32_8)
    call acc_update_device(a); call acc_update_device(m)
    call acc_update_device_async(a, 32_8, q); call acc_update_device_async(a, q)
    call acc_update_self(x, 4_8); call acc_update_self(a, 32_8)
    call acc_update_self(a); call acc_update_self(m)
    call acc_update_self_async(a, 32_8, q); call acc_update_self_async(a, q)

    ! The OpenACC 2.0 spellings of copyin and create.
    call acc_pcopyin(a, 32_8); call acc_pcopyin(a)
    call acc_present_or_copyin(a, 32_8); call acc_present_or_copyin(a)
    call acc_pcreate(a, 32_8); call acc_pcreate(a)
    call acc_present_or_create(a, 32_8); call acc_present_or_create(a)

    ! Presence, pointers and attachment.
    l = acc_is_present(a); l = acc_is_present(a, 32_8)
    l = acc_is_present(x, 4_8); l = acc_is_present(m); l = acc_is_present(al)
    d = acc_deviceptr(a); d = acc_hostptr(d)
    call acc_attach(p); call acc_attach_async(p, q)
    call acc_detach(p); call acc_detach_async(p, q)
    call acc_detach_finalize(p); call acc_detach_finalize_async(p, q)

    ! Memory.
    d = acc_malloc(32_8); call acc_free(d)
    call acc_map_data(a, d, 32_8); call acc_unmap_data(a)
    call acc_memcpy_to_device(d, a, 32_8)
    call acc_memcpy_to_device_async(d, a, 32_8, q)
    call acc_memcpy_from_device(a, d, 32_8)
    call acc_memcpy_from_device_async(a, d, 32_8, q)
    call acc_memcpy_device(d, d, 32_8)
    call acc_memcpy_device_async(d, d, 32_8, q)
    call acc_memcpy_d2d(a, m, 16_8, 0, 1)
    call acc_memcpy_d2d_async(a, m, 16_8, 0, 1, q)

    ! Devices and properties.
    i = acc_get_num_devices(acc_device_nvidia)
    call acc_set_device_type(acc_device_default); i = acc_get_device_type()
    call acc_set_device_num(0, acc_device_nvidia)
    i = acc_get_device_num(acc_device_nvidia)
    call acc_init(acc_device_nvidia); call acc_init_device(0, acc_device_nvidia)
    call acc_shutdown(acc_device_nvidia)
    call acc_shutdown_device(0, acc_device_nvidia)
    l = acc_on_device(acc_device_host)
    v = acc_get_property(0, acc_device_nvidia, acc_property_memory)
    v = acc_get_property(0, acc_device_nvidia, acc_property_free_memory)
    v = acc_get_property(0, acc_device_nvidia, acc_property_shared_memory_support)
    call acc_get_property_string(0, acc_device_nvidia, acc_property_name, s)
    call acc_get_property_string(0, acc_device_nvidia, acc_property_vendor, s)
    call acc_get_property_string(0, acc_device_nvidia, acc_property_driver, s)

    ! Queues, and the OpenACC 1.0 spellings of wait.
    i = acc_wait_any(2, w); i = acc_wait_any_device(2, w, 0)
    call acc_wait(q); call acc_wait_async(q, q); call acc_wait_device(q, 0)
    call acc_wait_device_async(q, q, 0)
    call acc_wait_all(); call acc_wait_all_async(q); call acc_wait_all_device(0)
    call acc_wait_all_device_async(q, 0)
    call acc_async_wait(q); call acc_async_wait_all()
    l = acc_async_test(q); l = acc_async_test_device(q, 0)
    l = acc_async_test_all(); l = acc_async_test_all_device(0)
    q = acc_get_default_async(); call acc_set_default_async(q)
    q = acc_async_sync + acc_async_noval + acc_async_default
  end if

  print '(A)', 'PASS'
end program
