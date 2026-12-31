module spec_kinds
  use, intrinsic :: iso_fortran_env, only: real64, int32, int64
  use, intrinsic :: iso_c_binding, only: c_double, c_double_complex, c_int32_t
  implicit none
  private

  integer, parameter, public :: wp = real64
  integer, parameter, public :: i32 = int32
  integer, parameter, public :: i64 = int64
  integer, parameter, public :: c_wp = c_double
  integer, parameter, public :: c_cw = c_double_complex
  integer, parameter, public :: c_i32 = c_int32_t
end module spec_kinds
