module spec_error
  use, intrinsic :: iso_c_binding, only: c_int32_t, c_char, c_null_char
  use spec_kinds, only: i32
  implicit none
  private

  integer(i32), parameter, public :: MSSPEC_OK = 0_i32
  integer(i32), parameter, public :: MSSPEC_ERR_INVALID_ARG = 1_i32
  integer(i32), parameter, public :: MSSPEC_ERR_ALLOC = 2_i32
  integer(i32), parameter, public :: MSSPEC_ERR_NUMERIC = 3_i32
  integer(i32), parameter, public :: MSSPEC_ERR_NOT_CONVERGED = 4_i32

  interface
    subroutine msspec_set_last_error_c(code, msg) bind(C, name="msspec_set_last_error")
      import :: c_int32_t, c_char
      integer(c_int32_t), value, intent(in) :: code
      character(kind=c_char), intent(in) :: msg(*)
    end subroutine msspec_set_last_error_c
  end interface

  type, public :: error_t
    integer(i32) :: code = MSSPEC_OK
    character(len=256) :: message = ""
  contains
    procedure :: ok => error_is_ok
    procedure :: set => error_set
    procedure :: clear => error_clear
  end type error_t

  public :: set_last_error

contains

  subroutine set_last_error(code, message)
    integer(i32), intent(in) :: code
    character(len=*), intent(in) :: message
    character(kind=c_char), allocatable :: cbuf(:)
    integer(i32) :: n, i

    n = min(len_trim(message), 255_i32)
    allocate(cbuf(n + 1_i32))
    do i = 1_i32, n
      cbuf(i) = message(i:i)
    end do
    cbuf(n + 1_i32) = c_null_char
    call msspec_set_last_error_c(code, cbuf)
  end subroutine set_last_error

  pure function error_is_ok(self) result(is_ok)
    class(error_t), intent(in) :: self
    logical :: is_ok
    is_ok = (self%code == MSSPEC_OK)
  end function error_is_ok

  pure subroutine error_set(self, code, message)
    class(error_t), intent(inout) :: self
    integer(i32), intent(in) :: code
    character(len=*), intent(in) :: message
    self%code = code
    self%message = message(1:min(len(message), len(self%message)))
  end subroutine error_set

  pure subroutine error_clear(self)
    class(error_t), intent(inout) :: self
    self%code = MSSPEC_OK
    self%message = ""
  end subroutine error_clear

end module spec_error
