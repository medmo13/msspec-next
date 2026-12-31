module spec_error
  use spec_kinds, only: i32
  implicit none
  private

  integer(i32), parameter, public :: MSSPEC_OK = 0_i32
  integer(i32), parameter, public :: MSSPEC_ERR_INVALID_ARG = 1_i32
  integer(i32), parameter, public :: MSSPEC_ERR_ALLOC = 2_i32
  integer(i32), parameter, public :: MSSPEC_ERR_NUMERIC = 3_i32
  integer(i32), parameter, public :: MSSPEC_ERR_NOT_CONVERGED = 4_i32

  type, public :: error_t
    integer(i32) :: code = MSSPEC_OK
    character(len=256) :: message = ""
  contains
    procedure :: ok => error_is_ok
    procedure :: set => error_set
    procedure :: clear => error_clear
  end type error_t

contains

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
