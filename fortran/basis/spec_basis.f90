module spec_basis
  ! Channel-basis descriptors enabling basis-agnostic multiple-scattering solvers.
  use spec_kinds, only: i32
  use spec_spin_angular, only: n_dirac_channels
  implicit none
  private

  integer(i32), parameter, public :: BASIS_SCALAR = 0_i32
  integer(i32), parameter, public :: BASIS_SPIN_COLLINEAR = 1_i32
  integer(i32), parameter, public :: BASIS_DIRAC = 2_i32

  type, public :: basis_t
    integer(i32) :: kind = BASIS_SCALAR
    integer(i32) :: lmax = 0_i32
  end type basis_t

  public :: basis_n_channels

contains

  pure function basis_n_channels(kind, lmax) result(nch)
    integer(i32), intent(in) :: kind, lmax
    integer(i32) :: nch, nlm
    nlm = (lmax + 1_i32) * (lmax + 1_i32)
    select case (kind)
    case (BASIS_SCALAR)
      nch = nlm
    case (BASIS_SPIN_COLLINEAR)
      nch = 2_i32 * nlm
    case (BASIS_DIRAC)
      nch = n_dirac_channels(lmax)
    case default
      nch = 0_i32
    end select
  end function basis_n_channels

end module spec_basis
