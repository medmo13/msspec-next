module spec_constants
  use spec_kinds, only: wp
  implicit none
  private

  ! CODATA-2018+ double-precision physical and mathematical constants
  real(wp), parameter, public :: PI = acos(-1.0_wp)
  real(wp), parameter, public :: TWO_PI = 2.0_wp * PI
  real(wp), parameter, public :: FOUR_PI = 4.0_wp * PI
  real(wp), parameter, public :: SQRT4PI_INV = 1.0_wp / sqrt(FOUR_PI)
  real(wp), parameter, public :: DEG2RAD = PI / 180.0_wp
  real(wp), parameter, public :: RAD2DEG = 180.0_wp / PI
  real(wp), parameter, public :: BOHR_ANG = 0.529177210903_wp
  real(wp), parameter, public :: ALPHA_FS = 7.2973525693e-3_wp
  real(wp), parameter, public :: RY_EV = 13.605693122994_wp

  ! Explicit legacy-compatibility constants from fixed old MsSpec (FP64 representation)
  real(wp), parameter, public :: LEGACY_PI = 3.141593_wp
  real(wp), parameter, public :: LEGACY_DEG2RAD = 0.017453_wp
  real(wp), parameter, public :: LEGACY_ALPHA_FS = 0.007297_wp
  real(wp), parameter, public :: LEGACY_BOHR_ANG = 0.529177_wp

  ! Phagen-parity constants preserving exact E2 20/20 reference agreement
  real(wp), parameter, public :: PHAGEN_BOHR_ANG = 0.52917721067_wp
  real(wp), parameter, public :: PHAGEN_BOHR_K = 0.52917715_wp
  real(wp), parameter, public :: PHAGEN_ALPHA_FS = 7.29735e-3_wp
  real(wp), parameter, public :: PHAGEN_FSCS4 = 1.331283e-5_wp

  complex(wp), parameter, public :: C_ZERO = (0.0_wp, 0.0_wp)
  complex(wp), parameter, public :: C_ONE = (1.0_wp, 0.0_wp)
  complex(wp), parameter, public :: C_I = (0.0_wp, 1.0_wp)
end module spec_constants
