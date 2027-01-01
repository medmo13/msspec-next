module spec_math_capi
  use, intrinsic :: iso_c_binding, only: c_int32_t, c_double, c_double_complex
  use spec_error, only: MSSPEC_ERR_INVALID_ARG
  use spec_math, only: ylm_all, sph_hankel1, wigner_d, wigner_3j, gaunt_coeff, snell_refract
  use spec_spin_angular, only: build_cg_matrix
  implicit none
  private

  integer(c_int32_t), parameter :: ABI_VERSION = 17_c_int32_t

  public :: msspec_abi_version
  public :: msspec_ylm_all
  public :: msspec_sph_hankel1
  public :: msspec_wigner_d
  public :: msspec_wigner_3j
  public :: msspec_gaunt
  public :: msspec_snell_refract
  public :: msspec_cg_matrix

contains

  function msspec_abi_version() bind(C, name="msspec_abi_version") result(ver)
    integer(c_int32_t) :: ver
    ver = ABI_VERSION
  end function msspec_abi_version

  function msspec_ylm_all(lmax, theta, phi, ylm_out) bind(C, name="msspec_ylm_all") result(ierr)
    integer(c_int32_t), value, intent(in) :: lmax
    real(c_double), value, intent(in) :: theta, phi
    complex(c_double_complex), intent(out) :: ylm_out((lmax + 1_c_int32_t) * (lmax + 1_c_int32_t))
    integer(c_int32_t) :: ierr

    if (lmax < 0_c_int32_t) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    ylm_out = (0.0_c_double, 0.0_c_double)
    call ylm_all(lmax, theta, phi, ylm_out, ierr)
  end function msspec_ylm_all

  function msspec_sph_hankel1(lmax, z_re, z_im, h_out) bind(C, name="msspec_sph_hankel1") result(ierr)
    integer(c_int32_t), value, intent(in) :: lmax
    real(c_double), value, intent(in) :: z_re, z_im
    complex(c_double_complex), intent(out) :: h_out(lmax + 1_c_int32_t)
    integer(c_int32_t) :: ierr

    if (lmax < 0_c_int32_t) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    h_out = (0.0_c_double, 0.0_c_double)
    call sph_hankel1(lmax, cmplx(z_re, z_im, kind=c_double), h_out, ierr)
  end function msspec_sph_hankel1

  function msspec_wigner_d(l, beta, dmat_out) bind(C, name="msspec_wigner_d") result(ierr)
    integer(c_int32_t), value, intent(in) :: l
    real(c_double), value, intent(in) :: beta
    real(c_double), intent(out) :: dmat_out(2_c_int32_t * l + 1_c_int32_t, 2_c_int32_t * l + 1_c_int32_t)
    integer(c_int32_t) :: ierr

    if (l < 0_c_int32_t) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    dmat_out = 0.0_c_double
    call wigner_d(l, beta, dmat_out, ierr)
  end function msspec_wigner_d

  function msspec_wigner_3j(l1, l2, l3, m1, m2, m3) bind(C, name="msspec_wigner_3j") result(val)
    integer(c_int32_t), value, intent(in) :: l1, l2, l3, m1, m2, m3
    real(c_double) :: val

    val = wigner_3j(l1, l2, l3, m1, m2, m3)
  end function msspec_wigner_3j

  function msspec_gaunt(l1, m1, l2, m2, l3, m3) bind(C, name="msspec_gaunt") result(val)
    integer(c_int32_t), value, intent(in) :: l1, m1, l2, m2, l3, m3
    real(c_double) :: val

    val = gaunt_coeff(l1, m1, l2, m2, l3, m3)
  end function msspec_gaunt

  function msspec_snell_refract(theta_ext, e_kin, v_int, theta_int_out) &
      bind(C, name="msspec_snell_refract") result(ierr)
    real(c_double), value, intent(in) :: theta_ext, e_kin, v_int
    real(c_double), intent(out) :: theta_int_out
    integer(c_int32_t) :: ierr

    theta_int_out = 0.0_c_double
    call snell_refract(theta_ext, e_kin, v_int, theta_int_out, ierr)
  end function msspec_snell_refract

  function msspec_cg_matrix(lmax, cmat_out) bind(C, name="msspec_cg_matrix") result(ierr)
    integer(c_int32_t), value, intent(in) :: lmax
    real(c_double), intent(out) :: cmat_out(2_c_int32_t * (lmax + 1_c_int32_t) * (lmax + 1_c_int32_t), &
                                            2_c_int32_t * (lmax + 1_c_int32_t) * (lmax + 1_c_int32_t))
    integer(c_int32_t) :: ierr

    if (lmax < 0_c_int32_t) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    cmat_out = 0.0_c_double
    call build_cg_matrix(lmax, cmat_out, ierr)
  end function msspec_cg_matrix

end module spec_math_capi
