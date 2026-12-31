module spec_dipole_scalar
  ! Scalar electric-dipole (E1) excitation vertex matching electron_photon.f90:760-771.
  use spec_kinds, only: wp, i32
  use spec_constants, only: C_I, C_ZERO
  use spec_math, only: gaunt_coeff
  use spec_types, only: ped_request_t
  implicit none
  private

  public :: build_e1_matrix

contains

  subroutine build_e1_matrix(req, pi_use, mlfli_e1)
    ! Computes dipole matrix elements M_{E1}(mi, mf, lf, j_po=1..3) matching
    ! electron_photon.f90:760-771 with exact Gaunt integrals.
    type(ped_request_t), intent(in) :: req
    real(wp), intent(in) :: pi_use
    complex(wp), allocatable, intent(out) :: mlfli_e1(:, :, :, :)

    integer(i32) :: li, lf, mi, mf, md, j_po
    real(wp) :: fpi3, koe1, koe2, gnt_val
    complex(wp) :: rad, prod, ylm1(3, -1:1), i_pow(0:3), il_phase

    li = req%li
    allocate(mlfli_e1(-li:li, -(li + 1_i32):(li + 1_i32), 0:(li + 1_i32), 3))
    mlfli_e1 = C_ZERO

    i_pow(0) = (1.0_wp, 0.0_wp)
    i_pow(1) = C_I
    i_pow(2) = (-1.0_wp, 0.0_wp)
    i_pow(3) = -C_I

    fpi3 = (4.0_wp / 3.0_wp) * pi_use
    koe1 = 0.5_wp * sqrt(1.5_wp / pi_use)
    koe2 = 0.5_wp * sqrt(3.0_wp / pi_use)

    ylm1 = C_ZERO
    ylm1(1, -1) = cmplx(koe1, 0.0_wp, kind=wp)
    ylm1(1, 1) = cmplx(-koe1, 0.0_wp, kind=wp)
    ylm1(2, -1) = cmplx(0.0_wp, -koe1, kind=wp)
    ylm1(2, 1) = cmplx(0.0_wp, -koe1, kind=wp)
    ylm1(3, 0) = cmplx(koe2, 0.0_wp, kind=wp)

    do lf = req%lf1, req%lf2, req%istep_lf
      if (abs(lf - li) /= 1_i32) cycle
      il_phase = i_pow(mod(lf, 4_i32))
      if (lf == li - 1_i32) then
        rad = req%rad_minus
      else
        rad = req%rad_plus
      end if
      do mi = -li, li
        do mf = -lf, lf
          md = mf - mi
          if (abs(md) > 1_i32) cycle
          gnt_val = gaunt_coeff(lf, mf, li, mi, 1_i32, md)
          prod = (fpi3 * gnt_val) * il_phase * rad
          do j_po = 1_i32, 3_i32
            mlfli_e1(mi, mf, lf, j_po) = prod * conjg(ylm1(j_po, md))
          end do
        end do
      end do
    end do
  end subroutine build_e1_matrix

end module spec_dipole_scalar
