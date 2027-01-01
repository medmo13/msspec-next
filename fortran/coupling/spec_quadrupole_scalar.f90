module spec_quadrupole_scalar
  ! Scalar electric-quadrupole (E2) excitation vertex for E2 and E1+E2 interference.
  ! Computes exact matrix elements of (k_ph_hat . r_hat)(eps . r_hat) using the
  ! rank-2 spherical-harmonic expansion contracted with exact Gaunt integrals.
  !
  ! Selection rules: Delta l = 0, +/-2 and |m_f - m_i| <= 2.
  ! Under k_ph_hat -> -k_ph_hat, M_E2 flips sign identically, so E1-E2 interference
  ! is strictly odd while |E1|^2 and |E2|^2 are strictly even.
  use spec_kinds, only: wp, i32
  use spec_constants, only: C_I, C_ZERO
  use spec_math, only: gaunt_coeff
  implicit none
  private

  ! Hbar * c in eV * Angstrom (CODATA 2018)
  real(wp), parameter, public :: HBARC_EV_ANG = 1973.269804_wp

  public :: build_e2_matrix
  public :: e2_coupling_prefactor

contains

  pure function e2_coupling_prefactor(e_photon_ev) result(pref)
    ! Dimensionless coupling i * k_ph / 2 (with r in Angstrom; caller supplies radial integral).
    real(wp), intent(in) :: e_photon_ev
    complex(wp) :: pref
    pref = (0.5_wp * max(e_photon_ev, 0.0_wp) / HBARC_EV_ANG) * C_I
  end function e2_coupling_prefactor

  subroutine build_e2_matrix(li, lf_max, k_hat, pol_vec, pi_use, rad_q, m_e2)
    ! Computes m_e2(-li:li, -lf_max:lf_max, 0:lf_max) =
    !   i^lf * rad_q(lf) * <lf, mf | (k_hat . r_hat)(pol_vec . r_hat) | li, mi>.
    ! rad_q(0:lf_max) supplies the radial quadrupole matrix element <f|r^2|i> (or proxy).
    integer(i32), intent(in) :: li, lf_max
    real(wp), intent(in) :: k_hat(3), pi_use
    complex(wp), intent(in) :: pol_vec(3), rad_q(0:lf_max)
    complex(wp), allocatable, intent(out) :: m_e2(:, :, :)

    integer(i32) :: lf, mi, mf, q
    real(wp) :: gnt_val
    complex(wp) :: cq(-2:2), kdot_p, i_pow(0:3), il_phase, s2pi15, s2pi5
    complex(wp) :: kxx_yy, kxy_yx, kxz_zx, kyz_zy, kz_comb

    allocate(m_e2(-li:li, -lf_max:lf_max, 0:lf_max))
    m_e2 = C_ZERO

    i_pow(0) = (1.0_wp, 0.0_wp)
    i_pow(1) = C_I
    i_pow(2) = (-1.0_wp, 0.0_wp)
    i_pow(3) = -C_I

    s2pi15 = sqrt(2.0_wp * pi_use / 15.0_wp)
    s2pi5 = (2.0_wp / 3.0_wp) * sqrt(pi_use / 5.0_wp)

    kxx_yy = k_hat(1) * pol_vec(1) - k_hat(2) * pol_vec(2)
    kxy_yx = k_hat(1) * pol_vec(2) + k_hat(2) * pol_vec(1)
    kxz_zx = k_hat(1) * pol_vec(3) + k_hat(3) * pol_vec(1)
    kyz_zy = k_hat(2) * pol_vec(3) + k_hat(3) * pol_vec(2)
    kz_comb = 2.0_wp * k_hat(3) * pol_vec(3) - k_hat(1) * pol_vec(1) - k_hat(2) * pol_vec(2)

    cq(2) = s2pi15 * (kxx_yy - C_I * kxy_yx)
    cq(-2) = s2pi15 * (kxx_yy + C_I * kxy_yx)
    cq(1) = -s2pi15 * (kxz_zx - C_I * kyz_zy)
    cq(-1) = s2pi15 * (kxz_zx + C_I * kyz_zy)
    cq(0) = s2pi5 * kz_comb

    kdot_p = (k_hat(1) * pol_vec(1) + k_hat(2) * pol_vec(2) + k_hat(3) * pol_vec(3)) / 3.0_wp

    do lf = 0_i32, lf_max
      if (abs(lf - li) /= 0_i32 .and. abs(lf - li) /= 2_i32) cycle
      if (abs(rad_q(lf)) <= 0.0_wp) cycle
      il_phase = i_pow(mod(lf, 4_i32))
      do mi = -li, li
        do mf = -lf, lf
          q = mf - mi
          if (abs(q) > 2_i32) cycle
          gnt_val = gaunt_coeff(lf, mf, li, mi, 2_i32, q)
          m_e2(mi, mf, lf) = il_phase * rad_q(lf) * (gnt_val * cq(q))
          if (lf == li .and. mf == mi) then
            m_e2(mi, mf, lf) = m_e2(mi, mf, lf) + il_phase * rad_q(lf) * kdot_p
          end if
        end do
      end do
    end do
  end subroutine build_e2_matrix

end module spec_quadrupole_scalar
