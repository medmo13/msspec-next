module spec_quadrupole_dirac
  ! Relativistic electric-quadrupole (E2) excitation vertex in the (kappa, mu) basis.
  ! Transforms the exact scalar quadrupole matrix M_E2(mi, mf, lf) from
  ! spec_quadrupole_scalar into M_e2_rel(ch_i, ch_f) via exact spin-diagonal
  ! Clebsch-Gordan contraction:
  !   M_e2_rel(ch_i, ch_f) = sum_{m_s = +-1/2}
  !       C(kap_f, mu_f; m_f, m_s) * C(kap_i, mu_i; m_i, m_s) * M_E2(m_i, m_f, l_f).
  ! Selection rules: Delta l = 0, +/-2, |Delta mu| <= 2, odd under k_ph -> -k_ph.
  use spec_kinds, only: wp, i32
  use spec_constants, only: C_ZERO
  use spec_quadrupole_scalar, only: build_e2_matrix, e2_coupling_prefactor
  use spec_spin_angular, only: n_dirac_kappa, n_dirac_channels, index_to_kappa, &
                               kappa_to_l, kappa_to_two_j, dirac_channel_index, &
                               cg_spin_angular
  implicit none
  private

  public :: build_e2_dirac_matrix
  public :: e2_coupling_prefactor

contains

  subroutine build_e2_dirac_matrix(li, lf_max, k_hat, pol_vec, pi_use, rad_q, &
                                   m_e2_rel, nch_i, nch_f)
    ! Builds m_e2_rel(1:nch_i, 1:nch_f) where initial channels span shell li
    ! (indexed locally 1..2*(2*li+1)) and final channels span 1..n_dirac_channels(lf_max).
    integer(i32), intent(in) :: li, lf_max
    real(wp), intent(in) :: k_hat(3), pi_use
    complex(wp), intent(in) :: pol_vec(3), rad_q(0:lf_max)
    complex(wp), allocatable, intent(out) :: m_e2_rel(:, :)
    integer(i32), intent(out) :: nch_i, nch_f

    complex(wp), allocatable :: m_sc(:, :, :)
    integer(i32) :: off_i, iki, ikf, kap_i, kap_f, lf, tj_i, tj_f, mu_i, mu_f
    integer(i32) :: ch_i, ch_f, two_ms, mi, mf
    real(wp) :: cg_i, cg_f

    off_i = 2_i32 * li * li
    nch_i = 2_i32 * (2_i32 * li + 1_i32)
    nch_f = n_dirac_channels(lf_max)

    call build_e2_matrix(li, lf_max, k_hat, pol_vec, pi_use, rad_q, m_sc)
    allocate(m_e2_rel(nch_i, nch_f))
    m_e2_rel = C_ZERO

    do iki = 1_i32, n_dirac_kappa(li)
      kap_i = index_to_kappa(iki)
      if (kappa_to_l(kap_i) /= li) cycle
      tj_i = kappa_to_two_j(kap_i)
      do mu_i = -tj_i, tj_i, 2_i32
        ch_i = dirac_channel_index(kap_i, mu_i) - off_i
        do ikf = 1_i32, n_dirac_kappa(lf_max)
          kap_f = index_to_kappa(ikf)
          lf = kappa_to_l(kap_f)
          if (abs(lf - li) /= 0_i32 .and. abs(lf - li) /= 2_i32) cycle
          if (lf > lf_max) cycle
          tj_f = kappa_to_two_j(kap_f)
          do mu_f = -tj_f, tj_f, 2_i32
            if (abs(mu_f - mu_i) > 4_i32) cycle
            ch_f = dirac_channel_index(kap_f, mu_f)
            do two_ms = 1_i32, -1_i32, -2_i32
              mi = (mu_i - two_ms) / 2_i32
              mf = (mu_f - two_ms) / 2_i32
              if (abs(mi) > li .or. abs(mf) > lf) cycle
              cg_i = cg_spin_angular(kap_i, mu_i, two_ms)
              cg_f = cg_spin_angular(kap_f, mu_f, two_ms)
              m_e2_rel(ch_i, ch_f) = m_e2_rel(ch_i, ch_f) + &
                                     (cg_i * cg_f) * m_sc(mi, mf, lf)
            end do
          end do
        end do
      end do
    end do
  end subroutine build_e2_dirac_matrix

end module spec_quadrupole_dirac
