module spec_dipole_dirac
  ! Relativistic electric-dipole (E1) excitation vertex in the (kappa, mu) basis.
  ! Transforms the exact scalar dipole matrix M_E1(mi, mf, lf, j_po) into
  ! M_rel(ch_i, ch_f, j_po) via exact spin-angular Clebsch-Gordan coefficients.
  ! Reduces identically to scalar E1 when summed over all (kappa_i, mu_i) with weight 1/2.
  use spec_kinds, only: wp, i32
  use spec_constants, only: C_ZERO
  use spec_types, only: ped_request_t
  use spec_dipole_scalar, only: build_e1_matrix
  use spec_spin_angular, only: n_dirac_kappa, n_dirac_channels, index_to_kappa, &
                               kappa_to_l, kappa_to_two_j, dirac_channel_index, &
                               cg_spin_angular
  implicit none
  private

  public :: build_e1_dirac_matrix

contains

  subroutine build_e1_dirac_matrix(req, pi_use, m_rel, nch_i, nch_f)
    ! Builds m_rel(1:nch_i, 1:nch_f, 1:3) where initial channels span shell li
    ! (indexed locally 1..2*(2*li+1)) and final channels span 1..n_dirac_channels(li+1).
    type(ped_request_t), intent(in) :: req
    real(wp), intent(in) :: pi_use
    complex(wp), allocatable, intent(out) :: m_rel(:, :, :)
    integer(i32), intent(out) :: nch_i, nch_f

    complex(wp), allocatable :: m_sc(:, :, :, :)
    integer(i32) :: li, off_i, iki, ikf, kap_i, kap_f, lf, tj_i, tj_f, mu_i, mu_f
    integer(i32) :: ch_i, ch_f, two_ms, mi, mf, j_po
    real(wp) :: cg_i, cg_f

    li = req%li
    off_i = 2_i32 * li * li
    nch_i = 2_i32 * (2_i32 * li + 1_i32)
    nch_f = n_dirac_channels(li + 1_i32)

    call build_e1_matrix(req, pi_use, m_sc)
    allocate(m_rel(nch_i, nch_f, 3))
    m_rel = C_ZERO

    do iki = 1_i32, n_dirac_kappa(li)
      kap_i = index_to_kappa(iki)
      if (kappa_to_l(kap_i) /= li) cycle
      tj_i = kappa_to_two_j(kap_i)
      do mu_i = -tj_i, tj_i, 2_i32
        ch_i = dirac_channel_index(kap_i, mu_i) - off_i
        do ikf = 1_i32, n_dirac_kappa(li + 1_i32)
          kap_f = index_to_kappa(ikf)
          lf = kappa_to_l(kap_f)
          if (abs(lf - li) /= 1_i32) cycle
          if (lf < req%lf1 .or. lf > req%lf2) cycle
          tj_f = kappa_to_two_j(kap_f)
          do mu_f = -tj_f, tj_f, 2_i32
            ch_f = dirac_channel_index(kap_f, mu_f)
            do two_ms = 1_i32, -1_i32, -2_i32
              mi = (mu_i - two_ms) / 2_i32
              mf = (mu_f - two_ms) / 2_i32
              if (abs(mi) > li .or. abs(mf) > lf) cycle
              cg_i = cg_spin_angular(kap_i, mu_i, two_ms)
              cg_f = cg_spin_angular(kap_f, mu_f, two_ms)
              do j_po = 1_i32, 3_i32
                m_rel(ch_i, ch_f, j_po) = m_rel(ch_i, ch_f, j_po) + &
                                          (cg_i * cg_f) * m_sc(mi, mf, lf, j_po)
              end do
            end do
          end do
        end do
      end do
    end do
  end subroutine build_e1_dirac_matrix

end module spec_dipole_dirac
