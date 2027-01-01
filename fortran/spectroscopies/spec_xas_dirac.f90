module spec_xas_dirac
  ! Full relativistic Dirac dipole XAS optical-theorem solver.
  ! Supports j_i-resolved edges (kappa_i_sel != 0) and full-shell sum (kappa_i_sel == 0,
  ! reducing identically to scalar XAS when t_{l+1/2} == t_{l-1/2}).
  use spec_kinds, only: wp, i32
  use spec_constants, only: PI, ALPHA_FS, C_I, C_ZERO, LEGACY_PI, LEGACY_ALPHA_FS
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG
  use spec_types, only: cluster_t, ped_request_t, mfp_value
  use spec_spin_angular, only: n_dirac_kappa, index_to_kappa, kappa_to_l, &
                               kappa_to_two_j, kappa_to_index, dirac_channel_index
  use spec_propagator_dirac, only: dirac_tmatrix_t, solve_tau_dirac
  use spec_dipole_dirac, only: build_e1_dirac_matrix
  implicit none
  private

  public :: compute_xas_dirac_point

contains

  subroutine xas_dirac_for_pol(req, kappa_i_sel, m_rel, nch_f, dtmat, abs_idx, abs_typ, &
                               tau_d, d_offsets, pol_vec, c_xas, wt_i, sig_tot, sig_atom)
    ! Optical-theorem dipole contraction using the Hermitian form conjg(dvec)*tau*dvec.
    ! For real XC potentials (where radial dipole integrals are real), this is exact.
    type(ped_request_t), intent(in) :: req
    integer(i32), intent(in) :: kappa_i_sel, nch_f, abs_idx, abs_typ, d_offsets(:)
    complex(wp), intent(in) :: m_rel(:, :, :), tau_d(:, :), pol_vec(3)
    type(dirac_tmatrix_t), intent(in) :: dtmat
    real(wp), intent(in) :: c_xas, wt_i
    real(wp), intent(out) :: sig_tot, sig_atom

    integer(i32) :: off_i, oabs, iki, kap_i, tj_i, mu_i, ch_i, ch_f, ch_fp
    integer(i32) :: ikf, kap_f, tj_f, mu_f, lmax_abs, nch_eff
    complex(wp), allocatable :: dvec(:), tl_diag(:)
    complex(wp) :: acc_tot, acc_atom

    off_i = 2_i32 * req%li * req%li
    oabs = d_offsets(abs_idx) - 1_i32
    lmax_abs = dtmat%lmax_type(abs_typ)
    nch_eff = min(nch_f, size(tau_d, 2))
    allocate(dvec(nch_eff), tl_diag(nch_eff))
    tl_diag = C_ZERO
    if (.not. dtmat%is_magnetic) then
      do ikf = 1_i32, n_dirac_kappa(min(req%lf2, lmax_abs))
        kap_f = index_to_kappa(ikf)
        tj_f = kappa_to_two_j(kap_f)
        do mu_f = -tj_f, tj_f, 2_i32
          ch_f = dirac_channel_index(kap_f, mu_f)
          if (ch_f <= nch_eff) tl_diag(ch_f) = dtmat%tl_kappa(kappa_to_index(kap_f), abs_typ)
        end do
      end do
    end if

    acc_tot = C_ZERO
    acc_atom = C_ZERO
    do iki = 1_i32, n_dirac_kappa(req%li)
      kap_i = index_to_kappa(iki)
      if (kappa_to_l(kap_i) /= req%li) cycle
      if (kappa_i_sel /= 0_i32 .and. kap_i /= kappa_i_sel) cycle
      tj_i = kappa_to_two_j(kap_i)
      do mu_i = -tj_i, tj_i, 2_i32
        ch_i = dirac_channel_index(kap_i, mu_i) - off_i
        do ch_f = 1_i32, nch_eff
          dvec(ch_f) = m_rel(ch_i, ch_f, 1) * pol_vec(1) + &
                       m_rel(ch_i, ch_f, 2) * pol_vec(2) + &
                       m_rel(ch_i, ch_f, 3) * pol_vec(3)
        end do
        do ch_f = 1_i32, nch_eff
          if (abs(dvec(ch_f)) <= 0.0_wp) cycle
          if (dtmat%is_magnetic) then
            do ch_fp = 1_i32, nch_eff
              if (abs(dvec(ch_fp)) <= 0.0_wp) cycle
              acc_atom = acc_atom + &
                  conjg(dvec(ch_f)) * dtmat%t_mat_mag(ch_f, ch_fp, abs_typ) * dvec(ch_fp)
              acc_tot = acc_tot + conjg(dvec(ch_f)) * tau_d(oabs + ch_f, ch_fp) * dvec(ch_fp)
            end do
          else
            acc_atom = acc_atom + conjg(dvec(ch_f)) * tl_diag(ch_f) * dvec(ch_f)
            do ch_fp = 1_i32, nch_eff
              if (abs(dvec(ch_fp)) <= 0.0_wp) cycle
              acc_tot = acc_tot + conjg(dvec(ch_f)) * tau_d(oabs + ch_f, ch_fp) * dvec(ch_fp)
            end do
          end if
        end do
      end do
    end do

    sig_tot = wt_i * c_xas * aimag(acc_tot)
    sig_atom = wt_i * c_xas * aimag(acc_atom)
  end subroutine xas_dirac_for_pol

  subroutine compute_xas_dirac_point(clu, dtmat, req, kappa_i_sel, pol_mode, pol_vec_in, &
                                     sigma_out, sigma0_out, ierr)
    type(cluster_t), intent(in) :: clu
    type(dirac_tmatrix_t), intent(in) :: dtmat
    type(ped_request_t), intent(in) :: req
    integer(i32), intent(in) :: kappa_i_sel, pol_mode
    complex(wp), intent(in) :: pol_vec_in(3)
    real(wp), intent(out) :: sigma_out, sigma0_out
    integer(i32), intent(out) :: ierr

    integer(i32) :: abs_idx, abs_typ, nch_i, nch_f, i
    real(wp) :: pi_use, alpha_use, xmfp, gamma_att, vkr, c_xas, wt_i, s_t, s_0
    complex(wp) :: k_eff, pvec(3)
    complex(wp), allocatable :: tau_d(:, :), m_rel(:, :, :)
    integer(i32), allocatable :: d_offsets(:)

    sigma_out = 0.0_wp
    sigma0_out = 0.0_wp
    if (clu%n_atoms <= 0_i32 .or. (pol_mode /= 0_i32 .and. pol_mode /= 1_i32)) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    abs_idx = clu%absorber_idx
    abs_typ = clu%atom_type(abs_idx)
    if (req%legacy_compat /= 0_i32) then
      pi_use = LEGACY_PI; alpha_use = LEGACY_ALPHA_FS
    else
      pi_use = PI; alpha_use = ALPHA_FS
    end if

    xmfp = mfp_value(req%imfp, req%e_kin, req%v_int, req%xmfp0)
    gamma_att = 0.5_wp / xmfp
    k_eff = dtmat%k_wave
    if (dtmat%ipotc == 0_i32) k_eff = k_eff + C_I * gamma_att
    vkr = real(k_eff, kind=wp)
    c_xas = 4.0_wp * pi_use * alpha_use * max(req%e_photon, 1.0_wp) * max(vkr, 1.0e-12_wp)
    wt_i = 0.5_wp

    call solve_tau_dirac(clu, dtmat, req, k_eff, tau_d, d_offsets, ierr)
    if (ierr /= MSSPEC_OK) return
    call build_e1_dirac_matrix(req, pi_use, m_rel, nch_i, nch_f)

    if (pol_mode == 1_i32) then
      call xas_dirac_for_pol(req, kappa_i_sel, m_rel, nch_f, dtmat, abs_idx, abs_typ, &
                             tau_d, d_offsets, pol_vec_in, c_xas, wt_i, sigma_out, sigma0_out)
    else
      do i = 1_i32, 3_i32
        pvec = C_ZERO
        pvec(i) = (1.0_wp, 0.0_wp)
        call xas_dirac_for_pol(req, kappa_i_sel, m_rel, nch_f, dtmat, abs_idx, abs_typ, &
                               tau_d, d_offsets, pvec, c_xas, wt_i, s_t, s_0)
        sigma_out = sigma_out + s_t / 3.0_wp
        sigma0_out = sigma0_out + s_0 / 3.0_wp
      end do
    end if
    ierr = MSSPEC_OK
  end subroutine compute_xas_dirac_point

end module spec_xas_dirac
