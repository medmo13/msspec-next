module spec_xas_dirac
  ! Full relativistic Dirac dipole XAS optical-theorem solver.
  ! Supports j_i-resolved edges (kappa_i_sel != 0) and full-shell sum (kappa_i_sel == 0,
  ! reducing identically to scalar XAS when t_{l+1/2} == t_{l-1/2}).
  use spec_kinds, only: wp, i32
  use spec_constants, only: PI, ALPHA_FS, C_ZERO, LEGACY_PI, LEGACY_ALPHA_FS
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG
  use spec_types, only: cluster_t, ped_request_t
  use spec_geometry, only: compute_k_eff
  use spec_spin_angular, only: n_dirac_kappa, index_to_kappa, kappa_to_l, &
                               kappa_to_two_j, kappa_to_index, dirac_channel_index
  use spec_propagator_dirac, only: dirac_tmatrix_t
  use spec_block_gmres, only: solve_tau_dirac
  use spec_dipole_dirac, only: build_e1_dirac_matrix
  use spec_quadrupole_dirac, only: build_e2_dirac_matrix, e2_coupling_prefactor
  implicit none
  private

  public :: compute_xas_dirac_point

contains

  subroutine xas_dirac_for_pol(req, kappa_i_sel, m_rel, m_rel_unit, nch_f, dtmat, abs_idx, &
                               abs_typ, tau_d, d_offsets, pol_vec, c_xas, wt_i, &
                               sig_tot, sig_atom)
    ! Optical-theorem dipole contraction in the relativistic (kappa, mu) basis.
    ! When single-site irregular Green's function integrals are supplied, uses the
    ! exact single-site + complex-symmetric MS decomposition.
    type(ped_request_t), intent(in) :: req
    integer(i32), intent(in) :: kappa_i_sel, nch_f, abs_idx, abs_typ, d_offsets(:)
    complex(wp), intent(in) :: m_rel(:, :, :), m_rel_unit(:, :, :), tau_d(:, :), pol_vec(3)
    type(dirac_tmatrix_t), intent(in) :: dtmat
    real(wp), intent(in) :: c_xas, wt_i
    real(wp), intent(out) :: sig_tot, sig_atom

    integer(i32) :: off_i, oabs, iki, kap_i, tj_i, mu_i, ch_i, ch_f, ch_fp
    integer(i32) :: ikf, kap_f, tj_f, mu_f, lmax_abs, nch_eff, lf
    logical :: use_irreg, use_irreg_mag, use_rad_rel
    complex(wp), allocatable :: dvec(:), dvec_u(:), dvec_left(:), dvec_right(:)
    complex(wp), allocatable :: tl_diag(:), rad_ch(:), irreg_ch(:)
    complex(wp) :: acc_tot, acc_atom, tau_ms

    off_i = 2_i32 * req%li * req%li
    oabs = d_offsets(abs_idx) - 1_i32
    lmax_abs = dtmat%lmax_type(abs_typ)
    nch_eff = min(nch_f, size(tau_d, 2))
    use_irreg = (abs(req%irreg_minus) + abs(req%irreg_plus) > 0.0_wp)
    use_irreg_mag = dtmat%is_magnetic .and. allocated(req%irreg_mag)
    use_rad_rel = .false.
    if (allocated(req%rad_rel)) then
      if (size(req%rad_rel) >= 4_i32) use_rad_rel = .true.
    end if
    allocate(dvec(nch_eff), dvec_u(nch_eff), dvec_left(nch_eff), dvec_right(nch_eff), &
             tl_diag(nch_eff), rad_ch(nch_eff), irreg_ch(nch_eff))
    tl_diag = C_ZERO
    rad_ch = C_ZERO
    irreg_ch = C_ZERO
    do ikf = 1_i32, n_dirac_kappa(min(req%lf2, lmax_abs))
      kap_f = index_to_kappa(ikf)
      lf = kappa_to_l(kap_f)
      tj_f = kappa_to_two_j(kap_f)
      do mu_f = -tj_f, tj_f, 2_i32
        ch_f = dirac_channel_index(kap_f, mu_f)
        if (ch_f <= nch_eff) then
          if (use_rad_rel) then
            if (lf == req%li - 1_i32) then
              rad_ch(ch_f) = merge(req%rad_rel(1), req%rad_rel(2), kap_f < 0_i32)
            else if (lf == req%li + 1_i32) then
              rad_ch(ch_f) = merge(req%rad_rel(3), req%rad_rel(4), kap_f < 0_i32)
            end if
          else
            rad_ch(ch_f) = merge(req%rad_minus, req%rad_plus, lf == req%li - 1_i32)
          end if
          irreg_ch(ch_f) = merge(req%irreg_minus, req%irreg_plus, lf == req%li - 1_i32)
          if (.not. dtmat%is_magnetic) then
            tl_diag(ch_f) = dtmat%tl_kappa(kappa_to_index(kap_f), abs_typ)
          end if
        end if
      end do
    end do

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
          dvec_u(ch_f) = m_rel_unit(ch_i, ch_f, 1) * pol_vec(1) + &
                         m_rel_unit(ch_i, ch_f, 2) * pol_vec(2) + &
                         m_rel_unit(ch_i, ch_f, 3) * pol_vec(3)
          if (use_rad_rel) then
            dvec(ch_f) = dvec_u(ch_f) * rad_ch(ch_f)
          end if
          dvec_left(ch_f) = conjg(dvec_u(ch_f)) * rad_ch(ch_f)
          dvec_right(ch_f) = dvec_u(ch_f) * rad_ch(ch_f)
        end do
        if (use_irreg_mag) then
          do ch_f = 1_i32, nch_eff
            if (abs(dvec_u(ch_f)) <= 0.0_wp) cycle
            do ch_fp = 1_i32, nch_eff
              if (abs(dvec_u(ch_fp)) <= 0.0_wp) cycle
              if (ch_f <= size(req%irreg_mag, 1) .and. ch_fp <= size(req%irreg_mag, 2)) then
                acc_atom = acc_atom + &
                    conjg(dvec_u(ch_f)) * req%irreg_mag(ch_f, ch_fp) * dvec_u(ch_fp)
                acc_tot = acc_tot + &
                    conjg(dvec_u(ch_f)) * req%irreg_mag(ch_f, ch_fp) * dvec_u(ch_fp)
              end if
              tau_ms = tau_d(oabs + ch_f, ch_fp) - dtmat%t_mat_mag(ch_f, ch_fp, abs_typ)
              acc_tot = acc_tot + dvec_left(ch_f) * tau_ms * dvec_right(ch_fp)
            end do
          end do
        else if (use_irreg) then
          do ch_f = 1_i32, nch_eff
            if (abs(dvec_u(ch_f)) <= 0.0_wp) cycle
            if (dtmat%is_magnetic) then
              do ch_fp = 1_i32, nch_eff
                if (abs(dvec(ch_fp)) <= 0.0_wp) cycle
                acc_atom = acc_atom + &
                    conjg(dvec(ch_f)) * dtmat%t_mat_mag(ch_f, ch_fp, abs_typ) * dvec(ch_fp)
                acc_tot = acc_tot + conjg(dvec(ch_f)) * tau_d(oabs + ch_f, ch_fp) * dvec(ch_fp)
              end do
            else
              acc_atom = acc_atom + conjg(dvec_u(ch_f)) * irreg_ch(ch_f) * dvec_u(ch_f)
              acc_tot = acc_tot + conjg(dvec_u(ch_f)) * irreg_ch(ch_f) * dvec_u(ch_f)
              do ch_fp = 1_i32, nch_eff
                if (abs(dvec_u(ch_fp)) <= 0.0_wp) cycle
                tau_ms = tau_d(oabs + ch_f, ch_fp)
                if (ch_f == ch_fp) tau_ms = tau_ms - tl_diag(ch_f)
                acc_tot = acc_tot + dvec_left(ch_f) * tau_ms * dvec_right(ch_fp)
              end do
            end if
          end do
        else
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
        end if
      end do
    end do

    sig_tot = wt_i * c_xas * aimag(acc_tot)
    sig_atom = wt_i * c_xas * aimag(acc_atom)
  end subroutine xas_dirac_for_pol

  subroutine xas_dirac_e2_for_pol(req, kappa_i_sel, m_rel, nch_f_e1, lf_max_e, k_hat, &
                                  e2_only, e2_pref, rad_q, pi_use, dtmat, abs_idx, &
                                  abs_typ, tau_d, d_offsets, pol_vec, c_xas, wt_i, &
                                  sig_tot, sig_atom)
    type(ped_request_t), intent(in) :: req
    integer(i32), intent(in) :: kappa_i_sel, nch_f_e1, lf_max_e, abs_idx, abs_typ, d_offsets(:)
    real(wp), intent(in) :: k_hat(3), pi_use, c_xas, wt_i
    logical, intent(in) :: e2_only
    complex(wp), intent(in) :: m_rel(:, :, :), e2_pref, rad_q(0:lf_max_e)
    complex(wp), intent(in) :: tau_d(:, :), pol_vec(3)
    type(dirac_tmatrix_t), intent(in) :: dtmat
    real(wp), intent(out) :: sig_tot, sig_atom

    integer(i32) :: off_i, oabs, iki, kap_i, tj_i, mu_i, ch_i, ch_f, ch_fp
    integer(i32) :: nch_i_e2, nch_f_e2, nch_eff, ikf, kap_f, tj_f, mu_f, lmax_abs
    complex(wp), allocatable :: m_e2_rel(:, :), dvec(:), tl_diag(:)
    complex(wp) :: acc_tot, acc_atom

    call build_e2_dirac_matrix(req%li, lf_max_e, k_hat, pol_vec, pi_use, rad_q, &
                               m_e2_rel, nch_i_e2, nch_f_e2)
    off_i = 2_i32 * req%li * req%li
    oabs = d_offsets(abs_idx) - 1_i32
    lmax_abs = dtmat%lmax_type(abs_typ)
    nch_eff = min(nch_f_e2, size(tau_d, 2))
    allocate(dvec(nch_eff), tl_diag(nch_eff))
    tl_diag = C_ZERO
    if (.not. dtmat%is_magnetic) then
      do ikf = 1_i32, n_dirac_kappa(min(lf_max_e, lmax_abs))
        kap_f = index_to_kappa(ikf)
        tj_f = kappa_to_two_j(kap_f)
        do mu_f = -tj_f, tj_f, 2_i32
          ch_f = dirac_channel_index(kap_f, mu_f)
          if (ch_f <= nch_eff) then
            tl_diag(ch_f) = dtmat%tl_kappa(kappa_to_index(kap_f), abs_typ)
          end if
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
        if (ch_i > nch_i_e2) cycle
        dvec = C_ZERO
        if (.not. e2_only) then
          do ch_f = 1_i32, min(nch_f_e1, nch_eff)
            dvec(ch_f) = m_rel(ch_i, ch_f, 1) * pol_vec(1) + &
                         m_rel(ch_i, ch_f, 2) * pol_vec(2) + &
                         m_rel(ch_i, ch_f, 3) * pol_vec(3)
          end do
        end if
        do ch_f = 1_i32, nch_eff
          dvec(ch_f) = dvec(ch_f) + e2_pref * m_e2_rel(ch_i, ch_f)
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
  end subroutine xas_dirac_e2_for_pol

  subroutine compute_xas_dirac_point(clu, dtmat, req, kappa_i_sel, pol_mode, pol_vec_in, &
                                     sigma_out, sigma0_out, ierr)
    type(cluster_t), intent(in) :: clu
    type(dirac_tmatrix_t), intent(in) :: dtmat
    type(ped_request_t), intent(in) :: req
    integer(i32), intent(in) :: kappa_i_sel, pol_mode
    complex(wp), intent(in) :: pol_vec_in(3)
    real(wp), intent(out) :: sigma_out, sigma0_out
    integer(i32), intent(out) :: ierr

    integer(i32) :: abs_idx, abs_typ, nch_i, nch_f, i, lf_max_e
    logical :: use_e2, e2_only, flip_k
    real(wp) :: pi_use, alpha_use, xmfp, gamma_att, vkr, c_xas, wt_i, s_t, s_0
    real(wp) :: th_k, ph_k, k_hat(3)
    type(ped_request_t) :: req_unit, req_tau
    complex(wp) :: k_eff, pvec(3), e2_pref
    complex(wp), allocatable :: tau_d(:, :), m_rel(:, :, :), m_rel_unit(:, :, :), rad_q(:)
    integer(i32), allocatable :: d_offsets(:)

    sigma_out = 0.0_wp
    sigma0_out = 0.0_wp
    if (clu%n_atoms <= 0_i32 .or. (pol_mode /= 0_i32 .and. pol_mode /= 1_i32)) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    use_e2 = btest(req%flags, 0)
    e2_only = use_e2 .and. btest(req%flags, 1)
    flip_k = btest(req%flags, 2)
    lf_max_e = min(dtmat%lmax_global, max(req%lf2, req%li + 2_i32))

    abs_idx = clu%absorber_idx
    abs_typ = clu%atom_type(abs_idx)
    if (req%legacy_compat /= 0_i32) then
      pi_use = LEGACY_PI; alpha_use = LEGACY_ALPHA_FS
    else
      pi_use = PI; alpha_use = ALPHA_FS
    end if

    call compute_k_eff(dtmat%k_wave, dtmat%ipotc, req%imfp, req%e_kin, req%v_int, req%xmfp0, &
                       k_eff, xmfp, gamma_att)
    vkr = real(k_eff, kind=wp)
    c_xas = 4.0_wp * pi_use * alpha_use * max(req%e_photon, 1.0_wp) * max(vkr, 1.0e-12_wp)
    wt_i = 0.5_wp

    req_tau = req
    if (use_e2) then
      req_tau%lf1 = 0_i32
      req_tau%lf2 = lf_max_e
      req_tau%istep_lf = 1_i32
    end if
    call solve_tau_dirac(clu, dtmat, req_tau, k_eff, tau_d, d_offsets, ierr)
    if (ierr /= MSSPEC_OK) return
    call build_e1_dirac_matrix(req, pi_use, m_rel, nch_i, nch_f)
    req_unit = req
    req_unit%rad_minus = (1.0_wp, 0.0_wp)
    req_unit%rad_plus = (1.0_wp, 0.0_wp)
    call build_e1_dirac_matrix(req_unit, pi_use, m_rel_unit, nch_i, nch_f)

    if (use_e2) then
      th_k = req%th_lum_deg * (pi_use / 180.0_wp)
      ph_k = req%ph_lum_deg * (pi_use / 180.0_wp)
      k_hat = [sin(th_k) * cos(ph_k), sin(th_k) * sin(ph_k), cos(th_k)]
      if (flip_k) k_hat = -k_hat
      e2_pref = merge((1.0_wp, 0.0_wp), e2_coupling_prefactor(req%e_photon), e2_only)
      allocate(rad_q(0:lf_max_e))
      rad_q = (1.0_wp, 0.0_wp)
      if (allocated(req%rad_rel)) then
        if (size(req%rad_rel) >= 6_i32) then
          if (req%li + 2_i32 <= lf_max_e) rad_q(req%li + 2_i32) = req%rad_rel(5)
          if (req%li <= lf_max_e) rad_q(req%li) = req%rad_rel(6)
        else
          if (size(req%rad_rel) >= 1_i32 .and. req%li + 2_i32 <= lf_max_e) then
            rad_q(req%li + 2_i32) = req%rad_rel(1)
          end if
          if (size(req%rad_rel) >= 2_i32 .and. req%li <= lf_max_e) then
            rad_q(req%li) = req%rad_rel(2)
          end if
        end if
      end if
      if (pol_mode == 1_i32) then
        call xas_dirac_e2_for_pol(req, kappa_i_sel, m_rel, nch_f, lf_max_e, k_hat, &
                                  e2_only, e2_pref, rad_q, pi_use, dtmat, abs_idx, &
                                  abs_typ, tau_d, d_offsets, pol_vec_in, c_xas, wt_i, &
                                  sigma_out, sigma0_out)
      else
        do i = 1_i32, 3_i32
          pvec = C_ZERO
          pvec(i) = (1.0_wp, 0.0_wp)
          call xas_dirac_e2_for_pol(req, kappa_i_sel, m_rel, nch_f, lf_max_e, k_hat, &
                                    e2_only, e2_pref, rad_q, pi_use, dtmat, abs_idx, &
                                    abs_typ, tau_d, d_offsets, pvec, c_xas, wt_i, s_t, s_0)
          sigma_out = sigma_out + s_t / 3.0_wp
          sigma0_out = sigma0_out + s_0 / 3.0_wp
        end do
      end if
    else if (pol_mode == 1_i32) then
      call xas_dirac_for_pol(req, kappa_i_sel, m_rel, m_rel_unit, nch_f, dtmat, abs_idx, &
                             abs_typ, tau_d, d_offsets, pol_vec_in, c_xas, wt_i, &
                             sigma_out, sigma0_out)
    else
      do i = 1_i32, 3_i32
        pvec = C_ZERO
        pvec(i) = (1.0_wp, 0.0_wp)
        call xas_dirac_for_pol(req, kappa_i_sel, m_rel, m_rel_unit, nch_f, dtmat, abs_idx, &
                               abs_typ, tau_d, d_offsets, pvec, c_xas, wt_i, s_t, s_0)
        sigma_out = sigma_out + s_t / 3.0_wp
        sigma0_out = sigma0_out + s_0 / 3.0_wp
      end do
    end if
    ierr = MSSPEC_OK
  end subroutine compute_xas_dirac_point

end module spec_xas_dirac
