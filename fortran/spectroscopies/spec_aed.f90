module spec_aed
  use spec_kinds, only: wp, i32
  use spec_constants, only: DEG2RAD, C_I, C_ZERO, LEGACY_DEG2RAD
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC
  use spec_math, only: ylm_all, snell_refract
  use spec_types, only: cluster_t, tmatrix_t, ped_request_t
  use spec_geometry, only: compute_k_eff
  use spec_propagator, only: build_tg_matrix
  use spec_rehr_albers, only: solve_tau_ra_se_re
  use spec_tau_mi, only: solve_tau_mi
  use spec_tau_sm, only: solve_tau_sm
  use spec_tau_se_re, only: compute_renorm_coeffs, solve_tau_se_re
  use spec_tau_ce, only: solve_tau_ce
  use spec_block_gmres, only: solve_tau_scalar_gmres
  implicit none
  private

  public :: compute_aed_scan

contains

  subroutine compute_aed_scan(clu, tmat, req, l_emit, amp_emit, theta_deg, phi_deg, &
                              direct_out, cross_out, ierr)
    ! Auger Electron Diffraction (AED) scan for an emitter partial wave l_emit
    ! summed incoherently over m = -l_emit..l_emit (independent of photon polarization).
    ! Supports all 5 MS solvers (MI, SM, SE, RE, CE) and matrix-free Rehr-Albers (ra_cutoff >= 1).
    type(cluster_t), intent(in) :: clu
    type(tmatrix_t), intent(in) :: tmat
    type(ped_request_t), intent(in) :: req
    integer(i32), intent(in) :: l_emit
    complex(wp), intent(in) :: amp_emit
    real(wp), intent(in) :: theta_deg(:), phi_deg(:)
    real(wp), intent(out) :: direct_out(:), cross_out(:)
    integer(i32), intent(out) :: ierr

    integer(i32) :: n_pts, nat, abs_idx, abs_typ, lmax_g, nlm_g, nlm_f
    integer(i32) :: j_pt, j_at, j_typ, lm_j, m_e, ind_e, alloc_stat
    logical :: in_fwd, in_bwd
    real(wp) :: d2r, xmfp, gamma_att, k2_abs, rth_ext, rph_ext, rth_int
    real(wp) :: kdir(3), z_surfe, z_surfj, att_se, att_sj, dw_ter, r_vec(3), r_dist, cs_th
    real(wp) :: s_dir, s_dif
    real(wp), allocatable :: uj2_use(:)
    complex(wp) :: k_eff, att_m, sum_j, sl_j, al_e
    complex(wp), allocatable :: tg_mat(:, :), tau(:, :, :), ylm(:), c_ren(:)
    integer(i32), allocatable :: offsets(:)

    n_pts = size(theta_deg)
    nat = clu%n_atoms
    abs_idx = clu%absorber_idx
    abs_typ = clu%atom_type(abs_idx)
    lmax_g = tmat%lmax_global
    nlm_g = (lmax_g + 1_i32) * (lmax_g + 1_i32)
    nlm_f = (l_emit + 1_i32) * (l_emit + 1_i32)

    if (nat <= 0_i32 .or. n_pts <= 0_i32 .or. l_emit < 0_i32 .or. &
        l_emit > tmat%lmax_type(abs_typ) .or. size(phi_deg) /= n_pts .or. &
        size(direct_out) < n_pts .or. size(cross_out) < n_pts) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    d2r = merge(LEGACY_DEG2RAD, DEG2RAD, req%legacy_compat /= 0_i32)
    call compute_k_eff(tmat%k_wave, tmat%ipotc, req%imfp, req%e_kin, req%v_int, req%xmfp0, &
                       k_eff, xmfp, gamma_att)
    k2_abs = abs(k_eff * k_eff)

    if (nat == 1_i32) then
      allocate(tau(nlm_g, nlm_f, 1), stat=alloc_stat)
      if (alloc_stat /= 0) then
        ierr = MSSPEC_ERR_ALLOC
        return
      end if
      tau = C_ZERO
      do m_e = -l_emit, l_emit
        ind_e = l_emit * (l_emit + 1_i32) + m_e + 1_i32
        tau(ind_e, ind_e, 1) = tmat%tl(l_emit, abs_typ)
      end do
    else if ((req%ra_cutoff >= 1_i32 .or. allocated(clu%ra_cutoff_atom)) .and. &
             (req%algorithm == 2_i32 .or. req%algorithm == 3_i32)) then
      if (req%algorithm == 2_i32) then
        call compute_renorm_coeffs(0_i32, 0_i32, req%n_scat, req%ren_omega, c_ren, ierr)
      else
        call compute_renorm_coeffs(req%i_ren, req%n_ren, req%n_scat, req%ren_omega, c_ren, ierr)
      end if
      if (ierr /= MSSPEC_OK) return
      call solve_tau_ra_se_re(clu, tmat, k_eff, req%ra_cutoff, req%n_scat, c_ren, &
                              l_emit, l_emit, tau, ierr, &
                              ra_cutoff_damping=req%ra_cutoff_damping)
      if (ierr /= MSSPEC_OK) return
    else
      call build_tg_matrix(clu, tmat, k_eff, req%legacy_compat, tg_mat, offsets, ierr)
      if (ierr /= MSSPEC_OK) return
      if (req%algorithm == 0_i32) then
        call solve_tau_mi(clu, tmat, tg_mat, offsets, l_emit, l_emit, tau, ierr)
      else if (req%algorithm == 1_i32) then
        call solve_tau_sm(clu, tmat, tg_mat, offsets, l_emit, l_emit, req%n_scat, tau, ierr)
      else if (req%algorithm == 2_i32) then
        call compute_renorm_coeffs(0_i32, 0_i32, req%n_scat, req%ren_omega, c_ren, ierr)
        if (ierr /= MSSPEC_OK) return
        call solve_tau_se_re(clu, tmat, tg_mat, offsets, l_emit, l_emit, req%n_scat, c_ren, &
                             tau, ierr)
      else if (req%algorithm == 3_i32) then
        call compute_renorm_coeffs(req%i_ren, req%n_ren, req%n_scat, req%ren_omega, c_ren, ierr)
        if (ierr /= MSSPEC_OK) return
        call solve_tau_se_re(clu, tmat, tg_mat, offsets, l_emit, l_emit, req%n_scat, c_ren, &
                             tau, ierr)
      else if (req%algorithm == 4_i32) then
        call solve_tau_ce(clu, tmat, tg_mat, offsets, l_emit, l_emit, req%ce_ngr, tau, ierr)
      else if (req%algorithm == 5_i32) then
        call solve_tau_scalar_gmres(clu, tmat, tg_mat, offsets, l_emit, l_emit, 1_i32, &
                                    max(req%gmres_restart, 2_i32), req%gmres_tol, tau, ierr)
      else
        ierr = MSSPEC_ERR_INVALID_ARG
        return
      end if
      if (ierr /= MSSPEC_OK) return
    end if

    allocate(ylm(nlm_g), uj2_use(nat), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    if (allocated(clu%uj2)) then
      uj2_use = clu%uj2
    else
      uj2_use = 0.0_wp
    end if

    z_surfe = max(0.0_wp, clu%z_surf - clu%coords(3, abs_idx))

    do j_pt = 1_i32, n_pts
      rth_ext = theta_deg(j_pt) * d2r
      rph_ext = phi_deg(j_pt) * d2r

      if (abs(req%v_int) < 1.0e-3_wp) then
        rth_int = rth_ext
      else
        call snell_refract(rth_ext, req%e_kin, abs(req%v_int), rth_int, ierr)
        if (ierr /= MSSPEC_OK) return
      end if

      kdir(1) = sin(rth_int) * cos(rph_ext)
      kdir(2) = sin(rth_int) * sin(rph_ext)
      kdir(3) = cos(rth_int)

      call ylm_all(lmax_g, rth_int, rph_ext, ylm, ierr)
      if (ierr /= MSSPEC_OK) return

      att_se = 1.0_wp
      if (req%iatts /= 0_i32) then
        att_se = exp(-z_surfe * gamma_att / max(abs(kdir(3)), 1.0e-3_wp))
      end if

      s_dir = 0.0_wp
      s_dif = 0.0_wp
      do m_e = -l_emit, l_emit
        ind_e = l_emit * (l_emit + 1_i32) + m_e + 1_i32
        al_e = ylm(ind_e) * att_se * tmat%tl(l_emit, abs_typ) * amp_emit

        sum_j = C_ZERO
        do j_at = 1_i32, nat
          j_typ = clu%atom_type(j_at)
          lm_j = tmat%lmax_type(j_typ)
          if (j_at == abs_idx) then
            att_m = cmplx(att_se, 0.0_wp, kind=wp)
          else
            r_vec = clu%coords(:, j_at) - clu%coords(:, abs_idx)
            r_dist = sqrt(r_vec(1) * r_vec(1) + r_vec(2) * r_vec(2) + r_vec(3) * r_vec(3))
            if (r_dist <= 1.0e-12_wp) then
              att_m = cmplx(att_se, 0.0_wp, kind=wp)
            else
              cs_th = dot_product(r_vec, kdir) / r_dist
              if (allocated(clu%cos_fwd) .or. allocated(clu%cos_bwd)) then
                in_fwd = .false.
                in_bwd = .false.
                if (allocated(clu%cos_fwd)) in_fwd = (cs_th >= clu%cos_fwd(j_at))
                if (allocated(clu%cos_bwd)) in_bwd = (cs_th <= -clu%cos_bwd(j_at))
                if (.not. (in_fwd .or. in_bwd)) cycle
              end if
              att_sj = 1.0_wp
              if (req%iatts /= 0_i32) then
                z_surfj = max(0.0_wp, clu%z_surf - clu%coords(3, j_at))
                att_sj = exp(-z_surfj * gamma_att / max(abs(kdir(3)), 1.0e-3_wp))
              end if
              dw_ter = 1.0_wp
              if (req%idwsph == 0_i32) then
                dw_ter = exp(-k2_abs * uj2_use(j_at) * (1.0_wp - cs_th))
              end if
              att_m = (att_sj * dw_ter) * exp(-C_I * k_eff * r_dist * cs_th)
            end if
          end if

          sl_j = sum(tau(1:(lm_j + 1_i32) * (lm_j + 1_i32), ind_e, j_at) * &
                     ylm(1:(lm_j + 1_i32) * (lm_j + 1_i32)))
          sum_j = sum_j + sl_j * att_m
        end do
        sum_j = sum_j * amp_emit

        s_dir = s_dir + real(al_e * conjg(al_e), kind=wp)
        s_dif = s_dif + real(sum_j * conjg(sum_j), kind=wp)
      end do

      direct_out(j_pt) = s_dir
      cross_out(j_pt) = s_dif
    end do

    ierr = MSSPEC_OK
  end subroutine compute_aed_scan

end module spec_aed