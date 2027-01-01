module spec_xas
  use spec_kinds, only: wp, i32
  use spec_constants, only: PI, ALPHA_FS, C_ZERO, LEGACY_PI, LEGACY_ALPHA_FS
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC
  use spec_types, only: cluster_t, tmatrix_t, ped_request_t
  use spec_geometry, only: compute_k_eff
  use spec_propagator, only: build_tg_matrix
  use spec_rehr_albers, only: solve_tau_ra_se_re
  use spec_tau_mi, only: solve_tau_mi
  use spec_tau_sm, only: solve_tau_sm
  use spec_tau_se_re, only: compute_renorm_coeffs, solve_tau_se_re
  use spec_tau_ce, only: solve_tau_ce
  use spec_block_gmres, only: solve_tau_scalar_gmres
  use spec_ped, only: build_e1_matrix
  use spec_quadrupole_scalar, only: build_e2_matrix, e2_coupling_prefactor
  implicit none
  private

  public :: compute_xas_point

contains

  subroutine xas_for_pol(req, mlfli_e1, mlfli_unit, tmat, abs_idx, abs_typ, tau, pol_vec, c_xas, &
                         sig_tot, sig_atom)
    ! Optical-theorem dipole contraction.
    ! When single-site irregular Green's function integrals (irreg_minus/irreg_plus)
    ! are supplied, uses the exact decomposition:
    !   sigma0 = c_xas * Im sum |d_unit|^2 * irreg_f
    !   sigma  = sigma0 + c_xas * Im sum dvec_left * (tau - t) * dvec_right
    ! where dvec_left conjugates only the angular/polarization factor (keeping complex
    ! rad unconjugated). Otherwise falls back to Hermitian conjg(dvec)*tau*dvec.
    type(ped_request_t), intent(in) :: req
    complex(wp), intent(in) :: mlfli_e1(-req%li:req%li, -(req%li + 1_i32):(req%li + 1_i32), &
                                        0:(req%li + 1_i32), 3)
    complex(wp), intent(in) :: mlfli_unit(-req%li:req%li, -(req%li + 1_i32):(req%li + 1_i32), &
                                          0:(req%li + 1_i32), 3)
    type(tmatrix_t), intent(in) :: tmat
    integer(i32), intent(in) :: abs_idx, abs_typ
    complex(wp), intent(in) :: tau(:, :, :)
    complex(wp), intent(in) :: pol_vec(3)
    real(wp), intent(in) :: c_xas
    real(wp), intent(out) :: sig_tot, sig_atom

    integer(i32) :: mi, lf, mf, lfp, mfp, ind_f, ind_fp, nlm_f
    logical :: use_irreg
    complex(wp), allocatable :: dvec(:), dvec_left(:), dvec_right(:), dvec_u(:)
    complex(wp) :: acc_tot, acc_atom, rad_f, irreg_f, tau_ms

    nlm_f = (req%lf2 + 1_i32) * (req%lf2 + 1_i32)
    use_irreg = (abs(req%irreg_minus) + abs(req%irreg_plus) > 0.0_wp)
    allocate(dvec(nlm_f), dvec_left(nlm_f), dvec_right(nlm_f), dvec_u(nlm_f))
    acc_tot = C_ZERO
    acc_atom = C_ZERO

    do mi = -req%li, req%li
      dvec = C_ZERO
      dvec_u = C_ZERO
      dvec_left = C_ZERO
      dvec_right = C_ZERO
      do lf = req%lf1, req%lf2, req%istep_lf
        rad_f = merge(req%rad_minus, req%rad_plus, lf == req%li - 1_i32)
        do mf = -lf, lf
          if (abs(mf - mi) > 1_i32) cycle
          ind_f = lf * (lf + 1_i32) + mf + 1_i32
          dvec(ind_f) = mlfli_e1(mi, mf, lf, 1) * pol_vec(1) + &
                        mlfli_e1(mi, mf, lf, 2) * pol_vec(2) + &
                        mlfli_e1(mi, mf, lf, 3) * pol_vec(3)
          dvec_u(ind_f) = mlfli_unit(mi, mf, lf, 1) * pol_vec(1) + &
                          mlfli_unit(mi, mf, lf, 2) * pol_vec(2) + &
                          mlfli_unit(mi, mf, lf, 3) * pol_vec(3)
          dvec_left(ind_f) = conjg(dvec_u(ind_f)) * rad_f
          dvec_right(ind_f) = dvec_u(ind_f) * rad_f
        end do
      end do

      if (use_irreg) then
        do lf = req%lf1, req%lf2, req%istep_lf
          irreg_f = merge(req%irreg_minus, req%irreg_plus, lf == req%li - 1_i32)
          do mf = -lf, lf
            if (abs(mf - mi) > 1_i32) cycle
            ind_f = lf * (lf + 1_i32) + mf + 1_i32
            acc_atom = acc_atom + conjg(dvec_u(ind_f)) * irreg_f * dvec_u(ind_f)
            acc_tot = acc_tot + conjg(dvec_u(ind_f)) * irreg_f * dvec_u(ind_f)
            do lfp = req%lf1, req%lf2, req%istep_lf
              do mfp = -lfp, lfp
                if (abs(mfp - mi) > 1_i32) cycle
                ind_fp = lfp * (lfp + 1_i32) + mfp + 1_i32
                tau_ms = tau(ind_f, ind_fp, abs_idx)
                if (ind_f == ind_fp) tau_ms = tau_ms - tmat%tl(lf, abs_typ)
                acc_tot = acc_tot + dvec_left(ind_f) * tau_ms * dvec_right(ind_fp)
              end do
            end do
          end do
        end do
      else
        do lf = req%lf1, req%lf2, req%istep_lf
          do mf = -lf, lf
            if (abs(mf - mi) > 1_i32) cycle
            ind_f = lf * (lf + 1_i32) + mf + 1_i32
            acc_atom = acc_atom + conjg(dvec(ind_f)) * tmat%tl(lf, abs_typ) * dvec(ind_f)
            do lfp = req%lf1, req%lf2, req%istep_lf
              do mfp = -lfp, lfp
                if (abs(mfp - mi) > 1_i32) cycle
                ind_fp = lfp * (lfp + 1_i32) + mfp + 1_i32
                acc_tot = acc_tot + conjg(dvec(ind_f)) * tau(ind_f, ind_fp, abs_idx) * dvec(ind_fp)
              end do
            end do
          end do
        end do
      end if
    end do

    ! Sign convention: Im(tmat%tl) > 0 and Im(irreg_f) > 0 in msspec-next conjugated convention
    sig_tot = c_xas * aimag(acc_tot)
    sig_atom = c_xas * aimag(acc_atom)
    deallocate(dvec, dvec_left, dvec_right, dvec_u)
  end subroutine xas_for_pol

  subroutine compute_xas_point(clu, tmat, req, pol_mode, pol_vec_in, sigma_out, sigma0_out, ierr)
    ! Optical-theorem dipole XAS/XANES/EXAFS cross section at a single energy point.
    ! pol_mode: 0 = isotropic average (x+y+z)/3, 1 = custom complex unit vector pol_vec_in(3).
    ! Supports all 5 MS solvers (MI, SM, SE, RE, CE) and matrix-free Rehr-Albers (ra_cutoff >= 1).
    type(cluster_t), intent(in) :: clu
    type(tmatrix_t), intent(in) :: tmat
    type(ped_request_t), intent(in) :: req
    integer(i32), intent(in) :: pol_mode
    complex(wp), intent(in) :: pol_vec_in(3)
    real(wp), intent(out) :: sigma_out, sigma0_out
    integer(i32), intent(out) :: ierr

    integer(i32) :: abs_idx, abs_typ, nlm_g, nlm_f, i, alloc_stat
    integer(i32) :: lf1_use, lf2_use, step_use, lf_max_e, mi, lf, mf, ind_f, ind_fp
    logical :: use_e2, e2_only, flip_k
    real(wp) :: pi_use, alpha_use, xmfp, gamma_att, vkr, c_xas, th_k, ph_k, k_hat(3)
    real(wp) :: s_t, s_0
    type(ped_request_t) :: req_unit
    complex(wp) :: k_eff, pvec(3), e2_pref, acc_tot, acc_atom
    complex(wp), allocatable :: tg_mat(:, :), tau(:, :, :), mlfli_e1(:, :, :, :), c_ren(:)
    complex(wp), allocatable :: mlfli_unit(:, :, :, :), m_e2(:, :, :), rad_q(:), dvec(:)
    integer(i32), allocatable :: offsets(:)

    sigma_out = 0.0_wp
    sigma0_out = 0.0_wp
    if (clu%n_atoms <= 0_i32 .or. (pol_mode /= 0_i32 .and. pol_mode /= 1_i32)) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    use_e2 = btest(req%flags, 0)
    e2_only = use_e2 .and. btest(req%flags, 1)
    flip_k = btest(req%flags, 2)
    lf_max_e = min(tmat%lmax_global, max(req%lf2, req%li + 2_i32))
    if (use_e2) then
      lf1_use = 0_i32
      lf2_use = lf_max_e
      step_use = 1_i32
    else
      lf1_use = req%lf1
      lf2_use = req%lf2
      step_use = req%istep_lf
    end if

    abs_idx = clu%absorber_idx
    abs_typ = clu%atom_type(abs_idx)
    if (req%legacy_compat /= 0_i32) then
      pi_use = LEGACY_PI
      alpha_use = LEGACY_ALPHA_FS
    else
      pi_use = PI
      alpha_use = ALPHA_FS
    end if

    call compute_k_eff(tmat%k_wave, tmat%ipotc, req%imfp, req%e_kin, req%v_int, req%xmfp0, &
                       k_eff, xmfp, gamma_att)
    vkr = real(k_eff, kind=wp)
    c_xas = 4.0_wp * pi_use * alpha_use * max(req%e_photon, 1.0_wp) * max(vkr, 1.0e-12_wp)

    if (clu%n_atoms == 1_i32) then
      nlm_g = (tmat%lmax_global + 1_i32) * (tmat%lmax_global + 1_i32)
      nlm_f = (lf2_use + 1_i32) * (lf2_use + 1_i32)
      allocate(tau(nlm_g, nlm_f, 1), stat=alloc_stat)
      if (alloc_stat /= 0) then
        ierr = MSSPEC_ERR_ALLOC
        return
      end if
      tau = C_ZERO
      do i = 0_i32, lf2_use
        do alloc_stat = -i, i
          tau(i * (i + 1_i32) + alloc_stat + 1_i32, &
              i * (i + 1_i32) + alloc_stat + 1_i32, 1) = tmat%tl(i, abs_typ)
        end do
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
                              lf1_use, lf2_use, tau, ierr, &
                              ra_cutoff_damping=req%ra_cutoff_damping)
      if (ierr /= MSSPEC_OK) return
    else
      call build_tg_matrix(clu, tmat, k_eff, req%legacy_compat, tg_mat, offsets, ierr)
      if (ierr /= MSSPEC_OK) return
      if (req%algorithm == 0_i32) then
        call solve_tau_mi(clu, tmat, tg_mat, offsets, lf1_use, lf2_use, tau, ierr)
      else if (req%algorithm == 1_i32) then
        call solve_tau_sm(clu, tmat, tg_mat, offsets, lf1_use, lf2_use, req%n_scat, tau, ierr)
      else if (req%algorithm == 2_i32) then
        call compute_renorm_coeffs(0_i32, 0_i32, req%n_scat, req%ren_omega, c_ren, ierr)
        if (ierr /= MSSPEC_OK) return
        call solve_tau_se_re(clu, tmat, tg_mat, offsets, lf1_use, lf2_use, req%n_scat, c_ren, &
                             tau, ierr)
      else if (req%algorithm == 3_i32) then
        call compute_renorm_coeffs(req%i_ren, req%n_ren, req%n_scat, req%ren_omega, c_ren, ierr)
        if (ierr /= MSSPEC_OK) return
        call solve_tau_se_re(clu, tmat, tg_mat, offsets, lf1_use, lf2_use, req%n_scat, c_ren, &
                             tau, ierr)
      else if (req%algorithm == 4_i32) then
        call solve_tau_ce(clu, tmat, tg_mat, offsets, lf1_use, lf2_use, req%ce_ngr, tau, ierr)
      else if (req%algorithm == 5_i32) then
        call solve_tau_scalar_gmres(clu, tmat, tg_mat, offsets, lf1_use, lf2_use, step_use, &
                                    max(req%gmres_restart, 2_i32), req%gmres_tol, tau, ierr)
      else
        ierr = MSSPEC_ERR_INVALID_ARG
        return
      end if
      if (ierr /= MSSPEC_OK) return
    end if

    call build_e1_matrix(req, pi_use, mlfli_e1)
    if (use_e2) then
      th_k = req%th_lum_deg * (pi_use / 180.0_wp)
      ph_k = req%ph_lum_deg * (pi_use / 180.0_wp)
      k_hat = [sin(th_k) * cos(ph_k), sin(th_k) * sin(ph_k), cos(th_k)]
      if (flip_k) k_hat = -k_hat
      e2_pref = merge((1.0_wp, 0.0_wp), e2_coupling_prefactor(req%e_photon), e2_only)
      allocate(rad_q(0:lf_max_e), dvec((lf_max_e + 1_i32) * (lf_max_e + 1_i32)))
      rad_q = (1.0_wp, 0.0_wp)
      if (allocated(req%rad_rel)) then
        if (size(req%rad_rel) >= 1_i32 .and. req%li + 2_i32 <= lf_max_e) then
          rad_q(req%li + 2_i32) = req%rad_rel(1)
        end if
        if (size(req%rad_rel) >= 2_i32 .and. req%li <= lf_max_e) then
          rad_q(req%li) = req%rad_rel(2)
        end if
      end if
      nlm_f = (lf_max_e + 1_i32) * (lf_max_e + 1_i32)
      do i = 1_i32, merge(3_i32, 1_i32, pol_mode == 0_i32)
        if (pol_mode == 0_i32) then
          pvec = C_ZERO
          pvec(i) = (1.0_wp, 0.0_wp)
        else
          pvec = pol_vec_in
        end if
        call build_e2_matrix(req%li, lf_max_e, k_hat, pvec, pi_use, rad_q, m_e2)
        acc_tot = C_ZERO
        acc_atom = C_ZERO
        do mi = -req%li, req%li
          dvec = C_ZERO
          if (.not. e2_only) then
            do lf = req%lf1, req%lf2, req%istep_lf
              if (lf > lf_max_e) cycle
              do mf = -lf, lf
                if (abs(mf - mi) > 1_i32) cycle
                ind_f = lf * (lf + 1_i32) + mf + 1_i32
                dvec(ind_f) = dvec(ind_f) + mlfli_e1(mi, mf, lf, 1) * pvec(1) + &
                              mlfli_e1(mi, mf, lf, 2) * pvec(2) + &
                              mlfli_e1(mi, mf, lf, 3) * pvec(3)
              end do
            end do
          end if
          do lf = 0_i32, lf_max_e
            if (abs(lf - req%li) /= 0_i32 .and. abs(lf - req%li) /= 2_i32) cycle
            do mf = -lf, lf
              ind_f = lf * (lf + 1_i32) + mf + 1_i32
              dvec(ind_f) = dvec(ind_f) + e2_pref * m_e2(mi, mf, lf)
            end do
          end do
          do ind_f = 1_i32, nlm_f
            if (abs(dvec(ind_f)) <= 0.0_wp) cycle
            lf = int(floor(sqrt(real(ind_f - 1_i32, wp))), i32)
            acc_atom = acc_atom + conjg(dvec(ind_f)) * tmat%tl(lf, abs_typ) * dvec(ind_f)
            do ind_fp = 1_i32, nlm_f
              if (abs(dvec(ind_fp)) <= 0.0_wp) cycle
              acc_tot = acc_tot + conjg(dvec(ind_f)) * tau(ind_f, ind_fp, abs_idx) * dvec(ind_fp)
            end do
          end do
        end do
        s_t = c_xas * aimag(acc_tot)
        s_0 = c_xas * aimag(acc_atom)
        if (pol_mode == 0_i32) then
          sigma_out = sigma_out + s_t / 3.0_wp
          sigma0_out = sigma0_out + s_0 / 3.0_wp
        else
          sigma_out = s_t
          sigma0_out = s_0
        end if
      end do
      ierr = MSSPEC_OK
      return
    end if
    req_unit = req
    req_unit%rad_minus = (1.0_wp, 0.0_wp)
    req_unit%rad_plus = (1.0_wp, 0.0_wp)
    call build_e1_matrix(req_unit, pi_use, mlfli_unit)

    if (pol_mode == 0_i32) then
      do i = 1_i32, 3_i32
        pvec = C_ZERO
        pvec(i) = (1.0_wp, 0.0_wp)
        call xas_for_pol(req, mlfli_e1, mlfli_unit, tmat, abs_idx, abs_typ, tau, pvec, &
                         c_xas, s_t, s_0)
        sigma_out = sigma_out + s_t
        sigma0_out = sigma0_out + s_0
      end do
      sigma_out = sigma_out / 3.0_wp
      sigma0_out = sigma0_out / 3.0_wp
    else
      call xas_for_pol(req, mlfli_e1, mlfli_unit, tmat, abs_idx, abs_typ, tau, pol_vec_in, &
                       c_xas, sigma_out, sigma0_out)
    end if

    ierr = MSSPEC_OK
  end subroutine compute_xas_point

end module spec_xas