module spec_xas
  use spec_kinds, only: wp, i32
  use spec_constants, only: PI, ALPHA_FS, C_I, C_ZERO, LEGACY_PI, LEGACY_ALPHA_FS
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC
  use spec_types, only: cluster_t, tmatrix_t, ped_request_t, mfp_value
  use spec_propagator, only: build_tg_matrix
  use spec_rehr_albers, only: solve_tau_ra_se_re
  use spec_tau_mi, only: solve_tau_mi
  use spec_tau_sm, only: solve_tau_sm
  use spec_tau_se_re, only: compute_renorm_coeffs, solve_tau_se_re
  use spec_tau_ce, only: solve_tau_ce
  use spec_ped, only: build_e1_matrix
  implicit none
  private

  public :: compute_xas_point

contains

  subroutine xas_for_pol(req, mlfli_e1, tmat, abs_idx, abs_typ, tau, pol_vec, c_xas, &
                         sig_tot, sig_atom)
    ! Optical-theorem dipole contraction using the Hermitian form conjg(dvec)*tau*dvec.
    ! For real XC potentials (where radial dipole integrals are real), this is exact.
    ! Note: a complex-symmetric (unconjugated rad) contraction requires the matching
    ! irregular radial single-site Green's function term to cancel the complex rad phase.
    type(ped_request_t), intent(in) :: req
    complex(wp), intent(in) :: mlfli_e1(-req%li:req%li, -(req%li + 1_i32):(req%li + 1_i32), &
                                        0:(req%li + 1_i32), 3)
    type(tmatrix_t), intent(in) :: tmat
    integer(i32), intent(in) :: abs_idx, abs_typ
    complex(wp), intent(in) :: tau(:, :, :)
    complex(wp), intent(in) :: pol_vec(3)
    real(wp), intent(in) :: c_xas
    real(wp), intent(out) :: sig_tot, sig_atom

    integer(i32) :: mi, lf, mf, lfp, mfp, ind_f, ind_fp, nlm_f
    complex(wp), allocatable :: dvec(:)
    complex(wp) :: acc_tot, acc_atom

    nlm_f = (req%lf2 + 1_i32) * (req%lf2 + 1_i32)
    allocate(dvec(nlm_f))
    acc_tot = C_ZERO
    acc_atom = C_ZERO

    do mi = -req%li, req%li
      dvec = C_ZERO
      do lf = req%lf1, req%lf2, req%istep_lf
        do mf = -lf, lf
          if (abs(mf - mi) > 1_i32) cycle
          ind_f = lf * (lf + 1_i32) + mf + 1_i32
          dvec(ind_f) = mlfli_e1(mi, mf, lf, 1) * pol_vec(1) + &
                        mlfli_e1(mi, mf, lf, 2) * pol_vec(2) + &
                        mlfli_e1(mi, mf, lf, 3) * pol_vec(3)
        end do
      end do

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
    end do

    ! Sign convention: Im(tmat%tl) > 0 in msspec-next conjugated convention
    sig_tot = c_xas * aimag(acc_tot)
    sig_atom = c_xas * aimag(acc_atom)
    deallocate(dvec)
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
    real(wp) :: pi_use, alpha_use, xmfp, gamma_att, vkr, c_xas
    real(wp) :: s_t, s_0
    complex(wp) :: k_eff, pvec(3)
    complex(wp), allocatable :: tg_mat(:, :), tau(:, :, :), mlfli_e1(:, :, :, :), c_ren(:)
    integer(i32), allocatable :: offsets(:)

    sigma_out = 0.0_wp
    sigma0_out = 0.0_wp
    if (clu%n_atoms <= 0_i32 .or. (pol_mode /= 0_i32 .and. pol_mode /= 1_i32)) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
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

    xmfp = mfp_value(req%imfp, req%e_kin, req%v_int, req%xmfp0)
    gamma_att = 0.5_wp / xmfp
    k_eff = tmat%k_wave
    if (tmat%ipotc == 0_i32) then
      k_eff = k_eff + C_I * gamma_att
    end if
    vkr = real(k_eff, kind=wp)
    c_xas = 4.0_wp * pi_use * alpha_use * max(req%e_photon, 1.0_wp) * max(vkr, 1.0e-12_wp)

    if (clu%n_atoms == 1_i32) then
      nlm_g = (tmat%lmax_global + 1_i32) * (tmat%lmax_global + 1_i32)
      nlm_f = (req%lf2 + 1_i32) * (req%lf2 + 1_i32)
      allocate(tau(nlm_g, nlm_f, 1), stat=alloc_stat)
      if (alloc_stat /= 0) then
        ierr = MSSPEC_ERR_ALLOC
        return
      end if
      tau = C_ZERO
      do i = 0_i32, req%lf2
        do alloc_stat = -i, i
          tau(i * (i + 1_i32) + alloc_stat + 1_i32, &
              i * (i + 1_i32) + alloc_stat + 1_i32, 1) = tmat%tl(i, abs_typ)
        end do
      end do
    else if (req%ra_cutoff >= 1_i32 .and. (req%algorithm == 2_i32 .or. req%algorithm == 3_i32)) then
      if (req%algorithm == 2_i32) then
        call compute_renorm_coeffs(0_i32, 0_i32, req%n_scat, req%ren_omega, c_ren, ierr)
      else
        call compute_renorm_coeffs(req%i_ren, req%n_ren, req%n_scat, req%ren_omega, c_ren, ierr)
      end if
      if (ierr /= MSSPEC_OK) return
      call solve_tau_ra_se_re(clu, tmat, k_eff, req%ra_cutoff, req%n_scat, c_ren, &
                              req%lf1, req%lf2, tau, ierr)
      if (ierr /= MSSPEC_OK) return
    else
      call build_tg_matrix(clu, tmat, k_eff, req%legacy_compat, tg_mat, offsets, ierr)
      if (ierr /= MSSPEC_OK) return
      if (req%algorithm == 0_i32) then
        call solve_tau_mi(clu, tmat, tg_mat, offsets, req%lf1, req%lf2, tau, ierr)
      else if (req%algorithm == 1_i32) then
        call solve_tau_sm(clu, tmat, tg_mat, offsets, req%lf1, req%lf2, req%n_scat, tau, ierr)
      else if (req%algorithm == 2_i32) then
        call compute_renorm_coeffs(0_i32, 0_i32, req%n_scat, req%ren_omega, c_ren, ierr)
        if (ierr /= MSSPEC_OK) return
        call solve_tau_se_re(clu, tmat, tg_mat, offsets, req%lf1, req%lf2, req%n_scat, c_ren, &
                             tau, ierr)
      else if (req%algorithm == 3_i32) then
        call compute_renorm_coeffs(req%i_ren, req%n_ren, req%n_scat, req%ren_omega, c_ren, ierr)
        if (ierr /= MSSPEC_OK) return
        call solve_tau_se_re(clu, tmat, tg_mat, offsets, req%lf1, req%lf2, req%n_scat, c_ren, &
                             tau, ierr)
      else if (req%algorithm == 4_i32) then
        call solve_tau_ce(clu, tmat, tg_mat, offsets, req%lf1, req%lf2, req%ce_ngr, tau, ierr)
      else
        ierr = MSSPEC_ERR_INVALID_ARG
        return
      end if
      if (ierr /= MSSPEC_OK) return
    end if

    call build_e1_matrix(req, pi_use, mlfli_e1)

    if (pol_mode == 0_i32) then
      do i = 1_i32, 3_i32
        pvec = C_ZERO
        pvec(i) = (1.0_wp, 0.0_wp)
        call xas_for_pol(req, mlfli_e1, tmat, abs_idx, abs_typ, tau, pvec, c_xas, s_t, s_0)
        sigma_out = sigma_out + s_t
        sigma0_out = sigma0_out + s_0
      end do
      sigma_out = sigma_out / 3.0_wp
      sigma0_out = sigma0_out / 3.0_wp
    else
      call xas_for_pol(req, mlfli_e1, tmat, abs_idx, abs_typ, tau, pol_vec_in, c_xas, &
                       sigma_out, sigma0_out)
    end if

    ierr = MSSPEC_OK
  end subroutine compute_xas_point

end module spec_xas