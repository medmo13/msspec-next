module spec_ped
  use spec_kinds, only: wp, i32
  use spec_constants, only: PI, DEG2RAD, ALPHA_FS, C_I, C_ZERO, &
                            LEGACY_PI, LEGACY_DEG2RAD, LEGACY_ALPHA_FS
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC
  use spec_math, only: ylm_all, gaunt_coeff, snell_refract
  use spec_types, only: cluster_t, tmatrix_t, ped_request_t, mfp_value
  use spec_propagator, only: build_tg_matrix
  use spec_rehr_albers, only: solve_tau_ra_se_re
  use spec_tau_mi, only: solve_tau_mi
  use spec_tau_sm, only: solve_tau_sm
  use spec_tau_se_re, only: compute_renorm_coeffs, solve_tau_se_re
  use spec_tau_ce, only: solve_tau_ce
  implicit none
  private

  public :: compute_ped_scan
  public :: build_e1_matrix

contains

  pure function cross3(a, b) result(c)
    real(wp), intent(in) :: a(3), b(3)
    real(wp) :: c(3)
    c(1) = a(2) * b(3) - a(3) * b(2)
    c(2) = a(3) * b(1) - a(1) * b(3)
    c(3) = a(1) * b(2) - a(2) * b(1)
  end function cross3

  pure subroutine init_inc_beam(th_lum_deg, ph_lum_deg, th0_deg, ph0_deg, imod, deg2rad_use, &
                              lum0, dirlum0)
    real(wp), intent(in) :: th_lum_deg, ph_lum_deg, th0_deg, ph0_deg, deg2rad_use
    integer(i32), intent(in) :: imod
    real(wp), intent(out) :: lum0(3), dirlum0(3)

    real(wp) :: rth_in, rph_in, rth0, rph0
    real(wp) :: bz(3), ct, st, cp, sp, r_l(3, 3)

    rth_in = th_lum_deg * deg2rad_use
    rph_in = ph_lum_deg * deg2rad_use
    bz(1) = sin(rth_in) * cos(rph_in)
    bz(2) = sin(rth_in) * sin(rph_in)
    bz(3) = cos(rth_in)

    dirlum0 = bz
    if (imod == 0_i32) then
      lum0 = bz
    else
      rth0 = th0_deg * deg2rad_use
      rph0 = ph0_deg * deg2rad_use
      ct = cos(rth0)
      st = sin(rth0)
      cp = cos(rph0)
      sp = sin(rph0)
      r_l(1, 1) = ct * cp * cp + sp * sp
      r_l(1, 2) = ct * sp * cp - sp * cp
      r_l(1, 3) = st * cp
      r_l(2, 1) = ct * sp * cp - sp * cp
      r_l(2, 2) = ct * sp * sp + cp * cp
      r_l(2, 3) = st * sp
      r_l(3, 1) = -st * cp
      r_l(3, 2) = -st * sp
      r_l(3, 3) = ct
      lum0 = matmul(r_l, bz)
    end if
  end subroutine init_inc_beam

  pure subroutine rotate_inc_beam(rtheta, rphi, rth0, rph0, scan_is_theta, lum0, dirlum)
    real(wp), intent(in) :: rtheta, rphi, rth0, rph0, lum0(3)
    integer(i32), intent(in) :: scan_is_theta
    real(wp), intent(out) :: dirlum(3)

    real(wp) :: axis(3), eps(3), rangle, prs, ca, sa

    if (scan_is_theta /= 0_i32) then
      axis(1) = -sin(rph0)
      axis(2) = cos(rph0)
      axis(3) = 0.0_wp
      rangle = rtheta - rth0
    else
      axis(1) = 0.0_wp
      axis(2) = 0.0_wp
      axis(3) = 1.0_wp
      rangle = rphi - rph0
    end if
    eps = cross3(axis, lum0)
    prs = dot_product(axis, lum0)
    ca = cos(rangle)
    sa = sin(rangle)
    dirlum = lum0 * ca + prs * (1.0_wp - ca) * axis + sa * eps
  end subroutine rotate_inc_beam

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

  subroutine compute_ped_scan(clu, tmat, req, theta_deg, phi_deg, direct_out, cross_out, ierr)
    ! Pure in-memory PED scan over n_pts (theta_deg, phi_deg) directions.
    ! Fixes legacy dichroism BOHR^2 inconsistency, NCORR mis-indexing, and LJ==LF2 bugs.
    type(cluster_t), intent(in) :: clu
    type(tmatrix_t), intent(in) :: tmat
    type(ped_request_t), intent(in) :: req
    real(wp), intent(in) :: theta_deg(:), phi_deg(:)
    real(wp), intent(out) :: direct_out(:), cross_out(:)
    integer(i32), intent(out) :: ierr

    integer(i32) :: n_pts, nat, abs_idx, abs_typ, lmax_g, nlm_g, nlm_f, alloc_stat
    integer(i32) :: j_pt, j_at, j_typ, lm_j, lf, mf, ind_f, mi, j_eps, neps, i_pol_slot
    integer(i32) :: l1, l2, l_val, m_val, ind
    real(wp) :: pi_use, deg2rad_use, alpha_use
    real(wp) :: xmfp, gamma_att, vkr, cfm, k2_abs
    real(wp) :: rth_ext, rph_ext, rth_int, rth0, rph0
    real(wp) :: kdir(3), lum0(3), dirlum(3), dirpol(3, 2)
    real(wp) :: th_lum, ph_lum, z_surfe, z_surfj, att_se, att_sj, dw_ter
    real(wp) :: r_vec(3), r_dist, cs_th, s_dir, s_dif, s_mi_dir, s_mi_dif, inv_sq2
    real(wp), allocatable :: uj2_use(:)
    complex(wp) :: k_eff, att_m, sum_j, sl_j, sj_dir, sj_dif, mlil0, pol_c(3)
    complex(wp), allocatable :: tg_mat(:, :), tau(:, :, :), ylm(:), al(:), bl(:)
    complex(wp), allocatable :: mlfli_e1(:, :, :, :), c_ren(:)
    integer(i32), allocatable :: offsets(:)

    n_pts = size(theta_deg)
    nat = clu%n_atoms
    abs_idx = clu%absorber_idx
    abs_typ = clu%atom_type(abs_idx)
    lmax_g = tmat%lmax_global
    nlm_g = (lmax_g + 1_i32) * (lmax_g + 1_i32)
    nlm_f = (req%lf2 + 1_i32) * (req%lf2 + 1_i32)

    if (size(phi_deg) /= n_pts .or. size(direct_out) < n_pts .or. size(cross_out) < n_pts) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    if (req%legacy_compat /= 0_i32) then
      pi_use = LEGACY_PI
      deg2rad_use = LEGACY_DEG2RAD
      alpha_use = LEGACY_ALPHA_FS
    else
      pi_use = PI
      deg2rad_use = DEG2RAD
      alpha_use = ALPHA_FS
    end if

    ! Inelastic mean free path and effective wavenumber (Angstrom^-1)
    xmfp = mfp_value(req%imfp, req%e_kin, req%v_int, req%xmfp0)
    gamma_att = 0.5_wp / xmfp
    k_eff = tmat%k_wave
    if (tmat%ipotc == 0_i32) then
      k_eff = k_eff + C_I * gamma_att
    end if
    vkr = real(k_eff, kind=wp)
    k2_abs = abs(k_eff * k_eff)
    cfm = 8.0_wp * pi_use * req%e_photon * alpha_use

    ! Assemble T*G propagator (or use matrix-free Rehr-Albers for SE/RE when ra_cutoff >= 1)
    if (req%ra_cutoff >= 1_i32 .and. (req%algorithm == 2_i32 .or. req%algorithm == 3_i32)) then
      if (req%algorithm == 2_i32) then
        call compute_renorm_coeffs(0_i32, 0_i32, req%n_scat, req%ren_omega, c_ren, ierr)
      else
        call compute_renorm_coeffs(req%i_ren, req%n_ren, req%n_scat, req%ren_omega, c_ren, ierr)
      end if
      if (ierr /= MSSPEC_OK) return
      call solve_tau_ra_se_re(clu, tmat, k_eff, req%ra_cutoff, req%n_scat, c_ren, &
                              req%lf1, req%lf2, tau, ierr)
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
    end if
    if (ierr /= MSSPEC_OK) return

    call build_e1_matrix(req, pi_use, mlfli_e1)

    allocate(ylm(nlm_g), al(nlm_f), bl(nlm_f), uj2_use(nat), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    if (allocated(clu%uj2)) then
      uj2_use = clu%uj2
    else
      uj2_use = 0.0_wp
    end if

    rth0 = req%th0_deg * deg2rad_use
    rph0 = req%ph0_deg * deg2rad_use
    call init_inc_beam(req%th_lum_deg, req%ph_lum_deg, req%th0_deg, req%ph0_deg, &
                       req%imod, deg2rad_use, lum0, dirlum)

    neps = 2_i32 - abs(req%ipol)
    if (neps < 1_i32) neps = 1_i32

    z_surfe = clu%z_surf - clu%coords(3, abs_idx)

    do j_pt = 1_i32, n_pts
      rth_ext = theta_deg(j_pt) * deg2rad_use
      rph_ext = phi_deg(j_pt) * deg2rad_use

      if (abs(req%v_int) < 1.0e-3_wp) then
        rth_int = rth_ext
      else
        call snell_refract(rth_ext, req%e_kin, abs(req%v_int), rth_int, ierr)
        if (ierr /= MSSPEC_OK) return
      end if

      kdir(1) = sin(rth_int) * cos(rph_ext)
      kdir(2) = sin(rth_int) * sin(rph_ext)
      kdir(3) = cos(rth_int)

      if (req%imod == 1_i32) then
        call rotate_inc_beam(rth_ext, rph_ext, rth0, rph0, req%scan_is_theta, lum0, dirlum)
      end if

      th_lum = acos(max(-1.0_wp, min(1.0_wp, dirlum(3))))
      ph_lum = atan2(dirlum(2), dirlum(1))

      ! Build outgoing spherical harmonics once per scan angle
      call ylm_all(lmax_g, rth_int, rph_ext, ylm, ierr)
      if (ierr /= MSSPEC_OK) return

      att_se = 1.0_wp
      if (req%iatts /= 0_i32) then
        att_se = exp(-z_surfe * gamma_att / kdir(3))
      end if

      ! Compute atomic (AL) and multiple-scattering (BL) amplitudes
      al = C_ZERO
      bl = C_ZERO
      l1 = req%lf1
      l2 = req%lf2
      do l_val = l1, l2, req%istep_lf
        do m_val = -l_val, l_val
          ind = l_val * (l_val + 1_i32) + m_val + 1_i32
          al(ind) = ylm(ind) * att_se * tmat%tl(l_val, abs_typ)

          sum_j = C_ZERO
          do j_at = 1_i32, nat
            j_typ = clu%atom_type(j_at)
            lm_j = tmat%lmax_type(j_typ)
            if (j_at == abs_idx) then
              att_m = cmplx(att_se, 0.0_wp, kind=wp)
            else
              r_vec = clu%coords(:, j_at) - clu%coords(:, abs_idx)
              r_dist = sqrt(r_vec(1) * r_vec(1) + r_vec(2) * r_vec(2) + r_vec(3) * r_vec(3))
              cs_th = dot_product(r_vec, kdir) / r_dist
              att_sj = 1.0_wp
              if (req%iatts /= 0_i32) then
                z_surfj = clu%z_surf - clu%coords(3, j_at)
                att_sj = exp(-z_surfj * gamma_att / kdir(3))
              end if
              dw_ter = 1.0_wp
              if (req%idwsph == 0_i32) then
                dw_ter = exp(-k2_abs * uj2_use(j_at) * (1.0_wp - cs_th))
              end if
              att_m = (att_sj * dw_ter) * exp(-C_I * k_eff * r_dist * cs_th)
            end if

            sl_j = sum(tau(1:(lm_j + 1_i32) * (lm_j + 1_i32), ind, j_at) * &
                       ylm(1:(lm_j + 1_i32) * (lm_j + 1_i32)))
            sum_j = sum_j + sl_j * att_m
          end do
          bl(ind) = sum_j
        end do
      end do

      ! Polarization loop (supports unpolarized=0, linear p/s=+/-1, circular L/R=+/-2)
      s_dir = 0.0_wp
      s_dif = 0.0_wp
      inv_sq2 = 1.0_wp / sqrt(2.0_wp)
      do j_eps = 1_i32, neps
        if (abs(req%ipol) == 2_i32) then
          ! Complex circular polarization: (e_p +/- i * e_s) / sqrt(2)
          dirpol(1, 1) = cos(th_lum) * cos(ph_lum)
          dirpol(2, 1) = cos(th_lum) * sin(ph_lum)
          dirpol(3, 1) = -sin(th_lum)
          dirpol(1, 2) = -sin(ph_lum)
          dirpol(2, 2) = cos(ph_lum)
          dirpol(3, 2) = 0.0_wp
          if (req%ipol == 2_i32) then
            pol_c = inv_sq2 * (cmplx(dirpol(:, 1), 0.0_wp, kind=wp) + &
                               C_I * cmplx(dirpol(:, 2), 0.0_wp, kind=wp))
          else
            pol_c = inv_sq2 * (cmplx(dirpol(:, 1), 0.0_wp, kind=wp) - &
                               C_I * cmplx(dirpol(:, 2), 0.0_wp, kind=wp))
          end if
        else if ((j_eps == 1_i32) .and. (req%ipol >= 0_i32)) then
          dirpol(1, j_eps) = cos(th_lum) * cos(ph_lum)
          dirpol(2, j_eps) = cos(th_lum) * sin(ph_lum)
          dirpol(3, j_eps) = -sin(th_lum)
          i_pol_slot = j_eps
          pol_c = cmplx(dirpol(:, i_pol_slot), 0.0_wp, kind=wp)
        else
          dirpol(1, j_eps) = -sin(ph_lum)
          dirpol(2, j_eps) = cos(ph_lum)
          dirpol(3, j_eps) = 0.0_wp
          i_pol_slot = j_eps
          pol_c = cmplx(dirpol(:, i_pol_slot), 0.0_wp, kind=wp)
        end if

        s_mi_dir = 0.0_wp
        s_mi_dif = 0.0_wp
        do mi = -req%li, req%li
          sj_dir = C_ZERO
          sj_dif = C_ZERO
          do lf = req%lf1, req%lf2, req%istep_lf
            do mf = -lf, lf
              if (abs(mf - mi) > 1_i32) cycle
              ind_f = lf * (lf + 1_i32) + mf + 1_i32
              mlil0 = mlfli_e1(mi, mf, lf, 1) * pol_c(1) + &
                      mlfli_e1(mi, mf, lf, 2) * pol_c(2) + &
                      mlfli_e1(mi, mf, lf, 3) * pol_c(3)
              sj_dir = sj_dir + al(ind_f) * mlil0
              sj_dif = sj_dif + bl(ind_f) * mlil0
            end do
          end do
          s_mi_dir = s_mi_dir + real(sj_dir * conjg(sj_dir), kind=wp)
          s_mi_dif = s_mi_dif + real(sj_dif * conjg(sj_dif), kind=wp)
        end do
        s_dir = s_dir + s_mi_dir * vkr * cfm
        s_dif = s_dif + s_mi_dif * vkr * cfm
      end do

      direct_out(j_pt) = s_dir
      cross_out(j_pt) = s_dif
    end do

    ierr = MSSPEC_OK
  end subroutine compute_ped_scan

end module spec_ped
