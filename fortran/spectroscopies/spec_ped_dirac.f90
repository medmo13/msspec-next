module spec_ped_dirac
  ! Full relativistic Dirac spin-resolved photoelectron diffraction (SP-PED) solver.
  ! Computes spin-up, spin-down, total direct/cross signals, and 3D spin polarization
  ! vector P = (Px, Py, Pz) from the coupled (kappa, mu) multiple-scattering operator.
  !
  ! kappa_i_sel == 0: sum over the full orbital shell li with weight wt_i = 1.0 (each
  !                   (kappa_i, mu_i) core state enters once, matching scalar PED's
  !                   unpolarized shell sum in the t_{l+1/2} == t_{l-1/2} limit).
  ! kappa_i_sel != 0: resolve a specific spin-orbit core subshell (e.g., +1 = p1/2, -2 = p3/2).
  use spec_kinds, only: wp, i32
  use spec_constants, only: PI, DEG2RAD, ALPHA_FS, C_I, C_ZERO, &
                            LEGACY_PI, LEGACY_DEG2RAD, LEGACY_ALPHA_FS
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC
  use spec_math, only: ylm_all, snell_refract
  use spec_types, only: cluster_t, ped_request_t, mfp_value
  use spec_spin_angular, only: n_dirac_kappa, n_dirac_channels, index_to_kappa, &
                               kappa_to_l, kappa_to_two_j, dirac_channel_index, &
                               cg_spin_angular
  use spec_propagator_dirac, only: dirac_tmatrix_t, solve_tau_dirac
  use spec_dipole_dirac, only: build_e1_dirac_matrix
  implicit none
  private

  public :: compute_ped_dirac_scan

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

    real(wp) :: rth_in, rph_in, rth0, rph0, bz(3), ct, st, cp, sp, r_l(3, 3)

    rth_in = th_lum_deg * deg2rad_use
    rph_in = ph_lum_deg * deg2rad_use
    bz = [sin(rth_in) * cos(rph_in), sin(rth_in) * sin(rph_in), cos(rth_in)]
    dirlum0 = bz
    if (imod == 0_i32) then
      lum0 = bz
    else
      rth0 = th0_deg * deg2rad_use
      rph0 = ph0_deg * deg2rad_use
      ct = cos(rth0); st = sin(rth0)
      cp = cos(rph0); sp = sin(rph0)
      r_l(1, :) = [ct * cp * cp + sp * sp, ct * sp * cp - sp * cp, st * cp]
      r_l(2, :) = [ct * sp * cp - sp * cp, ct * sp * sp + cp * cp, st * sp]
      r_l(3, :) = [-st * cp, -st * sp, ct]
      lum0 = matmul(r_l, bz)
    end if
  end subroutine init_inc_beam

  pure subroutine rotate_inc_beam(rtheta, rphi, rth0, rph0, scan_is_theta, lum0, dirlum)
    real(wp), intent(in) :: rtheta, rphi, rth0, rph0, lum0(3)
    integer(i32), intent(in) :: scan_is_theta
    real(wp), intent(out) :: dirlum(3)

    real(wp) :: axis(3), eps(3), rangle, prs, ca, sa

    if (scan_is_theta /= 0_i32) then
      axis = [-sin(rph0), cos(rph0), 0.0_wp]
      rangle = rtheta - rth0
    else
      axis = [0.0_wp, 0.0_wp, 1.0_wp]
      rangle = rphi - rph0
    end if
    eps = cross3(axis, lum0)
    prs = dot_product(axis, lum0)
    ca = cos(rangle); sa = sin(rangle)
    dirlum = lum0 * ca + prs * (1.0_wp - ca) * axis + sa * eps
  end subroutine rotate_inc_beam

  subroutine compute_ped_dirac_scan(clu, dtmat, req, kappa_i_sel, theta_deg, phi_deg, &
                                    direct_out, cross_out, spin_up_out, spin_dn_out, &
                                    spin_pol_out, ierr)
    type(cluster_t), intent(in) :: clu
    type(dirac_tmatrix_t), intent(in) :: dtmat
    type(ped_request_t), intent(in) :: req
    integer(i32), intent(in) :: kappa_i_sel
    real(wp), intent(in) :: theta_deg(:), phi_deg(:)
    real(wp), intent(out) :: direct_out(:), cross_out(:), spin_up_out(:), spin_dn_out(:)
    real(wp), intent(out) :: spin_pol_out(:, :)   ! (3, n_pts): Px, Py, Pz
    integer(i32), intent(out) :: ierr

    integer(i32) :: n_pts, nat, abs_idx, abs_typ, lmax_g, nlm_g, nch_i, nch_f, nch_f_eff, lmax_abs
    integer(i32) :: j_pt, j_at, j_typ, lm_j, ik, kap, l_val, tj, mu, ch_loc, ch_f
    integer(i32) :: two_ms, m_val, ind, oj_d, j_eps, neps, iki, kap_i, tj_i, mu_i
    integer(i32) :: ch_i, off_i, alloc_stat, s_idx
    logical :: in_fwd, in_bwd
    real(wp) :: pi_use, deg2rad_use, alpha_use, xmfp, gamma_att, vkr, cfm, k2_abs, wt_i
    real(wp) :: rth_ext, rph_ext, rth_int, rth0, rph0, z_surfe, z_surfj, att_se, att_sj, dw_ter
    real(wp) :: kdir(3), lum0(3), dirlum(3), dirpol(3, 2), th_lum, ph_lum, r_vec(3), r_dist, cs_th
    real(wp) :: inv_sq2, cg_v, i_up, i_dn, i_dir, p_x_num, p_y_num, denom
    real(wp), allocatable :: uj2_use(:)
    complex(wp) :: k_eff, att_m, pol_c(3), d_val, chi_dir(2), chi_dif(2)
    complex(wp), allocatable :: tau_d(:, :), m_rel(:, :, :), ylm(:)
    complex(wp), allocatable :: al_spin(:, :), bl_spin(:, :), ylm_abs_spin(:, :)
    integer(i32), allocatable :: d_offsets(:)

    ierr = MSSPEC_OK
    n_pts = size(theta_deg, kind=i32)
    nat = clu%n_atoms
    if (nat <= 0_i32 .or. n_pts <= 0_i32 .or. size(phi_deg) /= n_pts .or. &
        size(direct_out) /= n_pts .or. size(cross_out) /= n_pts .or. &
        size(spin_up_out) /= n_pts .or. size(spin_dn_out) /= n_pts .or. &
        size(spin_pol_out, 1) /= 3 .or. size(spin_pol_out, 2) /= n_pts) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    abs_idx = clu%absorber_idx
    abs_typ = clu%atom_type(abs_idx)
    lmax_g = dtmat%lmax_global
    nlm_g = (lmax_g + 1_i32) * (lmax_g + 1_i32)
    off_i = 2_i32 * req%li * req%li

    if (req%legacy_compat /= 0_i32) then
      pi_use = LEGACY_PI; deg2rad_use = LEGACY_DEG2RAD; alpha_use = LEGACY_ALPHA_FS
    else
      pi_use = PI; deg2rad_use = DEG2RAD; alpha_use = ALPHA_FS
    end if

    xmfp = mfp_value(req%imfp, req%e_kin, req%v_int, req%xmfp0)
    gamma_att = 0.5_wp / xmfp
    k_eff = dtmat%k_wave
    if (dtmat%ipotc == 0_i32) k_eff = k_eff + C_I * gamma_att
    vkr = real(k_eff, kind=wp)
    k2_abs = real(k_eff * conjg(k_eff), kind=wp)
    cfm = 4.0_wp * pi_use * alpha_use * req%e_photon

    call solve_tau_dirac(clu, dtmat, req, k_eff, tau_d, d_offsets, ierr)
    if (ierr /= MSSPEC_OK) return

    call build_e1_dirac_matrix(req, pi_use, m_rel, nch_i, nch_f)
    lmax_abs = dtmat%lmax_type(abs_typ)
    nch_f_eff = min(nch_f, size(tau_d, 2))

    allocate(ylm(nlm_g), al_spin(nch_f, 2), bl_spin(nch_f, 2), uj2_use(nat), stat=alloc_stat)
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
    z_surfe = max(0.0_wp, clu%z_surf - clu%coords(3, abs_idx))
    wt_i = 1.0_wp
    inv_sq2 = 1.0_wp / sqrt(2.0_wp)

    do j_pt = 1_i32, n_pts
      rth_ext = theta_deg(j_pt) * deg2rad_use
      rph_ext = phi_deg(j_pt) * deg2rad_use
      if (abs(req%v_int) < 1.0e-3_wp) then
        rth_int = rth_ext
      else
        call snell_refract(rth_ext, req%e_kin, abs(req%v_int), rth_int, ierr)
        if (ierr /= MSSPEC_OK) return
      end if

      kdir = [sin(rth_int) * cos(rph_ext), sin(rth_int) * sin(rph_ext), cos(rth_int)]
      if (req%imod == 1_i32) then
        call rotate_inc_beam(rth_ext, rph_ext, rth0, rph0, req%scan_is_theta, lum0, dirlum)
      end if
      th_lum = acos(max(-1.0_wp, min(1.0_wp, dirlum(3))))
      ph_lum = atan2(dirlum(2), dirlum(1))

      call ylm_all(lmax_g, rth_int, rph_ext, ylm, ierr)
      if (ierr /= MSSPEC_OK) return

      att_se = 1.0_wp
      if (req%iatts /= 0_i32) att_se = exp(-z_surfe * gamma_att / max(abs(kdir(3)), 1.0e-3_wp))

      ! Atomic (AL) and multiple-scattering (BL) spin-resolved outgoing amplitudes
      al_spin = C_ZERO
      bl_spin = C_ZERO
      if (dtmat%is_magnetic) then
        allocate(ylm_abs_spin(nch_f, 2))
        ylm_abs_spin = C_ZERO
        do ik = 1_i32, n_dirac_kappa(min(req%lf2, lmax_abs))
          kap = index_to_kappa(ik)
          l_val = kappa_to_l(kap)
          if (l_val < req%lf1 .or. l_val > req%lf2) cycle
          tj = kappa_to_two_j(kap)
          do mu = -tj, tj, 2_i32
            ch_f = dirac_channel_index(kap, mu)
            if (ch_f > nch_f_eff) cycle
            do two_ms = 1_i32, -1_i32, -2_i32
              s_idx = merge(1_i32, 2_i32, two_ms == 1_i32)
              m_val = (mu - two_ms) / 2_i32
              if (abs(m_val) > l_val) cycle
              cg_v = cg_spin_angular(kap, mu, two_ms)
              ind = l_val * (l_val + 1_i32) + m_val + 1_i32
              ylm_abs_spin(ch_f, s_idx) = ylm_abs_spin(ch_f, s_idx) + (cg_v * att_se) * ylm(ind)
            end do
          end do
        end do
        do ch_f = 1_i32, nch_f_eff
          do ch_loc = 1_i32, nch_f_eff
            al_spin(ch_f, 1) = al_spin(ch_f, 1) + &
                               ylm_abs_spin(ch_loc, 1) * dtmat%t_mat_mag(ch_loc, ch_f, abs_typ)
            al_spin(ch_f, 2) = al_spin(ch_f, 2) + &
                               ylm_abs_spin(ch_loc, 2) * dtmat%t_mat_mag(ch_loc, ch_f, abs_typ)
          end do
        end do
        deallocate(ylm_abs_spin)
      else
        do ik = 1_i32, n_dirac_kappa(min(req%lf2, lmax_abs))
          kap = index_to_kappa(ik)
          l_val = kappa_to_l(kap)
          if (l_val < req%lf1 .or. l_val > req%lf2) cycle
          tj = kappa_to_two_j(kap)
          do mu = -tj, tj, 2_i32
            ch_f = dirac_channel_index(kap, mu)
            if (ch_f > nch_f_eff) cycle
            do two_ms = 1_i32, -1_i32, -2_i32
              s_idx = merge(1_i32, 2_i32, two_ms == 1_i32)
              m_val = (mu - two_ms) / 2_i32
              if (abs(m_val) > l_val) cycle
              cg_v = cg_spin_angular(kap, mu, two_ms)
              ind = l_val * (l_val + 1_i32) + m_val + 1_i32
              al_spin(ch_f, s_idx) = al_spin(ch_f, s_idx) + &
                                     (cg_v * att_se) * ylm(ind) * dtmat%tl_kappa(ik, abs_typ)
            end do
          end do
        end do
      end if

      do j_at = 1_i32, nat
        j_typ = clu%atom_type(j_at)
        lm_j = dtmat%lmax_type(j_typ)
        oj_d = d_offsets(j_at) - 1_i32
        if (j_at == abs_idx) then
          att_m = cmplx(att_se, 0.0_wp, kind=wp)
        else
          r_vec = clu%coords(:, j_at) - clu%coords(:, abs_idx)
          r_dist = sqrt(dot_product(r_vec, r_vec))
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
            if (req%idwsph == 0_i32) dw_ter = exp(-k2_abs * uj2_use(j_at) * (1.0_wp - cs_th))
            att_m = (att_sj * dw_ter) * exp(-C_I * k_eff * r_dist * cs_th)
          end if
        end if

        do ik = 1_i32, n_dirac_kappa(lm_j)
          kap = index_to_kappa(ik)
          l_val = kappa_to_l(kap)
          tj = kappa_to_two_j(kap)
          do mu = -tj, tj, 2_i32
            ch_loc = oj_d + dirac_channel_index(kap, mu)
            do two_ms = 1_i32, -1_i32, -2_i32
              s_idx = merge(1_i32, 2_i32, two_ms == 1_i32)
              m_val = (mu - two_ms) / 2_i32
              if (abs(m_val) > l_val) cycle
              cg_v = cg_spin_angular(kap, mu, two_ms)
              ind = l_val * (l_val + 1_i32) + m_val + 1_i32
              do ch_f = 1_i32, nch_f_eff
                bl_spin(ch_f, s_idx) = bl_spin(ch_f, s_idx) + &
                                       tau_d(ch_loc, ch_f) * (att_m * cg_v * ylm(ind))
              end do
            end do
          end do
        end do
      end do

      i_dir = 0.0_wp
      i_up = 0.0_wp
      i_dn = 0.0_wp
      p_x_num = 0.0_wp
      p_y_num = 0.0_wp

      do j_eps = 1_i32, neps
        if (abs(req%ipol) == 2_i32) then
          dirpol(:, 1) = [cos(th_lum) * cos(ph_lum), cos(th_lum) * sin(ph_lum), -sin(th_lum)]
          dirpol(:, 2) = [-sin(ph_lum), cos(ph_lum), 0.0_wp]
          if (req%ipol == 2_i32) then
            pol_c = inv_sq2 * (cmplx(dirpol(:, 1), 0.0_wp, kind=wp) + &
                               C_I * cmplx(dirpol(:, 2), 0.0_wp, kind=wp))
          else
            pol_c = inv_sq2 * (cmplx(dirpol(:, 1), 0.0_wp, kind=wp) - &
                               C_I * cmplx(dirpol(:, 2), 0.0_wp, kind=wp))
          end if
        else if ((j_eps == 1_i32) .and. (req%ipol >= 0_i32)) then
          pol_c = cmplx([cos(th_lum) * cos(ph_lum), cos(th_lum) * sin(ph_lum), -sin(th_lum)], &
                        0.0_wp, kind=wp)
        else
          pol_c = cmplx([-sin(ph_lum), cos(ph_lum), 0.0_wp], 0.0_wp, kind=wp)
        end if

        do iki = 1_i32, n_dirac_kappa(req%li)
          kap_i = index_to_kappa(iki)
          if (kappa_to_l(kap_i) /= req%li) cycle
          if (kappa_i_sel /= 0_i32 .and. kap_i /= kappa_i_sel) cycle
          tj_i = kappa_to_two_j(kap_i)
          do mu_i = -tj_i, tj_i, 2_i32
            ch_i = dirac_channel_index(kap_i, mu_i) - off_i
            chi_dir = C_ZERO
            chi_dif = C_ZERO
            do ch_f = 1_i32, nch_f
              d_val = m_rel(ch_i, ch_f, 1) * pol_c(1) + &
                      m_rel(ch_i, ch_f, 2) * pol_c(2) + &
                      m_rel(ch_i, ch_f, 3) * pol_c(3)
              chi_dir(1) = chi_dir(1) + al_spin(ch_f, 1) * d_val
              chi_dir(2) = chi_dir(2) + al_spin(ch_f, 2) * d_val
              chi_dif(1) = chi_dif(1) + bl_spin(ch_f, 1) * d_val
              chi_dif(2) = chi_dif(2) + bl_spin(ch_f, 2) * d_val
            end do
            i_dir = i_dir + real(chi_dir(1) * conjg(chi_dir(1)) + &
                                 chi_dir(2) * conjg(chi_dir(2)), kind=wp)
            i_up = i_up + real(chi_dif(1) * conjg(chi_dif(1)), kind=wp)
            i_dn = i_dn + real(chi_dif(2) * conjg(chi_dif(2)), kind=wp)
            p_x_num = p_x_num + 2.0_wp * real(conjg(chi_dif(1)) * chi_dif(2), kind=wp)
            p_y_num = p_y_num + 2.0_wp * aimag(conjg(chi_dif(1)) * chi_dif(2))
          end do
        end do
      end do

      direct_out(j_pt) = (wt_i * vkr * cfm) * i_dir
      spin_up_out(j_pt) = (wt_i * vkr * cfm) * i_up
      spin_dn_out(j_pt) = (wt_i * vkr * cfm) * i_dn
      cross_out(j_pt) = spin_up_out(j_pt) + spin_dn_out(j_pt)
      denom = i_up + i_dn
      if (denom > 1.0e-30_wp) then
        spin_pol_out(1, j_pt) = p_x_num / denom
        spin_pol_out(2, j_pt) = p_y_num / denom
        spin_pol_out(3, j_pt) = (i_up - i_dn) / denom
      else
        spin_pol_out(:, j_pt) = 0.0_wp
      end if
    end do
    ierr = MSSPEC_OK
  end subroutine compute_ped_dirac_scan

end module spec_ped_dirac
