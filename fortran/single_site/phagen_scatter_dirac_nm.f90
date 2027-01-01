module phagen_scatter_dirac_nm
  ! Non-magnetic radial Dirac scattering kernels and RK4/RHS primitives.
  use spec_kinds, only: wp, i32
  use spec_constants, only: ALPHA_FS, PI, C_ZERO, C_ONE
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC
  use spec_spin_angular, only: kappa_to_l, cg_spin_angular, n_dirac_kappa, index_to_kappa
  use phagen_scatter_f90, only: csbf_f90, cshf2_f90, interp_c7
  implicit none
  private

  real(wp), parameter, public :: C_RY = 2.0_wp / ALPHA_FS
  real(wp), parameter, public :: C_RY_INV2 = 1.0_wp / (C_RY * C_RY)

  public :: sigma_z_matrix_element
  public :: dirac_rhs
  public :: dirac_rk4_step
  public :: dirac_mag_1ch_rhs
  public :: dirac_mag_2ch_rhs
  public :: solve_dirac_radial_kappa
  public :: solve_dirac_irreg_kappa
  public :: solve_dirac_phase_shifts_uniform

contains

  pure function sigma_z_matrix_element(kap1, kap2, two_mu) result(sz)
    ! Exact matrix element <kap1, mu | sigma_z | kap2, mu>.
    ! Nonzero only when l(kap1) == l(kap2) and |two_mu| <= min(2j1, 2j2).
    integer(i32), intent(in) :: kap1, kap2, two_mu
    real(wp) :: sz
    integer(i32) :: l1, l2, two_ms, m

    sz = 0.0_wp
    l1 = kappa_to_l(kap1)
    l2 = kappa_to_l(kap2)
    if (l1 /= l2 .or. l1 < 0_i32) return
    do two_ms = 1_i32, -1_i32, -2_i32
      m = (two_mu - two_ms) / 2_i32
      if (abs(m) > l1) cycle
      sz = sz + real(two_ms, wp) * cg_spin_angular(kap1, two_mu, two_ms) * &
           cg_spin_angular(kap2, two_mu, two_ms)
    end do
  end function sigma_z_matrix_element

  pure subroutine dirac_rhs(r, p_val, q_val, e_minus_v, kappa, c_inv2, dp_dr, dq_dr)
    real(wp), intent(in) :: r, c_inv2
    integer(i32), intent(in) :: kappa
    complex(wp), intent(in) :: p_val, q_val, e_minus_v
    complex(wp), intent(out) :: dp_dr, dq_dr

    real(wp) :: kap_over_r
    kap_over_r = real(kappa, wp) / r
    dp_dr = -kap_over_r * p_val + (1.0_wp + e_minus_v * c_inv2) * q_val
    dq_dr = kap_over_r * q_val - e_minus_v * p_val
  end subroutine dirac_rhs

  pure subroutine dirac_rk4_step(r0, r1, p_val, q_val, emv0, emvm, emv1, kappa, c_inv2)
    real(wp), intent(in) :: r0, r1, c_inv2
    integer(i32), intent(in) :: kappa
    complex(wp), intent(in) :: emv0, emvm, emv1
    complex(wp), intent(inout) :: p_val, q_val

    real(wp) :: h, rm
    complex(wp) :: k1p, k1q, k2p, k2q, k3p, k3q, k4p, k4q

    h = r1 - r0
    rm = 0.5_wp * (r0 + r1)
    call dirac_rhs(r0, p_val, q_val, emv0, kappa, c_inv2, k1p, k1q)
    call dirac_rhs(rm, p_val + 0.5_wp * h * k1p, q_val + 0.5_wp * h * k1q, &
                   emvm, kappa, c_inv2, k2p, k2q)
    call dirac_rhs(rm, p_val + 0.5_wp * h * k2p, q_val + 0.5_wp * h * k2q, &
                   emvm, kappa, c_inv2, k3p, k3q)
    call dirac_rhs(r1, p_val + h * k3p, q_val + h * k3q, emv1, kappa, c_inv2, k4p, k4q)
    p_val = p_val + (h / 6.0_wp) * (k1p + 2.0_wp * k2p + 2.0_wp * k3p + k4p)
    q_val = q_val + (h / 6.0_wp) * (k1q + 2.0_wp * k2q + 2.0_wp * k3q + k4q)
  end subroutine dirac_rk4_step

  pure subroutine dirac_mag_1ch_rhs(r, p_val, q_val, emv, bxc, sz, bsz, kappa, c_inv2, dp, dq)
    real(wp), intent(in) :: r, bxc, sz, bsz, c_inv2
    integer(i32), intent(in) :: kappa
    complex(wp), intent(in) :: p_val, q_val, emv
    complex(wp), intent(out) :: dp, dq

    real(wp) :: kr
    kr = real(kappa, wp) / r
    dp = -kr * p_val + (1.0_wp + (emv - bxc * bsz) * c_inv2) * q_val
    dq = kr * q_val - (emv + bxc * sz) * p_val
  end subroutine dirac_mag_1ch_rhs

  pure subroutine dirac_mag_2ch_rhs(r, y, emv, bxc, sz11, sz12, sz22, bsz11, bsz22, &
                                    kap1, kap2, c_inv2, dy)
    ! y = (P1, Q1, P2, Q2) for coupled (kap1=+l, kap2=-(l+1)) at fixed mu.
    real(wp), intent(in) :: r, bxc, sz11, sz12, sz22, bsz11, bsz22, c_inv2
    integer(i32), intent(in) :: kap1, kap2
    complex(wp), intent(in) :: y(4), emv
    complex(wp), intent(out) :: dy(4)

    real(wp) :: k1r, k2r
    k1r = real(kap1, wp) / r
    k2r = real(kap2, wp) / r
    dy(1) = -k1r * y(1) + (1.0_wp + (emv - bxc * bsz11) * c_inv2) * y(2)
    dy(2) = k1r * y(2) - (emv + bxc * sz11) * y(1) - (bxc * sz12) * y(3)
    dy(3) = -k2r * y(3) + (1.0_wp + (emv - bxc * bsz22) * c_inv2) * y(4)
    dy(4) = k2r * y(4) - (emv + bxc * sz22) * y(3) - (bxc * sz12) * y(1)
  end subroutine dirac_mag_2ch_rhs

  subroutine solve_dirac_radial_kappa(kappa, e_kin_ry, r_mesh, v_pot_ry, z_nuc, c_inv2, &
                                      k_rel, sbf_l, dsbf_l, shf_l, dshf_l, &
                                      p_out, q_out, ramf_out, tl_out, ierr, &
                                      r_match, k_match, v_con)
    integer(i32), intent(in) :: kappa, z_nuc
    real(wp), intent(in) :: e_kin_ry, r_mesh(:), c_inv2
    complex(wp), intent(in) :: v_pot_ry(:), k_rel, sbf_l, dsbf_l, shf_l, dshf_l
    complex(wp), intent(out) :: p_out(:), q_out(:), ramf_out, tl_out
    integer(i32), intent(out) :: ierr
    real(wp), intent(in), optional :: r_match
    integer(i32), intent(in), optional :: k_match
    complex(wp), intent(in), optional :: v_con

    integer(i32) :: nr, i, n_sub, s, l, k0, k_m
    real(wp) :: r0, r1, ra, rb, r_mt, gamma_d, alpha_z, p_scale
    complex(wp) :: p_cur, q_cur, emv0, emv1, emva, emvm, emvb, ps, dps, x_ld, ramff
    complex(wp) :: qs, dq_dummy, ev_ext, vc_use
    complex(wp), allocatable :: r_wave(:), q_wave(:)

    ierr = MSSPEC_OK
    nr = size(r_mesh, kind=i32)
    if (kappa == 0_i32 .or. nr < 7_i32 .or. size(v_pot_ry) /= nr .or. &
        size(p_out) /= nr .or. size(q_out) /= nr .or. r_mesh(1) <= 0.0_wp) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    l = kappa_to_l(kappa)
    alpha_z = real(max(z_nuc, 0_i32), wp) * ALPHA_FS
    if (c_inv2 > 0.0_wp .and. real(kappa * kappa, wp) > alpha_z * alpha_z) then
      gamma_d = sqrt(real(kappa * kappa, wp) - alpha_z * alpha_z)
    else
      gamma_d = real(l + 1_i32, wp)
    end if

    r0 = r_mesh(1)
    p_cur = C_ONE
    emv0 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(1)
    if (c_inv2 > 0.0_wp .and. abs(gamma_d - real(l + 1_i32, wp)) > 1.0e-12_wp) then
      q_cur = ((gamma_d + real(kappa, wp)) / (r0 * (1.0_wp + emv0 * c_inv2))) * p_cur
    else if (kappa < 0_i32) then
      q_cur = -(emv0 * r0 / real(2_i32 * l + 3_i32, wp)) * p_cur
    else
      q_cur = (real(2_i32 * l + 1_i32, wp) / (r0 * (1.0_wp + emv0 * c_inv2))) * p_cur
    end if
    p_out(1) = p_cur
    q_out(1) = q_cur

    do i = 1_i32, nr - 1_i32
      r0 = r_mesh(i)
      r1 = r_mesh(i + 1_i32)
      emv0 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(i)
      emv1 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(i + 1_i32)
      n_sub = max(2_i32, min(16_i32, int(abs(r1 - r0) / max(0.08_wp * r0, 1.0e-4_wp), i32) + 1_i32))
      do s = 0_i32, n_sub - 1_i32
        ra = r0 + (r1 - r0) * (real(s, wp) / real(n_sub, wp))
        rb = r0 + (r1 - r0) * (real(s + 1_i32, wp) / real(n_sub, wp))
        emva = emv0 + (emv1 - emv0) * (real(s, wp) / real(n_sub, wp))
        emvb = emv0 + (emv1 - emv0) * (real(s + 1_i32, wp) / real(n_sub, wp))
        emvm = 0.5_wp * (emva + emvb)
        call dirac_rk4_step(ra, rb, p_cur, q_cur, emva, emvm, emvb, kappa, c_inv2)
      end do
      p_scale = max(abs(p_cur), abs(q_cur) * r1)
      if (p_scale > 1.0e100_wp) then
        p_cur = p_cur * 1.0e-100_wp
        q_cur = q_cur * 1.0e-100_wp
        p_out(1:i) = p_out(1:i) * 1.0e-100_wp
        q_out(1:i) = q_out(1:i) * 1.0e-100_wp
      end if
      p_out(i + 1_i32) = p_cur
      q_out(i + 1_i32) = q_cur
    end do

    allocate(r_wave(nr), q_wave(nr))
    do i = 1_i32, nr
      r_wave(i) = p_out(i) / r_mesh(i)
      q_wave(i) = q_out(i) / r_mesh(i)
    end do

    if (present(r_match)) then
      r_mt = r_match
    else
      r_mt = r_mesh(nr)
    end if
    if (present(k_match)) then
      k_m = max(4_i32, min(nr - 3_i32, k_match))
    else
      k_m = nr - 3_i32
    end if
    if (present(v_con)) then
      vc_use = v_con
    else
      vc_use = C_ZERO
    end if
    ev_ext = cmplx(e_kin_ry, 0.0_wp, kind=wp) - vc_use
    k0 = k_m - 3_i32
    call interp_c7(r_mesh(k0:k0 + 6_i32), r_wave(k0:k0 + 6_i32), 7_i32, r_mt, ps, dps, .true.)
    call interp_c7(r_mesh(k0:k0 + 6_i32), q_wave(k0:k0 + 6_i32), 7_i32, r_mt, qs, dq_dummy, .true.)
    dps = -(real(kappa + 1_i32, wp) / r_mt) * ps + (1.0_wp + ev_ext * c_inv2) * qs

    if (abs(ps) <= tiny(1.0_wp)) then
      x_ld = (1.0e30_wp, 0.0_wp)
    else
      x_ld = dps / ps
    end if
    ramff = sbf_l * x_ld - dsbf_l
    tl_out = ramff / (shf_l * x_ld - dshf_l)
    ramf_out = ramff * ps * r_mt * r_mt * k_rel
  end subroutine solve_dirac_radial_kappa

  subroutine solve_dirac_irreg_kappa(kappa, e_kin_ry, r_mesh, v_pot_ry, c_inv2, &
                                     shf_l, dshf_l, r_match, k_match, v_con, &
                                     p_reg, q_reg, chi_out, w_const_out, ierr)
    ! Integrates the irregular radial Dirac solution (P, Q) inward from r_match down to r(1)
    ! with boundary condition P(r_mt) = r_mt * shf_l and matching Q(r_mt).
    ! Returns chi_out(i) = P_irreg(i) / r(i) and exact Dirac Wronskian W_D at r_mt.
    integer(i32), intent(in) :: kappa
    real(wp), intent(in) :: e_kin_ry, r_mesh(:), c_inv2, r_match
    complex(wp), intent(in) :: v_pot_ry(:), shf_l, dshf_l, v_con, p_reg(:), q_reg(:)
    integer(i32), intent(in) :: k_match
    complex(wp), intent(out) :: chi_out(:), w_const_out
    integer(i32), intent(out) :: ierr

    integer(i32) :: nr, km, k0, i, s, n_sub
    real(wp) :: r0, r1, ra, rb, mag
    complex(wp) :: ev_ext, p_cur, q_cur, emv0, emv1, emva, emvm, emvb
    complex(wp) :: pr_mt, qr_mt, dr_tmp

    ierr = MSSPEC_OK
    nr = size(r_mesh, kind=i32)
    chi_out = (0.0_wp, 0.0_wp)
    w_const_out = (0.0_wp, 0.0_wp)
    if (kappa == 0_i32 .or. nr < 7_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    km = max(4_i32, min(nr - 3_i32, k_match))
    k0 = km - 3_i32
    ev_ext = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_con
    p_cur = r_match * shf_l
    q_cur = (r_match * dshf_l + real(kappa + 1_i32, wp) * shf_l) / (1.0_wp + ev_ext * c_inv2)

    call interp_c7(r_mesh(k0:k0 + 6_i32), p_reg(k0:k0 + 6_i32), 7_i32, r_match, pr_mt, dr_tmp, .false.)
    call interp_c7(r_mesh(k0:k0 + 6_i32), q_reg(k0:k0 + 6_i32), 7_i32, r_match, qr_mt, dr_tmp, .false.)
    w_const_out = pr_mt * q_cur - qr_mt * p_cur

    ! Step from r_match to r_mesh(km)
    r0 = r_match
    r1 = r_mesh(km)
    if (abs(r1 - r0) > 0.0_wp) then
      emv0 = ev_ext
      emv1 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(km)
      emvm = 0.5_wp * (emv0 + emv1)
      call dirac_rk4_step(r0, r1, p_cur, q_cur, emv0, emvm, emv1, kappa, c_inv2)
    end if
    chi_out(km) = p_cur / r_mesh(km)

    do i = km, 2_i32, -1_i32
      r0 = r_mesh(i)
      r1 = r_mesh(i - 1_i32)
      emv0 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(i)
      emv1 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(i - 1_i32)
      n_sub = max(2_i32, min(16_i32, int(abs(r0 - r1) / max(0.08_wp * r1, 1.0e-4_wp), i32) + 1_i32))
      do s = 0_i32, n_sub - 1_i32
        ra = r0 + (r1 - r0) * (real(s, wp) / real(n_sub, wp))
        rb = r0 + (r1 - r0) * (real(s + 1_i32, wp) / real(n_sub, wp))
        emva = emv0 + (emv1 - emv0) * (real(s, wp) / real(n_sub, wp))
        emvb = emv0 + (emv1 - emv0) * (real(s + 1_i32, wp) / real(n_sub, wp))
        emvm = 0.5_wp * (emva + emvb)
        call dirac_rk4_step(ra, rb, p_cur, q_cur, emva, emvm, emvb, kappa, c_inv2)
        mag = max(abs(p_cur), abs(q_cur) * rb)
        if (mag > 1.0e80_wp) return
      end do
      chi_out(i - 1_i32) = p_cur / r1
    end do
  end subroutine solve_dirac_irreg_kappa


  subroutine solve_dirac_phase_shifts_uniform(nr, r_mesh, v_pot_ry, e_kin_ry, lmax, z_nuc, &
                                              c_inv2, delta_out, tl_out, ierr)
    integer(i32), intent(in) :: nr, lmax, z_nuc
    real(wp), intent(in) :: r_mesh(nr), v_pot_ry(nr), e_kin_ry, c_inv2
    real(wp), intent(out) :: delta_out(2_i32 * lmax + 1_i32)
    complex(wp), intent(out) :: tl_out(2_i32 * lmax + 1_i32)
    integer(i32), intent(out) :: ierr

    integer(i32) :: nk, ik, kappa, l, ml
    complex(wp) :: k_rel, arg, ramf_tmp, tl_tmp, v_c(nr)
    complex(wp), allocatable :: sbf(:), dsbf(:), shf(:), dshf(:), p_buf(:), q_buf(:)

    delta_out = 0.0_wp
    tl_out = C_ZERO
    if (nr < 7_i32 .or. lmax < 0_i32 .or. e_kin_ry <= 0.0_wp .or. c_inv2 < 0.0_wp) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    nk = n_dirac_kappa(lmax)
    ml = max(lmax + 1_i32, 3_i32)
    k_rel = cmplx(sqrt(e_kin_ry * (1.0_wp + e_kin_ry * c_inv2)), 0.0_wp, kind=wp)
    arg = k_rel * r_mesh(nr)

    allocate(sbf(ml), dsbf(ml), shf(ml), dshf(ml), p_buf(nr), q_buf(nr))
    call csbf_f90(arg, k_rel, ml, sbf, dsbf, ierr)
    if (ierr /= MSSPEC_OK) return
    call cshf2_f90(arg, k_rel, ml, shf, dshf, ierr)
    if (ierr /= MSSPEC_OK) return

    v_c = cmplx(v_pot_ry, 0.0_wp, kind=wp)
    do ik = 1_i32, nk
      kappa = index_to_kappa(ik)
      l = kappa_to_l(kappa)
      call solve_dirac_radial_kappa(kappa, e_kin_ry, r_mesh, v_c, z_nuc, c_inv2, &
                                    k_rel, sbf(l + 1_i32), dsbf(l + 1_i32), &
                                    shf(l + 1_i32), dshf(l + 1_i32), &
                                    p_buf, q_buf, ramf_tmp, tl_tmp, ierr)
      if (ierr /= MSSPEC_OK) return
      tl_out(ik) = tl_tmp
      delta_out(ik) = 0.5_wp * atan2(2.0_wp * real(tl_tmp, wp), 1.0_wp + 2.0_wp * aimag(tl_tmp))
    end do
    ierr = MSSPEC_OK
  end subroutine solve_dirac_phase_shifts_uniform


end module phagen_scatter_dirac_nm
