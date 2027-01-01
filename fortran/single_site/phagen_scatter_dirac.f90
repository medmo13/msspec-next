module phagen_scatter_dirac
  ! Coupled radial Dirac scattering solvers in Rydberg atomic units
  ! (hbar = 1, 2m = 1, c_ry = 2 / alpha_fs = 274.0720).
  !
  ! Non-magnetic (kappa != 0):
  !   dP/dr = -(kappa / r) * P + (1 + (E - V(r)) * c_inv2) * Q
  !   dQ/dr = +(kappa / r) * Q - (E - V(r)) * P
  !
  ! Spin-polarized / magnetic (H = c alpha.p + beta m c^2 + V(r) - beta sigma_z B_xc(r)):
  !   Positive B_xc lowers potential energy for majority spin ms = +1/2 (V_up = V - B_xc).
  !   Stretched states (l = 0, or |2*mu| = 2*l + 1) remain 1-channel.
  !   Interior states (l >= 1, |2*mu| <= 2*l - 1) couple kappa_1 = +l and kappa_2 = -(l+1)
  !   into a 4-component (P1, Q1, P2, Q2) system with exact 2x2 non-diagonal T-matrix.
  !   Arbitrary non-collinear magnetization directions (theta_m, phi_m) are supported via
  !   exact unitary rotation U_D = C * (U_{1/2} x D^l) * C^T.
  use spec_kinds, only: wp, i32
  use spec_constants, only: ALPHA_FS, PI, C_ZERO, C_ONE
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC
  use spec_math, only: wigner_d
  use spec_spin_angular, only: kappa_to_l, n_dirac_channels, dirac_channel_index, &
                               cg_spin_angular, n_dirac_kappa, index_to_kappa, kappa_to_two_j
  use phagen_scatter_f90, only: csbf_f90, cshf2_f90, interp_c7, defint0_c, integrcm_c
  implicit none
  private

  real(wp), parameter, public :: C_RY = 2.0_wp / ALPHA_FS
  real(wp), parameter, public :: C_RY_INV2 = 1.0_wp / (C_RY * C_RY)

  public :: sigma_z_matrix_element
  public :: solve_dirac_radial_kappa
  public :: solve_dirac_irreg_kappa
  public :: solve_dirac_phase_shifts_uniform
  public :: solve_dirac_magnetic_site
  public :: compute_dirac_mag_irreg_site
  public :: rotate_dirac_tmatrix
  public :: solve_dirac_magnetic_tmatrix_uniform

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

  subroutine solve_dirac_mag_1ch(kappa, two_mu, e_kin_ry, r_mesh, v_pot_ry, b_xc_ry, z_nuc, &
                                 c_inv2, sbf_l, dsbf_l, shf_l, dshf_l, tl_out, ierr, &
                                 r_match, k_match, v_con)
    integer(i32), intent(in) :: kappa, two_mu, z_nuc
    real(wp), intent(in) :: e_kin_ry, r_mesh(:), b_xc_ry(:), c_inv2
    complex(wp), intent(in) :: v_pot_ry(:), sbf_l, dsbf_l, shf_l, dshf_l
    complex(wp), intent(out) :: tl_out
    integer(i32), intent(out) :: ierr
    real(wp), intent(in), optional :: r_match
    integer(i32), intent(in), optional :: k_match
    complex(wp), intent(in), optional :: v_con

    integer(i32) :: nr, i, n_sub, s, l, k0, k_m
    real(wp) :: r0, r1, ra, rb, rm, h, r_mt, gamma_d, alpha_z, sz, bsz
    real(wp) :: b0, b1, ba, bm, bb, p_scale
    complex(wp) :: p_cur, q_cur, emv0, emv1, emva, emvm, emvb, ps, dps, x_ld
    complex(wp) :: qs, dq_dummy, ev_ext, vc_use
    complex(wp) :: k1p, k1q, k2p, k2q, k3p, k3q, k4p, k4q
    complex(wp), allocatable :: r_wave(:), q_wave(:), p_buf(:), q_buf(:)

    ierr = MSSPEC_OK
    nr = size(r_mesh, kind=i32)
    l = kappa_to_l(kappa)
    sz = sigma_z_matrix_element(kappa, kappa, two_mu)
    bsz = sigma_z_matrix_element(-kappa, -kappa, two_mu)
    alpha_z = real(max(z_nuc, 0_i32), wp) * ALPHA_FS
    if (c_inv2 > 0.0_wp .and. real(kappa * kappa, wp) > alpha_z * alpha_z) then
      gamma_d = sqrt(real(kappa * kappa, wp) - alpha_z * alpha_z)
    else
      gamma_d = real(l + 1_i32, wp)
    end if

    allocate(p_buf(nr), q_buf(nr), r_wave(nr), q_wave(nr))
    r0 = r_mesh(1)
    p_cur = C_ONE
    emv0 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(1)
    if (c_inv2 > 0.0_wp .and. abs(gamma_d - real(l + 1_i32, wp)) > 1.0e-12_wp) then
      q_cur = ((gamma_d + real(kappa, wp)) / (r0 * (1.0_wp + emv0 * c_inv2))) * p_cur
    else if (kappa < 0_i32) then
      q_cur = -((emv0 + b_xc_ry(1) * sz) * r0 / real(2_i32 * l + 3_i32, wp)) * p_cur
    else
      q_cur = (real(2_i32 * l + 1_i32, wp) / (r0 * (1.0_wp + emv0 * c_inv2))) * p_cur
    end if
    p_buf(1) = p_cur
    q_buf(1) = q_cur

    do i = 1_i32, nr - 1_i32
      r0 = r_mesh(i); r1 = r_mesh(i + 1_i32)
      emv0 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(i)
      emv1 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(i + 1_i32)
      b0 = b_xc_ry(i); b1 = b_xc_ry(i + 1_i32)
      n_sub = max(2_i32, min(16_i32, int(abs(r1 - r0) / max(0.08_wp * r0, 1.0e-4_wp), i32) + 1_i32))
      do s = 0_i32, n_sub - 1_i32
        ra = r0 + (r1 - r0) * (real(s, wp) / real(n_sub, wp))
        rb = r0 + (r1 - r0) * (real(s + 1_i32, wp) / real(n_sub, wp))
        rm = 0.5_wp * (ra + rb)
        h = rb - ra
        emva = emv0 + (emv1 - emv0) * (real(s, wp) / real(n_sub, wp))
        emvb = emv0 + (emv1 - emv0) * (real(s + 1_i32, wp) / real(n_sub, wp))
        emvm = 0.5_wp * (emva + emvb)
        ba = b0 + (b1 - b0) * (real(s, wp) / real(n_sub, wp))
        bb = b0 + (b1 - b0) * (real(s + 1_i32, wp) / real(n_sub, wp))
        bm = 0.5_wp * (ba + bb)
        call dirac_mag_1ch_rhs(ra, p_cur, q_cur, emva, ba, sz, bsz, kappa, c_inv2, k1p, k1q)
        call dirac_mag_1ch_rhs(rm, p_cur + 0.5_wp * h * k1p, q_cur + 0.5_wp * h * k1q, &
                               emvm, bm, sz, bsz, kappa, c_inv2, k2p, k2q)
        call dirac_mag_1ch_rhs(rm, p_cur + 0.5_wp * h * k2p, q_cur + 0.5_wp * h * k2q, &
                               emvm, bm, sz, bsz, kappa, c_inv2, k3p, k3q)
        call dirac_mag_1ch_rhs(rb, p_cur + h * k3p, q_cur + h * k3q, &
                               emvb, bb, sz, bsz, kappa, c_inv2, k4p, k4q)
        p_cur = p_cur + (h / 6.0_wp) * (k1p + 2.0_wp * k2p + 2.0_wp * k3p + k4p)
        q_cur = q_cur + (h / 6.0_wp) * (k1q + 2.0_wp * k2q + 2.0_wp * k3q + k4q)
      end do
      p_scale = max(abs(p_cur), abs(q_cur) * r1)
      if (p_scale > 1.0e100_wp) then
        p_cur = p_cur * 1.0e-100_wp; q_cur = q_cur * 1.0e-100_wp
        p_buf(1:i) = p_buf(1:i) * 1.0e-100_wp; q_buf(1:i) = q_buf(1:i) * 1.0e-100_wp
      end if
      p_buf(i + 1_i32) = p_cur; q_buf(i + 1_i32) = q_cur
    end do

    do i = 1_i32, nr
      r_wave(i) = p_buf(i) / r_mesh(i)
      q_wave(i) = q_buf(i) / r_mesh(i)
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
    tl_out = (sbf_l * x_ld - dsbf_l) / (shf_l * x_ld - dshf_l)
  end subroutine solve_dirac_mag_1ch

  subroutine solve_dirac_mag_2ch(l, two_mu, e_kin_ry, r_mesh, v_pot_ry, b_xc_ry, z_nuc, &
                                 c_inv2, sbf_l, dsbf_l, shf_l, dshf_l, t2_out, ierr, &
                                 r_match, k_match, v_con)
    ! Solves the exact 2-channel coupled (kap1 = +l, kap2 = -(l+1)) Dirac equation
    ! for a fixed mu with |2*mu| <= 2*l - 1, returning the 2x2 single-site T-matrix.
    integer(i32), intent(in) :: l, two_mu, z_nuc
    real(wp), intent(in) :: e_kin_ry, r_mesh(:), b_xc_ry(:), c_inv2
    complex(wp), intent(in) :: v_pot_ry(:), sbf_l, dsbf_l, shf_l, dshf_l
    complex(wp), intent(out) :: t2_out(2, 2)
    integer(i32), intent(out) :: ierr
    real(wp), intent(in), optional :: r_match
    integer(i32), intent(in), optional :: k_match
    complex(wp), intent(in), optional :: v_con

    integer(i32) :: nr, kap1, kap2, sol, i, n_sub, s, k0, k_m, a
    real(wp) :: r0, r1, ra, rb, rm, h, r_mt, alpha_z, g1, g2
    real(wp) :: sz11, sz12, sz22, bsz11, bsz22, b0, b1, ba, bm, bb, y_scale
    complex(wp) :: y(4), dy1(4), dy2(4), dy3(4), dy4(4), emv0, emv1, emva, emvm, emvb
    complex(wp) :: r_mt_mat(2, 2), dr_mt_mat(2, 2), a_mat(2, 2), b_mat(2, 2), det_b, binv(2, 2)
    complex(wp) :: q_mt_mat(2, 2), dq_dummy, ev_ext, vc_use
    complex(wp), allocatable :: r1_buf(:), r2_buf(:), q1_buf(:), q2_buf(:)

    ierr = MSSPEC_OK
    nr = size(r_mesh, kind=i32)
    kap1 = l
    kap2 = -(l + 1_i32)
    sz11 = sigma_z_matrix_element(kap1, kap1, two_mu)
    sz12 = sigma_z_matrix_element(kap1, kap2, two_mu)
    sz22 = sigma_z_matrix_element(kap2, kap2, two_mu)
    bsz11 = sigma_z_matrix_element(-kap1, -kap1, two_mu)
    bsz22 = sigma_z_matrix_element(-kap2, -kap2, two_mu)
    if (present(v_con)) then
      vc_use = v_con
    else
      vc_use = C_ZERO
    end if
    ev_ext = cmplx(e_kin_ry, 0.0_wp, kind=wp) - vc_use

    alpha_z = real(max(z_nuc, 0_i32), wp) * ALPHA_FS
    if (c_inv2 > 0.0_wp .and. real(kap1 * kap1, wp) > alpha_z * alpha_z) then
      g1 = sqrt(real(kap1 * kap1, wp) - alpha_z * alpha_z)
    else
      g1 = real(l + 1_i32, wp)
    end if
    if (c_inv2 > 0.0_wp .and. real(kap2 * kap2, wp) > alpha_z * alpha_z) then
      g2 = sqrt(real(kap2 * kap2, wp) - alpha_z * alpha_z)
    else
      g2 = real(l + 1_i32, wp)
    end if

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
    k0 = k_m - 3_i32

    allocate(r1_buf(nr), r2_buf(nr), q1_buf(nr), q2_buf(nr))
    do sol = 1_i32, 2_i32
      r0 = r_mesh(1)
      emv0 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(1)
      y = C_ZERO
      if (sol == 1_i32) then
        y(1) = C_ONE
        if (c_inv2 > 0.0_wp .and. abs(g1 - real(l + 1_i32, wp)) > 1.0e-12_wp) then
          y(2) = ((g1 + real(kap1, wp)) / (r0 * (1.0_wp + emv0 * c_inv2)))
        else
          y(2) = real(2_i32 * l + 1_i32, wp) / (r0 * (1.0_wp + emv0 * c_inv2))
        end if
      else
        y(3) = C_ONE
        if (c_inv2 > 0.0_wp .and. abs(g2 - real(l + 1_i32, wp)) > 1.0e-12_wp) then
          y(4) = ((g2 + real(kap2, wp)) / (r0 * (1.0_wp + emv0 * c_inv2)))
        else
          y(4) = -((emv0 + b_xc_ry(1) * sz22) * r0 / real(2_i32 * l + 3_i32, wp))
        end if
      end if
      r1_buf(1) = y(1) / r0
      r2_buf(1) = y(3) / r0
      q1_buf(1) = y(2) / r0
      q2_buf(1) = y(4) / r0

      do i = 1_i32, nr - 1_i32
        r0 = r_mesh(i); r1 = r_mesh(i + 1_i32)
        emv0 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(i)
        emv1 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(i + 1_i32)
        b0 = b_xc_ry(i); b1 = b_xc_ry(i + 1_i32)
        n_sub = max(2_i32, min(16_i32, int(abs(r1 - r0) / max(0.08_wp * r0, 1.0e-4_wp), i32) + 1_i32))
        do s = 0_i32, n_sub - 1_i32
          ra = r0 + (r1 - r0) * (real(s, wp) / real(n_sub, wp))
          rb = r0 + (r1 - r0) * (real(s + 1_i32, wp) / real(n_sub, wp))
          rm = 0.5_wp * (ra + rb)
          h = rb - ra
          emva = emv0 + (emv1 - emv0) * (real(s, wp) / real(n_sub, wp))
          emvb = emv0 + (emv1 - emv0) * (real(s + 1_i32, wp) / real(n_sub, wp))
          emvm = 0.5_wp * (emva + emvb)
          ba = b0 + (b1 - b0) * (real(s, wp) / real(n_sub, wp))
          bb = b0 + (b1 - b0) * (real(s + 1_i32, wp) / real(n_sub, wp))
          bm = 0.5_wp * (ba + bb)
          call dirac_mag_2ch_rhs(ra, y, emva, ba, sz11, sz12, sz22, bsz11, bsz22, &
                                 kap1, kap2, c_inv2, dy1)
          call dirac_mag_2ch_rhs(rm, y + 0.5_wp * h * dy1, emvm, bm, sz11, sz12, sz22, &
                                 bsz11, bsz22, kap1, kap2, c_inv2, dy2)
          call dirac_mag_2ch_rhs(rm, y + 0.5_wp * h * dy2, emvm, bm, sz11, sz12, sz22, &
                                 bsz11, bsz22, kap1, kap2, c_inv2, dy3)
          call dirac_mag_2ch_rhs(rb, y + h * dy3, emvb, bb, sz11, sz12, sz22, &
                                 bsz11, bsz22, kap1, kap2, c_inv2, dy4)
          y = y + (h / 6.0_wp) * (dy1 + 2.0_wp * dy2 + 2.0_wp * dy3 + dy4)
        end do
        y_scale = max(abs(y(1)), abs(y(3)), abs(y(2)) * r1, abs(y(4)) * r1)
        if (y_scale > 1.0e100_wp) then
          y = y * 1.0e-100_wp
          r1_buf(1:i) = r1_buf(1:i) * 1.0e-100_wp
          r2_buf(1:i) = r2_buf(1:i) * 1.0e-100_wp
          q1_buf(1:i) = q1_buf(1:i) * 1.0e-100_wp
          q2_buf(1:i) = q2_buf(1:i) * 1.0e-100_wp
        end if
        r1_buf(i + 1_i32) = y(1) / r1
        r2_buf(i + 1_i32) = y(3) / r1
        q1_buf(i + 1_i32) = y(2) / r1
        q2_buf(i + 1_i32) = y(4) / r1
      end do

      call interp_c7(r_mesh(k0:k0 + 6_i32), r1_buf(k0:k0 + 6_i32), 7_i32, r_mt, &
                     r_mt_mat(1, sol), dr_mt_mat(1, sol), .true.)
      call interp_c7(r_mesh(k0:k0 + 6_i32), r2_buf(k0:k0 + 6_i32), 7_i32, r_mt, &
                     r_mt_mat(2, sol), dr_mt_mat(2, sol), .true.)
      call interp_c7(r_mesh(k0:k0 + 6_i32), q1_buf(k0:k0 + 6_i32), 7_i32, r_mt, &
                     q_mt_mat(1, sol), dq_dummy, .true.)
      call interp_c7(r_mesh(k0:k0 + 6_i32), q2_buf(k0:k0 + 6_i32), 7_i32, r_mt, &
                     q_mt_mat(2, sol), dq_dummy, .true.)
      ! Continuous Dirac spinor derivative on the external (B_xc = 0, V = V_con) side
      dr_mt_mat(1, sol) = -(real(kap1 + 1_i32, wp) / r_mt) * r_mt_mat(1, sol) + &
                          (1.0_wp + ev_ext * c_inv2) * q_mt_mat(1, sol)
      dr_mt_mat(2, sol) = -(real(kap2 + 1_i32, wp) / r_mt) * r_mt_mat(2, sol) + &
                          (1.0_wp + ev_ext * c_inv2) * q_mt_mat(2, sol)
    end do

    ! Exact column-basis-invariant matching: T = (j_l R' - j_l' R) * (h_l R' - h_l' R)^-1
    do sol = 1_i32, 2_i32
      do a = 1_i32, 2_i32
        a_mat(a, sol) = sbf_l * dr_mt_mat(a, sol) - dsbf_l * r_mt_mat(a, sol)
        b_mat(a, sol) = shf_l * dr_mt_mat(a, sol) - dshf_l * r_mt_mat(a, sol)
      end do
    end do
    det_b = b_mat(1, 1) * b_mat(2, 2) - b_mat(1, 2) * b_mat(2, 1)
    if (abs(det_b) <= tiny(1.0_wp)) then
      ierr = MSSPEC_ERR_INVALID_ARG
      t2_out = C_ZERO
      return
    end if
    binv(1, 1) = b_mat(2, 2) / det_b
    binv(1, 2) = -b_mat(1, 2) / det_b
    binv(2, 1) = -b_mat(2, 1) / det_b
    binv(2, 2) = b_mat(1, 1) / det_b
    t2_out = matmul(a_mat, binv)
  end subroutine solve_dirac_mag_2ch

  subroutine solve_dirac_magnetic_site(nr, r_mesh, v_pot_ry, b_xc_ry, e_kin_ry, lmax, z_nuc, &
                                       c_inv2, sbf, dsbf, shf, dshf, t_mat_loc, ierr, &
                                       r_match, k_match, v_con)
    ! Builds the full (nch, nch) single-site magnetic Dirac T-matrix in the local m || +z frame.
    integer(i32), intent(in) :: nr, lmax, z_nuc
    real(wp), intent(in) :: r_mesh(nr), b_xc_ry(nr), e_kin_ry, c_inv2
    complex(wp), intent(in) :: v_pot_ry(nr), sbf(:), dsbf(:), shf(:), dshf(:)
    complex(wp), intent(out) :: t_mat_loc(:, :)
    integer(i32), intent(out) :: ierr
    real(wp), intent(in), optional :: r_match
    integer(i32), intent(in), optional :: k_match
    complex(wp), intent(in), optional :: v_con

    integer(i32) :: nch, l, two_mu, ch1, ch2
    complex(wp) :: tl_1, t2(2, 2)

    ierr = MSSPEC_OK
    nch = n_dirac_channels(lmax)
    if (nr < 7_i32 .or. lmax < 0_i32 .or. size(t_mat_loc, 1) < nch .or. &
        size(t_mat_loc, 2) < nch) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    t_mat_loc(1:nch, 1:nch) = C_ZERO

    do l = 0_i32, lmax
      if (l == 0_i32) then
        do two_mu = -1_i32, 1_i32, 2_i32
          call solve_dirac_mag_1ch(-1_i32, two_mu, e_kin_ry, r_mesh, v_pot_ry, b_xc_ry, &
                                   z_nuc, c_inv2, sbf(1), dsbf(1), shf(1), dshf(1), &
                                   tl_1, ierr, r_match=r_match, k_match=k_match, v_con=v_con)
          if (ierr /= MSSPEC_OK) return
          ch1 = dirac_channel_index(-1_i32, two_mu)
          t_mat_loc(ch1, ch1) = tl_1
        end do
      else
        ! Stretched states |mu| = l + 1/2 (kappa = -(l+1) only)
        do two_mu = -(2_i32 * l + 1_i32), (2_i32 * l + 1_i32), 2_i32 * (2_i32 * l + 1_i32)
          call solve_dirac_mag_1ch(-(l + 1_i32), two_mu, e_kin_ry, r_mesh, v_pot_ry, b_xc_ry, &
                                   z_nuc, c_inv2, sbf(l + 1_i32), dsbf(l + 1_i32), &
                                   shf(l + 1_i32), dshf(l + 1_i32), tl_1, ierr, &
                                   r_match=r_match, k_match=k_match, v_con=v_con)
          if (ierr /= MSSPEC_OK) return
          ch1 = dirac_channel_index(-(l + 1_i32), two_mu)
          t_mat_loc(ch1, ch1) = tl_1
        end do
        ! Coupled 2-channel states |mu| <= l - 1/2 (kappa = +l and -(l+1))
        do two_mu = -(2_i32 * l - 1_i32), (2_i32 * l - 1_i32), 2_i32
          call solve_dirac_mag_2ch(l, two_mu, e_kin_ry, r_mesh, v_pot_ry, b_xc_ry, &
                                   z_nuc, c_inv2, sbf(l + 1_i32), dsbf(l + 1_i32), &
                                   shf(l + 1_i32), dshf(l + 1_i32), t2, ierr, &
                                   r_match=r_match, k_match=k_match, v_con=v_con)
          if (ierr /= MSSPEC_OK) return
          ch1 = dirac_channel_index(l, two_mu)
          ch2 = dirac_channel_index(-(l + 1_i32), two_mu)
          t_mat_loc(ch1, ch1) = t2(1, 1)
          t_mat_loc(ch1, ch2) = t2(1, 2)
          t_mat_loc(ch2, ch1) = t2(2, 1)
          t_mat_loc(ch2, ch2) = t2(2, 2)
        end do
      end if
    end do
  end subroutine solve_dirac_magnetic_site

  subroutine rotate_dirac_tmatrix(lmax, theta_m, phi_m, t_loc, t_glob, ierr)
    ! Rotates a block-diagonal-in-l magnetic Dirac T-matrix from local m || +z to
    ! global magnetization direction (theta_m, phi_m) in radians via
    !   T_glob = U_D * T_loc * U_D^dagger,  U_D = C * (U_{1/2} x D^l) * C^T.
    integer(i32), intent(in) :: lmax
    real(wp), intent(in) :: theta_m, phi_m
    complex(wp), intent(in) :: t_loc(:, :)
    complex(wp), intent(out) :: t_glob(:, :)
    integer(i32), intent(out) :: ierr

    integer(i32) :: nch, l, n_l, dim_l, off_l, mp, m, sp, s, row_sp, col_sp
    integer(i32) :: ik, kap, tj, two_mu, ch_loc, two_ms, m_val, i_c, j_c, alloc_stat
    real(wp) :: ct2, st2, cg_v
    real(wp), allocatable :: dl(:, :), c_l(:, :)
    complex(wp) :: u_s(2, 2), em_p, ep_p
    complex(wp), allocatable :: d_orb(:, :), u_sp(:, :), u_d(:, :), tl_blk(:, :), tg_blk(:, :)

    ierr = MSSPEC_OK
    nch = n_dirac_channels(lmax)
    if (size(t_loc, 1) < nch .or. size(t_loc, 2) < nch .or. &
        size(t_glob, 1) < nch .or. size(t_glob, 2) < nch) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    t_glob(1:nch, 1:nch) = C_ZERO
    if (abs(theta_m) < 1.0e-15_wp .and. abs(phi_m) < 1.0e-15_wp) then
      t_glob(1:nch, 1:nch) = t_loc(1:nch, 1:nch)
      return
    end if

    ct2 = cos(0.5_wp * theta_m)
    st2 = sin(0.5_wp * theta_m)
    em_p = cmplx(cos(-0.5_wp * phi_m), sin(-0.5_wp * phi_m), kind=wp)
    ep_p = cmplx(cos(0.5_wp * phi_m), sin(0.5_wp * phi_m), kind=wp)
    u_s(1, 1) = em_p * ct2
    u_s(1, 2) = -em_p * st2
    u_s(2, 1) = ep_p * st2
    u_s(2, 2) = ep_p * ct2

    do l = 0_i32, lmax
      n_l = 2_i32 * l + 1_i32
      dim_l = 2_i32 * n_l
      off_l = 2_i32 * l * l
      allocate(dl(n_l, n_l), d_orb(n_l, n_l), c_l(dim_l, dim_l), &
               u_sp(dim_l, dim_l), u_d(dim_l, dim_l), &
               tl_blk(dim_l, dim_l), tg_blk(dim_l, dim_l), stat=alloc_stat)
      if (alloc_stat /= 0) then
        ierr = MSSPEC_ERR_ALLOC
        return
      end if

      call wigner_d(l, theta_m, dl, ierr)
      if (ierr /= MSSPEC_OK) return
      do mp = -l, l
        em_p = cmplx(cos(-real(mp, wp) * phi_m), sin(-real(mp, wp) * phi_m), kind=wp)
        do m = -l, l
          d_orb(mp + l + 1_i32, m + l + 1_i32) = em_p * dl(mp + l + 1_i32, m + l + 1_i32)
        end do
      end do

      do sp = 1_i32, 2_i32
        do s = 1_i32, 2_i32
          do mp = 1_i32, n_l
            row_sp = (sp - 1_i32) * n_l + mp
            do m = 1_i32, n_l
              col_sp = (s - 1_i32) * n_l + m
              u_sp(row_sp, col_sp) = u_s(sp, s) * d_orb(mp, m)
            end do
          end do
        end do
      end do

      c_l = 0.0_wp
      do ik = 1_i32, n_dirac_kappa(l)
        kap = index_to_kappa(ik)
        if (kappa_to_l(kap) /= l) cycle
        tj = kappa_to_two_j(kap)
        do two_mu = -tj, tj, 2_i32
          ch_loc = dirac_channel_index(kap, two_mu) - off_l
          do two_ms = 1_i32, -1_i32, -2_i32
            m_val = (two_mu - two_ms) / 2_i32
            if (abs(m_val) > l) cycle
            cg_v = cg_spin_angular(kap, two_mu, two_ms)
            col_sp = (m_val + l + 1_i32) + merge(0_i32, n_l, two_ms == 1_i32)
            c_l(ch_loc, col_sp) = cg_v
          end do
        end do
      end do

      u_d = matmul(cmplx(c_l, 0.0_wp, kind=wp), &
                   matmul(u_sp, transpose(cmplx(c_l, 0.0_wp, kind=wp))))
      do j_c = 1_i32, dim_l
        do i_c = 1_i32, dim_l
          tl_blk(i_c, j_c) = t_loc(off_l + i_c, off_l + j_c)
        end do
      end do
      tg_blk = matmul(u_d, matmul(tl_blk, conjg(transpose(u_d))))
      do j_c = 1_i32, dim_l
        do i_c = 1_i32, dim_l
          t_glob(off_l + i_c, off_l + j_c) = tg_blk(i_c, j_c)
        end do
      end do

      deallocate(dl, d_orb, c_l, u_sp, u_d, tl_blk, tg_blk)
    end do
  end subroutine rotate_dirac_tmatrix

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

  subroutine solve_dirac_magnetic_tmatrix_uniform(nr, r_mesh, v_pot_ry, b_xc_ry, e_kin_ry, lmax, &
                                                  z_nuc, c_inv2, theta_m, phi_m, t_mat_out, ierr)
    integer(i32), intent(in) :: nr, lmax, z_nuc
    real(wp), intent(in) :: r_mesh(nr), v_pot_ry(nr), b_xc_ry(nr), e_kin_ry, c_inv2
    real(wp), intent(in) :: theta_m, phi_m
    complex(wp), intent(out) :: t_mat_out(n_dirac_channels(lmax), n_dirac_channels(lmax))
    integer(i32), intent(out) :: ierr

    integer(i32) :: ml, nch
    complex(wp) :: k_rel, arg, v_c(nr)
    complex(wp), allocatable :: sbf(:), dsbf(:), shf(:), dshf(:), t_loc(:, :)

    nch = n_dirac_channels(lmax)
    t_mat_out = C_ZERO
    if (nr < 7_i32 .or. lmax < 0_i32 .or. e_kin_ry <= 0.0_wp .or. c_inv2 < 0.0_wp) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    ml = max(lmax + 1_i32, 3_i32)
    k_rel = cmplx(sqrt(e_kin_ry * (1.0_wp + e_kin_ry * c_inv2)), 0.0_wp, kind=wp)
    arg = k_rel * r_mesh(nr)

    allocate(sbf(ml), dsbf(ml), shf(ml), dshf(ml), t_loc(nch, nch))
    call csbf_f90(arg, k_rel, ml, sbf, dsbf, ierr)
    if (ierr /= MSSPEC_OK) return
    call cshf2_f90(arg, k_rel, ml, shf, dshf, ierr)
    if (ierr /= MSSPEC_OK) return

    v_c = cmplx(v_pot_ry, 0.0_wp, kind=wp)
    call solve_dirac_magnetic_site(nr, r_mesh, v_c, b_xc_ry, e_kin_ry, lmax, z_nuc, &
                                   c_inv2, sbf, dsbf, shf, dshf, t_loc, ierr)
    if (ierr /= MSSPEC_OK) return
    call rotate_dirac_tmatrix(lmax, theta_m, phi_m, t_loc, t_mat_out, ierr)
  end subroutine solve_dirac_magnetic_tmatrix_uniform

  subroutine solve_dirac_mag_irreg_1ch(kappa, two_mu, e_kin_ry, r_mesh, v_pot_ry, b_xc_ry, &
                                       z_nuc, c_inv2, shf_l, dshf_l, r_mt, k_m, v_con, &
                                       r_reg, chi_irr, w_d, ierr)
    integer(i32), intent(in) :: kappa, two_mu, z_nuc, k_m
    real(wp), intent(in) :: e_kin_ry, r_mesh(:), b_xc_ry(:), c_inv2, r_mt
    complex(wp), intent(in) :: v_pot_ry(:), shf_l, dshf_l, v_con
    complex(wp), intent(out) :: r_reg(:), chi_irr(:), w_d
    integer(i32), intent(out) :: ierr

    integer(i32) :: nr, i, s, n_sub, l, k0
    real(wp) :: r0, r1, ra, rb, rm, h, alpha_z, gamma_d, sz, bsz
    real(wp) :: b0, b1, ba, bm, bb, p_scale, mag
    complex(wp) :: p_cur, q_cur, emv0, emv1, emva, emvm, emvb, ev_ext, pr_mt, qr_mt, dq_tmp
    complex(wp) :: k1p, k1q, k2p, k2q, k3p, k3q, k4p, k4q
    complex(wp), allocatable :: p_buf(:), q_buf(:)

    ierr = MSSPEC_OK
    nr = size(r_mesh, kind=i32)
    l = kappa_to_l(kappa)
    sz = sigma_z_matrix_element(kappa, kappa, two_mu)
    bsz = sigma_z_matrix_element(-kappa, -kappa, two_mu)
    alpha_z = real(max(z_nuc, 0_i32), wp) * ALPHA_FS
    if (c_inv2 > 0.0_wp .and. real(kappa * kappa, wp) > alpha_z * alpha_z) then
      gamma_d = sqrt(real(kappa * kappa, wp) - alpha_z * alpha_z)
    else
      gamma_d = real(l + 1_i32, wp)
    end if

    allocate(p_buf(nr), q_buf(nr))
    r0 = r_mesh(1)
    p_cur = C_ONE
    emv0 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(1)
    if (c_inv2 > 0.0_wp .and. abs(gamma_d - real(l + 1_i32, wp)) > 1.0e-12_wp) then
      q_cur = ((gamma_d + real(kappa, wp)) / (r0 * (1.0_wp + emv0 * c_inv2))) * p_cur
    else if (kappa < 0_i32) then
      q_cur = -((emv0 + b_xc_ry(1) * sz) * r0 / real(2_i32 * l + 3_i32, wp)) * p_cur
    else
      q_cur = (real(2_i32 * l + 1_i32, wp) / (r0 * (1.0_wp + emv0 * c_inv2))) * p_cur
    end if
    p_buf(1) = p_cur; q_buf(1) = q_cur
    do i = 1_i32, nr - 1_i32
      r0 = r_mesh(i); r1 = r_mesh(i + 1_i32)
      emv0 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(i)
      emv1 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(i + 1_i32)
      b0 = b_xc_ry(i); b1 = b_xc_ry(i + 1_i32)
      n_sub = max(2_i32, min(16_i32, int(abs(r1 - r0) / max(0.08_wp * r0, 1.0e-4_wp), i32) + 1_i32))
      do s = 0_i32, n_sub - 1_i32
        ra = r0 + (r1 - r0) * (real(s, wp) / real(n_sub, wp))
        rb = r0 + (r1 - r0) * (real(s + 1_i32, wp) / real(n_sub, wp))
        rm = 0.5_wp * (ra + rb); h = rb - ra
        emva = emv0 + (emv1 - emv0) * (real(s, wp) / real(n_sub, wp))
        emvb = emv0 + (emv1 - emv0) * (real(s + 1_i32, wp) / real(n_sub, wp))
        emvm = 0.5_wp * (emva + emvb)
        ba = b0 + (b1 - b0) * (real(s, wp) / real(n_sub, wp))
        bb = b0 + (b1 - b0) * (real(s + 1_i32, wp) / real(n_sub, wp))
        bm = 0.5_wp * (ba + bb)
        call dirac_mag_1ch_rhs(ra, p_cur, q_cur, emva, ba, sz, bsz, kappa, c_inv2, k1p, k1q)
        call dirac_mag_1ch_rhs(rm, p_cur + 0.5_wp * h * k1p, q_cur + 0.5_wp * h * k1q, &
                               emvm, bm, sz, bsz, kappa, c_inv2, k2p, k2q)
        call dirac_mag_1ch_rhs(rm, p_cur + 0.5_wp * h * k2p, q_cur + 0.5_wp * h * k2q, &
                               emvm, bm, sz, bsz, kappa, c_inv2, k3p, k3q)
        call dirac_mag_1ch_rhs(rb, p_cur + h * k3p, q_cur + h * k3q, &
                               emvb, bb, sz, bsz, kappa, c_inv2, k4p, k4q)
        p_cur = p_cur + (h / 6.0_wp) * (k1p + 2.0_wp * k2p + 2.0_wp * k3p + k4p)
        q_cur = q_cur + (h / 6.0_wp) * (k1q + 2.0_wp * k2q + 2.0_wp * k3q + k4q)
      end do
      p_scale = max(abs(p_cur), abs(q_cur) * r1)
      if (p_scale > 1.0e100_wp) then
        p_cur = p_cur * 1.0e-100_wp; q_cur = q_cur * 1.0e-100_wp
        p_buf(1:i) = p_buf(1:i) * 1.0e-100_wp; q_buf(1:i) = q_buf(1:i) * 1.0e-100_wp
      end if
      p_buf(i + 1_i32) = p_cur; q_buf(i + 1_i32) = q_cur
    end do
    r_reg(1:nr) = p_buf(1:nr) / r_mesh(1:nr)

    ev_ext = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_con
    k0 = k_m - 3_i32
    call interp_c7(r_mesh(k0:k0 + 6_i32), p_buf(k0:k0 + 6_i32), 7_i32, r_mt, pr_mt, dq_tmp, .false.)
    call interp_c7(r_mesh(k0:k0 + 6_i32), q_buf(k0:k0 + 6_i32), 7_i32, r_mt, qr_mt, dq_tmp, .false.)

    chi_irr(1:nr) = C_ZERO
    p_cur = r_mt * shf_l
    q_cur = (r_mt * dshf_l + real(kappa + 1_i32, wp) * shf_l) / (1.0_wp + ev_ext * c_inv2)
    w_d = (1.0_wp + ev_ext * c_inv2) * (pr_mt * q_cur - qr_mt * p_cur)

    r0 = r_mt; r1 = r_mesh(k_m)
    if (abs(r1 - r0) > 0.0_wp) then
      h = r1 - r0; rm = 0.5_wp * (r0 + r1)
      emva = ev_ext; emvb = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(k_m)
      emvm = 0.5_wp * (emva + emvb); ba = 0.0_wp; bb = b_xc_ry(k_m); bm = 0.5_wp * (ba + bb)
      call dirac_mag_1ch_rhs(r0, p_cur, q_cur, emva, ba, sz, bsz, kappa, c_inv2, k1p, k1q)
      call dirac_mag_1ch_rhs(rm, p_cur + 0.5_wp * h * k1p, q_cur + 0.5_wp * h * k1q, &
                             emvm, bm, sz, bsz, kappa, c_inv2, k2p, k2q)
      call dirac_mag_1ch_rhs(rm, p_cur + 0.5_wp * h * k2p, q_cur + 0.5_wp * h * k2q, &
                             emvm, bm, sz, bsz, kappa, c_inv2, k3p, k3q)
      call dirac_mag_1ch_rhs(r1, p_cur + h * k3p, q_cur + h * k3q, &
                             emvb, bb, sz, bsz, kappa, c_inv2, k4p, k4q)
      p_cur = p_cur + (h / 6.0_wp) * (k1p + 2.0_wp * k2p + 2.0_wp * k3p + k4p)
      q_cur = q_cur + (h / 6.0_wp) * (k1q + 2.0_wp * k2q + 2.0_wp * k3q + k4q)
    end if
    chi_irr(k_m) = p_cur / r_mesh(k_m)
    do i = k_m, 2_i32, -1_i32
      r0 = r_mesh(i); r1 = r_mesh(i - 1_i32)
      emv0 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(i)
      emv1 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(i - 1_i32)
      b0 = b_xc_ry(i); b1 = b_xc_ry(i - 1_i32)
      n_sub = max(2_i32, min(16_i32, int(abs(r0 - r1) / max(0.08_wp * r1, 1.0e-4_wp), i32) + 1_i32))
      do s = 0_i32, n_sub - 1_i32
        ra = r0 + (r1 - r0) * (real(s, wp) / real(n_sub, wp))
        rb = r0 + (r1 - r0) * (real(s + 1_i32, wp) / real(n_sub, wp))
        rm = 0.5_wp * (ra + rb); h = rb - ra
        emva = emv0 + (emv1 - emv0) * (real(s, wp) / real(n_sub, wp))
        emvb = emv0 + (emv1 - emv0) * (real(s + 1_i32, wp) / real(n_sub, wp))
        emvm = 0.5_wp * (emva + emvb)
        ba = b0 + (b1 - b0) * (real(s, wp) / real(n_sub, wp))
        bb = b0 + (b1 - b0) * (real(s + 1_i32, wp) / real(n_sub, wp))
        bm = 0.5_wp * (ba + bb)
        call dirac_mag_1ch_rhs(ra, p_cur, q_cur, emva, ba, sz, bsz, kappa, c_inv2, k1p, k1q)
        call dirac_mag_1ch_rhs(rm, p_cur + 0.5_wp * h * k1p, q_cur + 0.5_wp * h * k1q, &
                               emvm, bm, sz, bsz, kappa, c_inv2, k2p, k2q)
        call dirac_mag_1ch_rhs(rm, p_cur + 0.5_wp * h * k2p, q_cur + 0.5_wp * h * k2q, &
                               emvm, bm, sz, bsz, kappa, c_inv2, k3p, k3q)
        call dirac_mag_1ch_rhs(rb, p_cur + h * k3p, q_cur + h * k3q, &
                               emvb, bb, sz, bsz, kappa, c_inv2, k4p, k4q)
        p_cur = p_cur + (h / 6.0_wp) * (k1p + 2.0_wp * k2p + 2.0_wp * k3p + k4p)
        q_cur = q_cur + (h / 6.0_wp) * (k1q + 2.0_wp * k2q + 2.0_wp * k3q + k4q)
        mag = max(abs(p_cur), abs(q_cur) * rb)
        if (mag > 1.0e80_wp) return
      end do
      chi_irr(i - 1_i32) = p_cur / r1
    end do
  end subroutine solve_dirac_mag_irreg_1ch

  subroutine solve_dirac_mag_irreg_2ch(l, two_mu, e_kin_ry, r_mesh, v_pot_ry, b_xc_ry, &
                                       z_nuc, c_inv2, shf_l, dshf_l, r_mt, k_m, v_con, &
                                       r_reg, chi_irr, w_inv, ierr)
    integer(i32), intent(in) :: l, two_mu, z_nuc, k_m
    real(wp), intent(in) :: e_kin_ry, r_mesh(:), b_xc_ry(:), c_inv2, r_mt
    complex(wp), intent(in) :: v_pot_ry(:), shf_l, dshf_l, v_con
    complex(wp), intent(out) :: r_reg(:, :, :), chi_irr(:, :, :), w_inv(2, 2)
    integer(i32), intent(out) :: ierr

    integer(i32) :: nr, kap1, kap2, sol, i, s, n_sub, k0, c
    real(wp) :: r0, r1, ra, rb, rm, h, alpha_z, g1, g2
    real(wp) :: sz11, sz12, sz22, bsz11, bsz22, b0, b1, ba, bm, bb, y_scale, mag
    complex(wp) :: y(4), dy1(4), dy2(4), dy3(4), dy4(4), emv0, emv1, emva, emvm, emvb
    complex(wp) :: ev_ext, pr_mt(2, 2), qr_mt(2, 2), pi_mt(2, 2), qi_mt(2, 2)
    complex(wp) :: w_mat(2, 2), det_w, dq_tmp
    complex(wp), allocatable :: p1_b(:), q1_b(:), p2_b(:), q2_b(:)

    ierr = MSSPEC_OK
    nr = size(r_mesh, kind=i32)
    kap1 = l; kap2 = -(l + 1_i32)
    sz11 = sigma_z_matrix_element(kap1, kap1, two_mu)
    sz12 = sigma_z_matrix_element(kap1, kap2, two_mu)
    sz22 = sigma_z_matrix_element(kap2, kap2, two_mu)
    bsz11 = sigma_z_matrix_element(-kap1, -kap1, two_mu)
    bsz22 = sigma_z_matrix_element(-kap2, -kap2, two_mu)
    ev_ext = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_con
    alpha_z = real(max(z_nuc, 0_i32), wp) * ALPHA_FS
    if (c_inv2 > 0.0_wp .and. real(kap1 * kap1, wp) > alpha_z * alpha_z) then
      g1 = sqrt(real(kap1 * kap1, wp) - alpha_z * alpha_z)
    else
      g1 = real(l + 1_i32, wp)
    end if
    if (c_inv2 > 0.0_wp .and. real(kap2 * kap2, wp) > alpha_z * alpha_z) then
      g2 = sqrt(real(kap2 * kap2, wp) - alpha_z * alpha_z)
    else
      g2 = real(l + 1_i32, wp)
    end if
    k0 = k_m - 3_i32
    allocate(p1_b(nr), q1_b(nr), p2_b(nr), q2_b(nr))

    ! Outward regular solutions (sol = 1, 2)
    do sol = 1_i32, 2_i32
      r0 = r_mesh(1)
      emv0 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(1)
      y = C_ZERO
      if (sol == 1_i32) then
        y(1) = C_ONE
        if (c_inv2 > 0.0_wp .and. abs(g1 - real(l + 1_i32, wp)) > 1.0e-12_wp) then
          y(2) = (g1 + real(kap1, wp)) / (r0 * (1.0_wp + emv0 * c_inv2))
        else
          y(2) = real(2_i32 * l + 1_i32, wp) / (r0 * (1.0_wp + emv0 * c_inv2))
        end if
      else
        y(3) = C_ONE
        if (c_inv2 > 0.0_wp .and. abs(g2 - real(l + 1_i32, wp)) > 1.0e-12_wp) then
          y(4) = (g2 + real(kap2, wp)) / (r0 * (1.0_wp + emv0 * c_inv2))
        else
          y(4) = -((emv0 + b_xc_ry(1) * sz22) * r0 / real(2_i32 * l + 3_i32, wp))
        end if
      end if
      p1_b(1) = y(1); q1_b(1) = y(2); p2_b(1) = y(3); q2_b(1) = y(4)
      do i = 1_i32, nr - 1_i32
        r0 = r_mesh(i); r1 = r_mesh(i + 1_i32)
        emv0 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(i)
        emv1 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(i + 1_i32)
        b0 = b_xc_ry(i); b1 = b_xc_ry(i + 1_i32)
        n_sub = max(2_i32, min(16_i32, int(abs(r1 - r0) / max(0.08_wp * r0, 1.0e-4_wp), i32) + 1_i32))
        do s = 0_i32, n_sub - 1_i32
          ra = r0 + (r1 - r0) * (real(s, wp) / real(n_sub, wp))
          rb = r0 + (r1 - r0) * (real(s + 1_i32, wp) / real(n_sub, wp))
          rm = 0.5_wp * (ra + rb); h = rb - ra
          emva = emv0 + (emv1 - emv0) * (real(s, wp) / real(n_sub, wp))
          emvb = emv0 + (emv1 - emv0) * (real(s + 1_i32, wp) / real(n_sub, wp))
          emvm = 0.5_wp * (emva + emvb)
          ba = b0 + (b1 - b0) * (real(s, wp) / real(n_sub, wp))
          bb = b0 + (b1 - b0) * (real(s + 1_i32, wp) / real(n_sub, wp))
          bm = 0.5_wp * (ba + bb)
          call dirac_mag_2ch_rhs(ra, y, emva, ba, sz11, sz12, sz22, bsz11, bsz22, &
                                 kap1, kap2, c_inv2, dy1)
          call dirac_mag_2ch_rhs(rm, y + 0.5_wp * h * dy1, emvm, bm, sz11, sz12, sz22, &
                                 bsz11, bsz22, kap1, kap2, c_inv2, dy2)
          call dirac_mag_2ch_rhs(rm, y + 0.5_wp * h * dy2, emvm, bm, sz11, sz12, sz22, &
                                 bsz11, bsz22, kap1, kap2, c_inv2, dy3)
          call dirac_mag_2ch_rhs(rb, y + h * dy3, emvb, bb, sz11, sz12, sz22, &
                                 bsz11, bsz22, kap1, kap2, c_inv2, dy4)
          y = y + (h / 6.0_wp) * (dy1 + 2.0_wp * dy2 + 2.0_wp * dy3 + dy4)
        end do
        y_scale = max(abs(y(1)), abs(y(3)), abs(y(2)) * r1, abs(y(4)) * r1)
        if (y_scale > 1.0e100_wp) then
          y = y * 1.0e-100_wp
          p1_b(1:i) = p1_b(1:i) * 1.0e-100_wp; q1_b(1:i) = q1_b(1:i) * 1.0e-100_wp
          p2_b(1:i) = p2_b(1:i) * 1.0e-100_wp; q2_b(1:i) = q2_b(1:i) * 1.0e-100_wp
        end if
        p1_b(i + 1_i32) = y(1); q1_b(i + 1_i32) = y(2)
        p2_b(i + 1_i32) = y(3); q2_b(i + 1_i32) = y(4)
      end do
      r_reg(1, sol, 1:nr) = p1_b(1:nr) / r_mesh(1:nr)
      r_reg(2, sol, 1:nr) = p2_b(1:nr) / r_mesh(1:nr)
      call interp_c7(r_mesh(k0:k0 + 6_i32), p1_b(k0:k0 + 6_i32), 7_i32, r_mt, &
                     pr_mt(1, sol), dq_tmp, .false.)
      call interp_c7(r_mesh(k0:k0 + 6_i32), p2_b(k0:k0 + 6_i32), 7_i32, r_mt, &
                     pr_mt(2, sol), dq_tmp, .false.)
      call interp_c7(r_mesh(k0:k0 + 6_i32), q1_b(k0:k0 + 6_i32), 7_i32, r_mt, &
                     qr_mt(1, sol), dq_tmp, .false.)
      call interp_c7(r_mesh(k0:k0 + 6_i32), q2_b(k0:k0 + 6_i32), 7_i32, r_mt, &
                     qr_mt(2, sol), dq_tmp, .false.)
    end do

    ! Inward irregular solutions (sol = 1, 2)
    chi_irr(:, :, 1:nr) = C_ZERO
    pi_mt = C_ZERO; qi_mt = C_ZERO
    do sol = 1_i32, 2_i32
      y = C_ZERO
      if (sol == 1_i32) then
        y(1) = r_mt * shf_l
        y(2) = (r_mt * dshf_l + real(kap1 + 1_i32, wp) * shf_l) / (1.0_wp + ev_ext * c_inv2)
      else
        y(3) = r_mt * shf_l
        y(4) = (r_mt * dshf_l + real(kap2 + 1_i32, wp) * shf_l) / (1.0_wp + ev_ext * c_inv2)
      end if
      pi_mt(1, sol) = y(1); qi_mt(1, sol) = y(2)
      pi_mt(2, sol) = y(3); qi_mt(2, sol) = y(4)

      r0 = r_mt; r1 = r_mesh(k_m)
      if (abs(r1 - r0) > 0.0_wp) then
        h = r1 - r0; rm = 0.5_wp * (r0 + r1)
        emva = ev_ext; emvb = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(k_m)
        emvm = 0.5_wp * (emva + emvb); ba = 0.0_wp; bb = b_xc_ry(k_m); bm = 0.5_wp * (ba + bb)
        call dirac_mag_2ch_rhs(r0, y, emva, ba, sz11, sz12, sz22, bsz11, bsz22, &
                               kap1, kap2, c_inv2, dy1)
        call dirac_mag_2ch_rhs(rm, y + 0.5_wp * h * dy1, emvm, bm, sz11, sz12, sz22, &
                               bsz11, bsz22, kap1, kap2, c_inv2, dy2)
        call dirac_mag_2ch_rhs(rm, y + 0.5_wp * h * dy2, emvm, bm, sz11, sz12, sz22, &
                               bsz11, bsz22, kap1, kap2, c_inv2, dy3)
        call dirac_mag_2ch_rhs(r1, y + h * dy3, emvb, bb, sz11, sz12, sz22, &
                               bsz11, bsz22, kap1, kap2, c_inv2, dy4)
        y = y + (h / 6.0_wp) * (dy1 + 2.0_wp * dy2 + 2.0_wp * dy3 + dy4)
      end if
      chi_irr(1, sol, k_m) = y(1) / r_mesh(k_m)
      chi_irr(2, sol, k_m) = y(3) / r_mesh(k_m)
      do i = k_m, 2_i32, -1_i32
        r0 = r_mesh(i); r1 = r_mesh(i - 1_i32)
        emv0 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(i)
        emv1 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(i - 1_i32)
        b0 = b_xc_ry(i); b1 = b_xc_ry(i - 1_i32)
        n_sub = max(2_i32, min(16_i32, int(abs(r0 - r1) / max(0.08_wp * r1, 1.0e-4_wp), i32) + 1_i32))
        do s = 0_i32, n_sub - 1_i32
          ra = r0 + (r1 - r0) * (real(s, wp) / real(n_sub, wp))
          rb = r0 + (r1 - r0) * (real(s + 1_i32, wp) / real(n_sub, wp))
          rm = 0.5_wp * (ra + rb); h = rb - ra
          emva = emv0 + (emv1 - emv0) * (real(s, wp) / real(n_sub, wp))
          emvb = emv0 + (emv1 - emv0) * (real(s + 1_i32, wp) / real(n_sub, wp))
          emvm = 0.5_wp * (emva + emvb)
          ba = b0 + (b1 - b0) * (real(s, wp) / real(n_sub, wp))
          bb = b0 + (b1 - b0) * (real(s + 1_i32, wp) / real(n_sub, wp))
          bm = 0.5_wp * (ba + bb)
          call dirac_mag_2ch_rhs(ra, y, emva, ba, sz11, sz12, sz22, bsz11, bsz22, &
                                 kap1, kap2, c_inv2, dy1)
          call dirac_mag_2ch_rhs(rm, y + 0.5_wp * h * dy1, emvm, bm, sz11, sz12, sz22, &
                                 bsz11, bsz22, kap1, kap2, c_inv2, dy2)
          call dirac_mag_2ch_rhs(rm, y + 0.5_wp * h * dy2, emvm, bm, sz11, sz12, sz22, &
                                 bsz11, bsz22, kap1, kap2, c_inv2, dy3)
          call dirac_mag_2ch_rhs(rb, y + h * dy3, emvb, bb, sz11, sz12, sz22, &
                                 bsz11, bsz22, kap1, kap2, c_inv2, dy4)
          y = y + (h / 6.0_wp) * (dy1 + 2.0_wp * dy2 + 2.0_wp * dy3 + dy4)
          mag = max(abs(y(1)), abs(y(3)), abs(y(2)) * rb, abs(y(4)) * rb)
          if (mag > 1.0e80_wp) exit
        end do
        if (mag > 1.0e80_wp) exit
        chi_irr(1, sol, i - 1_i32) = y(1) / r1
        chi_irr(2, sol, i - 1_i32) = y(3) / r1
      end do
    end do

    ! W(a, b) = (1 + ev_ext * c_inv2) * sum_c (P_reg(c, a) * Q_irr(c, b) - Q_reg(c, a) * P_irr(c, b))
    ! so that C = W^{-1} has row index b (irr) and column index a (reg) in G = P_irr * C * P_reg^T.
    w_mat = C_ZERO
    do sol = 1_i32, 2_i32
      do i = 1_i32, 2_i32
        do c = 1_i32, 2_i32
          w_mat(sol, i) = w_mat(sol, i) + &
                          (pr_mt(c, sol) * qi_mt(c, i) - qr_mt(c, sol) * pi_mt(c, i))
        end do
      end do
    end do
    w_mat = (1.0_wp + ev_ext * c_inv2) * w_mat
    det_w = w_mat(1, 1) * w_mat(2, 2) - w_mat(1, 2) * w_mat(2, 1)
    if (abs(det_w) <= tiny(1.0_wp)) then
      w_inv = C_ZERO
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    w_inv(1, 1) = w_mat(2, 2) / det_w
    w_inv(1, 2) = -w_mat(1, 2) / det_w
    w_inv(2, 1) = -w_mat(2, 1) / det_w
    w_inv(2, 2) = w_mat(1, 1) / det_w
  end subroutine solve_dirac_mag_irreg_2ch

  subroutine compute_dirac_mag_irreg_site(nr, kx, dh, r_mesh, w_ll, rpix, v_pot_ry, b_xc_ry, &
                                          e_kin_ry, lmax, l0i, z_nuc, c_inv2, shf, dshf, &
                                          r_match, k_match, v_con, theta_m, phi_m, &
                                          irreg_mag_out, ierr, ms_convention)
    ! Exact absorber-site single-site irregular radial Green's function dipole matrix
    ! in the global magnetization frame (matching rotate_dirac_tmatrix convention).
    ! When ms_convention=.true., rotates conjg(im_loc) with +phi_m directly into
    ! the MsSpec propagator convention (no caller conjugation or -phi_m negation).
    integer(i32), intent(in) :: nr, kx, lmax, l0i, z_nuc, k_match
    real(wp), intent(in) :: dh, r_mesh(nr), w_ll(kx), b_xc_ry(nr), e_kin_ry, c_inv2, r_match
    real(wp), intent(in) :: theta_m, phi_m
    complex(wp), intent(in) :: rpix(kx), v_pot_ry(nr), shf(:), dshf(:), v_con
    complex(wp), intent(out) :: irreg_mag_out(:, :)
    integer(i32), intent(out) :: ierr
    logical, intent(in), optional :: ms_convention

    integer(i32) :: nch, i, lf, two_mu, ch1, ch2, a, b, c, d
    complex(wp) :: w_d, w_inv(2, 2), g_outer, i_gt(2, 2)
    complex(wp), allocatable :: r1(:), c1(:), rid(:), cri(:)
    complex(wp), allocatable :: r2(:, :, :), c2(:, :, :), f_reg(:, :, :)
    complex(wp), allocatable :: im_loc(:, :)

    ierr = MSSPEC_OK
    nch = n_dirac_channels(lmax)
    if (size(irreg_mag_out, 1) < nch .or. size(irreg_mag_out, 2) < nch) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    allocate(im_loc(nch, nch), r1(nr), c1(nr), rid(kx), cri(kx), &
             r2(2, 2, nr), c2(2, 2, nr), f_reg(2, 2, kx))
    im_loc = C_ZERO

    do i = 1_i32, 2_i32
      if (l0i == 0_i32 .and. i == 1_i32) cycle
      lf = l0i + (-1_i32)**i
      if (lf < 0_i32 .or. lf > lmax) cycle

      if (lf == 0_i32) then
        do two_mu = -1_i32, 1_i32, 2_i32
          call solve_dirac_mag_irreg_1ch(-1_i32, two_mu, e_kin_ry, r_mesh, v_pot_ry, b_xc_ry, &
                                         z_nuc, c_inv2, shf(1), dshf(1), r_match, k_match, &
                                         v_con, r1, c1, w_d, ierr)
          if (ierr /= MSSPEC_OK) return
          if (abs(w_d) <= tiny(1.0_wp)) cycle
          rid = rpix * r1(1:kx) * w_ll
          call integrcm_c(rid, dh, kx, cri, 1_i32)
          rid = rpix * c1(1:kx) * cri * w_ll
          call defint0_c(rid, dh, kx, g_outer, 1_i32)
          ch1 = dirac_channel_index(-1_i32, two_mu)
          im_loc(ch1, ch1) = -(2.0_wp / (PI * w_d)) * g_outer
        end do
      else
        do two_mu = -(2_i32 * lf + 1_i32), (2_i32 * lf + 1_i32), 2_i32 * (2_i32 * lf + 1_i32)
          call solve_dirac_mag_irreg_1ch(-(lf + 1_i32), two_mu, e_kin_ry, r_mesh, v_pot_ry, &
                                         b_xc_ry, z_nuc, c_inv2, shf(lf + 1_i32), &
                                         dshf(lf + 1_i32), r_match, k_match, v_con, &
                                         r1, c1, w_d, ierr)
          if (ierr /= MSSPEC_OK) return
          if (abs(w_d) <= tiny(1.0_wp)) cycle
          rid = rpix * r1(1:kx) * w_ll
          call integrcm_c(rid, dh, kx, cri, 1_i32)
          rid = rpix * c1(1:kx) * cri * w_ll
          call defint0_c(rid, dh, kx, g_outer, 1_i32)
          ch1 = dirac_channel_index(-(lf + 1_i32), two_mu)
          im_loc(ch1, ch1) = -(2.0_wp / (PI * w_d)) * g_outer
        end do
        do two_mu = -(2_i32 * lf - 1_i32), (2_i32 * lf - 1_i32), 2_i32
          call solve_dirac_mag_irreg_2ch(lf, two_mu, e_kin_ry, r_mesh, v_pot_ry, b_xc_ry, &
                                         z_nuc, c_inv2, shf(lf + 1_i32), dshf(lf + 1_i32), &
                                         r_match, k_match, v_con, r2, c2, w_inv, ierr)
          if (ierr /= MSSPEC_OK) return
          do a = 1_i32, 2_i32
            do d = 1_i32, 2_i32
              rid = rpix * r2(d, a, 1:kx) * w_ll
              call integrcm_c(rid, dh, kx, cri, 1_i32)
              f_reg(d, a, 1:kx) = cri
            end do
          end do
          i_gt = C_ZERO
          do c = 1_i32, 2_i32
            do d = 1_i32, 2_i32
              do a = 1_i32, 2_i32
                do b = 1_i32, 2_i32
                  if (abs(w_inv(b, a)) <= tiny(1.0_wp)) cycle
                  rid = rpix * c2(c, b, 1:kx) * f_reg(d, a, 1:kx) * w_ll
                  call defint0_c(rid, dh, kx, g_outer, 1_i32)
                  i_gt(c, d) = i_gt(c, d) + w_inv(b, a) * g_outer
                end do
              end do
            end do
          end do
          ch1 = dirac_channel_index(lf, two_mu)
          ch2 = dirac_channel_index(-(lf + 1_i32), two_mu)
          im_loc(ch1, ch1) = -(2.0_wp / PI) * i_gt(1, 1)
          im_loc(ch2, ch2) = -(2.0_wp / PI) * i_gt(2, 2)
          im_loc(ch1, ch2) = -(1.0_wp / PI) * (i_gt(1, 2) + i_gt(2, 1))
          im_loc(ch2, ch1) = im_loc(ch1, ch2)
        end do
      end if
    end do

    if (present(ms_convention) .and. ms_convention) then
      im_loc = conjg(im_loc)
    end if
    call rotate_dirac_tmatrix(lmax, theta_m, phi_m, im_loc, irreg_mag_out, ierr)
  end subroutine compute_dirac_mag_irreg_site

end module phagen_scatter_dirac