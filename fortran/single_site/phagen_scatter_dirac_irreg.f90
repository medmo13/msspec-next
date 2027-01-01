module phagen_scatter_dirac_irreg
  ! Magnetic irregular single-site radial Dirac Green's functions (HL_COMPLEX XMCD).
  use spec_kinds, only: wp, i32
  use spec_constants, only: ALPHA_FS, PI, C_ZERO, C_ONE
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC
  use spec_spin_angular, only: n_dirac_channels, dirac_channel_index, &
                               n_dirac_kappa, index_to_kappa, kappa_to_l, kappa_to_two_j
  use phagen_scatter_f90, only: csbf_f90, cshf2_f90, interp_c7, defint0_c, integrcm_c
  use phagen_scatter_dirac_nm, only: C_RY_INV2, sigma_z_matrix_element, &
                                     dirac_mag_1ch_rhs, dirac_mag_2ch_rhs
  use phagen_scatter_dirac_mag, only: solve_dirac_mag_1ch, solve_dirac_mag_2ch, &
                                      rotate_dirac_tmatrix
  implicit none
  private

  public :: compute_dirac_mag_irreg_site

contains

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

end module phagen_scatter_dirac_irreg
