module phagen_scatter_dirac
  ! Coupled 2x2 radial Dirac scattering solver in Rydberg atomic units
  ! (hbar = 1, 2m = 1, c_ry = 2 / alpha_fs = 274.0720).
  !
  ! Solves the exact radial Dirac equations for relativistic quantum number kappa != 0:
  !   dP/dr = -(kappa / r) * P + (1 + (E - V(r)) * c_inv2) * Q
  !   dQ/dr = +(kappa / r) * Q - (E - V(r)) * P
  ! where P = r * g_kappa (large component) and Q = c_ry * r * f_kappa (scaled small component).
  ! Setting c_inv2 = 0.0 recovers the exact non-relativistic Schrodinger equation
  !   P'' + [E - V(r) - l(l+1)/r^2] P = 0  for BOTH kappa = +l and kappa = -(l+1).
  !
  ! Outside R_MT (constant potential V_con), the relativistic wavenumber is
  !   k_rel = sqrt((E - V_con) * (1 + (E - V_con) * c_inv2)).
  ! Matching R = P/r to j_l(k_rel r) and h_l^(1)(k_rel r) at R_MT yields exact t_kappa
  ! matching MsSpec's sign convention (same as pgenll1m_f90).
  use spec_kinds, only: wp, i32
  use spec_constants, only: ALPHA_FS
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG
  use spec_spin_angular, only: kappa_to_l
  use phagen_scatter_f90, only: csbf_f90, cshf2_f90, interp_c7
  implicit none
  private

  real(wp), parameter, public :: C_RY = 2.0_wp / ALPHA_FS
  real(wp), parameter, public :: C_RY_INV2 = 1.0_wp / (C_RY * C_RY)

  public :: solve_dirac_radial_kappa
  public :: solve_dirac_phase_shifts_uniform

contains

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
    ! Single 4th-order Runge-Kutta step across [r0, r1] with linear/midpoint potential values.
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

  subroutine solve_dirac_radial_kappa(kappa, e_kin_ry, r_mesh, v_pot_ry, z_nuc, c_inv2, &
                                      k_rel, sbf_l, dsbf_l, shf_l, dshf_l, &
                                      p_out, q_out, ramf_out, tl_out, ierr, r_match, k_match)
    ! Integrates coupled radial Dirac equations on an arbitrary strictly increasing mesh
    ! r_mesh(1:nr) (uniform or linear-log) using adaptive sub-stepping near the origin.
    ! Matches at r_match (default r_mesh(nr)) to spherical j_l, h_l^(1) with argument k_rel*r.
    integer(i32), intent(in) :: kappa, z_nuc
    real(wp), intent(in) :: e_kin_ry, r_mesh(:), c_inv2
    complex(wp), intent(in) :: v_pot_ry(:), k_rel, sbf_l, dsbf_l, shf_l, dshf_l
    complex(wp), intent(out) :: p_out(:), q_out(:), ramf_out, tl_out
    integer(i32), intent(out) :: ierr
    real(wp), intent(in), optional :: r_match
    integer(i32), intent(in), optional :: k_match

    integer(i32) :: nr, i, n_sub, s, l, k0, k_m
    real(wp) :: r0, r1, ra, rb, r_mt, gamma_d, alpha_z, p_scale
    complex(wp) :: p_cur, q_cur, emv0, emv1, emva, emvm, emvb, ps, dps, x_ld, ramff
    complex(wp), allocatable :: r_wave(:)

    ierr = MSSPEC_OK
    nr = size(r_mesh, kind=i32)
    if (kappa == 0_i32 .or. nr < 7_i32 .or. size(v_pot_ry) /= nr .or. &
        size(p_out) /= nr .or. size(q_out) /= nr) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (r_mesh(1) <= 0.0_wp) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    l = kappa_to_l(kappa)
    alpha_z = real(max(z_nuc, 0_i32), wp) * ALPHA_FS
    ! Exact point-nucleus Dirac indicial exponent gamma = sqrt(kappa^2 - (Z*alpha)^2)
    if (c_inv2 > 0.0_wp .and. real(kappa * kappa, wp) > alpha_z * alpha_z) then
      gamma_d = sqrt(real(kappa * kappa, wp) - alpha_z * alpha_z)
    else
      gamma_d = real(l + 1_i32, wp)
    end if

    ! Start solution P(r) ~ r^gamma, Q(r) ~ [(gamma + kappa) / (1 + (E-V)*c_inv2)] * r^(gamma-1)
    r0 = r_mesh(1)
    p_cur = (1.0_wp, 0.0_wp)
    emv0 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(1)
    if (c_inv2 > 0.0_wp .and. abs(gamma_d - real(l + 1_i32, wp)) > 1.0e-12_wp) then
      q_cur = ((gamma_d + real(kappa, wp)) / (r0 * (1.0_wp + emv0 * c_inv2))) * p_cur
    else if (kappa < 0_i32) then
      ! For kappa = -(l+1): gamma = l+1 => (gamma + kappa) = 0; leading term from Q' = (kappa/r)Q - (E-V)P
      q_cur = -(emv0 * r0 / real(2_i32 * l + 3_i32, wp)) * p_cur
    else
      ! For kappa = +l: gamma = l+1 => (gamma + kappa) = 2l+1
      q_cur = (real(2_i32 * l + 1_i32, wp) / (r0 * (1.0_wp + emv0 * c_inv2))) * p_cur
    end if
    p_out(1) = p_cur
    q_out(1) = q_cur

    do i = 1_i32, nr - 1_i32
      r0 = r_mesh(i)
      r1 = r_mesh(i + 1_i32)
      emv0 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(i)
      emv1 = cmplx(e_kin_ry, 0.0_wp, kind=wp) - v_pot_ry(i + 1_i32)

      ! Sub-step where relative radial step is large (keeps RK4 at full machine accuracy)
      n_sub = max(2_i32, min(16_i32, int(abs(r1 - r0) / max(0.08_wp * r0, 1.0e-4_wp), i32) + 1_i32))
      do s = 0_i32, n_sub - 1_i32
        ra = r0 + (r1 - r0) * (real(s, wp) / real(n_sub, wp))
        rb = r0 + (r1 - r0) * (real(s + 1_i32, wp) / real(n_sub, wp))
        emva = emv0 + (emv1 - emv0) * (real(s, wp) / real(n_sub, wp))
        emvb = emv0 + (emv1 - emv0) * (real(s + 1_i32, wp) / real(n_sub, wp))
        emvm = 0.5_wp * (emva + emvb)
        call dirac_rk4_step(ra, rb, p_cur, q_cur, emva, emvm, emvb, kappa, c_inv2)
      end do

      ! Prevent overflow for high l or deep Coulomb wells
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

    ! Radial wavefunction R(r) = P(r) / r for matching via 7-point Lagrange interpolation
    allocate(r_wave(nr))
    do i = 1_i32, nr
      r_wave(i) = p_out(i) / r_mesh(i)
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
    k0 = k_m - 3_i32
    call interp_c7(r_mesh(k0:k0 + 6_i32), r_wave(k0:k0 + 6_i32), 7_i32, r_mt, ps, dps, .true.)

    if (abs(ps) <= tiny(1.0_wp)) then
      x_ld = (1.0e30_wp, 0.0_wp)
    else
      x_ld = dps / ps
    end if
    ramff = sbf_l * x_ld - dsbf_l
    tl_out = ramff / (shf_l * x_ld - dshf_l)
    ramf_out = ramff * ps * r_mt * r_mt * k_rel
  end subroutine solve_dirac_radial_kappa

  subroutine solve_dirac_phase_shifts_uniform(nr, r_mesh, v_pot_ry, e_kin_ry, lmax, z_nuc, &
                                              c_inv2, delta_out, tl_out, ierr)
    ! Standalone uniform/general-mesh Dirac phase-shift solver exposed to Python/C API.
    ! kappa ordering matches spec_spin_angular:
    !   1: -1 (s1/2), 2: +1 (p1/2), 3: -2 (p3/2), 4: +2 (d3/2), 5: -3 (d5/2), ...
    integer(i32), intent(in) :: nr, lmax, z_nuc
    real(wp), intent(in) :: r_mesh(nr), v_pot_ry(nr), e_kin_ry, c_inv2
    real(wp), intent(out) :: delta_out(2_i32 * lmax + 1_i32)
    complex(wp), intent(out) :: tl_out(2_i32 * lmax + 1_i32)
    integer(i32), intent(out) :: ierr

    integer(i32) :: nk, ik, kappa, l, ml
    complex(wp) :: k_rel, arg, ramf_tmp, tl_tmp, v_c(nr)
    complex(wp), allocatable :: sbf(:), dsbf(:), shf(:), dshf(:), p_buf(:), q_buf(:)

    delta_out = 0.0_wp
    tl_out = (0.0_wp, 0.0_wp)
    if (nr < 7_i32 .or. lmax < 0_i32 .or. e_kin_ry <= 0.0_wp .or. c_inv2 < 0.0_wp) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    nk = 2_i32 * lmax + 1_i32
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
      if (ik == 1_i32) then
        kappa = -1_i32
      else if (mod(ik, 2_i32) == 0_i32) then
        kappa = ik / 2_i32
      else
        kappa = -(ik + 1_i32) / 2_i32
      end if
      l = kappa_to_l(kappa)
      call solve_dirac_radial_kappa(kappa, e_kin_ry, r_mesh, v_c, z_nuc, c_inv2, &
                                    k_rel, sbf(l + 1_i32), dsbf(l + 1_i32), &
                                    shf(l + 1_i32), dshf(l + 1_i32), &
                                    p_buf, q_buf, ramf_tmp, tl_tmp, ierr)
      if (ierr /= MSSPEC_OK) return
      ! Convert MsSpec stmat to physical t_l = exp(i*delta)*sin(delta)/k convention
      tl_out(ik) = tl_tmp
      delta_out(ik) = atan2(real(tl_tmp, wp), max(tiny(1.0_wp), 1.0_wp - aimag(tl_tmp)))
    end do
    ierr = MSSPEC_OK
  end subroutine solve_dirac_phase_shifts_uniform

end module phagen_scatter_dirac
