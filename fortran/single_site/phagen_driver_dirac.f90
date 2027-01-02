module phagen_driver_dirac
  ! Stage 2 relativistic Dirac single-site evaluator and magnetic drivers.
  use spec_kinds, only: wp, i32
  use spec_constants, only: PI_PH => PI, BOHR_K => PHAGEN_BOHR_K, FSC => PHAGEN_ALPHA_FS, &
                            FSCS4 => PHAGEN_FSCS4
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC
  use phagen_muffin_tin, only: ANTOAU_PHAGEN, dinterp_real
  use phagen_xc, only: compute_vxc_and_vrel, compute_lsda_bxc_radial
  use phagen_scatter_f90, only: csbf_f90, cshf2_f90, defint0_c, integrcm_c
  use phagen_scatter_dirac, only: C_RY_INV2, solve_dirac_radial_kappa, &
                                  solve_dirac_irreg_kappa, &
                                  solve_dirac_magnetic_site, compute_dirac_mag_irreg_site, &
                                  rotate_dirac_tmatrix
  use spec_spin_angular, only: n_dirac_kappa, n_dirac_channels, index_to_kappa, kappa_to_l
  use phagen_driver_scalar, only: mt_context_t, phagen_build_mt_context
  implicit none
  private

  public :: phagen_eval_dirac_from_ctx
  public :: phagen_eval_dirac_rad_rel_from_ctx
  public :: phagen_compute_dirac
  public :: phagen_compute_dirac_magnetic

contains

  pure subroutine phagen_nearest_1d(r_arr, n, r_val, i1, i2, i3)
    integer(i32), intent(in) :: n
    real(wp), intent(in) :: r_arr(n), r_val
    integer(i32), intent(out) :: i1, i2, i3
    integer(i32) :: k, idx
    idx = 2_i32
    do k = 1_i32, n
      if (r_arr(k) >= r_val) then
        idx = k
        exit
      end if
      idx = k
    end do
    i1 = max(1_i32, min(n - 2_i32, idx - 1_i32))
    i2 = i1 + 1_i32
    i3 = i1 + 2_i32
  end subroutine phagen_nearest_1d

  subroutine phagen_eval_dirac_from_ctx(ctx, lmaxt, lmax_mode, use_nr_limit, e_kin_ry, gamma_ry, &
                                        lmax_type_out, k_wave_out, tl_kappa_out, &
                                        rad_minus_out, rad_plus_out, vcon_out, eftr_out, ierr, &
                                        irreg_out, is_magnetic, b_xc_type_ry, b_xc_mode, &
                                        theta_m_rad, phi_m_rad, t_mat_mag_out, irreg_mag_out)
    ! Evaluates non-magnetic or magnetic Dirac scattering from a cached mt_context_t.
    ! Supports native below-vacuum (e_kin_ry <= 0) energies whenever |E - v_con| > 1e-12.
    ! Magnetic matrices are rotated directly with +phi_m_rad into MsSpec convention
    ! (conjg(t_loc) rotated by +phi_m_rad), eliminating caller conjugation/negation.
    type(mt_context_t), intent(in) :: ctx
    integer(i32), intent(in) :: lmaxt, lmax_mode, use_nr_limit
    real(wp), intent(in) :: e_kin_ry, gamma_ry
    integer(i32), intent(out) :: lmax_type_out(ctx%n_types)
    complex(wp), intent(out) :: k_wave_out, tl_kappa_out(2_i32 * lmaxt + 1_i32, ctx%n_types)
    complex(wp), intent(out) :: rad_minus_out, rad_plus_out, vcon_out
    real(wp), intent(out) :: eftr_out
    integer(i32), intent(out) :: ierr
    complex(wp), intent(out), optional :: irreg_out(2)
    logical, intent(in), optional :: is_magnetic
    real(wp), intent(in), optional :: b_xc_type_ry(:), theta_m_rad(:), phi_m_rad(:)
    integer(i32), intent(in), optional :: b_xc_mode
    complex(wp), intent(out), optional :: t_mat_mag_out(:, :, :), irreg_mag_out(:, :)

    logical :: do_mag
    integer(i32) :: bxc_mode_use, n_types, na, l, ml, kmx_n, kx, i, np, alloc_stat
    integer(i32) :: lmax_na, lmax_abs_calc, nk_na, ik, kappa, nk_tot, nch_na, nch_max
    integer(i32) :: kmax_n, j_ll, i1, i2, i3, k_mt, kmx_abs, lmax_abs_mag
    real(wp) :: dh, c_inv2, b_val, db_dummy, e_lmax
    complex(wp) :: ev, k_rel, arg, ramf_tmp, tl_tmp, dmxx(2), w_tmp, g_outer
    real(wp), allocatable :: b_prof(:), b_hs(:), b_prof_abs(:)
    complex(wp), allocatable :: vx_ll(:, :), vxr_ll(:, :), bx_ll(:, :)
    complex(wp), allocatable :: sbf(:), dsbf(:), shf(:), dshf(:)
    complex(wp), allocatable :: sbf_abs(:), dsbf_abs(:), shf_abs(:), dshf_abs(:)
    complex(wp), allocatable :: p_tmp(:), q_tmp(:), r_abs(:, :), ramf_abs(:), rid(:), cri(:)
    complex(wp), allocatable :: chi_abs(:, :), w_abs(:), t_loc(:, :), t_glob(:, :)

    n_types = ctx%n_types
    nk_tot = n_dirac_kappa(lmaxt)
    nch_max = n_dirac_channels(lmaxt)
    do_mag = .false.
    if (present(is_magnetic)) do_mag = is_magnetic
    bxc_mode_use = 0_i32
    if (present(b_xc_mode)) bxc_mode_use = b_xc_mode

    lmax_type_out = 0_i32
    k_wave_out = (0.0_wp, 0.0_wp)
    tl_kappa_out = (0.0_wp, 0.0_wp)
    rad_minus_out = (0.0_wp, 0.0_wp)
    rad_plus_out = (0.0_wp, 0.0_wp)
    vcon_out = (0.0_wp, 0.0_wp)
    eftr_out = ctx%mt%eftr
    if (present(irreg_out)) irreg_out = (0.0_wp, 0.0_wp)
    if (do_mag .and. present(t_mat_mag_out)) t_mat_mag_out = (0.0_wp, 0.0_wp)
    if (do_mag .and. present(irreg_mag_out)) irreg_mag_out = (0.0_wp, 0.0_wp)

    if (n_types <= 0_i32 .or. lmaxt < 0_i32 .or. &
        lmax_mode < 0_i32 .or. lmax_mode > 2_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (do_mag .and. (.not. present(b_xc_type_ry) .or. .not. present(theta_m_rad) .or. &
                      .not. present(phi_m_rad) .or. .not. present(t_mat_mag_out) .or. &
                      (bxc_mode_use /= 0_i32 .and. bxc_mode_use /= 1_i32))) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    c_inv2 = merge(0.0_wp, C_RY_INV2, use_nr_limit /= 0_i32)

    allocate(vx_ll(ctx%mt%rdx_max, n_types), vxr_ll(ctx%mt%rdx_max, n_types), &
             bx_ll(ctx%mt%rdx_max, n_types), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    ! compute_vxc_and_vrel accepts e_xc_ry > 0 for Hedin-Lundqvist; clamp XC energy at small positive
    call compute_vxc_and_vrel(ctx%mt, max(e_kin_ry, 1.0e-3_wp), gamma_ry, &
                              ctx%irho, ctx%nedhlp, ctx%imvhl, &
                              vcon_out, vx_ll, vxr_ll, bx_ll, ierr)
    if (ierr /= MSSPEC_OK) return

    ev = cmplx(e_kin_ry, 0.0_wp, kind=wp) - vcon_out
    if (abs(ev) <= 1.0e-12_wp) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    k_rel = sqrt(ev * (1.0_wp + ev * c_inv2))
    k_wave_out = k_rel / BOHR_K
    e_lmax = max(e_kin_ry, 1.0e-3_wp)

    ml = max(lmaxt + 1_i32, 3_i32)
    allocate(sbf(ml), dsbf(ml), shf(ml), dshf(ml), &
             p_tmp(ctx%mt%rdx_max), q_tmp(ctx%mt%rdx_max), &
             r_abs(ctx%mt%rdx_max, 0:lmaxt), ramf_abs(0:lmaxt), &
             chi_abs(ctx%mt%rdx_max, 0:lmaxt), w_abs(0:lmaxt), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    if (do_mag) then
      allocate(b_prof(ctx%mt%rdx_max), t_loc(nch_max, nch_max), t_glob(nch_max, nch_max), &
               stat=alloc_stat)
      if (alloc_stat /= 0) then
        ierr = MSSPEC_ERR_ALLOC
        return
      end if
    end if
    r_abs = (0.0_wp, 0.0_wp)
    ramf_abs = (0.0_wp, 0.0_wp)
    chi_abs = (0.0_wp, 0.0_wp)
    w_abs = (0.0_wp, 0.0_wp)

    do na = 1_i32, n_types
      if (lmax_mode == 0_i32) then
        lmax_na = lmaxt
      else
        lmax_na = min(lmaxt, max(1_i32, int(sqrt(e_lmax) * ctx%mt%rs_type(na), i32) + 1_i32))
      end if
      lmax_type_out(na) = lmax_na
      nch_na = n_dirac_channels(lmax_na)
      lmax_abs_calc = lmax_na
      if (na == 1_i32) lmax_abs_calc = min(lmaxt, max(lmax_na, ctx%l0i + 2_i32))
      nk_na = min(nk_tot, n_dirac_kappa(lmax_abs_calc))

      kmx_n = ctx%mt%kmx(na)
      arg = k_rel * ctx%mt%rs_type(na)
      call csbf_f90(arg, k_rel, ml, sbf, dsbf, ierr)
      if (ierr /= MSSPEC_OK) return
      call cshf2_f90(arg, k_rel, ml, shf, dshf, ierr)
      if (ierr /= MSSPEC_OK) return

      do ik = 1_i32, nk_na
        kappa = index_to_kappa(ik)
        l = kappa_to_l(kappa)
        call solve_dirac_radial_kappa(kappa, e_kin_ry, ctx%mt%rx_ll(1:kmx_n, na), &
                                      vx_ll(1:kmx_n, na), ctx%mt%nz_type(na), c_inv2, &
                                      k_rel, sbf(l + 1_i32), dsbf(l + 1_i32), &
                                      shf(l + 1_i32), dshf(l + 1_i32), &
                                      p_tmp(1:kmx_n), q_tmp(1:kmx_n), ramf_tmp, tl_tmp, ierr, &
                                      r_match=ctx%mt%rs_type(na), k_match=ctx%mt%kplx(na), &
                                      v_con=vcon_out)
        if (ierr /= MSSPEC_OK) return
        if (l <= lmax_na) tl_kappa_out(ik, na) = tl_tmp
        if (na == 1_i32 .and. kappa < 0_i32) then
          r_abs(1:kmx_n, l) = p_tmp(1:kmx_n) / ctx%mt%rx_ll(1:kmx_n, na)
          ramf_abs(l) = ramf_tmp
          if (.not. do_mag .and. present(irreg_out) .and. &
              (l == ctx%l0i - 1_i32 .or. l == ctx%l0i + 1_i32)) then
            call solve_dirac_irreg_kappa(kappa, e_kin_ry, ctx%mt%rx_ll(1:kmx_n, na), &
                                         vx_ll(1:kmx_n, na), c_inv2, &
                                         shf(l + 1_i32), dshf(l + 1_i32), &
                                         ctx%mt%rs_type(na), ctx%mt%kplx(na), vcon_out, &
                                         p_tmp(1:kmx_n), q_tmp(1:kmx_n), &
                                         chi_abs(1:kmx_n, l), w_tmp, ierr)
            if (ierr /= MSSPEC_OK) return
            w_abs(l) = (1.0_wp + ev * c_inv2) * w_tmp
          end if
        end if
      end do

      if (do_mag) then
        if (bxc_mode_use == 1_i32) then
          kmax_n = ctx%mt%kmax(na)
          allocate(b_hs(kmax_n))
          call compute_lsda_bxc_radial(kmax_n, ctx%mt%r_hs(1:kmax_n, na), &
                                       ctx%mt%rho_tot(1:kmax_n, na), &
                                       ctx%mt%rs_type(na), b_xc_type_ry(na), b_hs)
          k_mt = 0_i32
          do j_ll = 1_i32, kmax_n
            if (ctx%mt%r_hs(j_ll, na) <= ctx%mt%rs_type(na)) k_mt = j_ll
          end do
          b_prof(1:kmx_n) = 0.0_wp
          if (k_mt >= 3_i32) then
            do j_ll = 1_i32, kmx_n
              if (ctx%mt%rx_ll(j_ll, na) <= ctx%mt%rs_type(na)) then
                call phagen_nearest_1d(ctx%mt%r_hs(1:k_mt, na), k_mt, &
                                       ctx%mt%rx_ll(j_ll, na), i1, i2, i3)
                call dinterp_real(ctx%mt%r_hs([i1, i2, i3], na), b_hs([i1, i2, i3]), 3_i32, &
                                  ctx%mt%rx_ll(j_ll, na), b_val, db_dummy, .false.)
                b_prof(j_ll) = b_val
              end if
            end do
          end if
          deallocate(b_hs)
        else
          b_prof(1:kmx_n) = b_xc_type_ry(na)
        end if
        call solve_dirac_magnetic_site(kmx_n, ctx%mt%rx_ll(1:kmx_n, na), vx_ll(1:kmx_n, na), &
                                       b_prof(1:kmx_n), e_kin_ry, lmax_na, ctx%mt%nz_type(na), &
                                       c_inv2, sbf, dsbf, shf, dshf, t_loc, ierr, &
                                       r_match=ctx%mt%rs_type(na), k_match=ctx%mt%kplx(na), &
                                       v_con=vcon_out)
        if (ierr /= MSSPEC_OK) return
        ! Rotate conjg(t_loc) with +phi_m_rad directly into MsSpec propagator convention
        t_loc(1:nch_na, 1:nch_na) = conjg(t_loc(1:nch_na, 1:nch_na))
        call rotate_dirac_tmatrix(lmax_na, theta_m_rad(na), phi_m_rad(na), t_loc, t_glob, ierr)
        if (ierr /= MSSPEC_OK) return
        t_mat_mag_out(1:nch_na, 1:nch_na, na) = t_glob(1:nch_na, 1:nch_na)
        if (na == 1_i32 .and. present(irreg_mag_out)) then
          kmx_abs = kmx_n
          lmax_abs_mag = lmax_na
          allocate(b_prof_abs(kmx_abs), sbf_abs(ml), dsbf_abs(ml), shf_abs(ml), dshf_abs(ml))
          b_prof_abs = b_prof(1:kmx_abs)
          sbf_abs = sbf; dsbf_abs = dsbf; shf_abs = shf; dshf_abs = dshf
        end if
      end if
    end do

    kx = ctx%kx_abs
    dh = ctx%mt%hx_ll(1)
    allocate(rid(kx), cri(kx), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if

    dmxx = (0.0_wp, 0.0_wp)
    do i = 1_i32, 2_i32
      if (ctx%l0i == 0_i32 .and. i == 1_i32) cycle
      np = ctx%l0i + (-1_i32)**i
      if (np < 0_i32 .or. np > lmaxt) cycle
      if (abs(ramf_abs(np)) <= tiny(1.0_wp)) cycle
      do na = 1_i32, kx
        rid(na) = ctx%rpix(na) * r_abs(na, np) * ctx%w_ll(na)
      end do
      call integrcm_c(rid, dh, kx, cri, 1_i32)
      dmxx(i) = (cri(kx) / ramf_abs(np)) * sqrt(k_rel / PI_PH)
    end do
    if (ctx%l0i > 0_i32) rad_minus_out = dmxx(1)
    rad_plus_out = dmxx(2)

    if (.not. do_mag .and. present(irreg_out)) then
      do i = 1_i32, 2_i32
        if (ctx%l0i == 0_i32 .and. i == 1_i32) cycle
        np = ctx%l0i + (-1_i32)**i
        if (np < 0_i32 .or. np > lmaxt) cycle
        if (abs(w_abs(np)) <= tiny(1.0_wp)) cycle
        do na = 1_i32, kx
          rid(na) = ctx%rpix(na) * r_abs(na, np) * ctx%w_ll(na)
        end do
        call integrcm_c(rid, dh, kx, cri, 1_i32)
        do na = 1_i32, kx
          rid(na) = ctx%rpix(na) * chi_abs(na, np) * cri(na) * ctx%w_ll(na)
        end do
        call defint0_c(rid, dh, kx, g_outer, 1_i32)
        irreg_out(i) = -(2.0_wp / (PI_PH * w_abs(np))) * g_outer
      end do
    end if

    if (do_mag .and. present(irreg_mag_out)) then
      call compute_dirac_mag_irreg_site(kmx_abs, kx, dh, ctx%mt%rx_ll(1:kmx_abs, 1), &
                                        ctx%w_ll(1:kx), ctx%rpix(1:kx), &
                                        vx_ll(1:kmx_abs, 1), b_prof_abs, &
                                        e_kin_ry, lmax_abs_mag, ctx%l0i, ctx%mt%nz_type(1), &
                                        c_inv2, shf_abs, dshf_abs, ctx%mt%rs_type(1), &
                                        ctx%mt%kplx(1), vcon_out, &
                                        theta_m_rad(1), phi_m_rad(1), &
                                        irreg_mag_out, ierr, ms_convention=.true.)
      if (ierr /= MSSPEC_OK) return
    end if
    ierr = MSSPEC_OK
  end subroutine phagen_eval_dirac_from_ctx

  subroutine phagen_eval_dirac_rad_rel_from_ctx(ctx, lmaxt, lmax_mode, use_nr_limit, &
                                                e_kin_ry, gamma_ry, rad_rel_out, ierr)
    ! Computes full 4-component relativistic Dirac dipole radial integrals:
    !   R(kappa_f) = sqrt(k_rel / PI) / ramf(kappa_f)
    !                * int_0^{R_MT} [P_c(r) P_{kappa_f}(r) + sqrt(c_inv2) Q_c(r) Q_{kappa_f}(r)] r dr
    ! Slot order in rad_rel_out(4):
    !   1: l = li - 1, kappa_f = -(l + 1)   (j_f = l + 1/2)
    !   2: l = li - 1, kappa_f = +l         (j_f = l - 1/2)
    !   3: l = li + 1, kappa_f = -(l + 1)   (j_f = l + 1/2)
    !   4: l = li + 1, kappa_f = +l         (j_f = l - 1/2)
    type(mt_context_t), intent(in) :: ctx
    integer(i32), intent(in) :: lmaxt, lmax_mode, use_nr_limit
    real(wp), intent(in) :: e_kin_ry, gamma_ry
    complex(wp), intent(out) :: rad_rel_out(4)
    integer(i32), intent(out) :: ierr

    integer(i32) :: n_types, kmx_n, kx, ml, l_idx, lf, s_idx, kap_f, j, alloc_stat
    real(wp) :: dh, c_inv2, q_scale
    complex(wp) :: vcon_out, ev, k_rel, arg, ramf_tmp, tl_tmp
    complex(wp), allocatable :: vx_ll(:, :), vxr_ll(:, :), bx_ll(:, :)
    complex(wp), allocatable :: sbf(:), dsbf(:), shf(:), dshf(:)
    complex(wp), allocatable :: p_tmp(:), q_tmp(:), rid(:), cri(:)

    rad_rel_out = (0.0_wp, 0.0_wp)
    n_types = ctx%n_types
    if (n_types <= 0_i32 .or. lmaxt < 0_i32 .or. lmax_mode < 0_i32 .or. lmax_mode > 2_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    c_inv2 = merge(0.0_wp, C_RY_INV2, use_nr_limit /= 0_i32)
    q_scale = sqrt(c_inv2)

    allocate(vx_ll(ctx%mt%rdx_max, n_types), vxr_ll(ctx%mt%rdx_max, n_types), &
             bx_ll(ctx%mt%rdx_max, n_types), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    call compute_vxc_and_vrel(ctx%mt, max(e_kin_ry, 1.0e-3_wp), gamma_ry, &
                              ctx%irho, ctx%nedhlp, ctx%imvhl, &
                              vcon_out, vx_ll, vxr_ll, bx_ll, ierr)
    if (ierr /= MSSPEC_OK) return

    ev = cmplx(e_kin_ry, 0.0_wp, kind=wp) - vcon_out
    if (abs(ev) <= 1.0e-12_wp) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    k_rel = sqrt(ev * (1.0_wp + ev * c_inv2))

    ml = max(lmaxt + 1_i32, ctx%l0i + 3_i32, 3_i32)
    kmx_n = ctx%mt%kmx(1)
    kx = ctx%kx_abs
    dh = ctx%mt%hx_ll(1)
    allocate(sbf(ml), dsbf(ml), shf(ml), dshf(ml), p_tmp(kmx_n), q_tmp(kmx_n), &
             rid(kx), cri(kx), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    arg = k_rel * ctx%mt%rs_type(1)
    call csbf_f90(arg, k_rel, ml, sbf, dsbf, ierr)
    if (ierr /= MSSPEC_OK) return
    call cshf2_f90(arg, k_rel, ml, shf, dshf, ierr)
    if (ierr /= MSSPEC_OK) return

    do l_idx = 1_i32, 2_i32
      lf = ctx%l0i + (-1_i32)**l_idx
      if (lf < 0_i32 .or. lf > lmaxt) cycle
      do s_idx = 1_i32, 2_i32
        if (s_idx == 1_i32) then
          kap_f = -(lf + 1_i32)
        else
          if (lf == 0_i32) cycle
          kap_f = lf
        end if
        call solve_dirac_radial_kappa(kap_f, e_kin_ry, ctx%mt%rx_ll(1:kmx_n, 1), &
                                      vx_ll(1:kmx_n, 1), ctx%mt%nz_type(1), c_inv2, &
                                      k_rel, sbf(lf + 1_i32), dsbf(lf + 1_i32), &
                                      shf(lf + 1_i32), dshf(lf + 1_i32), &
                                      p_tmp, q_tmp, ramf_tmp, tl_tmp, ierr, &
                                      r_match=ctx%mt%rs_type(1), k_match=ctx%mt%kplx(1), &
                                      v_con=vcon_out)
        if (ierr /= MSSPEC_OK) return
        if (abs(ramf_tmp) <= tiny(1.0_wp)) cycle
        do j = 1_i32, kx
          rid(j) = (ctx%rpix_rel_p(j) * p_tmp(j) + &
                    q_scale * ctx%rpix_rel_q(j) * q_tmp(j)) * ctx%w_ll(j)
        end do
        call integrcm_c(rid, dh, kx, cri, 1_i32)
        rad_rel_out(2_i32 * (l_idx - 1_i32) + s_idx) = &
            (cri(kx) / ramf_tmp) * sqrt(k_rel / PI_PH)
      end do
    end do
    ierr = MSSPEC_OK
  end subroutine phagen_eval_dirac_rad_rel_from_ctx

  subroutine phagen_compute_dirac(nat, n_types, coords_ang, z_atoms, groupn_1based, &
                                  rep_idx_1based, lmaxt, ihole, l0i, charelx_ex, &
                                  i_exc_pot, lmax_mode, use_nr_limit, e_kin_ry, gamma_ry, &
                                  ionicity_by_z, ovlpfac, &
                                  lmax_type_out, k_wave_out, tl_kappa_out, &
                                  rad_minus_out, rad_plus_out, vcon_out, eftr_out, ierr, &
                                  irreg_out, hydrogen_radius_ang, &
                                  mt_radius_ang_type, mt_radius_scale_type)
    integer(i32), intent(in) :: nat, n_types, lmaxt, ihole, l0i, i_exc_pot
    integer(i32), intent(in) :: lmax_mode, use_nr_limit
    integer(i32), intent(in) :: z_atoms(nat), groupn_1based(nat), rep_idx_1based(n_types)
    real(wp), intent(in) :: coords_ang(3, nat), e_kin_ry, gamma_ry, ovlpfac
    real(wp), intent(in) :: ionicity_by_z(0:100)
    logical, intent(in) :: charelx_ex
    integer(i32), intent(out) :: lmax_type_out(n_types)
    complex(wp), intent(out) :: k_wave_out, tl_kappa_out(2_i32 * lmaxt + 1_i32, n_types)
    complex(wp), intent(out) :: rad_minus_out, rad_plus_out, vcon_out
    real(wp), intent(out) :: eftr_out
    integer(i32), intent(out) :: ierr
    complex(wp), intent(out), optional :: irreg_out(2)
    real(wp), intent(in), optional :: hydrogen_radius_ang
    real(wp), intent(in), optional :: mt_radius_ang_type(n_types), mt_radius_scale_type(n_types)

    type(mt_context_t) :: ctx

    call phagen_build_mt_context(nat, n_types, coords_ang, z_atoms, groupn_1based, &
                                 rep_idx_1based, ihole, l0i, charelx_ex, i_exc_pot, &
                                 ionicity_by_z, ovlpfac, ctx, ierr, &
                                 hydrogen_radius_ang=hydrogen_radius_ang, &
                                 mt_radius_ang_type=mt_radius_ang_type, &
                                 mt_radius_scale_type=mt_radius_scale_type)
    if (ierr /= MSSPEC_OK) return
    call phagen_eval_dirac_from_ctx(ctx, lmaxt, lmax_mode, use_nr_limit, e_kin_ry, gamma_ry, &
                                    lmax_type_out, k_wave_out, tl_kappa_out, &
                                    rad_minus_out, rad_plus_out, vcon_out, eftr_out, ierr, &
                                    irreg_out=irreg_out, is_magnetic=.false.)
  end subroutine phagen_compute_dirac

  subroutine phagen_compute_dirac_magnetic(nat, n_types, coords_ang, z_atoms, groupn_1based, &
                                           rep_idx_1based, lmaxt, ihole, l0i, charelx_ex, &
                                           i_exc_pot, lmax_mode, use_nr_limit, e_kin_ry, &
                                           gamma_ry, ionicity_by_z, ovlpfac, &
                                           b_xc_type_ry, b_xc_mode, theta_m_rad, phi_m_rad, &
                                           lmax_type_out, k_wave_out, tl_kappa_out, &
                                           t_mat_mag_out, rad_minus_out, rad_plus_out, &
                                           vcon_out, eftr_out, ierr, hydrogen_radius_ang, &
                                           mt_radius_ang_type, mt_radius_scale_type, &
                                           irreg_mag_out)
    integer(i32), intent(in) :: nat, n_types, lmaxt, ihole, l0i, i_exc_pot
    integer(i32), intent(in) :: lmax_mode, use_nr_limit, b_xc_mode
    integer(i32), intent(in) :: z_atoms(nat), groupn_1based(nat), rep_idx_1based(n_types)
    real(wp), intent(in) :: coords_ang(3, nat), e_kin_ry, gamma_ry, ovlpfac
    real(wp), intent(in) :: ionicity_by_z(0:100)
    real(wp), intent(in) :: b_xc_type_ry(n_types), theta_m_rad(n_types), phi_m_rad(n_types)
    logical, intent(in) :: charelx_ex
    integer(i32), intent(out) :: lmax_type_out(n_types)
    complex(wp), intent(out) :: k_wave_out, tl_kappa_out(2_i32 * lmaxt + 1_i32, n_types)
    complex(wp), intent(out) :: t_mat_mag_out(n_dirac_channels(lmaxt), &
                                              n_dirac_channels(lmaxt), n_types)
    complex(wp), intent(out) :: rad_minus_out, rad_plus_out, vcon_out
    real(wp), intent(out) :: eftr_out
    integer(i32), intent(out) :: ierr
    real(wp), intent(in), optional :: hydrogen_radius_ang
    real(wp), intent(in), optional :: mt_radius_ang_type(n_types), mt_radius_scale_type(n_types)
    complex(wp), intent(out), optional :: irreg_mag_out(:, :)

    type(mt_context_t) :: ctx

    call phagen_build_mt_context(nat, n_types, coords_ang, z_atoms, groupn_1based, &
                                 rep_idx_1based, ihole, l0i, charelx_ex, i_exc_pot, &
                                 ionicity_by_z, ovlpfac, ctx, ierr, &
                                 hydrogen_radius_ang=hydrogen_radius_ang, &
                                 mt_radius_ang_type=mt_radius_ang_type, &
                                 mt_radius_scale_type=mt_radius_scale_type)
    if (ierr /= MSSPEC_OK) return
    call phagen_eval_dirac_from_ctx(ctx, lmaxt, lmax_mode, use_nr_limit, e_kin_ry, gamma_ry, &
                                    lmax_type_out, k_wave_out, tl_kappa_out, &
                                    rad_minus_out, rad_plus_out, vcon_out, eftr_out, ierr, &
                                    is_magnetic=.true., b_xc_type_ry=b_xc_type_ry, &
                                    b_xc_mode=b_xc_mode, theta_m_rad=theta_m_rad, &
                                    phi_m_rad=phi_m_rad, t_mat_mag_out=t_mat_mag_out, &
                                    irreg_mag_out=irreg_mag_out)
  end subroutine phagen_compute_dirac_magnetic

end module phagen_driver_dirac
