module phagen_driver
  ! Pure Fortran 2008+ two-stage in-memory phagen pipeline replacing the legacy F77 executable.
  ! Stage 1 (phagen_build_mt_context): energy-independent muffin-tin potential, Norman radii,
  !   linear-log mesh, and normalized absorber core wavefunction.
  ! Stage 2 (phagen_eval_*_from_ctx): fast per-energy XC self-energy, single-site T-matrix,
  !   irregular Green's function, and dipole/quadrupole radial matrix elements.
  use spec_kinds, only: wp, i32
  use spec_constants, only: PI_PH => PI, BOHR_K => PHAGEN_BOHR_K, FSC => PHAGEN_ALPHA_FS, &
                            FSCS4 => PHAGEN_FSCS4
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC
  use phagen_atomic, only: phagen_atom_core_wf
  use phagen_muffin_tin, only: muffin_tin_t, build_muffin_tin, dinterp_real, ANTOAU_PHAGEN
  use phagen_xc, only: compute_vxc_and_vrel, compute_lsda_bxc_radial
  use phagen_scatter_f90, only: csbf_f90, cshf2_f90, defint0_c, integrcm_c, pgenll1m_f90, &
                                solve_irreg_radial_scalar
  use phagen_scatter_dirac, only: C_RY_INV2, solve_dirac_radial_kappa, &
                                  solve_dirac_irreg_kappa, &
                                  solve_dirac_magnetic_site, compute_dirac_mag_irreg_site, &
                                  rotate_dirac_tmatrix
  use spec_spin_angular, only: n_dirac_kappa, n_dirac_channels, index_to_kappa, kappa_to_l
  implicit none
  private

  type, public :: mt_context_t
    type(muffin_tin_t) :: mt
    complex(wp), allocatable :: rpix(:)       ! pre-normalized absorber r^2 * R_core(r)
    complex(wp), allocatable :: rpix_rel_p(:) ! relativistic P_c(r) normalized via int(P^2+Q^2)dr=1
    complex(wp), allocatable :: rpix_rel_q(:) ! relativistic Q_c(r) normalized via int(P^2+Q^2)dr=1
    real(wp), allocatable :: w_ll(:)          ! linear-log Jacobian dr/dx on absorber
    real(wp) :: e_core_au = 0.0_wp
    integer(i32) :: n_types = 0_i32
    integer(i32) :: ihole = 1_i32
    integer(i32) :: l0i = 0_i32
    integer(i32) :: i_exc_pot = 5_i32
    integer(i32) :: irho = 2_i32
    integer(i32) :: nedhlp = 0_i32
    integer(i32) :: imvhl = 1_i32
    integer(i32) :: kmx_abs = 0_i32
    integer(i32) :: kx_abs = 0_i32
  end type mt_context_t

  public :: phagen_build_mt_context
  public :: phagen_eval_scalar_from_ctx
  public :: phagen_eval_dirac_from_ctx
  public :: phagen_eval_dirac_rad_rel_from_ctx
  public :: phagen_compute
  public :: phagen_compute_dirac
  public :: phagen_compute_dirac_magnetic
  public :: phagen_compute_dirac_from_potential

contains

  subroutine resolve_exc_pot(i_exc_pot, irho, nedhlp, imvhl, ierr)
    integer(i32), intent(in) :: i_exc_pot
    integer(i32), intent(out) :: irho, nedhlp, imvhl, ierr
    ierr = MSSPEC_OK
    select case (i_exc_pot)
    case (1_i32) ! xalpha
      irho = 0_i32; nedhlp = 0_i32; imvhl = 0_i32
    case (2_i32) ! real dirac-hara
      irho = 2_i32; nedhlp = 1_i32; imvhl = 0_i32
    case (3_i32) ! real hedin-lundqvist
      irho = 2_i32; nedhlp = 0_i32; imvhl = 0_i32
    case (4_i32) ! complex dirac-hara
      irho = 2_i32; nedhlp = 1_i32; imvhl = 1_i32
    case (5_i32) ! complex hedin-lundqvist
      irho = 2_i32; nedhlp = 0_i32; imvhl = 1_i32
    case default
      irho = 0_i32; nedhlp = 0_i32; imvhl = 0_i32
      ierr = MSSPEC_ERR_INVALID_ARG
    end select
  end subroutine resolve_exc_pot

  subroutine phagen_build_mt_context(nat, n_types, coords_ang, z_atoms, groupn_1based, &
                                     rep_idx_1based, ihole, l0i, charelx_ex, i_exc_pot, &
                                     ionicity_by_z, ovlpfac, ctx, ierr, hydrogen_radius_ang, &
                                     mt_radius_ang_type, mt_radius_scale_type)
    integer(i32), intent(in) :: nat, n_types, ihole, l0i, i_exc_pot
    integer(i32), intent(in) :: z_atoms(nat), groupn_1based(nat), rep_idx_1based(n_types)
    real(wp), intent(in) :: coords_ang(3, nat), ovlpfac, ionicity_by_z(0:100)
    logical, intent(in) :: charelx_ex
    type(mt_context_t), intent(out) :: ctx
    integer(i32), intent(out) :: ierr
    real(wp), intent(in), optional :: hydrogen_radius_ang
    real(wp), intent(in), optional :: mt_radius_ang_type(n_types), mt_radius_scale_type(n_types)

    real(wp), allocatable :: coords_bohr(:, :), cwfx(:), cwfq(:)
    complex(wp), allocatable :: rid(:)
    complex(wp) :: dx_norm, dx_rel_norm
    real(wp) :: wt_z, cc(3), fnisx, fnisx_rel
    integer(i32) :: i, kmx_n, alloc_stat

    if (nat < 2_i32 .or. n_types <= 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    call resolve_exc_pot(i_exc_pot, ctx%irho, ctx%nedhlp, ctx%imvhl, ierr)
    if (ierr /= MSSPEC_OK) return

    ctx%n_types = n_types
    ctx%ihole = ihole
    ctx%l0i = l0i
    ctx%i_exc_pot = i_exc_pot

    allocate(coords_bohr(3, nat), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    coords_bohr = coords_ang / ANTOAU_PHAGEN
    wt_z = 0.0_wp
    cc = 0.0_wp
    do i = 1_i32, nat
      wt_z = wt_z + real(z_atoms(i), wp)
      cc = cc + real(z_atoms(i), wp) * coords_bohr(:, i)
    end do
    if (wt_z > 0.0_wp) then
      cc = cc / wt_z
      do i = 1_i32, nat
        coords_bohr(:, i) = coords_bohr(:, i) - cc
      end do
    end if

    call build_muffin_tin(nat, n_types, coords_bohr, z_atoms, groupn_1based, &
                          rep_idx_1based, ihole, charelx_ex, ctx%irho, i_exc_pot, &
                          ionicity_by_z, ovlpfac, ctx%mt, ierr, &
                          hydrogen_radius_ang=hydrogen_radius_ang, &
                          mt_radius_ang_type=mt_radius_ang_type, &
                          mt_radius_scale_type=mt_radius_scale_type)
    if (ierr /= MSSPEC_OK) return

    ! Precompute normalized absorber core wavefunction and linear-log Jacobian once
    kmx_n = ctx%mt%kmx(1)
    ctx%kmx_abs = kmx_n
    ctx%kx_abs = kmx_n - 3_i32
    allocate(cwfx(kmx_n), cwfq(kmx_n), ctx%rpix(kmx_n), &
             ctx%rpix_rel_p(kmx_n), ctx%rpix_rel_q(kmx_n), ctx%w_ll(kmx_n), &
             rid(kmx_n), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    call phagen_atom_core_wf(ctx%mt%nz_type(1), 0_i32, ihole, 0.0_wp, &
                             ctx%mt%rx_ll(1:kmx_n, 1), kmx_n, cwfx, ctx%e_core_au, ierr, &
                             cwf_small=cwfq)
    if (ierr /= MSSPEC_OK) return

    do i = 1_i32, kmx_n
      ctx%w_ll(i) = ctx%mt%rx_ll(i, 1) / (ctx%mt%ll_alpha * ctx%mt%rx_ll(i, 1) + ctx%mt%ll_beta)
      ctx%rpix(i) = cmplx(cwfx(i), 0.0_wp, kind=wp)
      rid(i) = ctx%rpix(i) * ctx%rpix(i) * ctx%w_ll(i)
    end do
    call defint0_c(rid, ctx%mt%hx_ll(1), kmx_n, dx_norm, 1_i32)
    fnisx = sqrt(max(real(dx_norm, wp), tiny(1.0_wp)))
    do i = 1_i32, kmx_n
      rid(i) = cmplx(cwfx(i) * cwfx(i) + cwfq(i) * cwfq(i), 0.0_wp, kind=wp) * ctx%w_ll(i)
    end do
    call defint0_c(rid, ctx%mt%hx_ll(1), kmx_n, dx_rel_norm, 1_i32)
    fnisx_rel = sqrt(max(real(dx_rel_norm, wp), tiny(1.0_wp)))
    do i = 1_i32, kmx_n
      ctx%rpix(i) = (ctx%mt%rx_ll(i, 1)**2) * ctx%rpix(i) / fnisx
      ctx%rpix_rel_p(i) = cmplx(ctx%mt%rx_ll(i, 1) * cwfx(i) / fnisx_rel, 0.0_wp, kind=wp)
      ctx%rpix_rel_q(i) = cmplx(ctx%mt%rx_ll(i, 1) * cwfq(i) / fnisx_rel, 0.0_wp, kind=wp)
    end do
    ierr = MSSPEC_OK
  end subroutine phagen_build_mt_context

  subroutine phagen_eval_scalar_from_ctx(ctx, lmaxt, i_relc, lmax_mode, e_kin_ry, gamma_ry, &
                                         lmax_type_out, k_wave_out, tl_out, rad_out, &
                                         vcon_out, eftr_out, ierr, irreg_out)
    type(mt_context_t), intent(in) :: ctx
    integer(i32), intent(in) :: lmaxt, i_relc, lmax_mode
    real(wp), intent(in) :: e_kin_ry, gamma_ry
    integer(i32), intent(out) :: lmax_type_out(ctx%n_types)
    complex(wp), intent(out) :: k_wave_out, tl_out(0:lmaxt, ctx%n_types)
    complex(wp), intent(out) :: rad_out(5), vcon_out
    real(wp), intent(out) :: eftr_out
    integer(i32), intent(out) :: ierr
    complex(wp), intent(out), optional :: irreg_out(2)

    complex(wp), allocatable :: vx_ll(:, :), vxr_ll(:, :), bx_ll(:, :), bd_ll(:)
    complex(wp), allocatable :: sbf(:), dsbf(:), shf(:), dshf(:)
    complex(wp), allocatable :: p_tmp(:), p_abs(:, :), ramf_abs(:), rid(:), cri(:)
    complex(wp), allocatable :: chi_abs(:, :), w_abs(:)
    complex(wp) :: ev, xe, arg, ramf_tmp, stmat_tmp, dmxx(2), qmxx(3), y0, y1
    complex(wp) :: w_tmp, g_outer
    real(wp) :: dh, expr, fsc_z_sq
    integer(i32) :: n_types, na, l, ml, kmx_n, kx, i, m, np, lf, alloc_stat
    integer(i32) :: lmax_na, lmax_abs_calc

    n_types = ctx%n_types
    lmax_type_out = 0_i32
    k_wave_out = (0.0_wp, 0.0_wp)
    tl_out = (0.0_wp, 0.0_wp)
    rad_out = (0.0_wp, 0.0_wp)
    vcon_out = (0.0_wp, 0.0_wp)
    eftr_out = ctx%mt%eftr
    if (present(irreg_out)) irreg_out = (0.0_wp, 0.0_wp)

    if (n_types <= 0_i32 .or. lmaxt < 0_i32 .or. e_kin_ry <= 0.0_wp .or. &
        (i_relc /= 0_i32 .and. i_relc /= 1_i32) .or. &
        lmax_mode < 0_i32 .or. lmax_mode > 2_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    allocate(vx_ll(ctx%mt%rdx_max, n_types), vxr_ll(ctx%mt%rdx_max, n_types), &
             bx_ll(ctx%mt%rdx_max, n_types), bd_ll(ctx%mt%rdx_max), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    bd_ll = cmplx(FSCS4, 0.0_wp, kind=wp)
    call compute_vxc_and_vrel(ctx%mt, e_kin_ry, gamma_ry, ctx%irho, ctx%nedhlp, ctx%imvhl, &
                              vcon_out, vx_ll, vxr_ll, bx_ll, ierr)
    if (ierr /= MSSPEC_OK) return

    ev = cmplx(e_kin_ry, 0.0_wp, kind=wp) - vcon_out
    xe = sqrt(ev)
    k_wave_out = xe / BOHR_K

    ml = max(lmaxt + 1_i32, 3_i32)
    allocate(sbf(ml), dsbf(ml), shf(ml), dshf(ml), &
             p_tmp(ctx%mt%rdx_max), p_abs(ctx%mt%rdx_max, 0:lmaxt), ramf_abs(0:lmaxt), &
             chi_abs(ctx%mt%rdx_max, 0:lmaxt), w_abs(0:lmaxt), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    p_abs = (0.0_wp, 0.0_wp)
    ramf_abs = (0.0_wp, 0.0_wp)
    chi_abs = (0.0_wp, 0.0_wp)
    w_abs = (0.0_wp, 0.0_wp)

    do na = 1_i32, n_types
      if (lmax_mode == 0_i32) then
        lmax_na = lmaxt
      else
        lmax_na = min(lmaxt, max(1_i32, int(sqrt(e_kin_ry) * ctx%mt%rs_type(na), i32) + 1_i32))
      end if
      lmax_type_out(na) = lmax_na
      lmax_abs_calc = lmax_na
      if (na == 1_i32) lmax_abs_calc = min(lmaxt, max(lmax_na, ctx%l0i + 2_i32))

      kmx_n = ctx%mt%kmx(na)
      arg = xe * ctx%mt%rs_type(na)
      call csbf_f90(arg, xe, ml, sbf, dsbf, ierr)
      if (ierr /= MSSPEC_OK) return
      call cshf2_f90(arg, xe, ml, shf, dshf, ierr)
      if (ierr /= MSSPEC_OK) return

      fsc_z_sq = (FSC * real(ctx%mt%nz_type(na), wp))**2
      do l = 0_i32, lmax_abs_calc
        if (i_relc == 1_i32) then
          expr = 0.5_wp + sqrt(real(l * (l + 1_i32), wp) + 1.0_wp - fsc_z_sq)
          y0 = cmplx(ctx%mt%rx_ll(1, na)**expr, 0.0_wp, kind=wp)
          y1 = cmplx(ctx%mt%rx_ll(2, na)**expr, 0.0_wp, kind=wp)
          call pgenll1m_f90(l, e_kin_ry, ctx%mt%hx_ll(na), ctx%mt%rx_ll(1:kmx_n, na), &
                            vxr_ll(1:kmx_n, na), bx_ll(1:kmx_n, na), &
                            kmx_n, ctx%mt%kplx(na), ctx%mt%rs_type(na), &
                            xe, ctx%mt%ll_alpha, ctx%mt%ll_beta, y0, y1, &
                            sbf(l + 1_i32), dsbf(l + 1_i32), shf(l + 1_i32), dshf(l + 1_i32), &
                            p_tmp(1:kmx_n), ramf_tmp, stmat_tmp)
        else
          y0 = cmplx(ctx%mt%rx_ll(1, na)**(l + 1_i32), 0.0_wp, kind=wp)
          y1 = cmplx(ctx%mt%rx_ll(2, na)**(l + 1_i32), 0.0_wp, kind=wp)
          call pgenll1m_f90(l, e_kin_ry, ctx%mt%hx_ll(na), ctx%mt%rx_ll(1:kmx_n, na), &
                            vx_ll(1:kmx_n, na), bd_ll(1:kmx_n), &
                            kmx_n, ctx%mt%kplx(na), ctx%mt%rs_type(na), &
                            xe, ctx%mt%ll_alpha, ctx%mt%ll_beta, y0, y1, &
                            sbf(l + 1_i32), dsbf(l + 1_i32), shf(l + 1_i32), dshf(l + 1_i32), &
                            p_tmp(1:kmx_n), ramf_tmp, stmat_tmp)
        end if
        if (l <= lmax_na) tl_out(l, na) = stmat_tmp
        if (na == 1_i32) then
          p_abs(1:kmx_n, l) = p_tmp(1:kmx_n)
          ramf_abs(l) = ramf_tmp
          if (present(irreg_out) .and. (l == ctx%l0i - 1_i32 .or. l == ctx%l0i + 1_i32)) then
            if (i_relc == 1_i32) then
              call solve_irreg_radial_scalar(l, e_kin_ry, ctx%mt%rx_ll(1:kmx_n, na), &
                                             vxr_ll(1:kmx_n, na), kmx_n, ctx%mt%kplx(na), &
                                             ctx%mt%rs_type(na), shf(l + 1_i32), dshf(l + 1_i32), &
                                             chi_abs(1:kmx_n, l), w_tmp, p_tmp(1:kmx_n))
            else
              call solve_irreg_radial_scalar(l, e_kin_ry, ctx%mt%rx_ll(1:kmx_n, na), &
                                             vx_ll(1:kmx_n, na), kmx_n, ctx%mt%kplx(na), &
                                             ctx%mt%rs_type(na), shf(l + 1_i32), dshf(l + 1_i32), &
                                             chi_abs(1:kmx_n, l), w_tmp, p_tmp(1:kmx_n))
            end if
            w_abs(l) = w_tmp
          end if
        end if
      end do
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
      do na = 1_i32, kx
        rid(na) = ctx%rpix(na) * p_abs(na, np) * ctx%w_ll(na)
      end do
      call integrcm_c(rid, dh, kx, cri, 1_i32)
      dmxx(i) = (cri(kx) / ramf_abs(np))**2 * real(ctx%l0i - 1_i32 + i, wp)
    end do
    if (ctx%l0i > 0_i32) rad_out(1) = sqrt(dmxx(1) * xe / PI_PH / real(ctx%l0i, wp))
    rad_out(2) = sqrt(dmxx(2) * xe / PI_PH / real(ctx%l0i + 1_i32, wp))

    if (present(irreg_out)) then
      do i = 1_i32, 2_i32
        if (ctx%l0i == 0_i32 .and. i == 1_i32) cycle
        np = ctx%l0i + (-1_i32)**i
        if (np < 0_i32 .or. np > lmaxt) cycle
        if (abs(w_abs(np)) <= tiny(1.0_wp)) cycle
        do na = 1_i32, kx
          rid(na) = ctx%rpix(na) * p_abs(na, np) * ctx%w_ll(na)
        end do
        call integrcm_c(rid, dh, kx, cri, 1_i32)
        do na = 1_i32, kx
          rid(na) = ctx%rpix(na) * chi_abs(na, np) * cri(na) * ctx%w_ll(na)
        end do
        call defint0_c(rid, dh, kx, g_outer, 1_i32)
        irreg_out(i) = -(2.0_wp / (PI_PH * w_abs(np))) * g_outer
      end do
    end if

    qmxx = (0.0_wp, 0.0_wp)
    m = 0_i32
    do i = -2_i32, 2_i32, 2_i32
      m = m + 1_i32
      lf = ctx%l0i + i
      if (lf < 0_i32 .or. lf > lmaxt) cycle
      if (ctx%l0i == 0_i32 .and. lf == 0_i32) cycle
      do na = 1_i32, kx
        rid(na) = ctx%rpix(na) * ctx%mt%rx_ll(na, 1) * p_abs(na, lf) * ctx%w_ll(na)
      end do
      call integrcm_c(rid, dh, kx, cri, 1_i32)
      qmxx(m) = (cri(kx) / ramf_abs(lf))**2
    end do
    rad_out(3) = sqrt(qmxx(1) * xe / PI_PH)
    rad_out(4) = sqrt(qmxx(2) * xe / PI_PH)
    rad_out(5) = sqrt(qmxx(3) * xe / PI_PH)
    ierr = MSSPEC_OK
  end subroutine phagen_eval_scalar_from_ctx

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

  subroutine phagen_compute(nat, n_types, coords_ang, z_atoms, groupn_1based, &
                            rep_idx_1based, lmaxt, ihole, l0i, charelx_ex, &
                            i_exc_pot, i_relc, lmax_mode, e_kin_ry, gamma_ry, &
                            ionicity_by_z, ovlpfac, &
                            lmax_type_out, k_wave_out, tl_out, rad_out, &
                            vcon_out, eftr_out, ierr, irreg_out, hydrogen_radius_ang, &
                            mt_radius_ang_type, mt_radius_scale_type)
    integer(i32), intent(in) :: nat, n_types, lmaxt, ihole, l0i, i_exc_pot
    integer(i32), intent(in) :: i_relc, lmax_mode
    integer(i32), intent(in) :: z_atoms(nat), groupn_1based(nat), rep_idx_1based(n_types)
    real(wp), intent(in) :: coords_ang(3, nat), e_kin_ry, gamma_ry, ovlpfac
    real(wp), intent(in) :: ionicity_by_z(0:100)
    logical, intent(in) :: charelx_ex
    integer(i32), intent(out) :: lmax_type_out(n_types)
    complex(wp), intent(out) :: k_wave_out, tl_out(0:lmaxt, n_types)
    complex(wp), intent(out) :: rad_out(5), vcon_out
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
    call phagen_eval_scalar_from_ctx(ctx, lmaxt, i_relc, lmax_mode, e_kin_ry, gamma_ry, &
                                     lmax_type_out, k_wave_out, tl_out, rad_out, &
                                     vcon_out, eftr_out, ierr, irreg_out=irreg_out)
  end subroutine phagen_compute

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

  subroutine phagen_compute_dirac_from_potential( &
      n_types, nr_max, lmaxt, ihole, l0i, use_nr_limit, &
      e_ry, vcon_re_ry, vcon_im_ry, z_types, nr_type, r_mt_bohr, &
      r_mesh_bohr, v_avg_ry, b_xc_ry, theta_m_rad, phi_m_rad, &
      lmax_type_out, k_wave_out, tl_kappa_out, t_mat_mag_out, &
      rad_minus_out, rad_plus_out, irreg_mag_out, ierr)
    ! Spin-polarized Dirac scattering from caller-supplied radial potentials.
    ! Magnetic outputs (t_mat_mag_out, irreg_mag_out) are rotated directly with +phi_m_rad
    ! into the MsSpec propagator convention (zero caller conjugation or -phi_m negation).
    integer(i32), intent(in) :: n_types, nr_max, lmaxt, ihole, l0i, use_nr_limit
    real(wp), intent(in) :: e_ry, vcon_re_ry, vcon_im_ry
    integer(i32), intent(in) :: z_types(n_types), nr_type(n_types)
    real(wp), intent(in) :: r_mt_bohr(n_types), r_mesh_bohr(nr_max, n_types)
    real(wp), intent(in) :: v_avg_ry(nr_max, n_types), b_xc_ry(nr_max, n_types)
    real(wp), intent(in) :: theta_m_rad(n_types), phi_m_rad(n_types)
    integer(i32), intent(out) :: lmax_type_out(n_types)
    complex(wp), intent(out) :: k_wave_out
    complex(wp), intent(out) :: tl_kappa_out(2_i32 * lmaxt + 1_i32, n_types)
    complex(wp), intent(out) :: t_mat_mag_out(n_dirac_channels(lmaxt), &
                                              n_dirac_channels(lmaxt), n_types)
    complex(wp), intent(out) :: rad_minus_out, rad_plus_out
    complex(wp), intent(out) :: irreg_mag_out(n_dirac_channels(lmaxt), n_dirac_channels(lmaxt))
    integer(i32), intent(out) :: ierr

    integer(i32) :: na, nr_n, nr_ext, nk_tot, nch_max, ml, i, j, l, ik, kappa, np, alloc_stat
    real(wp) :: c_inv2, dr_end, r_pad_base, e_core_au, fnisx
    complex(wp) :: v_con, ev, k_rel, arg, ramf_tmp, tl_tmp, dx_norm, dmxx(2)
    real(wp), allocatable :: r_ext(:), b_ext(:), w_grid(:), cwfx(:)
    complex(wp), allocatable :: v_ext(:), sbf(:), dsbf(:), shf(:), dshf(:)
    complex(wp), allocatable :: t_loc(:, :), t_glob(:, :), p_tmp(:), q_tmp(:)
    complex(wp), allocatable :: r_abs(:, :), ramf_abs(:), rpix(:), rid(:), cri(:)

    nk_tot = n_dirac_kappa(lmaxt)
    nch_max = n_dirac_channels(lmaxt)
    lmax_type_out = 0_i32
    k_wave_out = (0.0_wp, 0.0_wp)
    tl_kappa_out = (0.0_wp, 0.0_wp)
    t_mat_mag_out = (0.0_wp, 0.0_wp)
    rad_minus_out = (0.0_wp, 0.0_wp)
    rad_plus_out = (0.0_wp, 0.0_wp)
    irreg_mag_out = (0.0_wp, 0.0_wp)

    if (n_types <= 0_i32 .or. nr_max < 8_i32 .or. lmaxt < 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    v_con = cmplx(vcon_re_ry, vcon_im_ry, kind=wp)
    ev = cmplx(e_ry, 0.0_wp, kind=wp) - v_con
    if (abs(ev) <= 1.0e-12_wp) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    c_inv2 = merge(0.0_wp, C_RY_INV2, use_nr_limit /= 0_i32)

    k_rel = sqrt(ev * (1.0_wp + ev * c_inv2))
    k_wave_out = k_rel / BOHR_K

    ml = max(lmaxt + 1_i32, 3_i32)
    allocate(sbf(ml), dsbf(ml), shf(ml), dshf(ml), &
             t_loc(nch_max, nch_max), t_glob(nch_max, nch_max), &
             r_abs(nr_max, 0:lmaxt), ramf_abs(0:lmaxt), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    r_abs = (0.0_wp, 0.0_wp)
    ramf_abs = (0.0_wp, 0.0_wp)

    do na = 1_i32, n_types
      nr_n = nr_type(na)
      if (nr_n < 8_i32 .or. nr_n > nr_max .or. r_mt_bohr(na) <= 0.0_wp) then
        ierr = MSSPEC_ERR_INVALID_ARG
        return
      end if
      if (r_mesh_bohr(1_i32, na) <= 0.0_wp) then
        ierr = MSSPEC_ERR_INVALID_ARG
        return
      end if
      do i = 2_i32, nr_n
        if (r_mesh_bohr(i, na) <= r_mesh_bohr(i - 1_i32, na)) then
          ierr = MSSPEC_ERR_INVALID_ARG
          return
        end if
      end do

      lmax_type_out(na) = lmaxt
      nr_ext = nr_n + 3_i32
      allocate(r_ext(nr_ext), v_ext(nr_ext), b_ext(nr_ext), stat=alloc_stat)
      if (alloc_stat /= 0) then
        ierr = MSSPEC_ERR_ALLOC
        return
      end if
      r_ext(1:nr_n) = r_mesh_bohr(1:nr_n, na)
      v_ext(1:nr_n) = cmplx(v_avg_ry(1:nr_n, na), vcon_im_ry, kind=wp)
      b_ext(1:nr_n) = b_xc_ry(1:nr_n, na)
      dr_end = max(r_ext(nr_n) - r_ext(nr_n - 1_i32), 1.0e-5_wp)
      r_pad_base = max(r_mt_bohr(na), r_ext(nr_n))
      do j = 1_i32, 3_i32
        r_ext(nr_n + j) = r_pad_base + real(j, wp) * dr_end
        v_ext(nr_n + j) = v_con
        b_ext(nr_n + j) = 0.0_wp
      end do

      arg = k_rel * r_mt_bohr(na)
      call csbf_f90(arg, k_rel, ml, sbf, dsbf, ierr)
      if (ierr /= MSSPEC_OK) return
      call cshf2_f90(arg, k_rel, ml, shf, dshf, ierr)
      if (ierr /= MSSPEC_OK) return

      allocate(p_tmp(nr_ext), q_tmp(nr_ext), stat=alloc_stat)
      if (alloc_stat /= 0) then
        ierr = MSSPEC_ERR_ALLOC
        return
      end if
      do ik = 1_i32, nk_tot
        kappa = index_to_kappa(ik)
        l = kappa_to_l(kappa)
        call solve_dirac_radial_kappa(kappa, e_ry, r_ext, v_ext, z_types(na), c_inv2, &
                                      k_rel, sbf(l + 1_i32), dsbf(l + 1_i32), &
                                      shf(l + 1_i32), dshf(l + 1_i32), &
                                      p_tmp, q_tmp, ramf_tmp, tl_tmp, ierr, &
                                      r_match=r_mt_bohr(na), k_match=nr_n, v_con=v_con)
        if (ierr /= MSSPEC_OK) return
        tl_kappa_out(ik, na) = tl_tmp
        if (na == 1_i32 .and. kappa < 0_i32 .and. allocated(r_abs) .and. allocated(ramf_abs)) then
          r_abs(1:nr_n, l) = p_tmp(1:nr_n) / r_ext(1:nr_n)
          ramf_abs(l) = ramf_tmp
        end if
      end do
      deallocate(p_tmp, q_tmp)

      call solve_dirac_magnetic_site(nr_ext, r_ext, v_ext, b_ext, e_ry, lmaxt, z_types(na), &
                                     c_inv2, sbf, dsbf, shf, dshf, t_loc, ierr, &
                                     r_match=r_mt_bohr(na), k_match=nr_n, v_con=v_con)
      if (ierr /= MSSPEC_OK) return
      t_loc(1:nch_max, 1:nch_max) = conjg(t_loc(1:nch_max, 1:nch_max))
      call rotate_dirac_tmatrix(lmaxt, theta_m_rad(na), phi_m_rad(na), t_loc, t_glob, ierr)
      if (ierr /= MSSPEC_OK) return
      t_mat_mag_out(1:nch_max, 1:nch_max, na) = t_glob(1:nch_max, 1:nch_max)

      if (na == 1_i32) then
        allocate(cwfx(nr_n), rpix(nr_n), rid(nr_n), cri(nr_n), w_grid(nr_n), stat=alloc_stat)
        if (alloc_stat /= 0) then
          ierr = MSSPEC_ERR_ALLOC
          return
        end if
        w_grid(1_i32) = r_ext(2_i32) - r_ext(1_i32)
        do i = 2_i32, nr_n - 1_i32
          w_grid(i) = 0.5_wp * (r_ext(i + 1_i32) - r_ext(i - 1_i32))
        end do
        w_grid(nr_n) = r_ext(nr_n) - r_ext(nr_n - 1_i32)

        call phagen_atom_core_wf(z_types(1_i32), 0_i32, ihole, 0.0_wp, &
                                 r_ext(1:nr_n), nr_n, cwfx, e_core_au, ierr)
        if (ierr /= MSSPEC_OK) return
        do i = 1_i32, nr_n
          rpix(i) = cmplx(cwfx(i), 0.0_wp, kind=wp)
          rid(i) = rpix(i) * rpix(i) * w_grid(i)
        end do
        call defint0_c(rid, 1.0_wp, nr_n, dx_norm, 1_i32)
        fnisx = sqrt(max(real(dx_norm, wp), tiny(1.0_wp)))
        do i = 1_i32, nr_n
          rpix(i) = (r_ext(i)**2) * rpix(i) / fnisx
        end do

        dmxx = (0.0_wp, 0.0_wp)
        do i = 1_i32, 2_i32
          if (l0i == 0_i32 .and. i == 1_i32) cycle
          np = l0i + (-1_i32)**i
          if (np < 0_i32 .or. np > lmaxt) cycle
          if (abs(ramf_abs(np)) <= tiny(1.0_wp)) cycle
          do j = 1_i32, nr_n
            rid(j) = rpix(j) * r_abs(j, np) * w_grid(j)
          end do
          call integrcm_c(rid, 1.0_wp, nr_n, cri, 1_i32)
          dmxx(i) = (cri(nr_n) / ramf_abs(np)) * sqrt(k_rel / PI_PH)
        end do
        if (l0i > 0_i32) rad_minus_out = dmxx(1)
        rad_plus_out = dmxx(2)

        call compute_dirac_mag_irreg_site(nr_ext, nr_n, 1.0_wp, r_ext, w_grid, &
                                          rpix, v_ext, b_ext, e_ry, lmaxt, l0i, &
                                          z_types(1_i32), c_inv2, shf, dshf, &
                                          r_mt_bohr(1_i32), nr_n, v_con, &
                                          theta_m_rad(1_i32), phi_m_rad(1_i32), &
                                          irreg_mag_out, ierr, ms_convention=.true.)
        if (ierr /= MSSPEC_OK) return
        deallocate(cwfx, rpix, rid, cri, w_grid)
      end if

      deallocate(r_ext, v_ext, b_ext)
    end do
    ierr = MSSPEC_OK
  end subroutine phagen_compute_dirac_from_potential

end module phagen_driver
