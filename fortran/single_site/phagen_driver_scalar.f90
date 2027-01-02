module phagen_driver_scalar
  ! Stage 1 muffin-tin context builder and Stage 2 scalar single-site evaluator.
  use spec_kinds, only: wp, i32
  use spec_constants, only: PI_PH => PI, BOHR_K => PHAGEN_BOHR_K, FSC => PHAGEN_ALPHA_FS, &
                            FSCS4 => PHAGEN_FSCS4
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC
  use phagen_atomic, only: phagen_atom_core_wf
  use phagen_muffin_tin, only: muffin_tin_t, build_muffin_tin, dinterp_real, ANTOAU_PHAGEN
  use phagen_xc, only: compute_vxc_and_vrel
  use phagen_scatter_f90, only: csbf_f90, cshf2_f90, defint0_c, integrcm_c, pgenll1m_f90, &
                                solve_irreg_radial_scalar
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


  public :: resolve_exc_pot
  public :: phagen_build_mt_context
  public :: phagen_eval_scalar_from_ctx
  public :: phagen_compute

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

end module phagen_driver_scalar
