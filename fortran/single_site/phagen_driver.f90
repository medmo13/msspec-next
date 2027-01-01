module phagen_driver
  ! Pure Fortran 2008+ in-memory phagen pipeline replacing the legacy F77 executable.
  ! Computes muffin-tin potential, XC self-energy, continuum T-matrix (tmatrix.tl),
  ! and dipole + quadrupole radial matrix elements (tmatrix.rad) directly in memory.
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

  public :: phagen_compute
  public :: phagen_compute_dirac
  public :: phagen_compute_dirac_magnetic
  public :: phagen_compute_dirac_from_potential

contains

  subroutine phagen_compute(nat, n_types, coords_ang, z_atoms, groupn_1based, &
                            rep_idx_1based, lmaxt, ihole, l0i, charelx_ex, &
                            i_exc_pot, i_relc, lmax_mode, e_kin_ry, gamma_ry, &
                            ionicity_by_z, ovlpfac, &
                            lmax_type_out, k_wave_out, tl_out, rad_out, &
                            vcon_out, eftr_out, ierr, irreg_out, hydrogen_radius_ang, &
                            mt_radius_ang_type, mt_radius_scale_type)
    ! Runs the full pure Fortran 2008+ phagen pipeline for a single kinetic energy.
    ! i_relc: 0 = non-relativistic ('nr'), 1 = scalar-relativistic ('sr').
    ! lmax_mode: 0 = imposed (lmaxt), 1/2 = dynamic min(lmaxt, max(1, int(sqrt(E)*R_MT)+1)).
    ! Output conventions match MsSpec/phagen fort.35 (stmat) and fort.55 (regular dipole +
    ! quadrupole ME), unconjugated (same raw sign convention as tmatrix.tl / tmatrix.rad on disk).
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

    type(muffin_tin_t) :: mt
    real(wp), allocatable :: coords_bohr(:, :), cwfx(:)
    complex(wp), allocatable :: vx_ll(:, :), vxr_ll(:, :), bx_ll(:, :), bd_ll(:)
    complex(wp), allocatable :: sbf(:), dsbf(:), shf(:), dshf(:)
    complex(wp), allocatable :: p_tmp(:), p_abs(:, :), ramf_abs(:), rpix(:), rid(:), cri(:)
    complex(wp), allocatable :: chi_abs(:, :), w_abs(:)
    complex(wp) :: ev, xe, arg, ramf_tmp, stmat_tmp, dx_norm, dmxx(2), qmxx(3), y0, y1
    complex(wp) :: w_tmp, g_outer
    real(wp) :: e_core_au, fnisx, dh, wt_z, cc(3), expr, fsc_z_sq
    integer(i32) :: irho, nedhlp, imvhl, na, l, ml, kmx_n, kx, i, m, np, lf, alloc_stat
    integer(i32) :: lmax_na, lmax_abs_calc

    lmax_type_out = 0_i32
    k_wave_out = (0.0_wp, 0.0_wp)
    tl_out = (0.0_wp, 0.0_wp)
    rad_out = (0.0_wp, 0.0_wp)
    vcon_out = (0.0_wp, 0.0_wp)
    eftr_out = 0.0_wp
    if (present(irreg_out)) irreg_out = (0.0_wp, 0.0_wp)

    if (nat < 2_i32 .or. n_types <= 0_i32 .or. lmaxt < 0_i32 .or. e_kin_ry <= 0.0_wp) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (i_relc /= 0_i32 .and. i_relc /= 1_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (lmax_mode < 0_i32 .or. lmax_mode > 2_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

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
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end select

    allocate(coords_bohr(3, nat), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    coords_bohr = coords_ang / ANTOAU_PHAGEN
    ! Place outer sphere at the unshifted nuclear-charge center in Bohr (matching incoor -> seteqs)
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

    ! 1) Build muffin-tin potential, charge density, Norman radii, and linear-log mesh
    call build_muffin_tin(nat, n_types, coords_bohr, z_atoms, groupn_1based, &
                          rep_idx_1based, ihole, charelx_ex, irho, i_exc_pot, &
                          ionicity_by_z, ovlpfac, mt, ierr, &
                          hydrogen_radius_ang=hydrogen_radius_ang, &
                          mt_radius_ang_type=mt_radius_ang_type, &
                          mt_radius_scale_type=mt_radius_scale_type)
    if (ierr /= MSSPEC_OK) return
    eftr_out = mt%eftr

    ! 2) Apply XC self-energy (vxc) and scalar-relativistic potential interpolation (vrel)
    allocate(vx_ll(mt%rdx_max, n_types), vxr_ll(mt%rdx_max, n_types), &
             bx_ll(mt%rdx_max, n_types), bd_ll(mt%rdx_max), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    bd_ll = cmplx(FSCS4, 0.0_wp, kind=wp)
    call compute_vxc_and_vrel(mt, e_kin_ry, gamma_ry, irho, nedhlp, imvhl, &
                              vcon_out, vx_ll, vxr_ll, bx_ll, ierr)
    if (ierr /= MSSPEC_OK) return

    ev = cmplx(e_kin_ry, 0.0_wp, kind=wp) - vcon_out
    xe = sqrt(ev)
    k_wave_out = xe / BOHR_K

    ! 3) Compute continuum T-matrix elements (smtxllm, NR or SR branch)
    ml = max(lmaxt + 1_i32, 3_i32)
    allocate(sbf(ml), dsbf(ml), shf(ml), dshf(ml), &
             p_tmp(mt%rdx_max), p_abs(mt%rdx_max, 0:lmaxt), ramf_abs(0:lmaxt), &
             chi_abs(mt%rdx_max, 0:lmaxt), w_abs(0:lmaxt), stat=alloc_stat)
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
        lmax_na = min(lmaxt, max(1_i32, int(sqrt(e_kin_ry) * mt%rs_type(na), i32) + 1_i32))
      end if
      lmax_type_out(na) = lmax_na
      lmax_abs_calc = lmax_na
      if (na == 1_i32) then
        lmax_abs_calc = min(lmaxt, max(lmax_na, l0i + 2_i32))
      end if

      kmx_n = mt%kmx(na)
      arg = xe * mt%rs_type(na)
      call csbf_f90(arg, xe, ml, sbf, dsbf, ierr)
      if (ierr /= MSSPEC_OK) return
      call cshf2_f90(arg, xe, ml, shf, dshf, ierr)
      if (ierr /= MSSPEC_OK) return

      fsc_z_sq = (FSC * real(mt%nz_type(na), wp))**2
      do l = 0_i32, lmax_abs_calc
        if (i_relc == 1_i32) then
          expr = 0.5_wp + sqrt(real(l * (l + 1_i32), wp) + 1.0_wp - fsc_z_sq)
          y0 = cmplx(mt%rx_ll(1, na)**expr, 0.0_wp, kind=wp)
          y1 = cmplx(mt%rx_ll(2, na)**expr, 0.0_wp, kind=wp)
          call pgenll1m_f90(l, e_kin_ry, mt%hx_ll(na), mt%rx_ll(1:kmx_n, na), &
                            vxr_ll(1:kmx_n, na), bx_ll(1:kmx_n, na), &
                            kmx_n, mt%kplx(na), mt%rs_type(na), &
                            xe, mt%ll_alpha, mt%ll_beta, y0, y1, &
                            sbf(l + 1_i32), dsbf(l + 1_i32), shf(l + 1_i32), dshf(l + 1_i32), &
                            p_tmp(1:kmx_n), ramf_tmp, stmat_tmp)
        else
          y0 = cmplx(mt%rx_ll(1, na)**(l + 1_i32), 0.0_wp, kind=wp)
          y1 = cmplx(mt%rx_ll(2, na)**(l + 1_i32), 0.0_wp, kind=wp)
          call pgenll1m_f90(l, e_kin_ry, mt%hx_ll(na), mt%rx_ll(1:kmx_n, na), &
                            vx_ll(1:kmx_n, na), bd_ll(1:kmx_n), &
                            kmx_n, mt%kplx(na), mt%rs_type(na), &
                            xe, mt%ll_alpha, mt%ll_beta, y0, y1, &
                            sbf(l + 1_i32), dsbf(l + 1_i32), shf(l + 1_i32), dshf(l + 1_i32), &
                            p_tmp(1:kmx_n), ramf_tmp, stmat_tmp)
        end if
        if (l <= lmax_na) then
          tl_out(l, na) = stmat_tmp
        end if
        if (na == 1_i32) then
          p_abs(1:kmx_n, l) = p_tmp(1:kmx_n)
          ramf_abs(l) = ramf_tmp
          if (present(irreg_out) .and. (l == l0i - 1_i32 .or. l == l0i + 1_i32)) then
            if (i_relc == 1_i32) then
              call solve_irreg_radial_scalar(l, e_kin_ry, mt%rx_ll(1:kmx_n, na), &
                                             vxr_ll(1:kmx_n, na), kmx_n, mt%kplx(na), &
                                             mt%rs_type(na), shf(l + 1_i32), dshf(l + 1_i32), &
                                             chi_abs(1:kmx_n, l), w_tmp, p_tmp(1:kmx_n))
            else
              call solve_irreg_radial_scalar(l, e_kin_ry, mt%rx_ll(1:kmx_n, na), &
                                             vx_ll(1:kmx_n, na), kmx_n, mt%kplx(na), &
                                             mt%rs_type(na), shf(l + 1_i32), dshf(l + 1_i32), &
                                             chi_abs(1:kmx_n, l), w_tmp, p_tmp(1:kmx_n))
            end if
            w_abs(l) = w_tmp
          end if
        end if
      end do
    end do

    ! 4) Core wavefunction on absorber's linear-log mesh (corewf) and dipole/quadrupole integrals
    kmx_n = mt%kmx(1)
    dh = mt%hx_ll(1)
    allocate(cwfx(kmx_n), rpix(kmx_n), rid(kmx_n), cri(kmx_n), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    call phagen_atom_core_wf(mt%nz_type(1), 0_i32, ihole, 0.0_wp, mt%rx_ll(1:kmx_n, 1), &
                             kmx_n, cwfx, e_core_au, ierr)
    if (ierr /= MSSPEC_OK) return

    do i = 1_i32, kmx_n
      rpix(i) = cmplx(cwfx(i), 0.0_wp, kind=wp)
      rid(i) = rpix(i) * rpix(i) * mt%rx_ll(i, 1) / (mt%ll_alpha * mt%rx_ll(i, 1) + mt%ll_beta)
    end do
    call defint0_c(rid, dh, kmx_n, dx_norm, 1_i32)
    fnisx = sqrt(real(dx_norm, wp))
    do i = 1_i32, kmx_n
      rpix(i) = (mt%rx_ll(i, 1)**2) * rpix(i) / fnisx
    end do

    kx = kmx_n - 3_i32
    dmxx = (0.0_wp, 0.0_wp)
    do i = 1_i32, 2_i32
      if (l0i == 0_i32 .and. i == 1_i32) cycle
      np = l0i + (-1_i32)**i
      if (np < 0_i32 .or. np > lmaxt) cycle
      do na = 1_i32, kx
        rid(na) = rpix(na) * p_abs(na, np) * mt%rx_ll(na, 1) / &
                  (mt%ll_alpha * mt%rx_ll(na, 1) + mt%ll_beta)
      end do
      call integrcm_c(rid(1:kx), dh, kx, cri(1:kx), 1_i32)
      dmxx(i) = (cri(kx) / ramf_abs(np))**2 * real(l0i - 1_i32 + i, wp)
    end do

    if (l0i > 0_i32) then
      rad_out(1) = sqrt(dmxx(1) * xe / PI_PH / real(l0i, wp))
    end if
    rad_out(2) = sqrt(dmxx(2) * xe / PI_PH / real(l0i + 1_i32, wp))

    if (present(irreg_out)) then
      do i = 1_i32, 2_i32
        if (l0i == 0_i32 .and. i == 1_i32) cycle
        np = l0i + (-1_i32)**i
        if (np < 0_i32 .or. np > lmaxt) cycle
        if (abs(w_abs(np)) <= tiny(1.0_wp)) cycle
        do na = 1_i32, kx
          rid(na) = rpix(na) * p_abs(na, np) * mt%rx_ll(na, 1) / &
                    (mt%ll_alpha * mt%rx_ll(na, 1) + mt%ll_beta)
        end do
        call integrcm_c(rid(1:kx), dh, kx, cri(1:kx), 1_i32)
        do na = 1_i32, kx
          rid(na) = rpix(na) * chi_abs(na, np) * cri(na) * mt%rx_ll(na, 1) / &
                    (mt%ll_alpha * mt%rx_ll(na, 1) + mt%ll_beta)
        end do
        call defint0_c(rid(1:kx), dh, kx, g_outer, 1_i32)
        irreg_out(i) = -(2.0_wp / (PI_PH * w_abs(np))) * g_outer
      end do
    end if

    ! Quadrupole regular radial matrix elements (radialx)
    do na = 1_i32, kx
      rpix(na) = rpix(na) * mt%rx_ll(na, 1)
    end do
    qmxx = (0.0_wp, 0.0_wp)
    m = 0_i32
    do i = -2_i32, 2_i32, 2_i32
      m = m + 1_i32
      lf = l0i + i
      if (lf < 0_i32 .or. lf > lmaxt) cycle
      if (l0i == 0_i32 .and. lf == 0_i32) cycle ! E2 forbids 0 -> 0
      do na = 1_i32, kx
        rid(na) = rpix(na) * p_abs(na, lf) * mt%rx_ll(na, 1) / &
                  (mt%ll_alpha * mt%rx_ll(na, 1) + mt%ll_beta)
      end do
      call integrcm_c(rid(1:kx), dh, kx, cri(1:kx), 1_i32)
      qmxx(m) = (cri(kx) / ramf_abs(lf))**2
    end do
    rad_out(3) = sqrt(qmxx(1) * xe / PI_PH)
    rad_out(4) = sqrt(qmxx(2) * xe / PI_PH)
    rad_out(5) = sqrt(qmxx(3) * xe / PI_PH)
    ierr = MSSPEC_OK
  end subroutine phagen_compute

  subroutine phagen_compute_dirac(nat, n_types, coords_ang, z_atoms, groupn_1based, &
                                  rep_idx_1based, lmaxt, ihole, l0i, charelx_ex, &
                                  i_exc_pot, lmax_mode, use_nr_limit, e_kin_ry, gamma_ry, &
                                  ionicity_by_z, ovlpfac, &
                                  lmax_type_out, k_wave_out, tl_kappa_out, &
                                  rad_minus_out, rad_plus_out, vcon_out, eftr_out, ierr, &
                                  irreg_out, hydrogen_radius_ang, &
                                  mt_radius_ang_type, mt_radius_scale_type)
    ! Full muffin-tin Dirac scattering pipeline returning kappa-resolved T-matrix
    ! tl_kappa_out(1:2*lmaxt+1, 1:n_types) and dipole radial integrals (raw unconjugated).
    ! When use_nr_limit == 1, sets c_inv2 = 0.0 (exact non-relativistic Dirac limit).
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

    type(muffin_tin_t) :: mt
    real(wp), allocatable :: coords_bohr(:, :), cwfx(:)
    complex(wp), allocatable :: vx_ll(:, :), vxr_ll(:, :), bx_ll(:, :)
    complex(wp), allocatable :: sbf(:), dsbf(:), shf(:), dshf(:)
    complex(wp), allocatable :: p_tmp(:), q_tmp(:), r_abs(:, :), ramf_abs(:), rpix(:), rid(:), cri(:)
    complex(wp), allocatable :: chi_abs(:, :), w_abs(:)
    complex(wp) :: ev, k_rel, arg, ramf_tmp, tl_tmp, dx_norm, dmxx(2), w_tmp, g_outer
    real(wp) :: e_core_au, fnisx, dh, wt_z, cc(3), c_inv2
    integer(i32) :: irho, nedhlp, imvhl, na, l, ml, kmx_n, kx, i, np, alloc_stat
    integer(i32) :: lmax_na, lmax_abs_calc, nk_na, ik, kappa, nk_tot

    nk_tot = n_dirac_kappa(lmaxt)
    lmax_type_out = 0_i32
    k_wave_out = (0.0_wp, 0.0_wp)
    tl_kappa_out = (0.0_wp, 0.0_wp)
    rad_minus_out = (0.0_wp, 0.0_wp)
    rad_plus_out = (0.0_wp, 0.0_wp)
    vcon_out = (0.0_wp, 0.0_wp)
    eftr_out = 0.0_wp
    if (present(irreg_out)) irreg_out = (0.0_wp, 0.0_wp)

    if (nat < 2_i32 .or. n_types <= 0_i32 .or. lmaxt < 0_i32 .or. e_kin_ry <= 0.0_wp) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (lmax_mode < 0_i32 .or. lmax_mode > 2_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    select case (i_exc_pot)
    case (1_i32)
      irho = 0_i32; nedhlp = 0_i32; imvhl = 0_i32
    case (2_i32)
      irho = 2_i32; nedhlp = 1_i32; imvhl = 0_i32
    case (3_i32)
      irho = 2_i32; nedhlp = 0_i32; imvhl = 0_i32
    case (4_i32)
      irho = 2_i32; nedhlp = 1_i32; imvhl = 1_i32
    case (5_i32)
      irho = 2_i32; nedhlp = 0_i32; imvhl = 1_i32
    case default
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end select

    c_inv2 = merge(0.0_wp, C_RY_INV2, use_nr_limit /= 0_i32)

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
                          rep_idx_1based, ihole, charelx_ex, irho, i_exc_pot, &
                          ionicity_by_z, ovlpfac, mt, ierr, &
                          hydrogen_radius_ang=hydrogen_radius_ang, &
                          mt_radius_ang_type=mt_radius_ang_type, &
                          mt_radius_scale_type=mt_radius_scale_type)
    if (ierr /= MSSPEC_OK) return
    eftr_out = mt%eftr

    allocate(vx_ll(mt%rdx_max, n_types), vxr_ll(mt%rdx_max, n_types), &
             bx_ll(mt%rdx_max, n_types), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    call compute_vxc_and_vrel(mt, e_kin_ry, gamma_ry, irho, nedhlp, imvhl, &
                              vcon_out, vx_ll, vxr_ll, bx_ll, ierr)
    if (ierr /= MSSPEC_OK) return

    ev = cmplx(e_kin_ry, 0.0_wp, kind=wp) - vcon_out
    k_rel = sqrt(ev * (1.0_wp + ev * c_inv2))
    k_wave_out = k_rel / BOHR_K

    ml = max(lmaxt + 1_i32, 3_i32)
    allocate(sbf(ml), dsbf(ml), shf(ml), dshf(ml), &
             p_tmp(mt%rdx_max), q_tmp(mt%rdx_max), &
             r_abs(mt%rdx_max, 0:lmaxt), ramf_abs(0:lmaxt), &
             chi_abs(mt%rdx_max, 0:lmaxt), w_abs(0:lmaxt), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    r_abs = (0.0_wp, 0.0_wp)
    ramf_abs = (0.0_wp, 0.0_wp)
    chi_abs = (0.0_wp, 0.0_wp)
    w_abs = (0.0_wp, 0.0_wp)

    do na = 1_i32, n_types
      if (lmax_mode == 0_i32) then
        lmax_na = lmaxt
      else
        lmax_na = min(lmaxt, max(1_i32, int(sqrt(e_kin_ry) * mt%rs_type(na), i32) + 1_i32))
      end if
      lmax_type_out(na) = lmax_na
      lmax_abs_calc = lmax_na
      if (na == 1_i32) then
        lmax_abs_calc = min(lmaxt, max(lmax_na, l0i + 2_i32))
      end if
      nk_na = min(nk_tot, n_dirac_kappa(lmax_abs_calc))

      kmx_n = mt%kmx(na)
      arg = k_rel * mt%rs_type(na)
      call csbf_f90(arg, k_rel, ml, sbf, dsbf, ierr)
      if (ierr /= MSSPEC_OK) return
      call cshf2_f90(arg, k_rel, ml, shf, dshf, ierr)
      if (ierr /= MSSPEC_OK) return

      do ik = 1_i32, nk_na
        kappa = index_to_kappa(ik)
        l = kappa_to_l(kappa)
        call solve_dirac_radial_kappa(kappa, e_kin_ry, mt%rx_ll(1:kmx_n, na), &
                                      vx_ll(1:kmx_n, na), mt%nz_type(na), c_inv2, &
                                      k_rel, sbf(l + 1_i32), dsbf(l + 1_i32), &
                                      shf(l + 1_i32), dshf(l + 1_i32), &
                                      p_tmp(1:kmx_n), q_tmp(1:kmx_n), ramf_tmp, tl_tmp, ierr, &
                                      r_match=mt%rs_type(na), k_match=mt%kplx(na), v_con=vcon_out)
        if (ierr /= MSSPEC_OK) return
        if (l <= lmax_na) then
          tl_kappa_out(ik, na) = tl_tmp
        end if
        if (na == 1_i32 .and. kappa < 0_i32) then
          ! Store j = l + 1/2 radial wavefunction R(r) = P(r)/r for dipole integrals
          r_abs(1:kmx_n, l) = p_tmp(1:kmx_n) / mt%rx_ll(1:kmx_n, na)
          ramf_abs(l) = ramf_tmp
          if (present(irreg_out) .and. (l == l0i - 1_i32 .or. l == l0i + 1_i32)) then
            call solve_dirac_irreg_kappa(kappa, e_kin_ry, mt%rx_ll(1:kmx_n, na), &
                                         vx_ll(1:kmx_n, na), c_inv2, &
                                         shf(l + 1_i32), dshf(l + 1_i32), &
                                         mt%rs_type(na), mt%kplx(na), vcon_out, &
                                         p_tmp(1:kmx_n), q_tmp(1:kmx_n), &
                                         chi_abs(1:kmx_n, l), w_tmp, ierr)
            if (ierr /= MSSPEC_OK) return
            w_abs(l) = (1.0_wp + ev * c_inv2) * w_tmp
          end if
        end if
      end do
    end do

    kmx_n = mt%kmx(1)
    dh = mt%hx_ll(1)
    allocate(cwfx(kmx_n), rpix(kmx_n), rid(kmx_n), cri(kmx_n), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    call phagen_atom_core_wf(mt%nz_type(1), 0_i32, ihole, 0.0_wp, mt%rx_ll(1:kmx_n, 1), &
                             kmx_n, cwfx, e_core_au, ierr)
    if (ierr /= MSSPEC_OK) return

    do i = 1_i32, kmx_n
      rpix(i) = cmplx(cwfx(i), 0.0_wp, kind=wp)
      rid(i) = rpix(i) * rpix(i) * mt%rx_ll(i, 1) / (mt%ll_alpha * mt%rx_ll(i, 1) + mt%ll_beta)
    end do
    call defint0_c(rid, dh, kmx_n, dx_norm, 1_i32)
    fnisx = sqrt(real(dx_norm, wp))
    do i = 1_i32, kmx_n
      rpix(i) = (mt%rx_ll(i, 1)**2) * rpix(i) / fnisx
    end do

    kx = kmx_n - 3_i32
    dmxx = (0.0_wp, 0.0_wp)
    do i = 1_i32, 2_i32
      if (l0i == 0_i32 .and. i == 1_i32) cycle
      np = l0i + (-1_i32)**i
      if (np < 0_i32 .or. np > lmaxt) cycle
      do na = 1_i32, kx
        rid(na) = rpix(na) * r_abs(na, np) * mt%rx_ll(na, 1) / &
                  (mt%ll_alpha * mt%rx_ll(na, 1) + mt%ll_beta)
      end do
      call integrcm_c(rid(1:kx), dh, kx, cri(1:kx), 1_i32)
      dmxx(i) = (cri(kx) / ramf_abs(np)) * sqrt(k_rel / PI_PH)
    end do
    if (l0i > 0_i32) then
      rad_minus_out = dmxx(1)
    end if
    rad_plus_out = dmxx(2)
    if (present(irreg_out)) then
      do i = 1_i32, 2_i32
        if (l0i == 0_i32 .and. i == 1_i32) cycle
        np = l0i + (-1_i32)**i
        if (np < 0_i32 .or. np > lmaxt) cycle
        if (abs(w_abs(np)) <= tiny(1.0_wp)) cycle
        do na = 1_i32, kx
          rid(na) = rpix(na) * r_abs(na, np) * mt%rx_ll(na, 1) / &
                    (mt%ll_alpha * mt%rx_ll(na, 1) + mt%ll_beta)
        end do
        call integrcm_c(rid(1:kx), dh, kx, cri(1:kx), 1_i32)
        do na = 1_i32, kx
          rid(na) = rpix(na) * chi_abs(na, np) * cri(na) * mt%rx_ll(na, 1) / &
                    (mt%ll_alpha * mt%rx_ll(na, 1) + mt%ll_beta)
        end do
        call defint0_c(rid(1:kx), dh, kx, g_outer, 1_i32)
        irreg_out(i) = -(2.0_wp / (PI_PH * w_abs(np))) * g_outer
      end do
    end if
    ierr = MSSPEC_OK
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
    ! Full muffin-tin spin-polarized / magnetic Dirac scattering pipeline supporting
    ! per-type uniform exchange fields (b_xc_mode == 0, b_xc_type_ry in Ry) or radial
    ! LSDA exchange fields (b_xc_mode == 1, b_xc_type_ry = site moment in mu_B), plus
    ! non-collinear magnetization directions (theta_m_rad, phi_m_rad).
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

    type(muffin_tin_t) :: mt
    real(wp), allocatable :: coords_bohr(:, :), cwfx(:), b_prof(:), b_hs(:), b_prof_abs(:), w_ll(:)
    complex(wp), allocatable :: vx_ll(:, :), vxr_ll(:, :), bx_ll(:, :)
    complex(wp), allocatable :: sbf(:), dsbf(:), shf(:), dshf(:), t_loc(:, :), t_glob(:, :)
    complex(wp), allocatable :: p_tmp(:), q_tmp(:), r_abs(:, :), ramf_abs(:), rpix(:), rid(:), cri(:)
    complex(wp), allocatable :: sbf_abs(:), dsbf_abs(:), shf_abs(:), dshf_abs(:)
    integer(i32) :: kmx_abs, lmax_abs_mag
    complex(wp) :: ev, k_rel, arg, ramf_tmp, tl_tmp, dx_norm, dmxx(2)
    real(wp) :: e_core_au, fnisx, dh, wt_z, cc(3), c_inv2, b_val, db_dummy
    integer(i32) :: irho, nedhlp, imvhl, na, l, ml, kmx_n, kx, i, np, alloc_stat, kmax_n, j_ll
    integer(i32) :: i1, i2, i3, k_mt
    integer(i32) :: lmax_na, lmax_abs_calc, nk_na, ik, kappa, nk_tot, nch_na, nch_max

    nk_tot = n_dirac_kappa(lmaxt)
    nch_max = n_dirac_channels(lmaxt)
    lmax_type_out = 0_i32
    k_wave_out = (0.0_wp, 0.0_wp)
    tl_kappa_out = (0.0_wp, 0.0_wp)
    t_mat_mag_out = (0.0_wp, 0.0_wp)
    rad_minus_out = (0.0_wp, 0.0_wp)
    rad_plus_out = (0.0_wp, 0.0_wp)
    vcon_out = (0.0_wp, 0.0_wp)
    eftr_out = 0.0_wp

    if (nat < 2_i32 .or. n_types <= 0_i32 .or. lmaxt < 0_i32 .or. e_kin_ry <= 0.0_wp .or. &
        lmax_mode < 0_i32 .or. lmax_mode > 2_i32 .or. &
        (b_xc_mode /= 0_i32 .and. b_xc_mode /= 1_i32)) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    select case (i_exc_pot)
    case (1_i32)
      irho = 0_i32; nedhlp = 0_i32; imvhl = 0_i32
    case (2_i32)
      irho = 2_i32; nedhlp = 1_i32; imvhl = 0_i32
    case (3_i32)
      irho = 2_i32; nedhlp = 0_i32; imvhl = 0_i32
    case (4_i32)
      irho = 2_i32; nedhlp = 1_i32; imvhl = 1_i32
    case (5_i32)
      irho = 2_i32; nedhlp = 0_i32; imvhl = 1_i32
    case default
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end select

    c_inv2 = merge(0.0_wp, C_RY_INV2, use_nr_limit /= 0_i32)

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
                          rep_idx_1based, ihole, charelx_ex, irho, i_exc_pot, &
                          ionicity_by_z, ovlpfac, mt, ierr, &
                          hydrogen_radius_ang=hydrogen_radius_ang, &
                          mt_radius_ang_type=mt_radius_ang_type, &
                          mt_radius_scale_type=mt_radius_scale_type)
    if (ierr /= MSSPEC_OK) return
    eftr_out = mt%eftr

    allocate(vx_ll(mt%rdx_max, n_types), vxr_ll(mt%rdx_max, n_types), &
             bx_ll(mt%rdx_max, n_types), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    call compute_vxc_and_vrel(mt, e_kin_ry, gamma_ry, irho, nedhlp, imvhl, &
                              vcon_out, vx_ll, vxr_ll, bx_ll, ierr)
    if (ierr /= MSSPEC_OK) return

    ev = cmplx(e_kin_ry, 0.0_wp, kind=wp) - vcon_out
    k_rel = sqrt(ev * (1.0_wp + ev * c_inv2))
    k_wave_out = k_rel / BOHR_K

    ml = max(lmaxt + 1_i32, 3_i32)
    allocate(sbf(ml), dsbf(ml), shf(ml), dshf(ml), b_prof(mt%rdx_max), &
             p_tmp(mt%rdx_max), q_tmp(mt%rdx_max), &
             r_abs(mt%rdx_max, 0:lmaxt), ramf_abs(0:lmaxt), &
             t_loc(nch_max, nch_max), t_glob(nch_max, nch_max), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    r_abs = (0.0_wp, 0.0_wp)
    ramf_abs = (0.0_wp, 0.0_wp)

    do na = 1_i32, n_types
      if (lmax_mode == 0_i32) then
        lmax_na = lmaxt
      else
        lmax_na = min(lmaxt, max(1_i32, int(sqrt(e_kin_ry) * mt%rs_type(na), i32) + 1_i32))
      end if
      lmax_type_out(na) = lmax_na
      nch_na = n_dirac_channels(lmax_na)
      lmax_abs_calc = lmax_na
      if (na == 1_i32) lmax_abs_calc = min(lmaxt, max(lmax_na, l0i + 2_i32))
      nk_na = min(nk_tot, n_dirac_kappa(lmax_abs_calc))

      kmx_n = mt%kmx(na)
      arg = k_rel * mt%rs_type(na)
      call csbf_f90(arg, k_rel, ml, sbf, dsbf, ierr)
      if (ierr /= MSSPEC_OK) return
      call cshf2_f90(arg, k_rel, ml, shf, dshf, ierr)
      if (ierr /= MSSPEC_OK) return

      do ik = 1_i32, nk_na
        kappa = index_to_kappa(ik)
        l = kappa_to_l(kappa)
        call solve_dirac_radial_kappa(kappa, e_kin_ry, mt%rx_ll(1:kmx_n, na), &
                                      vx_ll(1:kmx_n, na), mt%nz_type(na), c_inv2, &
                                      k_rel, sbf(l + 1_i32), dsbf(l + 1_i32), &
                                      shf(l + 1_i32), dshf(l + 1_i32), &
                                      p_tmp(1:kmx_n), q_tmp(1:kmx_n), ramf_tmp, tl_tmp, ierr, &
                                      r_match=mt%rs_type(na), k_match=mt%kplx(na), v_con=vcon_out)
        if (ierr /= MSSPEC_OK) return
        if (l <= lmax_na) tl_kappa_out(ik, na) = tl_tmp
        if (na == 1_i32 .and. kappa < 0_i32) then
          r_abs(1:kmx_n, l) = p_tmp(1:kmx_n) / mt%rx_ll(1:kmx_n, na)
          ramf_abs(l) = ramf_tmp
        end if
      end do

      if (b_xc_mode == 1_i32) then
        kmax_n = mt%kmax(na)
        allocate(b_hs(kmax_n))
        call compute_lsda_bxc_radial(kmax_n, mt%r_hs(1:kmax_n, na), mt%rho_tot(1:kmax_n, na), &
                                     mt%rs_type(na), b_xc_type_ry(na), b_hs)
        ! Restrict interpolation stencil to strictly interior knots (r_hs <= r_mt)
        ! to avoid Gibbs overshoot across the step discontinuity at r_mt.
        k_mt = 0_i32
        do j_ll = 1_i32, kmax_n
          if (mt%r_hs(j_ll, na) <= mt%rs_type(na)) k_mt = j_ll
        end do
        b_prof(1:kmx_n) = 0.0_wp
        if (k_mt >= 3_i32) then
          do j_ll = 1_i32, kmx_n
            if (mt%rx_ll(j_ll, na) <= mt%rs_type(na)) then
              call phagen_nearest_1d(mt%r_hs(1:k_mt, na), k_mt, mt%rx_ll(j_ll, na), i1, i2, i3)
              call dinterp_real(mt%r_hs([i1, i2, i3], na), b_hs([i1, i2, i3]), 3_i32, &
                                mt%rx_ll(j_ll, na), b_val, db_dummy, .false.)
              b_prof(j_ll) = b_val
            end if
          end do
        end if
        deallocate(b_hs)
      else
        b_prof(1:kmx_n) = b_xc_type_ry(na)
      end if
      call solve_dirac_magnetic_site(kmx_n, mt%rx_ll(1:kmx_n, na), vx_ll(1:kmx_n, na), &
                                     b_prof(1:kmx_n), e_kin_ry, lmax_na, mt%nz_type(na), &
                                     c_inv2, sbf, dsbf, shf, dshf, t_loc, ierr, &
                                     r_match=mt%rs_type(na), k_match=mt%kplx(na), v_con=vcon_out)
      if (ierr /= MSSPEC_OK) return
      ! Negate phi_m_rad internally so callers taking conjg(t_mat_mag_out) recover
      ! +phi_m_rad in the MsSpec convention (unlike msspec_dirac_magnetic_tmatrix,
      ! which passes +phi_m_rad directly with no conjugation required).
      call rotate_dirac_tmatrix(lmax_na, theta_m_rad(na), -phi_m_rad(na), t_loc, t_glob, ierr)
      if (ierr /= MSSPEC_OK) return
      t_mat_mag_out(1:nch_na, 1:nch_na, na) = t_glob(1:nch_na, 1:nch_na)
      if (na == 1_i32 .and. present(irreg_mag_out)) then
        kmx_abs = kmx_n
        lmax_abs_mag = lmax_na
        allocate(b_prof_abs(kmx_abs), sbf_abs(ml), dsbf_abs(ml), shf_abs(ml), dshf_abs(ml))
        b_prof_abs = b_prof(1:kmx_abs)
        sbf_abs = sbf; dsbf_abs = dsbf; shf_abs = shf; dshf_abs = dshf
      end if
    end do

    kmx_n = mt%kmx(1)
    dh = mt%hx_ll(1)
    allocate(cwfx(kmx_n), rpix(kmx_n), rid(kmx_n), cri(kmx_n), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    call phagen_atom_core_wf(mt%nz_type(1), 0_i32, ihole, 0.0_wp, mt%rx_ll(1:kmx_n, 1), &
                             kmx_n, cwfx, e_core_au, ierr)
    if (ierr /= MSSPEC_OK) return

    do i = 1_i32, kmx_n
      rpix(i) = cmplx(cwfx(i), 0.0_wp, kind=wp)
      rid(i) = rpix(i) * rpix(i) * mt%rx_ll(i, 1) / (mt%ll_alpha * mt%rx_ll(i, 1) + mt%ll_beta)
    end do
    call defint0_c(rid, dh, kmx_n, dx_norm, 1_i32)
    fnisx = sqrt(real(dx_norm, wp))
    do i = 1_i32, kmx_n
      rpix(i) = (mt%rx_ll(i, 1)**2) * rpix(i) / fnisx
    end do

    kx = kmx_n - 3_i32
    dmxx = (0.0_wp, 0.0_wp)
    do i = 1_i32, 2_i32
      if (l0i == 0_i32 .and. i == 1_i32) cycle
      np = l0i + (-1_i32)**i
      if (np < 0_i32 .or. np > lmaxt) cycle
      do na = 1_i32, kx
        rid(na) = rpix(na) * r_abs(na, np) * mt%rx_ll(na, 1) / &
                  (mt%ll_alpha * mt%rx_ll(na, 1) + mt%ll_beta)
      end do
      call integrcm_c(rid(1:kx), dh, kx, cri(1:kx), 1_i32)
      dmxx(i) = (cri(kx) / ramf_abs(np)) * sqrt(k_rel / PI_PH)
    end do
    if (l0i > 0_i32) rad_minus_out = dmxx(1)
    rad_plus_out = dmxx(2)
    if (present(irreg_mag_out)) then
      allocate(w_ll(kx))
      do i = 1_i32, kx
        w_ll(i) = mt%rx_ll(i, 1) / (mt%ll_alpha * mt%rx_ll(i, 1) + mt%ll_beta)
      end do
      call compute_dirac_mag_irreg_site(kmx_abs, kx, dh, mt%rx_ll(1:kmx_abs, 1), w_ll, &
                                        rpix(1:kx), vx_ll(1:kmx_abs, 1), b_prof_abs, &
                                        e_kin_ry, lmax_abs_mag, l0i, mt%nz_type(1), c_inv2, &
                                        shf_abs, dshf_abs, mt%rs_type(1), mt%kplx(1), &
                                        vcon_out, theta_m_rad(1), -phi_m_rad(1), &
                                        irreg_mag_out, ierr)
      if (ierr /= MSSPEC_OK) return
    end if
    ierr = MSSPEC_OK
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
    ! Spin-polarized Dirac scattering from caller-supplied radial potentials
    ! (e.g., DFT/KKR spin-resolved potentials or SCF 3d white-line models).
    ! Allows any e_ry with abs(e_ry - v_con) > 1e-12 (including e_ry <= 0 below vacuum).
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
    if (use_nr_limit /= 0_i32) then
      c_inv2 = 0.0_wp
    else
      c_inv2 = C_RY_INV2
    end if

    k_rel = sqrt(ev * (1.0_wp + ev * c_inv2))
    k_wave_out = k_rel / BOHR_K

    ml = max(lmaxt + 1_i32, 3_i32)
    allocate(sbf(ml), dsbf(ml), shf(ml), dshf(ml), &
             t_loc(nch_max, nch_max), t_glob(nch_max, nch_max), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if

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

      ! Populate non-magnetic kappa-resolved baseline tl_kappa_out for diagnostics/fallback
      allocate(p_tmp(nr_ext), q_tmp(nr_ext), stat=alloc_stat)
      if (alloc_stat /= 0) then
        ierr = MSSPEC_ERR_ALLOC
        return
      end if
      if (na == 1_i32) then
        allocate(r_abs(nr_n, 0:lmaxt), ramf_abs(0:lmaxt), stat=alloc_stat)
        if (alloc_stat /= 0) then
          ierr = MSSPEC_ERR_ALLOC
          return
        end if
        r_abs = (0.0_wp, 0.0_wp)
        ramf_abs = (0.0_wp, 0.0_wp)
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
        if (na == 1_i32 .and. kappa < 0_i32) then
          r_abs(1:nr_n, l) = p_tmp(1:nr_n) / r_ext(1:nr_n)
          ramf_abs(l) = ramf_tmp
        end if
      end do
      deallocate(p_tmp, q_tmp)

      call solve_dirac_magnetic_site(nr_ext, r_ext, v_ext, b_ext, e_ry, lmaxt, z_types(na), &
                                     c_inv2, sbf, dsbf, shf, dshf, t_loc, ierr, &
                                     r_match=r_mt_bohr(na), k_match=nr_n, v_con=v_con)
      if (ierr /= MSSPEC_OK) return
      call rotate_dirac_tmatrix(lmaxt, theta_m_rad(na), -phi_m_rad(na), t_loc, t_glob, ierr)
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
                                          theta_m_rad(1_i32), -phi_m_rad(1_i32), &
                                          irreg_mag_out, ierr)
        if (ierr /= MSSPEC_OK) return
        deallocate(cwfx, rpix, rid, cri, w_grid, r_abs, ramf_abs)
      end if

      deallocate(r_ext, v_ext, b_ext)
    end do
    ierr = MSSPEC_OK
  end subroutine phagen_compute_dirac_from_potential

end module phagen_driver
