module phagen_driver
  ! Pure Fortran 2008+ in-memory phagen pipeline replacing the legacy F77 executable.
  ! Computes muffin-tin potential, XC self-energy, continuum T-matrix (tmatrix.tl),
  ! and dipole + quadrupole radial matrix elements (tmatrix.rad) directly in memory.
  use spec_kinds, only: wp, i32
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC
  use phagen_atomic, only: phagen_atom_core_wf
  use phagen_muffin_tin, only: muffin_tin_t, build_muffin_tin, ANTOAU_PHAGEN
  use phagen_xc, only: compute_vxc_and_vrel
  use phagen_scatter_f90, only: csbf_f90, cshf2_f90, defint0_c, integrcm_c, pgenll1m_f90
  implicit none
  private

  real(wp), parameter :: PI_PH = 3.141592653589793_wp
  real(wp), parameter :: BOHR_K = 0.52917715_wp

  public :: phagen_compute

contains

  subroutine phagen_compute(nat, n_types, coords_ang, z_atoms, groupn_1based, &
                            rep_idx_1based, lmaxt, ihole, l0i, charelx_ex, &
                            i_exc_pot, e_kin_ry, gamma_ry, ionicity_by_z, ovlpfac, &
                            k_wave_out, tl_out, rad_out, vcon_out, eftr_out, ierr)
    ! Runs the full pure Fortran 2008+ phagen pipeline for a single kinetic energy.
    ! Output conventions match MsSpec/phagen fort.35 (stmat) and fort.55 (regular dipole +
    ! quadrupole ME), unconjugated (same raw sign convention as tmatrix.tl / tmatrix.rad on disk).
    integer(i32), intent(in) :: nat, n_types, lmaxt, ihole, l0i, i_exc_pot
    integer(i32), intent(in) :: z_atoms(nat), groupn_1based(nat), rep_idx_1based(n_types)
    real(wp), intent(in) :: coords_ang(3, nat), e_kin_ry, gamma_ry, ovlpfac
    real(wp), intent(in) :: ionicity_by_z(0:100)
    logical, intent(in) :: charelx_ex
    complex(wp), intent(out) :: k_wave_out, tl_out(0:lmaxt, n_types)
    complex(wp), intent(out) :: rad_out(5), vcon_out
    real(wp), intent(out) :: eftr_out
    integer(i32), intent(out) :: ierr

    type(muffin_tin_t) :: mt
    real(wp), allocatable :: coords_bohr(:, :), cwfx(:)
    complex(wp), allocatable :: vx_ll(:, :), vxr_ll(:, :), bx_ll(:, :)
    complex(wp), allocatable :: sbf(:), dsbf(:), shf(:), dshf(:)
    complex(wp), allocatable :: p_tmp(:), p_abs(:, :), ramf_abs(:), rpix(:), rid(:), cri(:)
    complex(wp) :: ev, xe, arg, ramf_tmp, stmat_tmp, dx_norm, dmxx(2), qmxx(3)
    real(wp) :: e_core_au, fnisx, dh, wt_z, cc(3)
    integer(i32) :: irho, nedhlp, imvhl, na, l, ml, kmx_n, kx, i, m, np, lf, alloc_stat

    k_wave_out = (0.0_wp, 0.0_wp)
    tl_out = (0.0_wp, 0.0_wp)
    rad_out = (0.0_wp, 0.0_wp)
    vcon_out = (0.0_wp, 0.0_wp)
    eftr_out = 0.0_wp

    if (nat <= 0_i32 .or. n_types <= 0_i32 .or. lmaxt < 0_i32 .or. e_kin_ry <= 0.0_wp) then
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
                          ionicity_by_z, ovlpfac, mt, ierr)
    if (ierr /= MSSPEC_OK) return
    eftr_out = mt%eftr

    ! 2) Apply XC self-energy (vxc) and scalar-relativistic potential interpolation (vrel)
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
    xe = sqrt(ev)
    k_wave_out = xe / BOHR_K

    ! 3) Compute continuum T-matrix elements (smtxllm, non-relativistic branch matching relc='nr')
    ml = max(lmaxt + 1_i32, 3_i32)
    allocate(sbf(ml), dsbf(ml), shf(ml), dshf(ml), &
             p_tmp(mt%rdx_max), p_abs(mt%rdx_max, 0:lmaxt), ramf_abs(0:lmaxt), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    p_abs = (0.0_wp, 0.0_wp)
    ramf_abs = (0.0_wp, 0.0_wp)

    do na = 1_i32, n_types
      kmx_n = mt%kmx(na)
      arg = xe * mt%rs_type(na)
      call csbf_f90(arg, xe, ml, sbf, dsbf, ierr)
      if (ierr /= MSSPEC_OK) return
      call cshf2_f90(arg, xe, ml, shf, dshf, ierr)
      if (ierr /= MSSPEC_OK) return

      do l = 0_i32, lmaxt
        call pgenll1m_f90(l, e_kin_ry, mt%hx_ll(na), mt%rx_ll(1:kmx_n, na), &
                          vx_ll(1:kmx_n, na), kmx_n, mt%kplx(na), mt%rs_type(na), &
                          xe, mt%ll_alpha, mt%ll_beta, &
                          sbf(l + 1_i32), dsbf(l + 1_i32), shf(l + 1_i32), dshf(l + 1_i32), &
                          p_tmp(1:kmx_n), ramf_tmp, stmat_tmp)
        tl_out(l, na) = stmat_tmp
        if (na == 1_i32) then
          p_abs(1:kmx_n, l) = p_tmp(1:kmx_n)
          ramf_abs(l) = ramf_tmp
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

end module phagen_driver
