module spec_ped_capi
  use, intrinsic :: iso_c_binding, only: c_int32_t, c_double, c_double_complex
  use spec_kinds, only: wp, i32
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG
  use spec_types, only: cluster_t, tmatrix_t, ped_request_t
  use spec_propagator, only: build_tg_matrix
  use spec_eig, only: spectral_radius_power
  use spec_ped, only: compute_ped_scan
  use spec_ped_dirac, only: compute_ped_dirac_scan
  use spec_xas, only: compute_xas_point
  use spec_xas_dirac, only: compute_xas_dirac_point
  use spec_leed, only: compute_leed_scan
  use spec_aed, only: compute_aed_scan
  use spec_propagator_dirac, only: dirac_tmatrix_t
  use phagen_scatter_f90, only: solve_radial_phase_shifts
  use phagen_scatter_dirac, only: C_RY_INV2, solve_dirac_phase_shifts_uniform, &
                                  solve_dirac_magnetic_tmatrix_uniform
  use phagen_driver, only: phagen_compute, phagen_compute_dirac, phagen_compute_dirac_magnetic
  use phagen_xc, only: compute_lsda_bxc_radial
  use spec_spin_angular, only: n_dirac_channels
  implicit none
  private

  public :: msspec_ped_scan
  public :: msspec_ped_dirac_scan
  public :: msspec_xas_point
  public :: msspec_xas_dirac_point
  public :: msspec_leed_scan
  public :: msspec_aed_scan
  public :: msspec_eig_spectral_radius
  public :: msspec_radial_phase_shifts
  public :: msspec_dirac_phase_shifts
  public :: msspec_phagen_compute
  public :: msspec_phagen_compute_dirac
  public :: msspec_dirac_magnetic_tmatrix
  public :: msspec_lsda_bxc_profile
  public :: msspec_phagen_compute_dirac_magnetic
  public :: msspec_ped_dirac_mag_scan
  public :: msspec_xas_dirac_mag_point

contains

  function msspec_ped_scan( &
      n_atoms, absorber_idx, coords, atom_type, uj2, z_surf, &
      n_types, lmax_global, lmax_type, k_re, k_im, ipotc, tl_flat, &
      li, lf1, lf2, istep_lf, ipol, imod, imfp, algorithm, n_scat, &
      i_ren, n_ren, ren_omega_re, ren_omega_im, ce_ngr, ra_cutoff, &
      legacy_compat, idwsph, iatts, &
      e_kin, e_photon, v_int, xmfp0, th_lum_deg, ph_lum_deg, th0_deg, ph0_deg, &
      scan_is_theta, rad_minus_re, rad_minus_im, rad_plus_re, rad_plus_im, &
      n_pts, theta_deg, phi_deg, direct_out, cross_out) &
      bind(C, name="msspec_ped_scan") result(ierr)
    integer(c_int32_t), value, intent(in) :: n_atoms, absorber_idx
    real(c_double), intent(in) :: coords(3, n_atoms)
    integer(c_int32_t), intent(in) :: atom_type(n_atoms)
    real(c_double), intent(in) :: uj2(n_atoms)
    real(c_double), value, intent(in) :: z_surf
    integer(c_int32_t), value, intent(in) :: n_types, lmax_global, ipotc
    integer(c_int32_t), intent(in) :: lmax_type(n_types)
    real(c_double), value, intent(in) :: k_re, k_im
    complex(c_double_complex), intent(in) :: tl_flat(lmax_global + 1_c_int32_t, n_types)
    integer(c_int32_t), value, intent(in) :: li, lf1, lf2, istep_lf, ipol, imod, imfp
    integer(c_int32_t), value, intent(in) :: algorithm, n_scat, i_ren, n_ren, ce_ngr, ra_cutoff
    real(c_double), value, intent(in) :: ren_omega_re, ren_omega_im
    integer(c_int32_t), value, intent(in) :: legacy_compat, idwsph, iatts
    real(c_double), value, intent(in) :: e_kin, e_photon, v_int, xmfp0
    real(c_double), value, intent(in) :: th_lum_deg, ph_lum_deg, th0_deg, ph0_deg
    integer(c_int32_t), value, intent(in) :: scan_is_theta
    real(c_double), value, intent(in) :: rad_minus_re, rad_minus_im, rad_plus_re, rad_plus_im
    integer(c_int32_t), value, intent(in) :: n_pts
    real(c_double), intent(in) :: theta_deg(n_pts), phi_deg(n_pts)
    real(c_double), intent(out) :: direct_out(n_pts), cross_out(n_pts)
    integer(c_int32_t) :: ierr

    type(cluster_t) :: clu
    type(tmatrix_t) :: tmat
    type(ped_request_t) :: req

    if (n_pts > 0_i32) then
      direct_out = 0.0_c_double
      cross_out = 0.0_c_double
    end if
    if (n_atoms <= 0_i32 .or. n_types <= 0_i32 .or. n_pts <= 0_i32 .or. &
        absorber_idx < 1_i32 .or. absorber_idx > n_atoms .or. &
        lmax_global < 0_i32 .or. istep_lf <= 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (any(atom_type < 1_i32 .or. atom_type > n_types) .or. &
        any(lmax_type < 0_i32 .or. lmax_type > lmax_global)) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    clu%n_atoms = n_atoms
    clu%absorber_idx = absorber_idx
    clu%z_surf = z_surf
    allocate(clu%coords(3, n_atoms), clu%atom_type(n_atoms), clu%uj2(n_atoms))
    clu%coords = coords
    clu%atom_type = atom_type
    clu%uj2 = uj2

    tmat%n_types = n_types
    tmat%lmax_global = lmax_global
    tmat%k_wave = cmplx(k_re, k_im, kind=wp)
    tmat%ipotc = ipotc
    allocate(tmat%lmax_type(n_types), tmat%tl(0:lmax_global, n_types))
    tmat%lmax_type = lmax_type
    tmat%tl(0:lmax_global, 1:n_types) = tl_flat(1:(lmax_global + 1_c_int32_t), 1:n_types)

    req%li = li
    req%lf1 = lf1
    req%lf2 = lf2
    req%istep_lf = istep_lf
    req%ipol = ipol
    req%imod = imod
    req%imfp = imfp
    req%algorithm = algorithm
    req%n_scat = n_scat
    req%i_ren = i_ren
    req%n_ren = n_ren
    req%ren_omega = cmplx(ren_omega_re, ren_omega_im, kind=wp)
    req%ce_ngr = ce_ngr
    req%ra_cutoff = ra_cutoff
    req%legacy_compat = legacy_compat
    req%idwsph = idwsph
    req%iatts = iatts
    req%e_kin = e_kin
    req%e_photon = e_photon
    req%v_int = v_int
    req%xmfp0 = xmfp0
    req%th_lum_deg = th_lum_deg
    req%ph_lum_deg = ph_lum_deg
    req%th0_deg = th0_deg
    req%ph0_deg = ph0_deg
    req%scan_is_theta = scan_is_theta
    req%rad_minus = cmplx(rad_minus_re, rad_minus_im, kind=wp)
    req%rad_plus = cmplx(rad_plus_re, rad_plus_im, kind=wp)

    call compute_ped_scan(clu, tmat, req, theta_deg, phi_deg, direct_out, cross_out, ierr)
  end function msspec_ped_scan

  function msspec_eig_spectral_radius( &
      n_atoms, absorber_idx, coords, atom_type, &
      n_types, lmax_global, lmax_type, k_re, k_im, tl_flat, &
      legacy_compat, max_iter, tol, rho_out, n_iter_out) &
      bind(C, name="msspec_eig_spectral_radius") result(ierr)
    integer(c_int32_t), value, intent(in) :: n_atoms, absorber_idx
    real(c_double), intent(in) :: coords(3, n_atoms)
    integer(c_int32_t), intent(in) :: atom_type(n_atoms)
    integer(c_int32_t), value, intent(in) :: n_types, lmax_global, legacy_compat, max_iter
    integer(c_int32_t), intent(in) :: lmax_type(n_types)
    real(c_double), value, intent(in) :: k_re, k_im, tol
    complex(c_double_complex), intent(in) :: tl_flat(lmax_global + 1_c_int32_t, n_types)
    real(c_double), intent(out) :: rho_out
    integer(c_int32_t), intent(out) :: n_iter_out
    integer(c_int32_t) :: ierr

    type(cluster_t) :: clu
    type(tmatrix_t) :: tmat
    complex(wp), allocatable :: tg_mat(:, :)
    integer(i32), allocatable :: offsets(:)

    rho_out = 0.0_c_double
    n_iter_out = 0_c_int32_t
    if (n_atoms <= 0_i32 .or. n_types <= 0_i32 .or. max_iter <= 0_i32 .or. &
        absorber_idx < 1_i32 .or. absorber_idx > n_atoms .or. &
        lmax_global < 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (any(atom_type < 1_i32 .or. atom_type > n_types) .or. &
        any(lmax_type < 0_i32 .or. lmax_type > lmax_global)) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    clu%n_atoms = n_atoms
    clu%absorber_idx = absorber_idx
    allocate(clu%coords(3, n_atoms), clu%atom_type(n_atoms))
    clu%coords = coords
    clu%atom_type = atom_type

    tmat%n_types = n_types
    tmat%lmax_global = lmax_global
    tmat%k_wave = cmplx(k_re, k_im, kind=wp)
    allocate(tmat%lmax_type(n_types), tmat%tl(0:lmax_global, n_types))
    tmat%lmax_type = lmax_type
    tmat%tl(0:lmax_global, 1:n_types) = tl_flat(1:(lmax_global + 1_c_int32_t), 1:n_types)

    call build_tg_matrix(clu, tmat, tmat%k_wave, legacy_compat, tg_mat, offsets, ierr)
    if (ierr /= MSSPEC_OK) return

    call spectral_radius_power(tg_mat, max_iter, tol, rho_out, n_iter_out, ierr)
  end function msspec_eig_spectral_radius

  function msspec_radial_phase_shifts(nr, r_mesh, v_pot_ry, e_kin_ry, lmax, delta_out, tl_out) &
      bind(C, name="msspec_radial_phase_shifts") result(ierr)
    integer(c_int32_t), value, intent(in) :: nr, lmax
    real(c_double), intent(in) :: r_mesh(nr), v_pot_ry(nr)
    real(c_double), value, intent(in) :: e_kin_ry
    real(c_double), intent(out) :: delta_out(lmax + 1_c_int32_t)
    complex(c_double_complex), intent(out) :: tl_out(lmax + 1_c_int32_t)
    integer(c_int32_t) :: ierr

    if (lmax < 0_c_int32_t) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    delta_out = 0.0_c_double
    tl_out = (0.0_c_double, 0.0_c_double)
    call solve_radial_phase_shifts(r_mesh, v_pot_ry, e_kin_ry, lmax, delta_out, tl_out, ierr)
  end function msspec_radial_phase_shifts

  function msspec_phagen_compute( &
      n_atoms, n_types, coords_ang, z_atoms, groupn_1based, rep_idx_1based, &
      lmaxt, ihole, l0i, charelx_ex, i_exc_pot, i_relc, lmax_mode, &
      e_kin_ry, gamma_ry, ionicity_by_z, ovlpfac, &
      lmax_type_out, k_re_out, k_im_out, tl_out, rad_out, &
      vcon_re_out, vcon_im_out, eftr_out) &
      bind(C, name="msspec_phagen_compute") result(ierr)
    integer(c_int32_t), value, intent(in) :: n_atoms, n_types, lmaxt, ihole, l0i
    integer(c_int32_t), value, intent(in) :: charelx_ex, i_exc_pot, i_relc, lmax_mode
    real(c_double), intent(in) :: coords_ang(3, n_atoms), ionicity_by_z(101)
    integer(c_int32_t), intent(in) :: z_atoms(n_atoms), groupn_1based(n_atoms)
    integer(c_int32_t), intent(in) :: rep_idx_1based(n_types)
    real(c_double), value, intent(in) :: e_kin_ry, gamma_ry, ovlpfac
    integer(c_int32_t), intent(out) :: lmax_type_out(n_types)
    real(c_double), intent(out) :: k_re_out, k_im_out
    complex(c_double_complex), intent(out) :: tl_out(lmaxt + 1_c_int32_t, n_types)
    complex(c_double_complex), intent(out) :: rad_out(5)
    real(c_double), intent(out) :: vcon_re_out, vcon_im_out, eftr_out
    integer(c_int32_t) :: ierr

    complex(wp) :: k_wave, vcon
    real(wp) :: ion_arr(0:100)
    logical :: charelx_flag

    k_re_out = 0.0_c_double
    k_im_out = 0.0_c_double
    rad_out = (0.0_c_double, 0.0_c_double)
    vcon_re_out = 0.0_c_double
    vcon_im_out = 0.0_c_double
    eftr_out = 0.0_c_double
    if (n_types > 0_i32) lmax_type_out = 0_c_int32_t
    if (lmaxt >= 0_i32 .and. n_types > 0_i32) tl_out = (0.0_c_double, 0.0_c_double)
    if (n_atoms <= 0_i32 .or. n_types <= 0_i32 .or. lmaxt < 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    ion_arr(0:100) = ionicity_by_z(1:101)
    charelx_flag = (charelx_ex /= 0_c_int32_t)

    call phagen_compute(n_atoms, n_types, coords_ang, z_atoms, groupn_1based, rep_idx_1based, &
                        lmaxt, ihole, l0i, charelx_flag, i_exc_pot, i_relc, lmax_mode, &
                        e_kin_ry, gamma_ry, ion_arr, ovlpfac, &
                        lmax_type_out, k_wave, tl_out, rad_out, vcon, eftr_out, ierr)
    if (ierr /= MSSPEC_OK) return

    k_re_out = real(k_wave, kind=c_double)
    k_im_out = aimag(k_wave)
    vcon_re_out = real(vcon, kind=c_double)
    vcon_im_out = aimag(vcon)
  end function msspec_phagen_compute

  function msspec_xas_point( &
      n_atoms, absorber_idx, coords, atom_type, uj2, z_surf, &
      n_types, lmax_global, lmax_type, k_re, k_im, ipotc, tl_flat, &
      li, lf1, lf2, istep_lf, imfp, algorithm, n_scat, &
      i_ren, n_ren, ren_omega_re, ren_omega_im, ce_ngr, ra_cutoff, &
      legacy_compat, e_kin, e_photon, v_int, xmfp0, &
      rad_minus_re, rad_minus_im, rad_plus_re, rad_plus_im, &
      pol_mode, pol_vec, sigma_out, sigma0_out) &
      bind(C, name="msspec_xas_point") result(ierr)
    integer(c_int32_t), value, intent(in) :: n_atoms, absorber_idx
    real(c_double), intent(in) :: coords(3, n_atoms), uj2(n_atoms)
    integer(c_int32_t), intent(in) :: atom_type(n_atoms)
    real(c_double), value, intent(in) :: z_surf
    integer(c_int32_t), value, intent(in) :: n_types, lmax_global, ipotc
    integer(c_int32_t), intent(in) :: lmax_type(n_types)
    real(c_double), value, intent(in) :: k_re, k_im
    complex(c_double_complex), intent(in) :: tl_flat(lmax_global + 1_c_int32_t, n_types)
    integer(c_int32_t), value, intent(in) :: li, lf1, lf2, istep_lf, imfp
    integer(c_int32_t), value, intent(in) :: algorithm, n_scat, i_ren, n_ren, ce_ngr, ra_cutoff
    real(c_double), value, intent(in) :: ren_omega_re, ren_omega_im
    integer(c_int32_t), value, intent(in) :: legacy_compat, pol_mode
    real(c_double), value, intent(in) :: e_kin, e_photon, v_int, xmfp0
    real(c_double), value, intent(in) :: rad_minus_re, rad_minus_im, rad_plus_re, rad_plus_im
    complex(c_double_complex), intent(in) :: pol_vec(3)
    real(c_double), intent(out) :: sigma_out, sigma0_out
    integer(c_int32_t) :: ierr

    type(cluster_t) :: clu
    type(tmatrix_t) :: tmat
    type(ped_request_t) :: req

    sigma_out = 0.0_c_double
    sigma0_out = 0.0_c_double
    if (n_atoms <= 0_i32 .or. n_types <= 0_i32 .or. &
        absorber_idx < 1_i32 .or. absorber_idx > n_atoms .or. &
        lmax_global < 0_i32 .or. istep_lf <= 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (any(atom_type < 1_i32 .or. atom_type > n_types) .or. &
        any(lmax_type < 0_i32 .or. lmax_type > lmax_global)) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    clu%n_atoms = n_atoms
    clu%absorber_idx = absorber_idx
    clu%z_surf = z_surf
    allocate(clu%coords(3, n_atoms), clu%atom_type(n_atoms), clu%uj2(n_atoms))
    clu%coords = coords
    clu%atom_type = atom_type
    clu%uj2 = uj2

    tmat%n_types = n_types
    tmat%lmax_global = lmax_global
    tmat%k_wave = cmplx(k_re, k_im, kind=wp)
    tmat%ipotc = ipotc
    allocate(tmat%lmax_type(n_types), tmat%tl(0:lmax_global, n_types))
    tmat%lmax_type = lmax_type
    tmat%tl(0:lmax_global, 1:n_types) = tl_flat(1:(lmax_global + 1_c_int32_t), 1:n_types)

    req%li = li
    req%lf1 = lf1
    req%lf2 = lf2
    req%istep_lf = istep_lf
    req%imfp = imfp
    req%algorithm = algorithm
    req%n_scat = n_scat
    req%i_ren = i_ren
    req%n_ren = n_ren
    req%ren_omega = cmplx(ren_omega_re, ren_omega_im, kind=wp)
    req%ce_ngr = ce_ngr
    req%ra_cutoff = ra_cutoff
    req%legacy_compat = legacy_compat
    req%e_kin = e_kin
    req%e_photon = e_photon
    req%v_int = v_int
    req%xmfp0 = xmfp0
    req%rad_minus = cmplx(rad_minus_re, rad_minus_im, kind=wp)
    req%rad_plus = cmplx(rad_plus_re, rad_plus_im, kind=wp)

    call compute_xas_point(clu, tmat, req, pol_mode, pol_vec, sigma_out, sigma0_out, ierr)
  end function msspec_xas_point

  function msspec_leed_scan( &
      n_atoms, coords, atom_type, z_surf, &
      n_types, lmax_global, lmax_type, k_re, k_im, ipotc, tl_flat, &
      th_in_deg, ph_in_deg, algorithm, n_scat, imfp, iatts, &
      e_kin, v_int, xmfp0, legacy_compat, &
      n_pts, th_out_deg, ph_out_deg, amp_re_out, amp_im_out, intensity_out) &
      bind(C, name="msspec_leed_scan") result(ierr)
    integer(c_int32_t), value, intent(in) :: n_atoms, n_types, lmax_global, ipotc
    real(c_double), intent(in) :: coords(3, n_atoms)
    integer(c_int32_t), intent(in) :: atom_type(n_atoms), lmax_type(n_types)
    real(c_double), value, intent(in) :: z_surf, k_re, k_im
    complex(c_double_complex), intent(in) :: tl_flat(lmax_global + 1_c_int32_t, n_types)
    real(c_double), value, intent(in) :: th_in_deg, ph_in_deg, e_kin, v_int, xmfp0
    integer(c_int32_t), value, intent(in) :: algorithm, n_scat, imfp, iatts, legacy_compat, n_pts
    real(c_double), intent(in) :: th_out_deg(n_pts), ph_out_deg(n_pts)
    real(c_double), intent(out) :: amp_re_out(n_pts), amp_im_out(n_pts), intensity_out(n_pts)
    integer(c_int32_t) :: ierr

    type(cluster_t) :: clu
    type(tmatrix_t) :: tmat

    if (n_pts > 0_i32) then
      amp_re_out = 0.0_c_double
      amp_im_out = 0.0_c_double
      intensity_out = 0.0_c_double
    end if
    if (n_atoms <= 0_i32 .or. n_types <= 0_i32 .or. n_pts <= 0_i32 .or. &
        lmax_global < 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (any(atom_type < 1_i32 .or. atom_type > n_types) .or. &
        any(lmax_type < 0_i32 .or. lmax_type > lmax_global)) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    clu%n_atoms = n_atoms
    clu%absorber_idx = 1_i32
    clu%z_surf = z_surf
    allocate(clu%coords(3, n_atoms), clu%atom_type(n_atoms))
    clu%coords = coords
    clu%atom_type = atom_type

    tmat%n_types = n_types
    tmat%lmax_global = lmax_global
    tmat%k_wave = cmplx(k_re, k_im, kind=wp)
    tmat%ipotc = ipotc
    allocate(tmat%lmax_type(n_types), tmat%tl(0:lmax_global, n_types))
    tmat%lmax_type = lmax_type
    tmat%tl(0:lmax_global, 1:n_types) = tl_flat(1:(lmax_global + 1_c_int32_t), 1:n_types)

    call compute_leed_scan(clu, tmat, th_in_deg, ph_in_deg, algorithm, n_scat, &
                           imfp, iatts, e_kin, v_int, xmfp0, legacy_compat, &
                           th_out_deg, ph_out_deg, amp_re_out, amp_im_out, intensity_out, ierr)
  end function msspec_leed_scan

  function msspec_aed_scan( &
      n_atoms, absorber_idx, coords, atom_type, uj2, z_surf, &
      n_types, lmax_global, lmax_type, k_re, k_im, ipotc, tl_flat, &
      l_emit, amp_emit_re, amp_emit_im, imfp, algorithm, n_scat, &
      i_ren, n_ren, ren_omega_re, ren_omega_im, ce_ngr, ra_cutoff, &
      legacy_compat, idwsph, iatts, e_kin, v_int, xmfp0, &
      n_pts, theta_deg, phi_deg, direct_out, cross_out) &
      bind(C, name="msspec_aed_scan") result(ierr)
    integer(c_int32_t), value, intent(in) :: n_atoms, absorber_idx, n_types, lmax_global, ipotc
    real(c_double), intent(in) :: coords(3, n_atoms), uj2(n_atoms)
    integer(c_int32_t), intent(in) :: atom_type(n_atoms), lmax_type(n_types)
    real(c_double), value, intent(in) :: z_surf, k_re, k_im
    complex(c_double_complex), intent(in) :: tl_flat(lmax_global + 1_c_int32_t, n_types)
    integer(c_int32_t), value, intent(in) :: l_emit, imfp, algorithm, n_scat
    integer(c_int32_t), value, intent(in) :: i_ren, n_ren, ce_ngr, ra_cutoff
    integer(c_int32_t), value, intent(in) :: legacy_compat, idwsph, iatts, n_pts
    real(c_double), value, intent(in) :: amp_emit_re, amp_emit_im
    real(c_double), value, intent(in) :: ren_omega_re, ren_omega_im, e_kin, v_int, xmfp0
    real(c_double), intent(in) :: theta_deg(n_pts), phi_deg(n_pts)
    real(c_double), intent(out) :: direct_out(n_pts), cross_out(n_pts)
    integer(c_int32_t) :: ierr

    type(cluster_t) :: clu
    type(tmatrix_t) :: tmat
    type(ped_request_t) :: req

    if (n_pts > 0_i32) then
      direct_out = 0.0_c_double
      cross_out = 0.0_c_double
    end if
    if (n_atoms <= 0_i32 .or. n_types <= 0_i32 .or. n_pts <= 0_i32 .or. &
        absorber_idx < 1_i32 .or. absorber_idx > n_atoms .or. &
        lmax_global < 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (any(atom_type < 1_i32 .or. atom_type > n_types) .or. &
        any(lmax_type < 0_i32 .or. lmax_type > lmax_global)) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    clu%n_atoms = n_atoms
    clu%absorber_idx = absorber_idx
    clu%z_surf = z_surf
    allocate(clu%coords(3, n_atoms), clu%atom_type(n_atoms), clu%uj2(n_atoms))
    clu%coords = coords
    clu%atom_type = atom_type
    clu%uj2 = uj2

    tmat%n_types = n_types
    tmat%lmax_global = lmax_global
    tmat%k_wave = cmplx(k_re, k_im, kind=wp)
    tmat%ipotc = ipotc
    allocate(tmat%lmax_type(n_types), tmat%tl(0:lmax_global, n_types))
    tmat%lmax_type = lmax_type
    tmat%tl(0:lmax_global, 1:n_types) = tl_flat(1:(lmax_global + 1_c_int32_t), 1:n_types)

    req%imfp = imfp
    req%algorithm = algorithm
    req%n_scat = n_scat
    req%i_ren = i_ren
    req%n_ren = n_ren
    req%ren_omega = cmplx(ren_omega_re, ren_omega_im, kind=wp)
    req%ce_ngr = ce_ngr
    req%ra_cutoff = ra_cutoff
    req%legacy_compat = legacy_compat
    req%idwsph = idwsph
    req%iatts = iatts
    req%e_kin = e_kin
    req%v_int = v_int
    req%xmfp0 = xmfp0

    call compute_aed_scan(clu, tmat, req, l_emit, cmplx(amp_emit_re, amp_emit_im, kind=wp), &
                          theta_deg, phi_deg, direct_out, cross_out, ierr)
  end function msspec_aed_scan

  function msspec_dirac_phase_shifts(nr, r_mesh, v_pot_ry, e_kin_ry, lmax, z_nuc, &
                                     use_nr_limit, delta_out, tl_out) &
      bind(C, name="msspec_dirac_phase_shifts") result(ierr)
    integer(c_int32_t), value, intent(in) :: nr, lmax, z_nuc, use_nr_limit
    real(c_double), intent(in) :: r_mesh(nr), v_pot_ry(nr)
    real(c_double), value, intent(in) :: e_kin_ry
    real(c_double), intent(out) :: delta_out(2_c_int32_t * lmax + 1_c_int32_t)
    complex(c_double_complex), intent(out) :: tl_out(2_c_int32_t * lmax + 1_c_int32_t)
    integer(c_int32_t) :: ierr
    real(wp) :: c_inv2

    if (lmax < 0_c_int32_t) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    delta_out = 0.0_c_double
    tl_out = (0.0_c_double, 0.0_c_double)
    c_inv2 = merge(0.0_wp, C_RY_INV2, use_nr_limit /= 0_c_int32_t)
    call solve_dirac_phase_shifts_uniform(nr, r_mesh, v_pot_ry, e_kin_ry, lmax, z_nuc, &
                                          c_inv2, delta_out, tl_out, ierr)
  end function msspec_dirac_phase_shifts

  function msspec_phagen_compute_dirac( &
      n_atoms, n_types, coords_ang, z_atoms, groupn_1based, rep_idx_1based, &
      lmaxt, ihole, l0i, charelx_ex, i_exc_pot, lmax_mode, use_nr_limit, &
      e_kin_ry, gamma_ry, ionicity_by_z, ovlpfac, &
      lmax_type_out, k_re_out, k_im_out, tl_kappa_out, &
      rad_minus_re, rad_minus_im, rad_plus_re, rad_plus_im, &
      vcon_re_out, vcon_im_out, eftr_out) &
      bind(C, name="msspec_phagen_compute_dirac") result(ierr)
    integer(c_int32_t), value, intent(in) :: n_atoms, n_types, lmaxt, ihole, l0i
    integer(c_int32_t), value, intent(in) :: charelx_ex, i_exc_pot, lmax_mode, use_nr_limit
    real(c_double), intent(in) :: coords_ang(3, n_atoms), ionicity_by_z(101)
    integer(c_int32_t), intent(in) :: z_atoms(n_atoms), groupn_1based(n_atoms)
    integer(c_int32_t), intent(in) :: rep_idx_1based(n_types)
    real(c_double), value, intent(in) :: e_kin_ry, gamma_ry, ovlpfac
    integer(c_int32_t), intent(out) :: lmax_type_out(n_types)
    real(c_double), intent(out) :: k_re_out, k_im_out, vcon_re_out, vcon_im_out, eftr_out
    real(c_double), intent(out) :: rad_minus_re, rad_minus_im, rad_plus_re, rad_plus_im
    complex(c_double_complex), intent(out) :: tl_kappa_out(2_c_int32_t * lmaxt + 1_c_int32_t, n_types)
    integer(c_int32_t) :: ierr

    real(wp) :: ion_arr(0:100)
    complex(wp) :: k_wave, rad_m, rad_p, vcon
    logical :: charelx_flag

    k_re_out = 0.0_c_double
    k_im_out = 0.0_c_double
    rad_minus_re = 0.0_c_double
    rad_minus_im = 0.0_c_double
    rad_plus_re = 0.0_c_double
    rad_plus_im = 0.0_c_double
    vcon_re_out = 0.0_c_double
    vcon_im_out = 0.0_c_double
    eftr_out = 0.0_c_double
    if (n_types > 0_i32) lmax_type_out = 0_c_int32_t
    if (lmaxt >= 0_i32 .and. n_types > 0_i32) tl_kappa_out = (0.0_c_double, 0.0_c_double)
    if (n_atoms <= 0_i32 .or. n_types <= 0_i32 .or. lmaxt < 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    ion_arr(0:100) = ionicity_by_z(1:101)
    charelx_flag = (charelx_ex /= 0_c_int32_t)

    call phagen_compute_dirac(n_atoms, n_types, coords_ang, z_atoms, groupn_1based, &
                              rep_idx_1based, lmaxt, ihole, l0i, charelx_flag, &
                              i_exc_pot, lmax_mode, use_nr_limit, e_kin_ry, gamma_ry, &
                              ion_arr, ovlpfac, lmax_type_out, k_wave, tl_kappa_out, &
                              rad_m, rad_p, vcon, eftr_out, ierr)
    if (ierr /= MSSPEC_OK) return

    k_re_out = real(k_wave, kind=c_double)
    k_im_out = aimag(k_wave)
    rad_minus_re = real(rad_m, kind=c_double)
    rad_minus_im = aimag(rad_m)
    rad_plus_re = real(rad_p, kind=c_double)
    rad_plus_im = aimag(rad_p)
    vcon_re_out = real(vcon, kind=c_double)
    vcon_im_out = aimag(vcon)
  end function msspec_phagen_compute_dirac

  function msspec_ped_dirac_scan( &
      n_atoms, absorber_idx, coords, atom_type, uj2, z_surf, &
      n_types, lmax_global, lmax_type, k_re, k_im, ipotc, tl_kappa_flat, &
      li, lf1, lf2, istep_lf, kappa_i_sel, ipol, imod, imfp, &
      algorithm, n_scat, i_ren, n_ren, ren_omega_re, ren_omega_im, &
      gmres_restart, gmres_tol, &
      legacy_compat, idwsph, iatts, &
      e_kin, e_photon, v_int, xmfp0, th_lum_deg, ph_lum_deg, th0_deg, ph0_deg, &
      scan_is_theta, rad_minus_re, rad_minus_im, rad_plus_re, rad_plus_im, &
      n_pts, theta_deg, phi_deg, direct_out, cross_out, &
      spin_up_out, spin_dn_out, spin_pol_out) &
      bind(C, name="msspec_ped_dirac_scan") result(ierr)
    integer(c_int32_t), value, intent(in) :: n_atoms, absorber_idx
    real(c_double), intent(in) :: coords(3, n_atoms), uj2(n_atoms)
    integer(c_int32_t), intent(in) :: atom_type(n_atoms)
    real(c_double), value, intent(in) :: z_surf, k_re, k_im
    integer(c_int32_t), value, intent(in) :: n_types, lmax_global, ipotc
    integer(c_int32_t), intent(in) :: lmax_type(n_types)
    complex(c_double_complex), intent(in) :: &
        tl_kappa_flat(2_c_int32_t * lmax_global + 1_c_int32_t, n_types)
    integer(c_int32_t), value, intent(in) :: li, lf1, lf2, istep_lf, kappa_i_sel
    integer(c_int32_t), value, intent(in) :: ipol, imod, imfp, legacy_compat, idwsph, iatts
    integer(c_int32_t), value, intent(in) :: algorithm, n_scat, i_ren, n_ren, gmres_restart
    real(c_double), value, intent(in) :: ren_omega_re, ren_omega_im, gmres_tol
    real(c_double), value, intent(in) :: e_kin, e_photon, v_int, xmfp0
    real(c_double), value, intent(in) :: th_lum_deg, ph_lum_deg, th0_deg, ph0_deg
    integer(c_int32_t), value, intent(in) :: scan_is_theta
    real(c_double), value, intent(in) :: rad_minus_re, rad_minus_im, rad_plus_re, rad_plus_im
    integer(c_int32_t), value, intent(in) :: n_pts
    real(c_double), intent(in) :: theta_deg(n_pts), phi_deg(n_pts)
    real(c_double), intent(out) :: direct_out(n_pts), cross_out(n_pts)
    real(c_double), intent(out) :: spin_up_out(n_pts), spin_dn_out(n_pts)
    real(c_double), intent(out) :: spin_pol_out(3, n_pts)
    integer(c_int32_t) :: ierr

    type(cluster_t) :: clu
    type(dirac_tmatrix_t) :: dtmat
    type(ped_request_t) :: req
    integer(i32) :: nkap

    if (n_pts > 0_i32) then
      direct_out = 0.0_c_double
      cross_out = 0.0_c_double
      spin_up_out = 0.0_c_double
      spin_dn_out = 0.0_c_double
      spin_pol_out = 0.0_c_double
    end if
    if (n_atoms <= 0_i32 .or. n_types <= 0_i32 .or. n_pts <= 0_i32 .or. &
        absorber_idx < 1_i32 .or. absorber_idx > n_atoms .or. &
        lmax_global < 0_i32 .or. istep_lf <= 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (any(atom_type < 1_i32 .or. atom_type > n_types) .or. &
        any(lmax_type < 0_i32 .or. lmax_type > lmax_global)) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    nkap = 2_i32 * lmax_global + 1_i32
    clu%n_atoms = n_atoms
    clu%absorber_idx = absorber_idx
    clu%z_surf = z_surf
    allocate(clu%coords(3, n_atoms), clu%atom_type(n_atoms), clu%uj2(n_atoms))
    clu%coords = coords
    clu%atom_type = atom_type
    clu%uj2 = uj2

    dtmat%n_types = n_types
    dtmat%lmax_global = lmax_global
    dtmat%k_wave = cmplx(k_re, k_im, kind=wp)
    dtmat%ipotc = ipotc
    allocate(dtmat%lmax_type(n_types), dtmat%tl_kappa(nkap, n_types))
    dtmat%lmax_type = lmax_type
    dtmat%tl_kappa(1:nkap, 1:n_types) = tl_kappa_flat(1:nkap, 1:n_types)

    req%li = li
    req%lf1 = lf1
    req%lf2 = lf2
    req%istep_lf = istep_lf
    req%ipol = ipol
    req%imod = imod
    req%imfp = imfp
    req%algorithm = algorithm
    req%n_scat = n_scat
    req%i_ren = i_ren
    req%n_ren = n_ren
    req%ren_omega = cmplx(ren_omega_re, ren_omega_im, kind=wp)
    req%gmres_restart = gmres_restart
    req%gmres_tol = gmres_tol
    req%legacy_compat = legacy_compat
    req%idwsph = idwsph
    req%iatts = iatts
    req%e_kin = e_kin
    req%e_photon = e_photon
    req%v_int = v_int
    req%xmfp0 = xmfp0
    req%th_lum_deg = th_lum_deg
    req%ph_lum_deg = ph_lum_deg
    req%th0_deg = th0_deg
    req%ph0_deg = ph0_deg
    req%scan_is_theta = scan_is_theta
    req%rad_minus = cmplx(rad_minus_re, rad_minus_im, kind=wp)
    req%rad_plus = cmplx(rad_plus_re, rad_plus_im, kind=wp)

    call compute_ped_dirac_scan(clu, dtmat, req, kappa_i_sel, theta_deg, phi_deg, &
                                direct_out, cross_out, spin_up_out, spin_dn_out, &
                                spin_pol_out, ierr)
  end function msspec_ped_dirac_scan

  function msspec_xas_dirac_point( &
      n_atoms, absorber_idx, coords, atom_type, uj2, z_surf, &
      n_types, lmax_global, lmax_type, k_re, k_im, ipotc, tl_kappa_flat, &
      li, lf1, lf2, istep_lf, kappa_i_sel, imfp, &
      algorithm, n_scat, i_ren, n_ren, ren_omega_re, ren_omega_im, &
      gmres_restart, gmres_tol, legacy_compat, &
      e_kin, e_photon, v_int, xmfp0, &
      rad_minus_re, rad_minus_im, rad_plus_re, rad_plus_im, &
      pol_mode, pol_vec, sigma_out, sigma0_out) &
      bind(C, name="msspec_xas_dirac_point") result(ierr)
    integer(c_int32_t), value, intent(in) :: n_atoms, absorber_idx
    real(c_double), intent(in) :: coords(3, n_atoms), uj2(n_atoms)
    integer(c_int32_t), intent(in) :: atom_type(n_atoms)
    real(c_double), value, intent(in) :: z_surf, k_re, k_im
    integer(c_int32_t), value, intent(in) :: n_types, lmax_global, ipotc
    integer(c_int32_t), intent(in) :: lmax_type(n_types)
    complex(c_double_complex), intent(in) :: &
        tl_kappa_flat(2_c_int32_t * lmax_global + 1_c_int32_t, n_types)
    integer(c_int32_t), value, intent(in) :: li, lf1, lf2, istep_lf, kappa_i_sel
    integer(c_int32_t), value, intent(in) :: algorithm, n_scat, i_ren, n_ren, gmres_restart
    real(c_double), value, intent(in) :: ren_omega_re, ren_omega_im, gmres_tol
    integer(c_int32_t), value, intent(in) :: imfp, legacy_compat, pol_mode
    real(c_double), value, intent(in) :: e_kin, e_photon, v_int, xmfp0
    real(c_double), value, intent(in) :: rad_minus_re, rad_minus_im, rad_plus_re, rad_plus_im
    complex(c_double_complex), intent(in) :: pol_vec(3)
    real(c_double), intent(out) :: sigma_out, sigma0_out
    integer(c_int32_t) :: ierr

    type(cluster_t) :: clu
    type(dirac_tmatrix_t) :: dtmat
    type(ped_request_t) :: req
    integer(i32) :: nkap

    sigma_out = 0.0_c_double
    sigma0_out = 0.0_c_double
    if (n_atoms <= 0_i32 .or. n_types <= 0_i32 .or. &
        absorber_idx < 1_i32 .or. absorber_idx > n_atoms .or. &
        lmax_global < 0_i32 .or. istep_lf <= 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (any(atom_type < 1_i32 .or. atom_type > n_types) .or. &
        any(lmax_type < 0_i32 .or. lmax_type > lmax_global)) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    nkap = 2_i32 * lmax_global + 1_i32
    clu%n_atoms = n_atoms
    clu%absorber_idx = absorber_idx
    clu%z_surf = z_surf
    allocate(clu%coords(3, n_atoms), clu%atom_type(n_atoms), clu%uj2(n_atoms))
    clu%coords = coords
    clu%atom_type = atom_type
    clu%uj2 = uj2

    dtmat%n_types = n_types
    dtmat%lmax_global = lmax_global
    dtmat%k_wave = cmplx(k_re, k_im, kind=wp)
    dtmat%ipotc = ipotc
    allocate(dtmat%lmax_type(n_types), dtmat%tl_kappa(nkap, n_types))
    dtmat%lmax_type = lmax_type
    dtmat%tl_kappa(1:nkap, 1:n_types) = tl_kappa_flat(1:nkap, 1:n_types)

    req%li = li
    req%lf1 = lf1
    req%lf2 = lf2
    req%istep_lf = istep_lf
    req%imfp = imfp
    req%algorithm = algorithm
    req%n_scat = n_scat
    req%i_ren = i_ren
    req%n_ren = n_ren
    req%ren_omega = cmplx(ren_omega_re, ren_omega_im, kind=wp)
    req%gmres_restart = gmres_restart
    req%gmres_tol = gmres_tol
    req%legacy_compat = legacy_compat
    req%e_kin = e_kin
    req%e_photon = e_photon
    req%v_int = v_int
    req%xmfp0 = xmfp0
    req%rad_minus = cmplx(rad_minus_re, rad_minus_im, kind=wp)
    req%rad_plus = cmplx(rad_plus_re, rad_plus_im, kind=wp)

    call compute_xas_dirac_point(clu, dtmat, req, kappa_i_sel, pol_mode, pol_vec, &
                                 sigma_out, sigma0_out, ierr)
  end function msspec_xas_dirac_point

  function msspec_dirac_magnetic_tmatrix(nr, r_mesh, v_pot_ry, b_xc_ry, e_kin_ry, lmax, &
                                         z_nuc, use_nr_limit, theta_m_rad, phi_m_rad, &
                                         t_mat_out) &
      bind(C, name="msspec_dirac_magnetic_tmatrix") result(ierr)
    integer(c_int32_t), value, intent(in) :: nr, lmax, z_nuc, use_nr_limit
    real(c_double), intent(in) :: r_mesh(nr), v_pot_ry(nr), b_xc_ry(nr)
    real(c_double), value, intent(in) :: e_kin_ry, theta_m_rad, phi_m_rad
    complex(c_double_complex), intent(out) :: &
        t_mat_out(2_c_int32_t * (lmax + 1_c_int32_t) * (lmax + 1_c_int32_t), &
                  2_c_int32_t * (lmax + 1_c_int32_t) * (lmax + 1_c_int32_t))
    integer(c_int32_t) :: ierr
    real(wp) :: c_inv2

    if (lmax < 0_c_int32_t) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    t_mat_out = (0.0_c_double, 0.0_c_double)
    c_inv2 = merge(0.0_wp, C_RY_INV2, use_nr_limit /= 0_c_int32_t)
    call solve_dirac_magnetic_tmatrix_uniform(nr, r_mesh, v_pot_ry, b_xc_ry, e_kin_ry, lmax, &
                                              z_nuc, c_inv2, theta_m_rad, phi_m_rad, &
                                              t_mat_out, ierr)
  end function msspec_dirac_magnetic_tmatrix

  function msspec_lsda_bxc_profile(nr, r_mesh, rho_4pir2, r_mt, mag_moment_mu_b, b_xc_ry_out) &
      bind(C, name="msspec_lsda_bxc_profile") result(ierr)
    integer(c_int32_t), value, intent(in) :: nr
    real(c_double), intent(in) :: r_mesh(nr), rho_4pir2(nr)
    real(c_double), value, intent(in) :: r_mt, mag_moment_mu_b
    real(c_double), intent(out) :: b_xc_ry_out(nr)
    integer(c_int32_t) :: ierr

    if (nr <= 0_i32 .or. r_mt <= 0.0_wp) then
      if (nr > 0_i32) b_xc_ry_out = 0.0_c_double
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    call compute_lsda_bxc_radial(nr, r_mesh, rho_4pir2, r_mt, mag_moment_mu_b, b_xc_ry_out)
    ierr = MSSPEC_OK
  end function msspec_lsda_bxc_profile

  function msspec_phagen_compute_dirac_magnetic( &
      n_atoms, n_types, coords_ang, z_atoms, groupn_1based, rep_idx_1based, &
      lmaxt, ihole, l0i, charelx_ex, i_exc_pot, lmax_mode, use_nr_limit, &
      e_kin_ry, gamma_ry, ionicity_by_z, ovlpfac, &
      b_xc_type_ry, b_xc_mode, theta_m_rad, phi_m_rad, &
      lmax_type_out, k_re_out, k_im_out, tl_kappa_out, t_mat_mag_out, &
      rad_minus_re, rad_minus_im, rad_plus_re, rad_plus_im, &
      vcon_re_out, vcon_im_out, eftr_out) &
      bind(C, name="msspec_phagen_compute_dirac_magnetic") result(ierr)
    integer(c_int32_t), value, intent(in) :: n_atoms, n_types, lmaxt, ihole, l0i
    integer(c_int32_t), value, intent(in) :: charelx_ex, i_exc_pot, lmax_mode, use_nr_limit
    integer(c_int32_t), value, intent(in) :: b_xc_mode
    real(c_double), intent(in) :: coords_ang(3, n_atoms), ionicity_by_z(101)
    real(c_double), intent(in) :: b_xc_type_ry(n_types), theta_m_rad(n_types), phi_m_rad(n_types)
    integer(c_int32_t), intent(in) :: z_atoms(n_atoms), groupn_1based(n_atoms)
    integer(c_int32_t), intent(in) :: rep_idx_1based(n_types)
    real(c_double), value, intent(in) :: e_kin_ry, gamma_ry, ovlpfac
    integer(c_int32_t), intent(out) :: lmax_type_out(n_types)
    real(c_double), intent(out) :: k_re_out, k_im_out, vcon_re_out, vcon_im_out, eftr_out
    real(c_double), intent(out) :: rad_minus_re, rad_minus_im, rad_plus_re, rad_plus_im
    complex(c_double_complex), intent(out) :: tl_kappa_out(2_c_int32_t * lmaxt + 1_c_int32_t, n_types)
    complex(c_double_complex), intent(out) :: &
        t_mat_mag_out(2_c_int32_t * (lmaxt + 1_c_int32_t) * (lmaxt + 1_c_int32_t), &
                      2_c_int32_t * (lmaxt + 1_c_int32_t) * (lmaxt + 1_c_int32_t), n_types)
    integer(c_int32_t) :: ierr

    real(wp) :: ion_arr(0:100)
    complex(wp) :: k_wave, rad_m, rad_p, vcon
    logical :: charelx_flag

    k_re_out = 0.0_c_double
    k_im_out = 0.0_c_double
    rad_minus_re = 0.0_c_double
    rad_minus_im = 0.0_c_double
    rad_plus_re = 0.0_c_double
    rad_plus_im = 0.0_c_double
    vcon_re_out = 0.0_c_double
    vcon_im_out = 0.0_c_double
    eftr_out = 0.0_c_double
    if (n_types > 0_i32) lmax_type_out = 0_c_int32_t
    if (lmaxt >= 0_i32 .and. n_types > 0_i32) then
      tl_kappa_out = (0.0_c_double, 0.0_c_double)
      t_mat_mag_out = (0.0_c_double, 0.0_c_double)
    end if
    if (n_atoms <= 0_i32 .or. n_types <= 0_i32 .or. lmaxt < 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    ion_arr(0:100) = ionicity_by_z(1:101)
    charelx_flag = (charelx_ex /= 0_c_int32_t)

    call phagen_compute_dirac_magnetic(n_atoms, n_types, coords_ang, z_atoms, groupn_1based, &
                                       rep_idx_1based, lmaxt, ihole, l0i, charelx_flag, &
                                       i_exc_pot, lmax_mode, use_nr_limit, e_kin_ry, gamma_ry, &
                                       ion_arr, ovlpfac, b_xc_type_ry, b_xc_mode, &
                                       theta_m_rad, phi_m_rad, &
                                       lmax_type_out, k_wave, tl_kappa_out, t_mat_mag_out, &
                                       rad_m, rad_p, vcon, eftr_out, ierr)
    if (ierr /= MSSPEC_OK) return

    k_re_out = real(k_wave, kind=c_double); k_im_out = aimag(k_wave)
    rad_minus_re = real(rad_m, kind=c_double); rad_minus_im = aimag(rad_m)
    rad_plus_re = real(rad_p, kind=c_double); rad_plus_im = aimag(rad_p)
    vcon_re_out = real(vcon, kind=c_double); vcon_im_out = aimag(vcon)
  end function msspec_phagen_compute_dirac_magnetic

  function msspec_ped_dirac_mag_scan( &
      n_atoms, absorber_idx, coords, atom_type, uj2, z_surf, &
      n_types, lmax_global, lmax_type, k_re, k_im, ipotc, t_mat_mag_flat, &
      li, lf1, lf2, istep_lf, kappa_i_sel, ipol, imod, imfp, &
      algorithm, n_scat, i_ren, n_ren, ren_omega_re, ren_omega_im, &
      gmres_restart, gmres_tol, legacy_compat, idwsph, iatts, &
      e_kin, e_photon, v_int, xmfp0, th_lum_deg, ph_lum_deg, th0_deg, ph0_deg, &
      scan_is_theta, rad_minus_re, rad_minus_im, rad_plus_re, rad_plus_im, &
      n_pts, theta_deg, phi_deg, direct_out, cross_out, &
      spin_up_out, spin_dn_out, spin_pol_out) &
      bind(C, name="msspec_ped_dirac_mag_scan") result(ierr)
    integer(c_int32_t), value, intent(in) :: n_atoms, absorber_idx
    real(c_double), intent(in) :: coords(3, n_atoms), uj2(n_atoms)
    integer(c_int32_t), intent(in) :: atom_type(n_atoms)
    real(c_double), value, intent(in) :: z_surf, k_re, k_im
    integer(c_int32_t), value, intent(in) :: n_types, lmax_global, ipotc
    integer(c_int32_t), intent(in) :: lmax_type(n_types)
    complex(c_double_complex), intent(in) :: &
        t_mat_mag_flat(2_c_int32_t * (lmax_global + 1_c_int32_t) * (lmax_global + 1_c_int32_t), &
                       2_c_int32_t * (lmax_global + 1_c_int32_t) * (lmax_global + 1_c_int32_t), &
                       n_types)
    integer(c_int32_t), value, intent(in) :: li, lf1, lf2, istep_lf, kappa_i_sel
    integer(c_int32_t), value, intent(in) :: ipol, imod, imfp, legacy_compat, idwsph, iatts
    integer(c_int32_t), value, intent(in) :: algorithm, n_scat, i_ren, n_ren, gmres_restart
    real(c_double), value, intent(in) :: ren_omega_re, ren_omega_im, gmres_tol
    real(c_double), value, intent(in) :: e_kin, e_photon, v_int, xmfp0
    real(c_double), value, intent(in) :: th_lum_deg, ph_lum_deg, th0_deg, ph0_deg
    integer(c_int32_t), value, intent(in) :: scan_is_theta
    real(c_double), value, intent(in) :: rad_minus_re, rad_minus_im, rad_plus_re, rad_plus_im
    integer(c_int32_t), value, intent(in) :: n_pts
    real(c_double), intent(in) :: theta_deg(n_pts), phi_deg(n_pts)
    real(c_double), intent(out) :: direct_out(n_pts), cross_out(n_pts)
    real(c_double), intent(out) :: spin_up_out(n_pts), spin_dn_out(n_pts)
    real(c_double), intent(out) :: spin_pol_out(3, n_pts)
    integer(c_int32_t) :: ierr

    type(cluster_t) :: clu
    type(dirac_tmatrix_t) :: dtmat
    type(ped_request_t) :: req
    integer(i32) :: nch

    if (n_pts > 0_i32) then
      direct_out = 0.0_c_double
      cross_out = 0.0_c_double
      spin_up_out = 0.0_c_double
      spin_dn_out = 0.0_c_double
      spin_pol_out = 0.0_c_double
    end if
    if (n_atoms <= 0_i32 .or. n_types <= 0_i32 .or. n_pts <= 0_i32 .or. &
        absorber_idx < 1_i32 .or. absorber_idx > n_atoms .or. &
        lmax_global < 0_i32 .or. istep_lf <= 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (any(atom_type < 1_i32 .or. atom_type > n_types) .or. &
        any(lmax_type < 0_i32 .or. lmax_type > lmax_global)) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    nch = n_dirac_channels(lmax_global)
    clu%n_atoms = n_atoms; clu%absorber_idx = absorber_idx; clu%z_surf = z_surf
    allocate(clu%coords(3, n_atoms), clu%atom_type(n_atoms), clu%uj2(n_atoms))
    clu%coords = coords; clu%atom_type = atom_type; clu%uj2 = uj2

    dtmat%n_types = n_types; dtmat%lmax_global = lmax_global
    dtmat%k_wave = cmplx(k_re, k_im, kind=wp); dtmat%ipotc = ipotc
    dtmat%is_magnetic = .true.
    allocate(dtmat%lmax_type(n_types), dtmat%t_mat_mag(nch, nch, n_types))
    dtmat%lmax_type = lmax_type
    dtmat%t_mat_mag = t_mat_mag_flat

    req%li = li; req%lf1 = lf1; req%lf2 = lf2; req%istep_lf = istep_lf
    req%ipol = ipol; req%imod = imod; req%imfp = imfp
    req%algorithm = algorithm; req%n_scat = n_scat
    req%i_ren = i_ren; req%n_ren = n_ren; req%ren_omega = cmplx(ren_omega_re, ren_omega_im, kind=wp)
    req%gmres_restart = gmres_restart; req%gmres_tol = gmres_tol
    req%legacy_compat = legacy_compat; req%idwsph = idwsph; req%iatts = iatts
    req%e_kin = e_kin; req%e_photon = e_photon; req%v_int = v_int; req%xmfp0 = xmfp0
    req%th_lum_deg = th_lum_deg; req%ph_lum_deg = ph_lum_deg
    req%th0_deg = th0_deg; req%ph0_deg = ph0_deg; req%scan_is_theta = scan_is_theta
    req%rad_minus = cmplx(rad_minus_re, rad_minus_im, kind=wp)
    req%rad_plus = cmplx(rad_plus_re, rad_plus_im, kind=wp)

    call compute_ped_dirac_scan(clu, dtmat, req, kappa_i_sel, theta_deg, phi_deg, &
                                direct_out, cross_out, spin_up_out, spin_dn_out, &
                                spin_pol_out, ierr)
  end function msspec_ped_dirac_mag_scan

  function msspec_xas_dirac_mag_point( &
      n_atoms, absorber_idx, coords, atom_type, uj2, z_surf, &
      n_types, lmax_global, lmax_type, k_re, k_im, ipotc, t_mat_mag_flat, &
      li, lf1, lf2, istep_lf, kappa_i_sel, imfp, &
      algorithm, n_scat, i_ren, n_ren, ren_omega_re, ren_omega_im, &
      gmres_restart, gmres_tol, legacy_compat, &
      e_kin, e_photon, v_int, xmfp0, &
      rad_minus_re, rad_minus_im, rad_plus_re, rad_plus_im, &
      pol_mode, pol_vec, sigma_out, sigma0_out) &
      bind(C, name="msspec_xas_dirac_mag_point") result(ierr)
    integer(c_int32_t), value, intent(in) :: n_atoms, absorber_idx
    real(c_double), intent(in) :: coords(3, n_atoms), uj2(n_atoms)
    integer(c_int32_t), intent(in) :: atom_type(n_atoms)
    real(c_double), value, intent(in) :: z_surf, k_re, k_im
    integer(c_int32_t), value, intent(in) :: n_types, lmax_global, ipotc
    integer(c_int32_t), intent(in) :: lmax_type(n_types)
    complex(c_double_complex), intent(in) :: &
        t_mat_mag_flat(2_c_int32_t * (lmax_global + 1_c_int32_t) * (lmax_global + 1_c_int32_t), &
                       2_c_int32_t * (lmax_global + 1_c_int32_t) * (lmax_global + 1_c_int32_t), &
                       n_types)
    integer(c_int32_t), value, intent(in) :: li, lf1, lf2, istep_lf, kappa_i_sel
    integer(c_int32_t), value, intent(in) :: algorithm, n_scat, i_ren, n_ren, gmres_restart
    real(c_double), value, intent(in) :: ren_omega_re, ren_omega_im, gmres_tol
    integer(c_int32_t), value, intent(in) :: imfp, legacy_compat, pol_mode
    real(c_double), value, intent(in) :: e_kin, e_photon, v_int, xmfp0
    real(c_double), value, intent(in) :: rad_minus_re, rad_minus_im, rad_plus_re, rad_plus_im
    complex(c_double_complex), intent(in) :: pol_vec(3)
    real(c_double), intent(out) :: sigma_out, sigma0_out
    integer(c_int32_t) :: ierr

    type(cluster_t) :: clu
    type(dirac_tmatrix_t) :: dtmat
    type(ped_request_t) :: req
    integer(i32) :: nch

    sigma_out = 0.0_c_double
    sigma0_out = 0.0_c_double
    if (n_atoms <= 0_i32 .or. n_types <= 0_i32 .or. &
        absorber_idx < 1_i32 .or. absorber_idx > n_atoms .or. &
        lmax_global < 0_i32 .or. istep_lf <= 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (any(atom_type < 1_i32 .or. atom_type > n_types) .or. &
        any(lmax_type < 0_i32 .or. lmax_type > lmax_global)) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    nch = n_dirac_channels(lmax_global)
    clu%n_atoms = n_atoms; clu%absorber_idx = absorber_idx; clu%z_surf = z_surf
    allocate(clu%coords(3, n_atoms), clu%atom_type(n_atoms), clu%uj2(n_atoms))
    clu%coords = coords; clu%atom_type = atom_type; clu%uj2 = uj2

    dtmat%n_types = n_types; dtmat%lmax_global = lmax_global
    dtmat%k_wave = cmplx(k_re, k_im, kind=wp); dtmat%ipotc = ipotc
    dtmat%is_magnetic = .true.
    allocate(dtmat%lmax_type(n_types), dtmat%t_mat_mag(nch, nch, n_types))
    dtmat%lmax_type = lmax_type
    dtmat%t_mat_mag = t_mat_mag_flat

    req%li = li; req%lf1 = lf1; req%lf2 = lf2; req%istep_lf = istep_lf
    req%imfp = imfp; req%algorithm = algorithm; req%n_scat = n_scat
    req%i_ren = i_ren; req%n_ren = n_ren; req%ren_omega = cmplx(ren_omega_re, ren_omega_im, kind=wp)
    req%gmres_restart = gmres_restart; req%gmres_tol = gmres_tol
    req%legacy_compat = legacy_compat
    req%e_kin = e_kin; req%e_photon = e_photon; req%v_int = v_int; req%xmfp0 = xmfp0
    req%rad_minus = cmplx(rad_minus_re, rad_minus_im, kind=wp)
    req%rad_plus = cmplx(rad_plus_re, rad_plus_im, kind=wp)

    call compute_xas_dirac_point(clu, dtmat, req, kappa_i_sel, pol_mode, pol_vec, &
                                 sigma_out, sigma0_out, ierr)
  end function msspec_xas_dirac_mag_point

end module spec_ped_capi
