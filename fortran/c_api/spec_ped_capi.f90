module spec_ped_capi
  ! Struct-based ISO_C_BINDING layer (ABI v16) for spectroscopies and phagen.
  use, intrinsic :: iso_c_binding, only: c_int32_t, c_double, c_double_complex, &
                                         c_ptr, c_null_ptr, c_associated, c_f_pointer
  use spec_kinds, only: wp, i32
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG
  use spec_types, only: cluster_t, tmatrix_t, ped_request_t
  use spec_capi_types, only: msspec_cluster_desc_t, msspec_tmatrix_desc_t, &
                             msspec_solver_desc_t, msspec_ped_desc_t, &
                             msspec_phagen_desc_t, msspec_ext_pot_desc_t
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
  use phagen_driver, only: phagen_compute, phagen_compute_dirac, &
                           phagen_compute_dirac_magnetic, phagen_compute_dirac_from_potential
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
  public :: msspec_phagen_compute_dirac_from_potential
  public :: msspec_dirac_magnetic_tmatrix
  public :: msspec_lsda_bxc_profile

contains

  subroutine unpack_cluster(desc, require_absorber, clu, ierr)
    type(msspec_cluster_desc_t), intent(in) :: desc
    logical, intent(in) :: require_absorber
    type(cluster_t), intent(out) :: clu
    integer(c_int32_t), intent(out) :: ierr

    real(c_double), pointer :: coords_p(:, :), uj2_p(:), cfwd_p(:), cbwd_p(:)
    integer(c_int32_t), pointer :: atype_p(:), ra_p(:)

    ierr = MSSPEC_ERR_INVALID_ARG
    if (desc%n_atoms <= 0_c_int32_t) return
    if (require_absorber .and. &
        (desc%absorber_idx < 1_c_int32_t .or. desc%absorber_idx > desc%n_atoms)) return
    if (.not. c_associated(desc%coords) .or. .not. c_associated(desc%atom_type)) return

    call c_f_pointer(desc%coords, coords_p, [3_i32, desc%n_atoms])
    call c_f_pointer(desc%atom_type, atype_p, [desc%n_atoms])

    clu%n_atoms = desc%n_atoms
    clu%absorber_idx = merge(desc%absorber_idx, 1_c_int32_t, require_absorber)
    clu%z_surf = desc%z_surf
    allocate(clu%coords(3, desc%n_atoms), clu%atom_type(desc%n_atoms), clu%uj2(desc%n_atoms))
    clu%coords = coords_p
    clu%atom_type = atype_p
    if (c_associated(desc%uj2)) then
      call c_f_pointer(desc%uj2, uj2_p, [desc%n_atoms])
      clu%uj2 = uj2_p
    else
      clu%uj2 = 0.0_wp
    end if
    if (c_associated(desc%cos_fwd)) then
      call c_f_pointer(desc%cos_fwd, cfwd_p, [desc%n_atoms])
      allocate(clu%cos_fwd(desc%n_atoms))
      clu%cos_fwd = cfwd_p
    end if
    if (c_associated(desc%cos_bwd)) then
      call c_f_pointer(desc%cos_bwd, cbwd_p, [desc%n_atoms])
      allocate(clu%cos_bwd(desc%n_atoms))
      clu%cos_bwd = cbwd_p
    end if
    if (c_associated(desc%ra_cutoff_atom)) then
      call c_f_pointer(desc%ra_cutoff_atom, ra_p, [desc%n_atoms])
      allocate(clu%ra_cutoff_atom(desc%n_atoms))
      clu%ra_cutoff_atom = ra_p
    end if
    ierr = MSSPEC_OK
  end subroutine unpack_cluster

  subroutine unpack_tmatrix(desc, clu, tmat, ierr)
    type(msspec_tmatrix_desc_t), intent(in) :: desc
    type(cluster_t), intent(in) :: clu
    type(tmatrix_t), intent(out) :: tmat
    integer(c_int32_t), intent(out) :: ierr

    integer(c_int32_t), pointer :: lmax_p(:)
    complex(c_double_complex), pointer :: tl_p(:, :)

    ierr = MSSPEC_ERR_INVALID_ARG
    if (desc%n_types <= 0_c_int32_t .or. desc%lmax_global < 0_c_int32_t) return
    if (.not. c_associated(desc%lmax_type) .or. .not. c_associated(desc%tl_flat)) return

    call c_f_pointer(desc%lmax_type, lmax_p, [desc%n_types])
    call c_f_pointer(desc%tl_flat, tl_p, [desc%lmax_global + 1_c_int32_t, desc%n_types])
    if (any(clu%atom_type < 1_i32 .or. clu%atom_type > desc%n_types)) return
    if (any(lmax_p < 0_i32 .or. lmax_p > desc%lmax_global)) return

    tmat%n_types = desc%n_types
    tmat%lmax_global = desc%lmax_global
    tmat%k_wave = cmplx(desc%k_re, desc%k_im, kind=wp)
    tmat%ipotc = desc%ipotc
    allocate(tmat%lmax_type(desc%n_types), tmat%tl(0:desc%lmax_global, desc%n_types))
    tmat%lmax_type = lmax_p
    tmat%tl(0:desc%lmax_global, 1:desc%n_types) = tl_p
    ierr = MSSPEC_OK
  end subroutine unpack_tmatrix

  subroutine unpack_dirac_tmatrix(desc, clu, dtmat, ierr)
    type(msspec_tmatrix_desc_t), intent(in) :: desc
    type(cluster_t), intent(in) :: clu
    type(dirac_tmatrix_t), intent(out) :: dtmat
    integer(c_int32_t), intent(out) :: ierr

    integer(c_int32_t), pointer :: lmax_p(:)
    complex(c_double_complex), pointer :: tl_p(:, :), tmag_p(:, :, :)
    integer(i32) :: nk, nch

    ierr = MSSPEC_ERR_INVALID_ARG
    if (desc%n_types <= 0_c_int32_t .or. desc%lmax_global < 0_c_int32_t) return
    if (.not. c_associated(desc%lmax_type) .or. .not. c_associated(desc%tl_flat)) return

    call c_f_pointer(desc%lmax_type, lmax_p, [desc%n_types])
    if (any(clu%atom_type < 1_i32 .or. clu%atom_type > desc%n_types)) return
    if (any(lmax_p < 0_i32 .or. lmax_p > desc%lmax_global)) return

    dtmat%n_types = desc%n_types
    dtmat%lmax_global = desc%lmax_global
    dtmat%k_wave = cmplx(desc%k_re, desc%k_im, kind=wp)
    dtmat%ipotc = desc%ipotc
    dtmat%is_magnetic = (desc%is_magnetic /= 0_c_int32_t)
    allocate(dtmat%lmax_type(desc%n_types))
    dtmat%lmax_type = lmax_p

    if (dtmat%is_magnetic) then
      nch = n_dirac_channels(desc%lmax_global)
      call c_f_pointer(desc%tl_flat, tmag_p, [nch, nch, desc%n_types])
      allocate(dtmat%t_mat_mag(nch, nch, desc%n_types))
      dtmat%t_mat_mag = tmag_p
    else
      nk = 2_i32 * desc%lmax_global + 1_i32
      call c_f_pointer(desc%tl_flat, tl_p, [nk, desc%n_types])
      allocate(dtmat%tl_kappa(nk, desc%n_types))
      dtmat%tl_kappa = tl_p
    end if
    ierr = MSSPEC_OK
  end subroutine unpack_dirac_tmatrix

  subroutine unpack_ped_req(sol, ped, req)
    type(msspec_solver_desc_t), intent(in) :: sol
    type(msspec_ped_desc_t), intent(in) :: ped
    type(ped_request_t), intent(out) :: req
    complex(c_double_complex), pointer :: imag_p(:, :)

    req%li = ped%li
    req%lf1 = ped%lf1
    req%lf2 = ped%lf2
    req%istep_lf = ped%istep_lf
    req%ipol = ped%ipol
    req%imod = ped%imod
    req%scan_is_theta = ped%scan_is_theta
    req%e_kin = ped%e_kin
    req%e_photon = ped%e_photon
    req%v_int = ped%v_int
    req%th_lum_deg = ped%th_lum_deg
    req%ph_lum_deg = ped%ph_lum_deg
    req%th0_deg = ped%th0_deg
    req%ph0_deg = ped%ph0_deg
    req%rad_minus = cmplx(ped%rad_minus_re, ped%rad_minus_im, kind=wp)
    req%rad_plus = cmplx(ped%rad_plus_re, ped%rad_plus_im, kind=wp)
    req%irreg_minus = cmplx(ped%irreg_minus_re, ped%irreg_minus_im, kind=wp)
    req%irreg_plus = cmplx(ped%irreg_plus_re, ped%irreg_plus_im, kind=wp)
    if (ped%irreg_mag_nch > 0_c_int32_t .and. c_associated(ped%irreg_mag)) then
      call c_f_pointer(ped%irreg_mag, imag_p, [ped%irreg_mag_nch, ped%irreg_mag_nch])
      allocate(req%irreg_mag(ped%irreg_mag_nch, ped%irreg_mag_nch))
      req%irreg_mag = imag_p
    end if

    req%algorithm = sol%algorithm
    req%n_scat = sol%n_scat
    req%i_ren = sol%i_ren
    req%n_ren = sol%n_ren
    req%ren_omega = cmplx(sol%ren_omega_re, sol%ren_omega_im, kind=wp)
    req%ce_ngr = sol%ce_ngr
    req%ra_cutoff = sol%ra_cutoff
    req%ra_cutoff_damping = sol%ra_cutoff_damping
    req%gmres_restart = sol%gmres_restart
    req%gmres_tol = sol%gmres_tol
    req%imfp = sol%imfp
    req%legacy_compat = sol%legacy_compat
    req%idwsph = sol%idwsph
    req%iatts = sol%iatts
    req%xmfp0 = sol%xmfp0
  end subroutine unpack_ped_req

  function msspec_ped_scan(clu_d, tmat_d, sol_d, ped_d, n_pts, theta_deg, phi_deg, &
                           direct_out, cross_out) &
      bind(C, name="msspec_ped_scan") result(ierr)
    type(msspec_cluster_desc_t), intent(in) :: clu_d
    type(msspec_tmatrix_desc_t), intent(in) :: tmat_d
    type(msspec_solver_desc_t), intent(in) :: sol_d
    type(msspec_ped_desc_t), intent(in) :: ped_d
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
    if (n_pts <= 0_i32 .or. ped_d%istep_lf <= 0_c_int32_t) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    call unpack_cluster(clu_d, .true., clu, ierr)
    if (ierr /= MSSPEC_OK) return
    call unpack_tmatrix(tmat_d, clu, tmat, ierr)
    if (ierr /= MSSPEC_OK) return
    call unpack_ped_req(sol_d, ped_d, req)
    call compute_ped_scan(clu, tmat, req, theta_deg, phi_deg, direct_out, cross_out, ierr)
  end function msspec_ped_scan

  function msspec_ped_dirac_scan(clu_d, dtmat_d, sol_d, ped_d, n_pts, theta_deg, phi_deg, &
                                 direct_out, cross_out, spin_up_out, spin_dn_out, &
                                 spin_pol_out) &
      bind(C, name="msspec_ped_dirac_scan") result(ierr)
    type(msspec_cluster_desc_t), intent(in) :: clu_d
    type(msspec_tmatrix_desc_t), intent(in) :: dtmat_d
    type(msspec_solver_desc_t), intent(in) :: sol_d
    type(msspec_ped_desc_t), intent(in) :: ped_d
    integer(c_int32_t), value, intent(in) :: n_pts
    real(c_double), intent(in) :: theta_deg(n_pts), phi_deg(n_pts)
    real(c_double), intent(out) :: direct_out(n_pts), cross_out(n_pts)
    real(c_double), intent(out) :: spin_up_out(n_pts), spin_dn_out(n_pts)
    real(c_double), intent(out) :: spin_pol_out(3, n_pts)
    integer(c_int32_t) :: ierr

    type(cluster_t) :: clu
    type(dirac_tmatrix_t) :: dtmat
    type(ped_request_t) :: req

    if (n_pts > 0_i32) then
      direct_out = 0.0_c_double
      cross_out = 0.0_c_double
      spin_up_out = 0.0_c_double
      spin_dn_out = 0.0_c_double
      spin_pol_out = 0.0_c_double
    end if
    if (n_pts <= 0_i32 .or. ped_d%istep_lf <= 0_c_int32_t) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    call unpack_cluster(clu_d, .true., clu, ierr)
    if (ierr /= MSSPEC_OK) return
    call unpack_dirac_tmatrix(dtmat_d, clu, dtmat, ierr)
    if (ierr /= MSSPEC_OK) return
    call unpack_ped_req(sol_d, ped_d, req)
    call compute_ped_dirac_scan(clu, dtmat, req, ped_d%kappa_i_sel, theta_deg, phi_deg, &
                                direct_out, cross_out, spin_up_out, spin_dn_out, &
                                spin_pol_out, ierr)
  end function msspec_ped_dirac_scan

  function msspec_xas_point(clu_d, tmat_d, sol_d, ped_d, pol_mode, pol_vec, &
                            sigma_out, sigma0_out) &
      bind(C, name="msspec_xas_point") result(ierr)
    type(msspec_cluster_desc_t), intent(in) :: clu_d
    type(msspec_tmatrix_desc_t), intent(in) :: tmat_d
    type(msspec_solver_desc_t), intent(in) :: sol_d
    type(msspec_ped_desc_t), intent(in) :: ped_d
    integer(c_int32_t), value, intent(in) :: pol_mode
    complex(c_double_complex), intent(in) :: pol_vec(3)
    real(c_double), intent(out) :: sigma_out, sigma0_out
    integer(c_int32_t) :: ierr

    type(cluster_t) :: clu
    type(tmatrix_t) :: tmat
    type(ped_request_t) :: req

    sigma_out = 0.0_c_double
    sigma0_out = 0.0_c_double
    if (ped_d%istep_lf <= 0_c_int32_t) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    call unpack_cluster(clu_d, .true., clu, ierr)
    if (ierr /= MSSPEC_OK) return
    call unpack_tmatrix(tmat_d, clu, tmat, ierr)
    if (ierr /= MSSPEC_OK) return
    call unpack_ped_req(sol_d, ped_d, req)
    call compute_xas_point(clu, tmat, req, pol_mode, pol_vec, sigma_out, sigma0_out, ierr)
  end function msspec_xas_point

  function msspec_xas_dirac_point(clu_d, dtmat_d, sol_d, ped_d, pol_mode, pol_vec, &
                                  sigma_out, sigma0_out) &
      bind(C, name="msspec_xas_dirac_point") result(ierr)
    type(msspec_cluster_desc_t), intent(in) :: clu_d
    type(msspec_tmatrix_desc_t), intent(in) :: dtmat_d
    type(msspec_solver_desc_t), intent(in) :: sol_d
    type(msspec_ped_desc_t), intent(in) :: ped_d
    integer(c_int32_t), value, intent(in) :: pol_mode
    complex(c_double_complex), intent(in) :: pol_vec(3)
    real(c_double), intent(out) :: sigma_out, sigma0_out
    integer(c_int32_t) :: ierr

    type(cluster_t) :: clu
    type(dirac_tmatrix_t) :: dtmat
    type(ped_request_t) :: req

    sigma_out = 0.0_c_double
    sigma0_out = 0.0_c_double
    if (ped_d%istep_lf <= 0_c_int32_t) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    call unpack_cluster(clu_d, .true., clu, ierr)
    if (ierr /= MSSPEC_OK) return
    call unpack_dirac_tmatrix(dtmat_d, clu, dtmat, ierr)
    if (ierr /= MSSPEC_OK) return
    call unpack_ped_req(sol_d, ped_d, req)
    call compute_xas_dirac_point(clu, dtmat, req, ped_d%kappa_i_sel, pol_mode, pol_vec, &
                                 sigma_out, sigma0_out, ierr)
  end function msspec_xas_dirac_point

  function msspec_leed_scan(clu_d, tmat_d, sol_d, th_in_deg, ph_in_deg, e_kin, v_int, &
                            n_pts, th_out_deg, ph_out_deg, amp_re_out, amp_im_out, &
                            intensity_out) &
      bind(C, name="msspec_leed_scan") result(ierr)
    type(msspec_cluster_desc_t), intent(in) :: clu_d
    type(msspec_tmatrix_desc_t), intent(in) :: tmat_d
    type(msspec_solver_desc_t), intent(in) :: sol_d
    real(c_double), value, intent(in) :: th_in_deg, ph_in_deg, e_kin, v_int
    integer(c_int32_t), value, intent(in) :: n_pts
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
    if (n_pts <= 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    call unpack_cluster(clu_d, .false., clu, ierr)
    if (ierr /= MSSPEC_OK) return
    call unpack_tmatrix(tmat_d, clu, tmat, ierr)
    if (ierr /= MSSPEC_OK) return
    call compute_leed_scan(clu, tmat, th_in_deg, ph_in_deg, sol_d%algorithm, sol_d%n_scat, &
                           sol_d%imfp, sol_d%iatts, e_kin, v_int, sol_d%xmfp0, &
                           sol_d%legacy_compat, th_out_deg, ph_out_deg, &
                           amp_re_out, amp_im_out, intensity_out, ierr)
  end function msspec_leed_scan

  function msspec_aed_scan(clu_d, tmat_d, sol_d, l_emit, amp_emit_re, amp_emit_im, &
                           e_kin, v_int, n_pts, theta_deg, phi_deg, direct_out, cross_out) &
      bind(C, name="msspec_aed_scan") result(ierr)
    type(msspec_cluster_desc_t), intent(in) :: clu_d
    type(msspec_tmatrix_desc_t), intent(in) :: tmat_d
    type(msspec_solver_desc_t), intent(in) :: sol_d
    integer(c_int32_t), value, intent(in) :: l_emit, n_pts
    real(c_double), value, intent(in) :: amp_emit_re, amp_emit_im, e_kin, v_int
    real(c_double), intent(in) :: theta_deg(n_pts), phi_deg(n_pts)
    real(c_double), intent(out) :: direct_out(n_pts), cross_out(n_pts)
    integer(c_int32_t) :: ierr

    type(cluster_t) :: clu
    type(tmatrix_t) :: tmat
    type(ped_request_t) :: req
    complex(wp) :: amp_emit

    if (n_pts > 0_i32) then
      direct_out = 0.0_c_double
      cross_out = 0.0_c_double
    end if
    if (n_pts <= 0_i32 .or. l_emit < 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    call unpack_cluster(clu_d, .true., clu, ierr)
    if (ierr /= MSSPEC_OK) return
    call unpack_tmatrix(tmat_d, clu, tmat, ierr)
    if (ierr /= MSSPEC_OK) return
    req%imfp = sol_d%imfp
    req%algorithm = sol_d%algorithm
    req%n_scat = sol_d%n_scat
    req%i_ren = sol_d%i_ren
    req%n_ren = sol_d%n_ren
    req%ren_omega = cmplx(sol_d%ren_omega_re, sol_d%ren_omega_im, kind=wp)
    req%ce_ngr = sol_d%ce_ngr
    req%ra_cutoff = sol_d%ra_cutoff
    req%ra_cutoff_damping = sol_d%ra_cutoff_damping
    req%legacy_compat = sol_d%legacy_compat
    req%idwsph = sol_d%idwsph
    req%iatts = sol_d%iatts
    req%e_kin = e_kin
    req%v_int = v_int
    req%xmfp0 = sol_d%xmfp0
    amp_emit = cmplx(amp_emit_re, amp_emit_im, kind=wp)
    call compute_aed_scan(clu, tmat, req, l_emit, amp_emit, theta_deg, phi_deg, &
                          direct_out, cross_out, ierr)
  end function msspec_aed_scan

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

    clu%n_atoms = n_atoms; clu%absorber_idx = absorber_idx
    allocate(clu%coords(3, n_atoms), clu%atom_type(n_atoms))
    clu%coords = coords; clu%atom_type = atom_type

    tmat%n_types = n_types; tmat%lmax_global = lmax_global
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

  function msspec_phagen_compute(desc, lmax_type_out, k_re_out, k_im_out, tl_out, rad_out, &
                                 irreg_out_ptr, vcon_re_out, vcon_im_out, eftr_out) &
      bind(C, name="msspec_phagen_compute") result(ierr)
    type(msspec_phagen_desc_t), intent(in) :: desc
    integer(c_int32_t), intent(out) :: lmax_type_out(desc%n_types)
    real(c_double), intent(out) :: k_re_out, k_im_out, vcon_re_out, vcon_im_out, eftr_out
    complex(c_double_complex), intent(out) :: tl_out(desc%lmaxt + 1_c_int32_t, desc%n_types)
    complex(c_double_complex), intent(out) :: rad_out(5)
    type(c_ptr), value, intent(in) :: irreg_out_ptr
    integer(c_int32_t) :: ierr

    real(c_double), pointer :: coords_p(:, :), ion_p(:), mtr_p(:), mts_p(:)
    integer(c_int32_t), pointer :: z_p(:), grp_p(:), rep_p(:)
    complex(c_double_complex), pointer :: irreg_p(:)
    real(wp) :: ion_arr(0:100), mtr_arr(desc%n_types), mts_arr(desc%n_types)
    complex(wp) :: k_wave, vcon, irreg_loc(2)
    logical :: charelx_flag

    k_re_out = 0.0_c_double; k_im_out = 0.0_c_double
    rad_out = (0.0_c_double, 0.0_c_double)
    irreg_loc = (0.0_wp, 0.0_wp)
    vcon_re_out = 0.0_c_double; vcon_im_out = 0.0_c_double; eftr_out = 0.0_c_double
    if (desc%n_types > 0_i32) lmax_type_out = 0_c_int32_t
    if (desc%lmaxt >= 0_i32 .and. desc%n_types > 0_i32) tl_out = (0.0_c_double, 0.0_c_double)
    if (c_associated(irreg_out_ptr)) then
      call c_f_pointer(irreg_out_ptr, irreg_p, [2_i32])
      irreg_p = (0.0_c_double, 0.0_c_double)
    end if

    if (desc%n_atoms <= 0_i32 .or. desc%n_types <= 0_i32 .or. desc%lmaxt < 0_i32 .or. &
        .not. c_associated(desc%coords_ang) .or. .not. c_associated(desc%z_atoms) .or. &
        .not. c_associated(desc%groupn_1based) .or. .not. c_associated(desc%rep_idx_1based) .or. &
        .not. c_associated(desc%ionicity_by_z)) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    call c_f_pointer(desc%coords_ang, coords_p, [3_i32, desc%n_atoms])
    call c_f_pointer(desc%z_atoms, z_p, [desc%n_atoms])
    call c_f_pointer(desc%groupn_1based, grp_p, [desc%n_atoms])
    call c_f_pointer(desc%rep_idx_1based, rep_p, [desc%n_types])
    call c_f_pointer(desc%ionicity_by_z, ion_p, [101_i32])
    ion_arr(0:100) = ion_p(1:101)
    charelx_flag = (desc%charelx_ex /= 0_c_int32_t)
    mtr_arr = 0.0_wp
    mts_arr = 0.0_wp
    if (c_associated(desc%mt_radius_ang)) then
      call c_f_pointer(desc%mt_radius_ang, mtr_p, [desc%n_types])
      mtr_arr = mtr_p
    end if
    if (c_associated(desc%mt_radius_scale)) then
      call c_f_pointer(desc%mt_radius_scale, mts_p, [desc%n_types])
      mts_arr = mts_p
    end if

    call phagen_compute(desc%n_atoms, desc%n_types, coords_p, z_p, grp_p, rep_p, &
                        desc%lmaxt, desc%ihole, desc%l0i, charelx_flag, desc%i_exc_pot, &
                        desc%i_relc, desc%lmax_mode, desc%e_kin_ry, desc%gamma_ry, &
                        ion_arr, desc%ovlpfac, lmax_type_out, k_wave, tl_out, rad_out, &
                        vcon, eftr_out, ierr, irreg_out=irreg_loc, &
                        hydrogen_radius_ang=desc%hydrogen_radius_ang, &
                        mt_radius_ang_type=mtr_arr, mt_radius_scale_type=mts_arr)
    if (ierr /= MSSPEC_OK) return

    k_re_out = real(k_wave, kind=c_double); k_im_out = aimag(k_wave)
    vcon_re_out = real(vcon, kind=c_double); vcon_im_out = aimag(vcon)
    if (c_associated(irreg_out_ptr)) then
      call c_f_pointer(irreg_out_ptr, irreg_p, [2_i32])
      irreg_p = irreg_loc
    end if
  end function msspec_phagen_compute

  function msspec_phagen_compute_dirac(desc, lmax_type_out, k_re_out, k_im_out, &
                                       tl_kappa_out, t_mat_mag_ptr, rad_out, irreg_out_ptr, &
                                       irreg_mag_out_ptr, vcon_re_out, vcon_im_out, eftr_out) &
      bind(C, name="msspec_phagen_compute_dirac") result(ierr)
    type(msspec_phagen_desc_t), intent(in) :: desc
    integer(c_int32_t), intent(out) :: lmax_type_out(desc%n_types)
    real(c_double), intent(out) :: k_re_out, k_im_out, vcon_re_out, vcon_im_out, eftr_out
    complex(c_double_complex), intent(out) :: &
        tl_kappa_out(2_c_int32_t * desc%lmaxt + 1_c_int32_t, desc%n_types)
    type(c_ptr), value, intent(in) :: t_mat_mag_ptr, irreg_out_ptr, irreg_mag_out_ptr
    complex(c_double_complex), intent(out) :: rad_out(2)
    integer(c_int32_t) :: ierr

    real(c_double), pointer :: coords_p(:, :), ion_p(:), bxc_p(:), thm_p(:), phm_p(:)
    real(c_double), pointer :: mtr_p(:), mts_p(:)
    integer(c_int32_t), pointer :: z_p(:), grp_p(:), rep_p(:)
    complex(c_double_complex), pointer :: tmag_p(:, :, :), irreg_p(:), imag_p(:, :)
    real(wp) :: ion_arr(0:100), mtr_arr(desc%n_types), mts_arr(desc%n_types)
    complex(wp) :: k_wave, rad_m, rad_p, vcon, irreg_loc(2)
    integer(i32) :: nch
    logical :: charelx_flag

    k_re_out = 0.0_c_double; k_im_out = 0.0_c_double
    rad_out = (0.0_c_double, 0.0_c_double)
    irreg_loc = (0.0_wp, 0.0_wp)
    vcon_re_out = 0.0_c_double; vcon_im_out = 0.0_c_double; eftr_out = 0.0_c_double
    if (desc%n_types > 0_i32) lmax_type_out = 0_c_int32_t
    if (desc%lmaxt >= 0_i32 .and. desc%n_types > 0_i32) then
      tl_kappa_out = (0.0_c_double, 0.0_c_double)
    end if
    if (c_associated(irreg_out_ptr)) then
      call c_f_pointer(irreg_out_ptr, irreg_p, [2_i32])
      irreg_p = (0.0_c_double, 0.0_c_double)
    end if
    if (c_associated(irreg_mag_out_ptr) .and. desc%lmaxt >= 0_i32) then
      nch = n_dirac_channels(desc%lmaxt)
      call c_f_pointer(irreg_mag_out_ptr, imag_p, [nch, nch])
      imag_p = (0.0_c_double, 0.0_c_double)
    end if

    if (desc%n_atoms <= 0_i32 .or. desc%n_types <= 0_i32 .or. desc%lmaxt < 0_i32 .or. &
        .not. c_associated(desc%coords_ang) .or. .not. c_associated(desc%z_atoms) .or. &
        .not. c_associated(desc%groupn_1based) .or. .not. c_associated(desc%rep_idx_1based) .or. &
        .not. c_associated(desc%ionicity_by_z)) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    call c_f_pointer(desc%coords_ang, coords_p, [3_i32, desc%n_atoms])
    call c_f_pointer(desc%z_atoms, z_p, [desc%n_atoms])
    call c_f_pointer(desc%groupn_1based, grp_p, [desc%n_atoms])
    call c_f_pointer(desc%rep_idx_1based, rep_p, [desc%n_types])
    call c_f_pointer(desc%ionicity_by_z, ion_p, [101_i32])
    ion_arr(0:100) = ion_p(1:101)
    charelx_flag = (desc%charelx_ex /= 0_c_int32_t)
    mtr_arr = 0.0_wp
    mts_arr = 0.0_wp
    if (c_associated(desc%mt_radius_ang)) then
      call c_f_pointer(desc%mt_radius_ang, mtr_p, [desc%n_types])
      mtr_arr = mtr_p
    end if
    if (c_associated(desc%mt_radius_scale)) then
      call c_f_pointer(desc%mt_radius_scale, mts_p, [desc%n_types])
      mts_arr = mts_p
    end if

    if (c_associated(desc%b_xc_type_ry)) then
      if (.not. c_associated(desc%theta_m_rad) .or. .not. c_associated(desc%phi_m_rad) .or. &
          .not. c_associated(t_mat_mag_ptr)) then
        ierr = MSSPEC_ERR_INVALID_ARG
        return
      end if
      nch = n_dirac_channels(desc%lmaxt)
      call c_f_pointer(desc%b_xc_type_ry, bxc_p, [desc%n_types])
      call c_f_pointer(desc%theta_m_rad, thm_p, [desc%n_types])
      call c_f_pointer(desc%phi_m_rad, phm_p, [desc%n_types])
      call c_f_pointer(t_mat_mag_ptr, tmag_p, [nch, nch, desc%n_types])
      tmag_p = (0.0_c_double, 0.0_c_double)
      if (c_associated(irreg_mag_out_ptr)) then
        call c_f_pointer(irreg_mag_out_ptr, imag_p, [nch, nch])
        call phagen_compute_dirac_magnetic(desc%n_atoms, desc%n_types, coords_p, z_p, grp_p, &
                                           rep_p, desc%lmaxt, desc%ihole, desc%l0i, charelx_flag, &
                                           desc%i_exc_pot, desc%lmax_mode, desc%use_nr_limit, &
                                           desc%e_kin_ry, desc%gamma_ry, ion_arr, desc%ovlpfac, &
                                           bxc_p, desc%b_xc_mode, thm_p, phm_p, lmax_type_out, &
                                           k_wave, tl_kappa_out, tmag_p, rad_m, rad_p, vcon, &
                                           eftr_out, ierr, &
                                           hydrogen_radius_ang=desc%hydrogen_radius_ang, &
                                           mt_radius_ang_type=mtr_arr, &
                                           mt_radius_scale_type=mts_arr, &
                                           irreg_mag_out=imag_p)
      else
        call phagen_compute_dirac_magnetic(desc%n_atoms, desc%n_types, coords_p, z_p, grp_p, &
                                           rep_p, desc%lmaxt, desc%ihole, desc%l0i, charelx_flag, &
                                           desc%i_exc_pot, desc%lmax_mode, desc%use_nr_limit, &
                                           desc%e_kin_ry, desc%gamma_ry, ion_arr, desc%ovlpfac, &
                                           bxc_p, desc%b_xc_mode, thm_p, phm_p, lmax_type_out, &
                                           k_wave, tl_kappa_out, tmag_p, rad_m, rad_p, vcon, &
                                           eftr_out, ierr, &
                                           hydrogen_radius_ang=desc%hydrogen_radius_ang, &
                                           mt_radius_ang_type=mtr_arr, &
                                           mt_radius_scale_type=mts_arr)
      end if
    else
      call phagen_compute_dirac(desc%n_atoms, desc%n_types, coords_p, z_p, grp_p, rep_p, &
                                desc%lmaxt, desc%ihole, desc%l0i, charelx_flag, desc%i_exc_pot, &
                                desc%lmax_mode, desc%use_nr_limit, desc%e_kin_ry, desc%gamma_ry, &
                                ion_arr, desc%ovlpfac, lmax_type_out, k_wave, tl_kappa_out, &
                                rad_m, rad_p, vcon, eftr_out, ierr, irreg_out=irreg_loc, &
                                hydrogen_radius_ang=desc%hydrogen_radius_ang, &
                                mt_radius_ang_type=mtr_arr, mt_radius_scale_type=mts_arr)
    end if
    if (ierr /= MSSPEC_OK) return

    k_re_out = real(k_wave, kind=c_double); k_im_out = aimag(k_wave)
    rad_out(1) = rad_m
    rad_out(2) = rad_p
    vcon_re_out = real(vcon, kind=c_double); vcon_im_out = aimag(vcon)
    if (c_associated(irreg_out_ptr)) then
      call c_f_pointer(irreg_out_ptr, irreg_p, [2_i32])
      irreg_p = irreg_loc
    end if
  end function msspec_phagen_compute_dirac

  function msspec_phagen_compute_dirac_from_potential( &
      desc, lmax_type_out, k_re_out, k_im_out, tl_kappa_out, &
      t_mat_mag_out, rad_out, irreg_mag_out) &
      bind(C, name="msspec_phagen_compute_dirac_from_potential") result(ierr)
    type(msspec_ext_pot_desc_t), intent(in) :: desc
    integer(c_int32_t), intent(out) :: lmax_type_out(desc%n_types)
    real(c_double), intent(out) :: k_re_out, k_im_out
    complex(c_double_complex), intent(out) :: tl_kappa_out(2_i32 * desc%lmaxt + 1_i32, desc%n_types)
    complex(c_double_complex), intent(out) :: t_mat_mag_out(n_dirac_channels(desc%lmaxt), &
                                                            n_dirac_channels(desc%lmaxt), &
                                                            desc%n_types)
    complex(c_double_complex), intent(out) :: rad_out(2_i32)
    complex(c_double_complex), intent(out) :: irreg_mag_out(n_dirac_channels(desc%lmaxt), &
                                                            n_dirac_channels(desc%lmaxt))
    integer(c_int32_t) :: ierr

    integer(c_int32_t), pointer :: z_p(:), nr_p(:)
    real(c_double), pointer :: rmt_p(:), r_p(:, :), v_p(:, :), b_p(:, :), thm_p(:), phm_p(:)
    complex(wp) :: k_wave, rad_m, rad_p

    if (desc%n_types > 0_c_int32_t) lmax_type_out = 0_c_int32_t
    k_re_out = 0.0_c_double; k_im_out = 0.0_c_double
    tl_kappa_out = (0.0_c_double, 0.0_c_double)
    t_mat_mag_out = (0.0_c_double, 0.0_c_double)
    rad_out = (0.0_c_double, 0.0_c_double)
    irreg_mag_out = (0.0_c_double, 0.0_c_double)

    if (desc%n_types <= 0_c_int32_t .or. desc%nr_max < 8_c_int32_t .or. desc%lmaxt < 0_c_int32_t .or. &
        .not. c_associated(desc%z_types) .or. .not. c_associated(desc%nr_type) .or. &
        .not. c_associated(desc%r_mt_bohr) .or. .not. c_associated(desc%r_mesh_bohr) .or. &
        .not. c_associated(desc%v_avg_ry) .or. .not. c_associated(desc%b_xc_ry) .or. &
        .not. c_associated(desc%theta_m_rad) .or. .not. c_associated(desc%phi_m_rad)) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    call c_f_pointer(desc%z_types, z_p, [desc%n_types])
    call c_f_pointer(desc%nr_type, nr_p, [desc%n_types])
    call c_f_pointer(desc%r_mt_bohr, rmt_p, [desc%n_types])
    call c_f_pointer(desc%r_mesh_bohr, r_p, [desc%nr_max, desc%n_types])
    call c_f_pointer(desc%v_avg_ry, v_p, [desc%nr_max, desc%n_types])
    call c_f_pointer(desc%b_xc_ry, b_p, [desc%nr_max, desc%n_types])
    call c_f_pointer(desc%theta_m_rad, thm_p, [desc%n_types])
    call c_f_pointer(desc%phi_m_rad, phm_p, [desc%n_types])

    call phagen_compute_dirac_from_potential( &
        desc%n_types, desc%nr_max, desc%lmaxt, desc%ihole, desc%l0i, desc%use_nr_limit, &
        desc%e_ry, desc%vcon_re_ry, desc%vcon_im_ry, z_p, nr_p, rmt_p, r_p, v_p, b_p, &
        thm_p, phm_p, lmax_type_out, k_wave, tl_kappa_out, t_mat_mag_out, rad_m, rad_p, &
        irreg_mag_out, ierr)
    if (ierr /= MSSPEC_OK) return

    k_re_out = real(k_wave, kind=c_double); k_im_out = aimag(k_wave)
    rad_out(1) = rad_m
    rad_out(2) = rad_p
  end function msspec_phagen_compute_dirac_from_potential

end module spec_ped_capi
