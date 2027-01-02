module spec_spectro_capi
  ! Struct-based ISO_C_BINDING layer (ABI v17) for spectroscopies and EIG.
  ! Validates field-0 struct_size on every descriptor and populates thread-local
  ! msspec_last_error on every entry (clear on entry, set message on error).
  use, intrinsic :: iso_c_binding, only: c_int32_t, c_double, c_double_complex, &
                                         c_associated, c_f_pointer, c_sizeof
  use spec_kinds, only: wp, i32
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, set_last_error
  use spec_types, only: cluster_t, tmatrix_t, ped_request_t
  use spec_capi_types, only: msspec_cluster_desc_t, msspec_tmatrix_desc_t, &
                             msspec_solver_desc_t, msspec_ped_desc_t, &
                             msspec_eig_desc_t
  use spec_propagator, only: build_tg_matrix
  use spec_eig, only: spectral_radius_power, spectral_radius_arnoldi, spectral_radius_dense
  use spec_ped, only: compute_ped_scan
  use spec_ped_dirac, only: compute_ped_dirac_scan
  use spec_xas, only: compute_xas_point
  use spec_xas_dirac, only: compute_xas_dirac_point
  use spec_leed, only: compute_leed_scan
  use spec_aed, only: compute_aed_scan
  use spec_propagator_dirac, only: dirac_tmatrix_t
  use spec_spin_angular, only: n_dirac_channels
  !$ use omp_lib, only: omp_set_num_threads, omp_get_max_threads
  implicit none
  private

  public :: msspec_set_num_threads
  public :: msspec_ped_scan
  public :: msspec_ped_dirac_scan
  public :: msspec_xas_point
  public :: msspec_xas_dirac_point
  public :: msspec_leed_scan
  public :: msspec_aed_scan
  public :: msspec_eig_spectral_radius

contains

  function msspec_set_num_threads(n_threads) &
      bind(C, name="msspec_set_num_threads") result(actual)
    integer(c_int32_t), value, intent(in) :: n_threads
    integer(c_int32_t) :: actual
    actual = 1_c_int32_t
    !$ if (n_threads > 0_c_int32_t) call omp_set_num_threads(int(n_threads))
    !$ actual = int(omp_get_max_threads(), c_int32_t)
  end function msspec_set_num_threads

  subroutine apply_solver_threads(n_req, n_prev)
    integer(c_int32_t), intent(in) :: n_req
    integer(c_int32_t), intent(out) :: n_prev
    n_prev = 0_c_int32_t
    !$ if (n_req > 0_c_int32_t) then
    !$   n_prev = int(omp_get_max_threads(), c_int32_t)
    !$   call omp_set_num_threads(int(n_req))
    !$ end if
  end subroutine apply_solver_threads

  subroutine restore_solver_threads(n_prev)
    integer(c_int32_t), intent(in) :: n_prev
    !$ if (n_prev > 0_c_int32_t) call omp_set_num_threads(int(n_prev))
  end subroutine restore_solver_threads

  logical function check_size(got, expected, label)
    integer(c_int32_t), intent(in) :: got, expected
    character(len=*), intent(in) :: label
    if (got /= expected) then
      call set_last_error(MSSPEC_ERR_INVALID_ARG, "struct_size mismatch for " // trim(label))
      check_size = .false.
    else
      check_size = .true.
    end if
  end function check_size

  subroutine record_err_if_needed(ierr, fallback_msg)
    integer(c_int32_t), intent(in) :: ierr
    character(len=*), intent(in) :: fallback_msg
    if (ierr /= MSSPEC_OK) call set_last_error(ierr, fallback_msg)
  end subroutine record_err_if_needed

  subroutine unpack_cluster(desc, require_absorber, clu, ierr)
    type(msspec_cluster_desc_t), intent(in) :: desc
    logical, intent(in) :: require_absorber
    type(cluster_t), intent(out) :: clu
    integer(c_int32_t), intent(out) :: ierr

    real(c_double), pointer :: coords_p(:, :), uj2_p(:), cfwd_p(:), cbwd_p(:)
    integer(c_int32_t), pointer :: atype_p(:), ra_p(:)

    ierr = MSSPEC_ERR_INVALID_ARG
    if (.not. check_size(desc%struct_size, int(c_sizeof(desc), c_int32_t), &
                         "msspec_cluster_desc_t")) return
    if (desc%n_atoms <= 0_c_int32_t) then
      call set_last_error(ierr, "cluster.n_atoms must be > 0")
      return
    end if
    if (require_absorber .and. &
        (desc%absorber_idx < 1_c_int32_t .or. desc%absorber_idx > desc%n_atoms)) then
      call set_last_error(ierr, "cluster.absorber_idx out of range [1, n_atoms]")
      return
    end if
    if (.not. c_associated(desc%coords) .or. .not. c_associated(desc%atom_type)) then
      call set_last_error(ierr, "cluster.coords and cluster.atom_type must be non-NULL")
      return
    end if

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
    if (.not. check_size(desc%struct_size, int(c_sizeof(desc), c_int32_t), &
                         "msspec_tmatrix_desc_t")) return
    if (desc%n_types <= 0_c_int32_t .or. desc%lmax_global < 0_c_int32_t) then
      call set_last_error(ierr, "tmatrix.n_types must be > 0 and lmax_global >= 0")
      return
    end if
    if (.not. c_associated(desc%lmax_type) .or. .not. c_associated(desc%tl_flat)) then
      call set_last_error(ierr, "tmatrix.lmax_type and tmatrix.tl_flat must be non-NULL")
      return
    end if

    call c_f_pointer(desc%lmax_type, lmax_p, [desc%n_types])
    call c_f_pointer(desc%tl_flat, tl_p, [desc%lmax_global + 1_c_int32_t, desc%n_types])
    if (any(clu%atom_type < 1_i32 .or. clu%atom_type > desc%n_types)) then
      call set_last_error(ierr, "cluster.atom_type out of range [1, n_types]")
      return
    end if
    if (any(lmax_p < 0_i32 .or. lmax_p > desc%lmax_global)) then
      call set_last_error(ierr, "tmatrix.lmax_type out of range [0, lmax_global]")
      return
    end if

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
    if (.not. check_size(desc%struct_size, int(c_sizeof(desc), c_int32_t), &
                         "msspec_tmatrix_desc_t")) return
    if (desc%n_types <= 0_c_int32_t .or. desc%lmax_global < 0_c_int32_t) then
      call set_last_error(ierr, "dirac tmatrix.n_types must be > 0 and lmax_global >= 0")
      return
    end if
    if (.not. c_associated(desc%lmax_type) .or. .not. c_associated(desc%tl_flat)) then
      call set_last_error(ierr, "dirac tmatrix pointers must be non-NULL")
      return
    end if

    call c_f_pointer(desc%lmax_type, lmax_p, [desc%n_types])
    if (any(clu%atom_type < 1_i32 .or. clu%atom_type > desc%n_types)) then
      call set_last_error(ierr, "cluster.atom_type out of range [1, n_types]")
      return
    end if
    if (any(lmax_p < 0_i32 .or. lmax_p > desc%lmax_global)) then
      call set_last_error(ierr, "dirac tmatrix.lmax_type out of range [0, lmax_global]")
      return
    end if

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
    complex(c_double_complex), pointer :: imag_p(:, :), rrel_p(:)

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
    if (ped%rad_rel_len > 0_c_int32_t .and. c_associated(ped%rad_rel)) then
      call c_f_pointer(ped%rad_rel, rrel_p, [ped%rad_rel_len])
      allocate(req%rad_rel(ped%rad_rel_len))
      req%rad_rel = rrel_p
    end if
    req%flags = ped%flags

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
    integer(c_int32_t) :: prev_threads

    call set_last_error(MSSPEC_OK, "")
    if (n_pts > 0_i32) then
      direct_out = 0.0_c_double
      cross_out = 0.0_c_double
    end if
    if (.not. check_size(sol_d%struct_size, int(c_sizeof(sol_d), c_int32_t), &
                         "msspec_solver_desc_t")) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (.not. check_size(ped_d%struct_size, int(c_sizeof(ped_d), c_int32_t), &
                         "msspec_ped_desc_t")) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (n_pts <= 0_i32 .or. ped_d%istep_lf <= 0_c_int32_t) then
      ierr = MSSPEC_ERR_INVALID_ARG
      call set_last_error(ierr, "ped_scan requires n_pts > 0 and istep_lf > 0")
      return
    end if
    call unpack_cluster(clu_d, .true., clu, ierr)
    if (ierr /= MSSPEC_OK) return
    call unpack_tmatrix(tmat_d, clu, tmat, ierr)
    if (ierr /= MSSPEC_OK) return
    call unpack_ped_req(sol_d, ped_d, req)
    call apply_solver_threads(sol_d%num_threads, prev_threads)
    call compute_ped_scan(clu, tmat, req, theta_deg, phi_deg, direct_out, cross_out, ierr)
    call restore_solver_threads(prev_threads)
    call record_err_if_needed(ierr, "compute_ped_scan failed")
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
    integer(c_int32_t) :: prev_threads

    call set_last_error(MSSPEC_OK, "")
    if (n_pts > 0_i32) then
      direct_out = 0.0_c_double
      cross_out = 0.0_c_double
      spin_up_out = 0.0_c_double
      spin_dn_out = 0.0_c_double
      spin_pol_out = 0.0_c_double
    end if
    if (.not. check_size(sol_d%struct_size, int(c_sizeof(sol_d), c_int32_t), &
                         "msspec_solver_desc_t")) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (.not. check_size(ped_d%struct_size, int(c_sizeof(ped_d), c_int32_t), &
                         "msspec_ped_desc_t")) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (n_pts <= 0_i32 .or. ped_d%istep_lf <= 0_c_int32_t) then
      ierr = MSSPEC_ERR_INVALID_ARG
      call set_last_error(ierr, "ped_dirac_scan requires n_pts > 0 and istep_lf > 0")
      return
    end if
    call unpack_cluster(clu_d, .true., clu, ierr)
    if (ierr /= MSSPEC_OK) return
    call unpack_dirac_tmatrix(dtmat_d, clu, dtmat, ierr)
    if (ierr /= MSSPEC_OK) return
    call unpack_ped_req(sol_d, ped_d, req)
    call apply_solver_threads(sol_d%num_threads, prev_threads)
    call compute_ped_dirac_scan(clu, dtmat, req, ped_d%kappa_i_sel, theta_deg, phi_deg, &
                                direct_out, cross_out, spin_up_out, spin_dn_out, &
                                spin_pol_out, ierr)
    call restore_solver_threads(prev_threads)
    call record_err_if_needed(ierr, "compute_ped_dirac_scan failed")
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
    integer(c_int32_t) :: prev_threads

    call set_last_error(MSSPEC_OK, "")
    sigma_out = 0.0_c_double
    sigma0_out = 0.0_c_double
    if (.not. check_size(sol_d%struct_size, int(c_sizeof(sol_d), c_int32_t), &
                         "msspec_solver_desc_t")) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (.not. check_size(ped_d%struct_size, int(c_sizeof(ped_d), c_int32_t), &
                         "msspec_ped_desc_t")) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (ped_d%istep_lf <= 0_c_int32_t) then
      ierr = MSSPEC_ERR_INVALID_ARG
      call set_last_error(ierr, "xas_point requires istep_lf > 0")
      return
    end if
    call unpack_cluster(clu_d, .true., clu, ierr)
    if (ierr /= MSSPEC_OK) return
    call unpack_tmatrix(tmat_d, clu, tmat, ierr)
    if (ierr /= MSSPEC_OK) return
    call unpack_ped_req(sol_d, ped_d, req)
    call apply_solver_threads(sol_d%num_threads, prev_threads)
    call compute_xas_point(clu, tmat, req, pol_mode, pol_vec, sigma_out, sigma0_out, ierr)
    call restore_solver_threads(prev_threads)
    call record_err_if_needed(ierr, "compute_xas_point failed")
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
    integer(c_int32_t) :: prev_threads

    call set_last_error(MSSPEC_OK, "")
    sigma_out = 0.0_c_double
    sigma0_out = 0.0_c_double
    if (.not. check_size(sol_d%struct_size, int(c_sizeof(sol_d), c_int32_t), &
                         "msspec_solver_desc_t")) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (.not. check_size(ped_d%struct_size, int(c_sizeof(ped_d), c_int32_t), &
                         "msspec_ped_desc_t")) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (ped_d%istep_lf <= 0_c_int32_t) then
      ierr = MSSPEC_ERR_INVALID_ARG
      call set_last_error(ierr, "xas_dirac_point requires istep_lf > 0")
      return
    end if
    call unpack_cluster(clu_d, .true., clu, ierr)
    if (ierr /= MSSPEC_OK) return
    call unpack_dirac_tmatrix(dtmat_d, clu, dtmat, ierr)
    if (ierr /= MSSPEC_OK) return
    call unpack_ped_req(sol_d, ped_d, req)
    call apply_solver_threads(sol_d%num_threads, prev_threads)
    call compute_xas_dirac_point(clu, dtmat, req, ped_d%kappa_i_sel, pol_mode, pol_vec, &
                                 sigma_out, sigma0_out, ierr)
    call restore_solver_threads(prev_threads)
    call record_err_if_needed(ierr, "compute_xas_dirac_point failed")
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
    integer(c_int32_t) :: prev_threads

    call set_last_error(MSSPEC_OK, "")
    if (n_pts > 0_i32) then
      amp_re_out = 0.0_c_double
      amp_im_out = 0.0_c_double
      intensity_out = 0.0_c_double
    end if
    if (.not. check_size(sol_d%struct_size, int(c_sizeof(sol_d), c_int32_t), &
                         "msspec_solver_desc_t")) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (n_pts <= 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      call set_last_error(ierr, "leed_scan requires n_pts > 0")
      return
    end if
    call unpack_cluster(clu_d, .false., clu, ierr)
    if (ierr /= MSSPEC_OK) return
    call unpack_tmatrix(tmat_d, clu, tmat, ierr)
    if (ierr /= MSSPEC_OK) return
    call apply_solver_threads(sol_d%num_threads, prev_threads)
    call compute_leed_scan(clu, tmat, th_in_deg, ph_in_deg, sol_d%algorithm, sol_d%n_scat, &
                           sol_d%imfp, sol_d%iatts, e_kin, v_int, sol_d%xmfp0, &
                           sol_d%legacy_compat, th_out_deg, ph_out_deg, &
                           amp_re_out, amp_im_out, intensity_out, ierr)
    call restore_solver_threads(prev_threads)
    call record_err_if_needed(ierr, "compute_leed_scan failed")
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
    integer(c_int32_t) :: prev_threads

    call set_last_error(MSSPEC_OK, "")
    if (n_pts > 0_i32) then
      direct_out = 0.0_c_double
      cross_out = 0.0_c_double
    end if
    if (.not. check_size(sol_d%struct_size, int(c_sizeof(sol_d), c_int32_t), &
                         "msspec_solver_desc_t")) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (n_pts <= 0_i32 .or. l_emit < 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      call set_last_error(ierr, "aed_scan requires n_pts > 0 and l_emit >= 0")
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
    req%gmres_restart = sol_d%gmres_restart
    req%gmres_tol = sol_d%gmres_tol
    req%legacy_compat = sol_d%legacy_compat
    req%idwsph = sol_d%idwsph
    req%iatts = sol_d%iatts
    req%e_kin = e_kin
    req%v_int = v_int
    req%xmfp0 = sol_d%xmfp0
    amp_emit = cmplx(amp_emit_re, amp_emit_im, kind=wp)
    call apply_solver_threads(sol_d%num_threads, prev_threads)
    call compute_aed_scan(clu, tmat, req, l_emit, amp_emit, theta_deg, phi_deg, &
                          direct_out, cross_out, ierr)
    call restore_solver_threads(prev_threads)
    call record_err_if_needed(ierr, "compute_aed_scan failed")
  end function msspec_aed_scan

  function msspec_eig_spectral_radius(clu_d, tmat_d, eig_d, rho_out, n_iter_out) &
      bind(C, name="msspec_eig_spectral_radius") result(ierr)
    type(msspec_cluster_desc_t), intent(in) :: clu_d
    type(msspec_tmatrix_desc_t), intent(in) :: tmat_d
    type(msspec_eig_desc_t), intent(in) :: eig_d
    real(c_double), intent(out) :: rho_out
    integer(c_int32_t), intent(out) :: n_iter_out
    integer(c_int32_t) :: ierr

    type(cluster_t) :: clu
    type(tmatrix_t) :: tmat
    complex(wp), allocatable :: tg_mat(:, :)
    integer(i32), allocatable :: offsets(:)

    call set_last_error(MSSPEC_OK, "")
    rho_out = 0.0_c_double
    n_iter_out = 0_c_int32_t
    if (.not. check_size(eig_d%struct_size, int(c_sizeof(eig_d), c_int32_t), &
                         "msspec_eig_desc_t")) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (eig_d%max_iter <= 0_c_int32_t .or. eig_d%tol <= 0.0_c_double) then
      ierr = MSSPEC_ERR_INVALID_ARG
      call set_last_error(ierr, "eig requires max_iter > 0 and tol > 0")
      return
    end if
    call unpack_cluster(clu_d, .true., clu, ierr)
    if (ierr /= MSSPEC_OK) return
    call unpack_tmatrix(tmat_d, clu, tmat, ierr)
    if (ierr /= MSSPEC_OK) return

    call build_tg_matrix(clu, tmat, tmat%k_wave, eig_d%legacy_compat, tg_mat, offsets, ierr)
    if (ierr /= MSSPEC_OK) then
      call set_last_error(ierr, "build_tg_matrix failed in eig_spectral_radius")
      return
    end if

    select case (eig_d%method)
    case (0_c_int32_t)
      call spectral_radius_power(tg_mat, eig_d%max_iter, eig_d%tol, rho_out, n_iter_out, ierr)
    case (1_c_int32_t)
      call spectral_radius_arnoldi(tg_mat, eig_d%block_size, eig_d%max_iter, eig_d%tol, &
                                   rho_out, n_iter_out, ierr)
    case (2_c_int32_t)
      call spectral_radius_dense(tg_mat, rho_out, n_iter_out, ierr)
    case default
      ierr = MSSPEC_ERR_INVALID_ARG
      call set_last_error(ierr, "unsupported eig.method (expected 0=power, 1=arnoldi, 2=inversion)")
      return
    end select
    call record_err_if_needed(ierr, "eig_spectral_radius solver failed")
  end function msspec_eig_spectral_radius

end module spec_spectro_capi
