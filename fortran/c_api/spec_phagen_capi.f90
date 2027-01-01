module spec_phagen_capi
  ! Struct-based ISO_C_BINDING layer (ABI v17) for single-site phagen & mt_context_t cache.
  ! All phagen outputs are returned directly in the MsSpec propagator convention
  ! (k_im = -aimag(k_wave), conjugated tl/tl_kappa and native rad/irreg; magnetic
  ! t_mat_mag and irreg_mag already rotated with +phi_m_rad into MsSpec convention
  ! inside phagen_driver). External-potential rad_out stays unconjugated for parity.
  use, intrinsic :: iso_c_binding, only: c_int32_t, c_double, c_double_complex, &
                                         c_ptr, c_null_ptr, c_associated, &
                                         c_f_pointer, c_loc, c_sizeof
  use spec_kinds, only: wp, i32
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC, set_last_error
  use spec_capi_types, only: msspec_phagen_desc_t, msspec_ext_pot_desc_t
  use phagen_scatter_f90, only: solve_radial_phase_shifts
  use phagen_scatter_dirac, only: C_RY_INV2, solve_dirac_phase_shifts_uniform, &
                                  solve_dirac_magnetic_tmatrix_uniform
  use phagen_driver, only: mt_context_t, phagen_build_mt_context, &
                           phagen_eval_scalar_from_ctx, phagen_eval_dirac_from_ctx, &
                           phagen_eval_dirac_rad_rel_from_ctx, &
                           phagen_compute, phagen_compute_dirac, &
                           phagen_compute_dirac_magnetic, phagen_compute_dirac_from_potential
  use phagen_xc, only: compute_lsda_bxc_radial
  use spec_spin_angular, only: n_dirac_channels
  implicit none
  private

  public :: msspec_radial_phase_shifts
  public :: msspec_dirac_phase_shifts
  public :: msspec_dirac_magnetic_tmatrix
  public :: msspec_lsda_bxc_profile
  public :: msspec_phagen_compute
  public :: msspec_phagen_compute_dirac
  public :: msspec_phagen_compute_dirac_from_potential
  public :: msspec_mt_context_create
  public :: msspec_mt_context_destroy
  public :: msspec_mt_context_eval_scalar
  public :: msspec_mt_context_eval_dirac
  public :: msspec_mt_context_eval_dirac_rad_rel

contains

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

  function msspec_radial_phase_shifts(nr, r_mesh, v_pot_ry, e_kin_ry, lmax, delta_out, tl_out) &
      bind(C, name="msspec_radial_phase_shifts") result(ierr)
    integer(c_int32_t), value, intent(in) :: nr, lmax
    real(c_double), intent(in) :: r_mesh(nr), v_pot_ry(nr)
    real(c_double), value, intent(in) :: e_kin_ry
    real(c_double), intent(out) :: delta_out(lmax + 1_c_int32_t)
    complex(c_double_complex), intent(out) :: tl_out(lmax + 1_c_int32_t)
    integer(c_int32_t) :: ierr

    call set_last_error(MSSPEC_OK, "")
    if (lmax < 0_c_int32_t .or. nr <= 0_c_int32_t) then
      ierr = MSSPEC_ERR_INVALID_ARG
      call set_last_error(ierr, "radial_phase_shifts requires nr > 0 and lmax >= 0")
      return
    end if
    delta_out = 0.0_c_double
    tl_out = (0.0_c_double, 0.0_c_double)
    call solve_radial_phase_shifts(r_mesh, v_pot_ry, e_kin_ry, lmax, delta_out, tl_out, ierr)
    call record_err_if_needed(ierr, "solve_radial_phase_shifts failed")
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

    call set_last_error(MSSPEC_OK, "")
    if (lmax < 0_c_int32_t .or. nr <= 0_c_int32_t) then
      ierr = MSSPEC_ERR_INVALID_ARG
      call set_last_error(ierr, "dirac_phase_shifts requires nr > 0 and lmax >= 0")
      return
    end if
    delta_out = 0.0_c_double
    tl_out = (0.0_c_double, 0.0_c_double)
    c_inv2 = merge(0.0_wp, C_RY_INV2, use_nr_limit /= 0_c_int32_t)
    call solve_dirac_phase_shifts_uniform(nr, r_mesh, v_pot_ry, e_kin_ry, lmax, z_nuc, &
                                          c_inv2, delta_out, tl_out, ierr)
    call record_err_if_needed(ierr, "solve_dirac_phase_shifts_uniform failed")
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

    call set_last_error(MSSPEC_OK, "")
    if (lmax < 0_c_int32_t .or. nr <= 0_c_int32_t) then
      ierr = MSSPEC_ERR_INVALID_ARG
      call set_last_error(ierr, "dirac_magnetic_tmatrix requires nr > 0 and lmax >= 0")
      return
    end if
    t_mat_out = (0.0_c_double, 0.0_c_double)
    c_inv2 = merge(0.0_wp, C_RY_INV2, use_nr_limit /= 0_c_int32_t)
    call solve_dirac_magnetic_tmatrix_uniform(nr, r_mesh, v_pot_ry, b_xc_ry, e_kin_ry, lmax, &
                                              z_nuc, c_inv2, theta_m_rad, phi_m_rad, &
                                              t_mat_out, ierr)
    call record_err_if_needed(ierr, "solve_dirac_magnetic_tmatrix_uniform failed")
  end function msspec_dirac_magnetic_tmatrix

  function msspec_lsda_bxc_profile(nr, r_mesh, rho_4pir2, r_mt, mag_moment_mu_b, b_xc_ry_out) &
      bind(C, name="msspec_lsda_bxc_profile") result(ierr)
    integer(c_int32_t), value, intent(in) :: nr
    real(c_double), intent(in) :: r_mesh(nr), rho_4pir2(nr)
    real(c_double), value, intent(in) :: r_mt, mag_moment_mu_b
    real(c_double), intent(out) :: b_xc_ry_out(nr)
    integer(c_int32_t) :: ierr

    call set_last_error(MSSPEC_OK, "")
    if (nr <= 0_i32 .or. r_mt <= 0.0_wp) then
      if (nr > 0_i32) b_xc_ry_out = 0.0_c_double
      ierr = MSSPEC_ERR_INVALID_ARG
      call set_last_error(ierr, "lsda_bxc_profile requires nr > 0 and r_mt > 0")
      return
    end if
    call compute_lsda_bxc_radial(nr, r_mesh, rho_4pir2, r_mt, mag_moment_mu_b, b_xc_ry_out)
    ierr = MSSPEC_OK
  end function msspec_lsda_bxc_profile

  subroutine validate_phagen_desc(desc, ierr)
    type(msspec_phagen_desc_t), intent(in) :: desc
    integer(c_int32_t), intent(out) :: ierr

    if (.not. check_size(desc%struct_size, int(c_sizeof(desc), c_int32_t), &
                         "msspec_phagen_desc_t")) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (desc%n_atoms <= 0_i32 .or. desc%n_types <= 0_i32 .or. desc%lmaxt < 0_i32 .or. &
        .not. c_associated(desc%coords_ang) .or. .not. c_associated(desc%z_atoms) .or. &
        .not. c_associated(desc%groupn_1based) .or. .not. c_associated(desc%rep_idx_1based) .or. &
        .not. c_associated(desc%ionicity_by_z)) then
      ierr = MSSPEC_ERR_INVALID_ARG
      call set_last_error(ierr, "invalid phagen descriptor dimensions or NULL array pointer")
      return
    end if
    ierr = MSSPEC_OK
  end subroutine validate_phagen_desc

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

    call set_last_error(MSSPEC_OK, "")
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

    call validate_phagen_desc(desc, ierr)
    if (ierr /= MSSPEC_OK) return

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
    if (ierr /= MSSPEC_OK) then
      call set_last_error(ierr, "phagen_compute failed")
      return
    end if

    ! Convert directly to MsSpec propagator convention (no caller conjugation)
    k_re_out = real(k_wave, kind=c_double)
    k_im_out = -aimag(k_wave)
    tl_out = conjg(tl_out)
    rad_out = conjg(rad_out)
    vcon_re_out = real(vcon, kind=c_double)
    vcon_im_out = aimag(vcon)
    if (c_associated(irreg_out_ptr)) then
      call c_f_pointer(irreg_out_ptr, irreg_p, [2_i32])
      irreg_p = conjg(irreg_loc)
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

    call set_last_error(MSSPEC_OK, "")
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

    call validate_phagen_desc(desc, ierr)
    if (ierr /= MSSPEC_OK) return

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
        call set_last_error(ierr, "magnetic phagen requires theta_m, phi_m, and t_mat_mag")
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
    if (ierr /= MSSPEC_OK) then
      call set_last_error(ierr, "phagen_compute_dirac failed")
      return
    end if

    ! Convert directly to MsSpec propagator convention (t_mat_mag & irreg_mag already converted)
    k_re_out = real(k_wave, kind=c_double)
    k_im_out = -aimag(k_wave)
    tl_kappa_out = conjg(tl_kappa_out)
    rad_out(1) = conjg(rad_m)
    rad_out(2) = conjg(rad_p)
    vcon_re_out = real(vcon, kind=c_double)
    vcon_im_out = aimag(vcon)
    if (c_associated(irreg_out_ptr)) then
      call c_f_pointer(irreg_out_ptr, irreg_p, [2_i32])
      irreg_p = conjg(irreg_loc)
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

    call set_last_error(MSSPEC_OK, "")
    if (desc%n_types > 0_c_int32_t) lmax_type_out = 0_c_int32_t
    k_re_out = 0.0_c_double; k_im_out = 0.0_c_double
    tl_kappa_out = (0.0_c_double, 0.0_c_double)
    t_mat_mag_out = (0.0_c_double, 0.0_c_double)
    rad_out = (0.0_c_double, 0.0_c_double)
    irreg_mag_out = (0.0_c_double, 0.0_c_double)

    if (.not. check_size(desc%struct_size, int(c_sizeof(desc), c_int32_t), &
                         "msspec_ext_pot_desc_t")) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (desc%n_types <= 0_c_int32_t .or. desc%nr_max < 8_c_int32_t .or. desc%lmaxt < 0_c_int32_t .or. &
        .not. c_associated(desc%z_types) .or. .not. c_associated(desc%nr_type) .or. &
        .not. c_associated(desc%r_mt_bohr) .or. .not. c_associated(desc%r_mesh_bohr) .or. &
        .not. c_associated(desc%v_avg_ry) .or. .not. c_associated(desc%b_xc_ry) .or. &
        .not. c_associated(desc%theta_m_rad) .or. .not. c_associated(desc%phi_m_rad)) then
      ierr = MSSPEC_ERR_INVALID_ARG
      call set_last_error(ierr, "invalid ext_pot descriptor dimensions or NULL pointer")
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
    if (ierr /= MSSPEC_OK) then
      call set_last_error(ierr, "phagen_compute_dirac_from_potential failed")
      return
    end if

    ! External potential parity: keep rad_out unconjugated; conjugate k_im and tl_kappa.
    ! t_mat_mag_out and irreg_mag_out are already in MsSpec convention inside phagen_driver.
    k_re_out = real(k_wave, kind=c_double)
    k_im_out = -aimag(k_wave)
    tl_kappa_out = conjg(tl_kappa_out)
    rad_out(1) = rad_m
    rad_out(2) = rad_p
  end function msspec_phagen_compute_dirac_from_potential

  function msspec_mt_context_create(desc, ctx_out) &
      bind(C, name="msspec_mt_context_create") result(ierr)
    type(msspec_phagen_desc_t), intent(in) :: desc
    type(c_ptr), intent(out) :: ctx_out
    integer(c_int32_t) :: ierr

    type(mt_context_t), pointer :: ctx_p
    real(c_double), pointer :: coords_p(:, :), ion_p(:), mtr_p(:), mts_p(:)
    integer(c_int32_t), pointer :: z_p(:), grp_p(:), rep_p(:)
    real(wp) :: ion_arr(0:100), mtr_arr(desc%n_types), mts_arr(desc%n_types)
    logical :: charelx_flag
    integer(i32) :: alloc_stat

    call set_last_error(MSSPEC_OK, "")
    ctx_out = c_null_ptr
    call validate_phagen_desc(desc, ierr)
    if (ierr /= MSSPEC_OK) return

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

    allocate(ctx_p, stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      call set_last_error(ierr, "failed to allocate mt_context_t")
      return
    end if

    call phagen_build_mt_context(desc%n_atoms, desc%n_types, coords_p, z_p, grp_p, rep_p, &
                                 desc%ihole, desc%l0i, charelx_flag, desc%i_exc_pot, &
                                 ion_arr, desc%ovlpfac, ctx_p, ierr, &
                                 hydrogen_radius_ang=desc%hydrogen_radius_ang, &
                                 mt_radius_ang_type=mtr_arr, mt_radius_scale_type=mts_arr)
    if (ierr /= MSSPEC_OK) then
      deallocate(ctx_p)
      call set_last_error(ierr, "phagen_build_mt_context failed")
      return
    end if
    ctx_out = c_loc(ctx_p)
  end function msspec_mt_context_create

  function msspec_mt_context_destroy(ctx_ptr) &
      bind(C, name="msspec_mt_context_destroy") result(ierr)
    type(c_ptr), value, intent(in) :: ctx_ptr
    integer(c_int32_t) :: ierr
    type(mt_context_t), pointer :: ctx_p

    call set_last_error(MSSPEC_OK, "")
    if (c_associated(ctx_ptr)) then
      call c_f_pointer(ctx_ptr, ctx_p)
      deallocate(ctx_p)
    end if
    ierr = MSSPEC_OK
  end function msspec_mt_context_destroy

  function msspec_mt_context_eval_scalar(ctx_ptr, lmaxt, i_relc, lmax_mode, e_kin_ry, gamma_ry, &
                                         lmax_type_out, k_re_out, k_im_out, tl_out, rad_out, &
                                         irreg_out_ptr, vcon_re_out, vcon_im_out, eftr_out) &
      bind(C, name="msspec_mt_context_eval_scalar") result(ierr)
    type(c_ptr), value, intent(in) :: ctx_ptr, irreg_out_ptr
    integer(c_int32_t), value, intent(in) :: lmaxt, i_relc, lmax_mode
    real(c_double), value, intent(in) :: e_kin_ry, gamma_ry
    integer(c_int32_t), intent(out) :: lmax_type_out(*)
    real(c_double), intent(out) :: k_re_out, k_im_out, vcon_re_out, vcon_im_out, eftr_out
    complex(c_double_complex), intent(out) :: tl_out(*), rad_out(5)
    integer(c_int32_t) :: ierr

    type(mt_context_t), pointer :: ctx_p
    complex(c_double_complex), pointer :: irreg_p(:)
    complex(wp) :: k_wave, vcon, irreg_loc(2)

    call set_last_error(MSSPEC_OK, "")
    k_re_out = 0.0_c_double; k_im_out = 0.0_c_double
    rad_out = (0.0_c_double, 0.0_c_double)
    vcon_re_out = 0.0_c_double; vcon_im_out = 0.0_c_double; eftr_out = 0.0_c_double
    if (.not. c_associated(ctx_ptr) .or. lmaxt < 0_c_int32_t) then
      ierr = MSSPEC_ERR_INVALID_ARG
      call set_last_error(ierr, "mt_context_eval_scalar requires non-NULL ctx and lmaxt >= 0")
      return
    end if
    call c_f_pointer(ctx_ptr, ctx_p)
    block
      integer(i32) :: n_tl
      complex(wp), allocatable :: tl_buf(:, :)
      allocate(tl_buf(0:lmaxt, ctx_p%n_types))
      call phagen_eval_scalar_from_ctx(ctx_p, lmaxt, i_relc, lmax_mode, e_kin_ry, gamma_ry, &
                                       lmax_type_out(1:ctx_p%n_types), k_wave, tl_buf, rad_out, &
                                       vcon, eftr_out, ierr, irreg_out=irreg_loc)
      if (ierr /= MSSPEC_OK) then
        call set_last_error(ierr, "phagen_eval_scalar_from_ctx failed")
        return
      end if
      n_tl = (lmaxt + 1_i32) * ctx_p%n_types
      tl_out(1:n_tl) = reshape(conjg(tl_buf), [n_tl])
    end block
    k_re_out = real(k_wave, kind=c_double)
    k_im_out = -aimag(k_wave)
    rad_out = conjg(rad_out)
    vcon_re_out = real(vcon, kind=c_double)
    vcon_im_out = aimag(vcon)
    if (c_associated(irreg_out_ptr)) then
      call c_f_pointer(irreg_out_ptr, irreg_p, [2_i32])
      irreg_p = conjg(irreg_loc)
    end if
  end function msspec_mt_context_eval_scalar

  function msspec_mt_context_eval_dirac(ctx_ptr, lmaxt, lmax_mode, use_nr_limit, e_kin_ry, &
                                        gamma_ry, b_xc_ptr, b_xc_mode, thm_ptr, phm_ptr, &
                                        lmax_type_out, k_re_out, k_im_out, tl_kappa_out, &
                                        t_mat_mag_ptr, rad_out, irreg_out_ptr, &
                                        irreg_mag_out_ptr, vcon_re_out, vcon_im_out, eftr_out) &
      bind(C, name="msspec_mt_context_eval_dirac") result(ierr)
    type(c_ptr), value, intent(in) :: ctx_ptr, b_xc_ptr, thm_ptr, phm_ptr
    type(c_ptr), value, intent(in) :: t_mat_mag_ptr, irreg_out_ptr, irreg_mag_out_ptr
    integer(c_int32_t), value, intent(in) :: lmaxt, lmax_mode, use_nr_limit, b_xc_mode
    real(c_double), value, intent(in) :: e_kin_ry, gamma_ry
    integer(c_int32_t), intent(out) :: lmax_type_out(*)
    real(c_double), intent(out) :: k_re_out, k_im_out, vcon_re_out, vcon_im_out, eftr_out
    complex(c_double_complex), intent(out) :: tl_kappa_out(*), rad_out(2)
    integer(c_int32_t) :: ierr

    type(mt_context_t), pointer :: ctx_p
    real(c_double), pointer :: bxc_p(:), thm_p(:), phm_p(:)
    complex(c_double_complex), pointer :: tmag_p(:, :, :), irreg_p(:), imag_p(:, :)
    complex(wp) :: k_wave, rad_m, rad_p, vcon, irreg_loc(2)
    integer(i32) :: nch, nk, n_tl
    complex(wp), allocatable :: tl_buf(:, :)

    call set_last_error(MSSPEC_OK, "")
    k_re_out = 0.0_c_double; k_im_out = 0.0_c_double
    rad_out = (0.0_c_double, 0.0_c_double)
    irreg_loc = (0.0_wp, 0.0_wp)
    vcon_re_out = 0.0_c_double; vcon_im_out = 0.0_c_double; eftr_out = 0.0_c_double
    if (.not. c_associated(ctx_ptr) .or. lmaxt < 0_c_int32_t) then
      ierr = MSSPEC_ERR_INVALID_ARG
      call set_last_error(ierr, "mt_context_eval_dirac requires non-NULL ctx and lmaxt >= 0")
      return
    end if
    call c_f_pointer(ctx_ptr, ctx_p)
    nk = 2_i32 * lmaxt + 1_i32
    n_tl = nk * ctx_p%n_types
    allocate(tl_buf(nk, ctx_p%n_types))

    if (c_associated(b_xc_ptr)) then
      if (.not. c_associated(thm_ptr) .or. .not. c_associated(phm_ptr) .or. &
          .not. c_associated(t_mat_mag_ptr)) then
        ierr = MSSPEC_ERR_INVALID_ARG
        call set_last_error(ierr, "magnetic eval_dirac requires theta_m, phi_m, and t_mat_mag")
        return
      end if
      nch = n_dirac_channels(lmaxt)
      call c_f_pointer(b_xc_ptr, bxc_p, [ctx_p%n_types])
      call c_f_pointer(thm_ptr, thm_p, [ctx_p%n_types])
      call c_f_pointer(phm_ptr, phm_p, [ctx_p%n_types])
      call c_f_pointer(t_mat_mag_ptr, tmag_p, [nch, nch, ctx_p%n_types])
      tmag_p = (0.0_c_double, 0.0_c_double)
      if (c_associated(irreg_mag_out_ptr)) then
        call c_f_pointer(irreg_mag_out_ptr, imag_p, [nch, nch])
        imag_p = (0.0_c_double, 0.0_c_double)
        call phagen_eval_dirac_from_ctx(ctx_p, lmaxt, lmax_mode, use_nr_limit, &
                                        e_kin_ry, gamma_ry, &
                                        lmax_type_out(1:ctx_p%n_types), k_wave, tl_buf, &
                                        rad_m, rad_p, vcon, eftr_out, ierr, &
                                        is_magnetic=.true., b_xc_type_ry=bxc_p, &
                                        b_xc_mode=b_xc_mode, theta_m_rad=thm_p, &
                                        phi_m_rad=phm_p, t_mat_mag_out=tmag_p, &
                                        irreg_mag_out=imag_p)
      else
        call phagen_eval_dirac_from_ctx(ctx_p, lmaxt, lmax_mode, use_nr_limit, &
                                        e_kin_ry, gamma_ry, &
                                        lmax_type_out(1:ctx_p%n_types), k_wave, tl_buf, &
                                        rad_m, rad_p, vcon, eftr_out, ierr, &
                                        is_magnetic=.true., b_xc_type_ry=bxc_p, &
                                        b_xc_mode=b_xc_mode, theta_m_rad=thm_p, &
                                        phi_m_rad=phm_p, t_mat_mag_out=tmag_p)
      end if
    else
      call phagen_eval_dirac_from_ctx(ctx_p, lmaxt, lmax_mode, use_nr_limit, &
                                      e_kin_ry, gamma_ry, &
                                      lmax_type_out(1:ctx_p%n_types), k_wave, tl_buf, &
                                      rad_m, rad_p, vcon, eftr_out, ierr, &
                                      irreg_out=irreg_loc)
    end if
    if (ierr /= MSSPEC_OK) then
      call set_last_error(ierr, "phagen_eval_dirac_from_ctx failed")
      return
    end if

    tl_kappa_out(1:n_tl) = reshape(conjg(tl_buf), [n_tl])
    k_re_out = real(k_wave, kind=c_double)
    k_im_out = -aimag(k_wave)
    rad_out(1) = conjg(rad_m)
    rad_out(2) = conjg(rad_p)
    vcon_re_out = real(vcon, kind=c_double)
    vcon_im_out = aimag(vcon)
    if (c_associated(irreg_out_ptr)) then
      call c_f_pointer(irreg_out_ptr, irreg_p, [2_i32])
      irreg_p = conjg(irreg_loc)
    end if
  end function msspec_mt_context_eval_dirac

  function msspec_mt_context_eval_dirac_rad_rel(ctx_ptr, lmaxt, lmax_mode, use_nr_limit, &
                                                e_kin_ry, gamma_ry, rad_rel_out) &
      bind(C, name="msspec_mt_context_eval_dirac_rad_rel") result(ierr)
    type(c_ptr), value, intent(in) :: ctx_ptr
    integer(c_int32_t), value, intent(in) :: lmaxt, lmax_mode, use_nr_limit
    real(c_double), value, intent(in) :: e_kin_ry, gamma_ry
    complex(c_double_complex), intent(out) :: rad_rel_out(4)
    integer(c_int32_t) :: ierr

    type(mt_context_t), pointer :: ctx_p
    complex(wp) :: rrel_loc(4)

    call set_last_error(MSSPEC_OK, "")
    rad_rel_out = (0.0_c_double, 0.0_c_double)
    if (.not. c_associated(ctx_ptr) .or. lmaxt < 0_c_int32_t) then
      ierr = MSSPEC_ERR_INVALID_ARG
      call set_last_error(ierr, "mt_context_eval_dirac_rad_rel requires non-NULL ctx & lmaxt >= 0")
      return
    end if
    call c_f_pointer(ctx_ptr, ctx_p)
    call phagen_eval_dirac_rad_rel_from_ctx(ctx_p, lmaxt, lmax_mode, use_nr_limit, &
                                            e_kin_ry, gamma_ry, rrel_loc, ierr)
    if (ierr /= MSSPEC_OK) then
      call set_last_error(ierr, "phagen_eval_dirac_rad_rel_from_ctx failed")
      return
    end if
    rad_rel_out = conjg(rrel_loc)
  end function msspec_mt_context_eval_dirac_rad_rel

end module spec_phagen_capi
