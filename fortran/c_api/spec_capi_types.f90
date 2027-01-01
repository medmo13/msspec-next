module spec_capi_types
  ! ISO_C_BINDING descriptor structs for ABI v17 (frozen through v0.1.0).
  ! Every struct starts with field-0 struct_size (bytes) and uses explicit
  ! 8-byte alignment padding matching include/msspec_capi.h field-for-field.
  use, intrinsic :: iso_c_binding, only: c_int32_t, c_double, c_ptr, c_null_ptr, c_sizeof
  implicit none
  private

  public :: msspec_cluster_desc_t
  public :: msspec_tmatrix_desc_t
  public :: msspec_solver_desc_t
  public :: msspec_ped_desc_t
  public :: msspec_phagen_desc_t
  public :: msspec_ext_pot_desc_t
  public :: msspec_eig_desc_t
  public :: msspec_capi_struct_sizes

  type, bind(C) :: msspec_cluster_desc_t
    integer(c_int32_t) :: struct_size = 0_c_int32_t
    integer(c_int32_t) :: n_atoms = 0_c_int32_t
    integer(c_int32_t) :: absorber_idx = 1_c_int32_t
    integer(c_int32_t) :: pad_ = 0_c_int32_t
    real(c_double) :: z_surf = 0.0_c_double
    type(c_ptr) :: coords = c_null_ptr
    type(c_ptr) :: atom_type = c_null_ptr
    type(c_ptr) :: uj2 = c_null_ptr
    type(c_ptr) :: cos_fwd = c_null_ptr
    type(c_ptr) :: cos_bwd = c_null_ptr
    type(c_ptr) :: ra_cutoff_atom = c_null_ptr
  end type msspec_cluster_desc_t

  type, bind(C) :: msspec_tmatrix_desc_t
    integer(c_int32_t) :: struct_size = 0_c_int32_t
    integer(c_int32_t) :: n_types = 0_c_int32_t
    integer(c_int32_t) :: lmax_global = 0_c_int32_t
    integer(c_int32_t) :: ipotc = 1_c_int32_t
    integer(c_int32_t) :: is_magnetic = 0_c_int32_t
    integer(c_int32_t) :: pad_ = 0_c_int32_t
    real(c_double) :: k_re = 0.0_c_double
    real(c_double) :: k_im = 0.0_c_double
    type(c_ptr) :: lmax_type = c_null_ptr
    type(c_ptr) :: tl_flat = c_null_ptr
  end type msspec_tmatrix_desc_t

  type, bind(C) :: msspec_solver_desc_t
    integer(c_int32_t) :: struct_size = 0_c_int32_t
    integer(c_int32_t) :: algorithm = 0_c_int32_t
    integer(c_int32_t) :: n_scat = 3_c_int32_t
    integer(c_int32_t) :: i_ren = 0_c_int32_t
    integer(c_int32_t) :: n_ren = 1_c_int32_t
    integer(c_int32_t) :: ce_ngr = 2_c_int32_t
    integer(c_int32_t) :: ra_cutoff = 0_c_int32_t
    integer(c_int32_t) :: gmres_restart = 30_c_int32_t
    integer(c_int32_t) :: imfp = 2_c_int32_t
    integer(c_int32_t) :: legacy_compat = 0_c_int32_t
    integer(c_int32_t) :: idwsph = 0_c_int32_t
    integer(c_int32_t) :: iatts = 1_c_int32_t
    integer(c_int32_t) :: num_threads = 0_c_int32_t
    integer(c_int32_t) :: pad_ = 0_c_int32_t
    real(c_double) :: ren_omega_re = 1.0_c_double
    real(c_double) :: ren_omega_im = 0.0_c_double
    real(c_double) :: gmres_tol = 1.0e-10_c_double
    real(c_double) :: xmfp0 = 15.0_c_double
    real(c_double) :: ra_cutoff_damping = 0.0_c_double
  end type msspec_solver_desc_t

  type, bind(C) :: msspec_ped_desc_t
    integer(c_int32_t) :: struct_size = 0_c_int32_t
    integer(c_int32_t) :: li = 0_c_int32_t
    integer(c_int32_t) :: lf1 = 0_c_int32_t
    integer(c_int32_t) :: lf2 = 0_c_int32_t
    integer(c_int32_t) :: istep_lf = 2_c_int32_t
    integer(c_int32_t) :: kappa_i_sel = 0_c_int32_t
    integer(c_int32_t) :: ipol = 0_c_int32_t
    integer(c_int32_t) :: imod = 1_c_int32_t
    integer(c_int32_t) :: scan_is_theta = 1_c_int32_t
    integer(c_int32_t) :: pad_head_ = 0_c_int32_t
    real(c_double) :: e_kin = 0.0_c_double
    real(c_double) :: e_photon = 0.0_c_double
    real(c_double) :: v_int = 0.0_c_double
    real(c_double) :: th_lum_deg = -55.0_c_double
    real(c_double) :: ph_lum_deg = 0.0_c_double
    real(c_double) :: th0_deg = 0.0_c_double
    real(c_double) :: ph0_deg = 0.0_c_double
    real(c_double) :: rad_minus_re = 0.0_c_double
    real(c_double) :: rad_minus_im = 0.0_c_double
    real(c_double) :: rad_plus_re = 0.0_c_double
    real(c_double) :: rad_plus_im = 0.0_c_double
    real(c_double) :: irreg_minus_re = 0.0_c_double
    real(c_double) :: irreg_minus_im = 0.0_c_double
    real(c_double) :: irreg_plus_re = 0.0_c_double
    real(c_double) :: irreg_plus_im = 0.0_c_double
    integer(c_int32_t) :: irreg_mag_nch = 0_c_int32_t
    integer(c_int32_t) :: rad_rel_len = 0_c_int32_t
    integer(c_int32_t) :: flags = 0_c_int32_t
    integer(c_int32_t) :: pad_tail_ = 0_c_int32_t
    type(c_ptr) :: irreg_mag = c_null_ptr
    type(c_ptr) :: rad_rel = c_null_ptr
  end type msspec_ped_desc_t

  type, bind(C) :: msspec_phagen_desc_t
    integer(c_int32_t) :: struct_size = 0_c_int32_t
    integer(c_int32_t) :: n_atoms = 0_c_int32_t
    integer(c_int32_t) :: n_types = 0_c_int32_t
    integer(c_int32_t) :: lmaxt = 0_c_int32_t
    integer(c_int32_t) :: ihole = 1_c_int32_t
    integer(c_int32_t) :: l0i = 0_c_int32_t
    integer(c_int32_t) :: charelx_ex = 1_c_int32_t
    integer(c_int32_t) :: i_exc_pot = 5_c_int32_t
    integer(c_int32_t) :: i_relc = 0_c_int32_t
    integer(c_int32_t) :: lmax_mode = 2_c_int32_t
    integer(c_int32_t) :: use_nr_limit = 0_c_int32_t
    integer(c_int32_t) :: b_xc_mode = 0_c_int32_t
    integer(c_int32_t) :: flags = 0_c_int32_t
    integer(c_int32_t) :: pad_ = 0_c_int32_t
    real(c_double) :: e_kin_ry = 0.0_c_double
    real(c_double) :: gamma_ry = 0.0_c_double
    real(c_double) :: ovlpfac = 0.0_c_double
    real(c_double) :: hydrogen_radius_ang = 0.9_c_double
    type(c_ptr) :: coords_ang = c_null_ptr
    type(c_ptr) :: z_atoms = c_null_ptr
    type(c_ptr) :: groupn_1based = c_null_ptr
    type(c_ptr) :: rep_idx_1based = c_null_ptr
    type(c_ptr) :: ionicity_by_z = c_null_ptr
    type(c_ptr) :: b_xc_type_ry = c_null_ptr
    type(c_ptr) :: theta_m_rad = c_null_ptr
    type(c_ptr) :: phi_m_rad = c_null_ptr
    type(c_ptr) :: mt_radius_ang = c_null_ptr
    type(c_ptr) :: mt_radius_scale = c_null_ptr
  end type msspec_phagen_desc_t

  type, bind(C) :: msspec_ext_pot_desc_t
    integer(c_int32_t) :: struct_size = 0_c_int32_t
    integer(c_int32_t) :: n_types = 0_c_int32_t
    integer(c_int32_t) :: nr_max = 0_c_int32_t
    integer(c_int32_t) :: lmaxt = 0_c_int32_t
    integer(c_int32_t) :: ihole = 1_c_int32_t
    integer(c_int32_t) :: l0i = 0_c_int32_t
    integer(c_int32_t) :: use_nr_limit = 0_c_int32_t
    integer(c_int32_t) :: flags = 0_c_int32_t
    real(c_double) :: e_ry = 0.0_c_double
    real(c_double) :: vcon_re_ry = 0.0_c_double
    real(c_double) :: vcon_im_ry = 0.0_c_double
    type(c_ptr) :: z_types = c_null_ptr
    type(c_ptr) :: nr_type = c_null_ptr
    type(c_ptr) :: r_mt_bohr = c_null_ptr
    type(c_ptr) :: r_mesh_bohr = c_null_ptr
    type(c_ptr) :: v_avg_ry = c_null_ptr
    type(c_ptr) :: b_xc_ry = c_null_ptr
    type(c_ptr) :: theta_m_rad = c_null_ptr
    type(c_ptr) :: phi_m_rad = c_null_ptr
  end type msspec_ext_pot_desc_t

  type, bind(C) :: msspec_eig_desc_t
    integer(c_int32_t) :: struct_size = 0_c_int32_t
    integer(c_int32_t) :: method = 0_c_int32_t
    integer(c_int32_t) :: max_iter = 200_c_int32_t
    integer(c_int32_t) :: block_size = 6_c_int32_t
    integer(c_int32_t) :: legacy_compat = 0_c_int32_t
    integer(c_int32_t) :: pad_ = 0_c_int32_t
    real(c_double) :: tol = 1.0e-10_c_double
  end type msspec_eig_desc_t

contains

  function msspec_capi_struct_sizes(sizes_out) &
      bind(C, name="msspec_capi_struct_sizes") result(ierr)
    integer(c_int32_t), intent(out) :: sizes_out(7)
    integer(c_int32_t) :: ierr
    type(msspec_cluster_desc_t) :: d_clu
    type(msspec_tmatrix_desc_t) :: d_tmat
    type(msspec_solver_desc_t) :: d_sol
    type(msspec_ped_desc_t) :: d_ped
    type(msspec_phagen_desc_t) :: d_ph
    type(msspec_ext_pot_desc_t) :: d_ep
    type(msspec_eig_desc_t) :: d_eig

    sizes_out(1) = int(c_sizeof(d_clu), c_int32_t)
    sizes_out(2) = int(c_sizeof(d_tmat), c_int32_t)
    sizes_out(3) = int(c_sizeof(d_sol), c_int32_t)
    sizes_out(4) = int(c_sizeof(d_ped), c_int32_t)
    sizes_out(5) = int(c_sizeof(d_ph), c_int32_t)
    sizes_out(6) = int(c_sizeof(d_ep), c_int32_t)
    sizes_out(7) = int(c_sizeof(d_eig), c_int32_t)
    ierr = 0_c_int32_t
  end function msspec_capi_struct_sizes

end module spec_capi_types
