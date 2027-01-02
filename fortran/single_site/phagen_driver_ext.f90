module phagen_driver_ext
  ! External spin-resolved radial potential driver for Dirac T-matrix and irregular G.
  use spec_kinds, only: wp, i32
  use spec_constants, only: PI_PH => PI, BOHR_K => PHAGEN_BOHR_K
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC
  use phagen_atomic, only: phagen_atom_core_wf
  use phagen_muffin_tin, only: ANTOAU_PHAGEN
  use phagen_scatter_f90, only: csbf_f90, cshf2_f90, defint0_c, integrcm_c
  use phagen_scatter_dirac, only: C_RY_INV2, solve_dirac_radial_kappa, &
                                  solve_dirac_magnetic_site, compute_dirac_mag_irreg_site, &
                                  rotate_dirac_tmatrix
  use spec_spin_angular, only: n_dirac_kappa, n_dirac_channels, index_to_kappa, kappa_to_l
  implicit none
  private

  public :: phagen_compute_dirac_from_potential

contains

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

end module phagen_driver_ext
