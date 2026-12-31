module spec_leed
  use spec_kinds, only: wp, i32
  use spec_constants, only: DEG2RAD, C_I, C_ZERO, C_ONE, LEGACY_DEG2RAD
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC, MSSPEC_ERR_NUMERIC
  use spec_math, only: ylm_all
  use spec_types, only: cluster_t, tmatrix_t, mfp_value
  use spec_propagator, only: build_tg_matrix, build_atom_offsets
  implicit none
  private

  public :: compute_leed_scan

  interface
    subroutine zgetrf(m, n, a, lda, ipiv, info)
      import :: wp, i32
      integer(i32), intent(in) :: m, n, lda
      complex(wp), intent(inout) :: a(lda, *)
      integer(i32), intent(out) :: ipiv(*)
      integer(i32), intent(out) :: info
    end subroutine zgetrf

    subroutine zgetrs(trans, n, nrhs, a, lda, ipiv, b, ldb, info)
      import :: wp, i32
      character(len=1), intent(in) :: trans
      integer(i32), intent(in) :: n, nrhs, lda, ldb
      complex(wp), intent(in) :: a(lda, *)
      integer(i32), intent(in) :: ipiv(*)
      complex(wp), intent(inout) :: b(ldb, *)
      integer(i32), intent(out) :: info
    end subroutine zgetrs

    subroutine zgemv(trans, m, n, alpha, a, lda, x, incx, beta, y, incy)
      import :: wp, i32
      character(len=1), intent(in) :: trans
      integer(i32), intent(in) :: m, n, lda, incx, incy
      complex(wp), intent(in) :: alpha, beta
      complex(wp), intent(in) :: a(lda, *), x(*)
      complex(wp), intent(inout) :: y(*)
    end subroutine zgemv
  end interface

contains

  subroutine compute_leed_scan(clu, tmat, th_in_deg, ph_in_deg, algorithm, n_scat, &
                               imfp, iatts, e_kin, v_int, xmfp0, legacy_compat, &
                               th_out_deg, ph_out_deg, amp_re_out, amp_im_out, &
                               intensity_out, ierr)
    ! Elastic finite-cluster LEED scattering amplitude and intensity I = |f(k_out, k_in)|^2.
    ! Solves (I - T*G) * X = T * E_in with exact time-reversal reciprocity:
    !   f(-k_in, -k_out) == f(k_out, k_in) when symmetric attenuation |cos(theta)| is used.
    type(cluster_t), intent(in) :: clu
    type(tmatrix_t), intent(in) :: tmat
    real(wp), intent(in) :: th_in_deg, ph_in_deg, e_kin, v_int, xmfp0
    integer(i32), intent(in) :: algorithm, n_scat, imfp, iatts, legacy_compat
    real(wp), intent(in) :: th_out_deg(:), ph_out_deg(:)
    real(wp), intent(out) :: amp_re_out(:), amp_im_out(:), intensity_out(:)
    integer(i32), intent(out) :: ierr

    integer(i32) :: nat, n_pts, n_tot, lmax_g, nlm_g, j_at, j_typ, lj_max, lj, mj
    integer(i32) :: row, j_pt, s, info, alloc_stat
    integer(i32), allocatable :: offsets(:), ipiv(:)
    real(wp) :: d2r, xmfp, gamma_att, vkr, rth_in, rph_in, rth_out, rph_out
    real(wp) :: kin_hat(3), kout_hat(3), dz_j, att_in, att_out, cs_in, cs_out
    complex(wp) :: k_eff, ph_in, ph_out, f_amp
    complex(wp), allocatable :: tg_mat(:, :), a_mat(:, :), e_in(:), x_sol(:), x_tmp(:)
    complex(wp), allocatable :: ylm_in(:), ylm_out(:)

    nat = clu%n_atoms
    n_pts = size(th_out_deg)
    lmax_g = tmat%lmax_global
    nlm_g = (lmax_g + 1_i32) * (lmax_g + 1_i32)
    if (nat <= 0_i32 .or. n_pts <= 0_i32 .or. size(ph_out_deg) /= n_pts .or. &
        size(amp_re_out) < n_pts .or. size(amp_im_out) < n_pts .or. &
        size(intensity_out) < n_pts) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    d2r = merge(LEGACY_DEG2RAD, DEG2RAD, legacy_compat /= 0_i32)
    xmfp = mfp_value(imfp, e_kin, v_int, xmfp0)
    gamma_att = 0.5_wp / xmfp
    k_eff = tmat%k_wave
    if (tmat%ipotc == 0_i32) then
      k_eff = k_eff + C_I * gamma_att
    end if
    vkr = real(k_eff, kind=wp)

    allocate(offsets(nat + 1_i32), ylm_in(nlm_g), ylm_out(nlm_g), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    call build_atom_offsets(clu, tmat, offsets, n_tot)

    allocate(e_in(n_tot), x_sol(n_tot), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if

    rth_in = th_in_deg * d2r
    rph_in = ph_in_deg * d2r
    kin_hat(1) = sin(rth_in) * cos(rph_in)
    kin_hat(2) = sin(rth_in) * sin(rph_in)
    kin_hat(3) = cos(rth_in)
    cs_in = max(abs(kin_hat(3)), 1.0e-3_wp)

    call ylm_all(lmax_g, rth_in, rph_in, ylm_in, ierr)
    if (ierr /= MSSPEC_OK) return

    e_in = C_ZERO
    do j_at = 1_i32, nat
      j_typ = clu%atom_type(j_at)
      lj_max = tmat%lmax_type(j_typ)
      att_in = 1.0_wp
      if (iatts /= 0_i32) then
        dz_j = max(0.0_wp, clu%z_surf - clu%coords(3, j_at))
        att_in = exp(-dz_j * gamma_att / cs_in)
      end if
      ph_in = att_in * exp(C_I * vkr * dot_product(kin_hat, clu%coords(:, j_at)))
      do lj = 0_i32, lj_max
        do mj = -lj, lj
          row = offsets(j_at) + lj * (lj + 1_i32) + mj
          e_in(row) = tmat%tl(lj, j_typ) * ph_in * conjg(ylm_in(lj * (lj + 1_i32) + mj + 1_i32))
        end do
      end do
    end do

    if (nat == 1_i32) then
      x_sol = e_in
    else
      call build_tg_matrix(clu, tmat, k_eff, legacy_compat, tg_mat, offsets, ierr)
      if (ierr /= MSSPEC_OK) return

      if (algorithm == 0_i32) then
        allocate(a_mat(n_tot, n_tot), ipiv(n_tot), stat=alloc_stat)
        if (alloc_stat /= 0) then
          ierr = MSSPEC_ERR_ALLOC
          return
        end if
        a_mat = -tg_mat
        do row = 1_i32, n_tot
          a_mat(row, row) = a_mat(row, row) + C_ONE
        end do
        x_sol = e_in
        call zgetrf(n_tot, n_tot, a_mat, n_tot, ipiv, info)
        if (info /= 0_i32) then
          ierr = MSSPEC_ERR_NUMERIC
          return
        end if
        call zgetrs('N', n_tot, 1_i32, a_mat, n_tot, ipiv, x_sol, n_tot, info)
        if (info /= 0_i32) then
          ierr = MSSPEC_ERR_NUMERIC
          return
        end if
      else if (algorithm == 1_i32 .or. algorithm == 2_i32) then
        allocate(x_tmp(n_tot), stat=alloc_stat)
        if (alloc_stat /= 0) then
          ierr = MSSPEC_ERR_ALLOC
          return
        end if
        x_sol = e_in
        do s = 1_i32, n_scat
          call zgemv('N', n_tot, n_tot, C_ONE, tg_mat, n_tot, e_in, 1_i32, C_ZERO, x_tmp, 1_i32)
          x_sol = x_sol + x_tmp
          e_in = x_tmp
        end do
      else
        ierr = MSSPEC_ERR_INVALID_ARG
        return
      end if
    end if

    do j_pt = 1_i32, n_pts
      rth_out = th_out_deg(j_pt) * d2r
      rph_out = ph_out_deg(j_pt) * d2r
      kout_hat(1) = sin(rth_out) * cos(rph_out)
      kout_hat(2) = sin(rth_out) * sin(rph_out)
      kout_hat(3) = cos(rth_out)
      cs_out = max(abs(kout_hat(3)), 1.0e-3_wp)

      call ylm_all(lmax_g, rth_out, rph_out, ylm_out, ierr)
      if (ierr /= MSSPEC_OK) return

      f_amp = C_ZERO
      do j_at = 1_i32, nat
        j_typ = clu%atom_type(j_at)
        lj_max = tmat%lmax_type(j_typ)
        att_out = 1.0_wp
        if (iatts /= 0_i32) then
          dz_j = max(0.0_wp, clu%z_surf - clu%coords(3, j_at))
          att_out = exp(-dz_j * gamma_att / cs_out)
        end if
        ph_out = att_out * exp(-C_I * vkr * dot_product(kout_hat, clu%coords(:, j_at)))
        do lj = 0_i32, lj_max
          do mj = -lj, lj
            row = offsets(j_at) + lj * (lj + 1_i32) + mj
            f_amp = f_amp + ph_out * ylm_out(lj * (lj + 1_i32) + mj + 1_i32) * x_sol(row)
          end do
        end do
      end do

      amp_re_out(j_pt) = real(f_amp, kind=wp)
      amp_im_out(j_pt) = aimag(f_amp)
      intensity_out(j_pt) = real(f_amp * conjg(f_amp), kind=wp)
    end do

    ierr = MSSPEC_OK
  end subroutine compute_leed_scan

end module spec_leed