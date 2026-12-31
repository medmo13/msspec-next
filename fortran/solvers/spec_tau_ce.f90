module spec_tau_ce
  use spec_kinds, only: wp, i32
  use spec_constants, only: C_ZERO, C_ONE
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC, MSSPEC_ERR_NUMERIC
  use spec_types, only: cluster_t, tmatrix_t
  implicit none
  private

  public :: solve_tau_ce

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
  end interface

contains

  pure function binom_real(n, k) result(val)
    integer(i32), intent(in) :: n, k
    real(wp) :: val
    integer(i32) :: i, kk

    if (k < 0_i32 .or. k > n) then
      val = 0.0_wp
      return
    end if
    kk = min(k, n - k)
    val = 1.0_wp
    do i = 1_i32, kk
      val = val * real(n - kk + i, wp) / real(i, wp)
    end do
  end function binom_real

  recursive subroutine enum_subsets(start_pos, depth, target_size, nat, others, subset, &
                                    weight, tg_mat, offsets, clu, tmat, lf1, lf2, nrhs, &
                                    tau_out, ierr)
    integer(i32), intent(in) :: start_pos, depth, target_size, nat, lf1, lf2, nrhs
    integer(i32), intent(in) :: others(:), offsets(:)
    integer(i32), intent(inout) :: subset(:)
    real(wp), intent(in) :: weight
    complex(wp), intent(in) :: tg_mat(:, :)
    type(cluster_t), intent(in) :: clu
    type(tmatrix_t), intent(in) :: tmat
    complex(wp), intent(inout) :: tau_out(:, :, :)
    integer(i32), intent(out) :: ierr

    integer(i32) :: p, remain_need, remain_avail

    if (depth == target_size) then
      call solve_and_accumulate_subset(subset(1:target_size), weight, tg_mat, offsets, &
                                       clu, tmat, lf1, lf2, nrhs, tau_out, ierr)
      return
    end if

    remain_need = target_size - depth
    do p = start_pos, size(others)
      remain_avail = size(others) - p + 1_i32
      if (remain_avail < remain_need) exit
      subset(depth + 1_i32) = others(p)
      call enum_subsets(p + 1_i32, depth + 1_i32, target_size, nat, others, subset, &
                        weight, tg_mat, offsets, clu, tmat, lf1, lf2, nrhs, tau_out, ierr)
      if (ierr /= MSSPEC_OK) return
    end do
  end subroutine enum_subsets

  subroutine solve_and_accumulate_subset(subset, weight, tg_mat, offsets, clu, tmat, &
                                         lf1, lf2, nrhs, tau_out, ierr)
    integer(i32), intent(in) :: subset(:), offsets(:), lf1, lf2, nrhs
    real(wp), intent(in) :: weight
    complex(wp), intent(in) :: tg_mat(:, :)
    type(cluster_t), intent(in) :: clu
    type(tmatrix_t), intent(in) :: tmat
    complex(wp), intent(inout) :: tau_out(:, :, :)
    integer(i32), intent(out) :: ierr

    integer(i32) :: m, n_sub, i, j, a_i, a_j, nlm_i, nlm_j, r0, c0, sr0, sc0
    integer(i32) :: lf, mf, idx_f, col_rhs, info, alloc_stat, abs_typ
    integer(i32), allocatable :: sub_off(:), ipiv(:)
    complex(wp), allocatable :: a_sub(:, :), rhs(:, :)
    complex(wp) :: tl_0, w_c

    m = size(subset)
    allocate(sub_off(m + 1_i32), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    sub_off(1) = 1_i32
    do i = 1_i32, m
      a_i = subset(i)
      nlm_i = offsets(a_i + 1_i32) - offsets(a_i)
      sub_off(i + 1_i32) = sub_off(i) + nlm_i
    end do
    n_sub = sub_off(m + 1_i32) - 1_i32

    allocate(a_sub(n_sub, n_sub), rhs(n_sub, nrhs), ipiv(n_sub), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if

    do j = 1_i32, m
      a_j = subset(j)
      c0 = offsets(a_j)
      sc0 = sub_off(j)
      nlm_j = offsets(a_j + 1_i32) - c0
      do i = 1_i32, m
        a_i = subset(i)
        r0 = offsets(a_i)
        sr0 = sub_off(i)
        nlm_i = offsets(a_i + 1_i32) - r0
        a_sub(sr0:sr0 + nlm_i - 1_i32, sc0:sc0 + nlm_j - 1_i32) = &
          -tg_mat(r0:r0 + nlm_i - 1_i32, c0:c0 + nlm_j - 1_i32)
      end do
    end do
    do i = 1_i32, n_sub
      a_sub(i, i) = a_sub(i, i) + C_ONE
    end do

    ! subset(1) is always the absorber atom
    rhs = C_ZERO
    col_rhs = 0_i32
    do lf = lf1, lf2
      do mf = -lf, lf
        idx_f = lf * (lf + 1_i32) + mf + 1_i32
        col_rhs = col_rhs + 1_i32
        rhs(sub_off(1) + idx_f - 1_i32, col_rhs) = C_ONE
      end do
    end do

    call zgetrf(n_sub, n_sub, a_sub, n_sub, ipiv, info)
    if (info /= 0_i32) then
      ierr = MSSPEC_ERR_NUMERIC
      return
    end if
    call zgetrs('N', n_sub, nrhs, a_sub, n_sub, ipiv, rhs, n_sub, info)
    if (info /= 0_i32) then
      ierr = MSSPEC_ERR_NUMERIC
      return
    end if

    abs_typ = clu%atom_type(clu%absorber_idx)
    w_c = cmplx(weight, 0.0_wp, kind=wp)
    col_rhs = 0_i32
    do lf = lf1, lf2
      tl_0 = tmat%tl(lf, abs_typ) * w_c
      do mf = -lf, lf
        idx_f = lf * (lf + 1_i32) + mf + 1_i32
        col_rhs = col_rhs + 1_i32
        do i = 1_i32, m
          a_i = subset(i)
          sr0 = sub_off(i)
          nlm_i = sub_off(i + 1_i32) - sr0
          tau_out(1:nlm_i, idx_f, a_i) = tau_out(1:nlm_i, idx_f, a_i) + &
                                         rhs(sr0:sr0 + nlm_i - 1_i32, col_rhs) * tl_0
        end do
      end do
    end do

    ierr = MSSPEC_OK
  end subroutine solve_and_accumulate_subset

  subroutine solve_tau_ce(clu, tmat, tg_mat, offsets, lf1, lf2, ngr, tau_out, ierr)
    ! General Correlation Expansion (CE) via exact Moebius inclusion-exclusion over
    ! all subsets S containing the absorber with 1 <= |S| <= ngr.
    ! Works for ANY 1 <= ngr <= n_atoms (no hardcoded NGR <= 5 limit, zero STOP).
    ! When ngr == n_atoms, reduces identically to full Matrix Inversion (MI).
    type(cluster_t), intent(in) :: clu
    type(tmatrix_t), intent(in) :: tmat
    complex(wp), intent(in) :: tg_mat(:, :)
    integer(i32), intent(in) :: offsets(:)
    integer(i32), intent(in) :: lf1, lf2, ngr
    complex(wp), allocatable, intent(out) :: tau_out(:, :, :)
    integer(i32), intent(out) :: ierr

    integer(i32) :: nat, abs_idx, abs_typ, lmax_g, nlm_g, nlm_f
    integer(i32) :: lf, nrhs, m, i, idx, ngr_eff, alloc_stat
    real(wp) :: w
    integer(i32), allocatable :: others(:), subset(:)

    nat = clu%n_atoms
    abs_idx = clu%absorber_idx
    abs_typ = clu%atom_type(abs_idx)
    lmax_g = tmat%lmax_global
    nlm_g = (lmax_g + 1_i32) * (lmax_g + 1_i32)
    nlm_f = (lf2 + 1_i32) * (lf2 + 1_i32)

    if (lf1 < 0_i32 .or. lf2 < lf1 .or. lf2 > tmat%lmax_type(abs_typ) .or. ngr < 1_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    ngr_eff = min(ngr, nat)

    nrhs = 0_i32
    do lf = lf1, lf2
      nrhs = nrhs + (2_i32 * lf + 1_i32)
    end do

    allocate(tau_out(nlm_g, nlm_f, nat), others(max(0_i32, nat - 1_i32)), &
             subset(ngr_eff), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    tau_out = C_ZERO

    idx = 0_i32
    do i = 1_i32, nat
      if (i /= abs_idx) then
        idx = idx + 1_i32
        others(idx) = i
      end if
    end do

    subset(1) = abs_idx
    do m = 1_i32, ngr_eff
      if (m == ngr_eff) then
        w = 1.0_wp
      else
        w = binom_real(nat - m - 1_i32, ngr_eff - m)
        if (mod(ngr_eff - m, 2_i32) /= 0_i32) w = -w
      end if
      if (abs(w) <= 0.0_wp) cycle
      call enum_subsets(1_i32, 1_i32, m, nat, others, subset, w, &
                        tg_mat, offsets, clu, tmat, lf1, lf2, nrhs, tau_out, ierr)
      if (ierr /= MSSPEC_OK) return
    end do

    ierr = MSSPEC_OK
  end subroutine solve_tau_ce

end module spec_tau_ce
