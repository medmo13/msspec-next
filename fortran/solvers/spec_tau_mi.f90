module spec_tau_mi
  use spec_kinds, only: wp, i32
  use spec_constants, only: C_ZERO, C_ONE
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC, MSSPEC_ERR_NUMERIC
  use spec_types, only: cluster_t, tmatrix_t
  implicit none
  private

  public :: solve_tau_mi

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

  subroutine solve_tau_mi(clu, tmat, tg_mat, offsets, lf1, lf2, tau_out, ierr)
    ! Solves (I - T*G) * X = E_0 for absorber columns lf in [lf1, lf2] via LAPACK
    ! ZGETRF/ZGETRS, returning TAU(lin_k, lin_f, k_at) = X(row_k, col_f) * t_{lf}^{(0)}.
    ! Stores the FULL [lf1, lf2] range (fixing the legacy LJ == LF2 bug).
    type(cluster_t), intent(in) :: clu
    type(tmatrix_t), intent(in) :: tmat
    complex(wp), intent(in) :: tg_mat(:, :)
    integer(i32), intent(in) :: offsets(:)
    integer(i32), intent(in) :: lf1, lf2
    complex(wp), allocatable, intent(out) :: tau_out(:, :, :)
    integer(i32), intent(out) :: ierr

    integer(i32) :: n_tot, nat, abs_idx, abs_typ, lmax_g, nlm_g, nlm_f
    integer(i32) :: i, j, lf, mf, idx_f, col_rhs, k_at, k_typ, lk_max, nlm_k, row0
    integer(i32) :: info, alloc_stat
    integer(i32), allocatable :: ipiv(:), rhs_idx(:)
    complex(wp), allocatable :: a_mat(:, :), rhs(:, :)
    complex(wp) :: tl_0

    nat = clu%n_atoms
    n_tot = size(tg_mat, 1)
    abs_idx = clu%absorber_idx
    abs_typ = clu%atom_type(abs_idx)
    lmax_g = tmat%lmax_global
    nlm_g = (lmax_g + 1_i32) * (lmax_g + 1_i32)
    nlm_f = (lf2 + 1_i32) * (lf2 + 1_i32)

    if (lf1 < 0_i32 .or. lf2 < lf1 .or. lf2 > tmat%lmax_type(abs_typ)) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    ! Count active RHS columns for lf in [lf1, lf2]
    col_rhs = 0_i32
    do lf = lf1, lf2
      col_rhs = col_rhs + (2_i32 * lf + 1_i32)
    end do

    allocate(a_mat(n_tot, n_tot), rhs(n_tot, col_rhs), ipiv(n_tot), &
             rhs_idx(col_rhs), tau_out(nlm_g, nlm_f, nat), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if

    ! Assemble A = I - T*G
    do j = 1_i32, n_tot
      do i = 1_i32, n_tot
        a_mat(i, j) = -tg_mat(i, j)
      end do
      a_mat(j, j) = a_mat(j, j) + C_ONE
    end do

    rhs = C_ZERO
    col_rhs = 0_i32
    do lf = lf1, lf2
      do mf = -lf, lf
        idx_f = lf * (lf + 1_i32) + mf + 1_i32
        col_rhs = col_rhs + 1_i32
        rhs_idx(col_rhs) = idx_f
        rhs(offsets(abs_idx) + idx_f - 1_i32, col_rhs) = C_ONE
      end do
    end do

    call zgetrf(n_tot, n_tot, a_mat, n_tot, ipiv, info)
    if (info /= 0_i32) then
      ierr = MSSPEC_ERR_NUMERIC
      return
    end if

    call zgetrs('N', n_tot, col_rhs, a_mat, n_tot, ipiv, rhs, n_tot, info)
    if (info /= 0_i32) then
      ierr = MSSPEC_ERR_NUMERIC
      return
    end if

    tau_out = C_ZERO
    col_rhs = 0_i32
    do lf = lf1, lf2
      tl_0 = tmat%tl(lf, abs_typ)
      do mf = -lf, lf
        idx_f = lf * (lf + 1_i32) + mf + 1_i32
        col_rhs = col_rhs + 1_i32
        do k_at = 1_i32, nat
          k_typ = clu%atom_type(k_at)
          lk_max = tmat%lmax_type(k_typ)
          nlm_k = (lk_max + 1_i32) * (lk_max + 1_i32)
          row0 = offsets(k_at)
          tau_out(1:nlm_k, idx_f, k_at) = rhs(row0:row0 + nlm_k - 1_i32, col_rhs) * tl_0
        end do
      end do
    end do

    ierr = MSSPEC_OK
  end subroutine solve_tau_mi

end module spec_tau_mi
