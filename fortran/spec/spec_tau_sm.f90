module spec_tau_sm
  use spec_kinds, only: wp, i32
  use spec_constants, only: C_ZERO, C_ONE
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC
  use spec_types, only: cluster_t, tmatrix_t
  implicit none
  private

  public :: solve_tau_sm

  interface
    subroutine zgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
      import :: wp, i32
      character(len=1), intent(in) :: transa, transb
      integer(i32), intent(in) :: m, n, k, lda, ldb, ldc
      complex(wp), intent(in) :: alpha, beta
      complex(wp), intent(in) :: a(lda, *), b(ldb, *)
      complex(wp), intent(inout) :: c(ldc, *)
    end subroutine zgemm
  end interface

contains

  subroutine solve_tau_sm(clu, tmat, tg_mat, offsets, lf1, lf2, n_scat, tau_out, ierr)
    ! Series-matrix expansion on the absorber block columns ONLY:
    !   X_0 = E_0,   X_{s} = (T*G) * X_{s-1},   X_sum = sum_{s=0}^{n_scat} X_s
    !   TAU(lin_k, lin_f, k_at) = X_sum(row_k, col_f) * t_{lf}^{(0)}
    ! Complexity is O(n_scat * N^2 * NRHS) instead of legacy O(n_scat * N^3),
    ! and stores the full [lf1, lf2] range (fixing legacy calc_tau_sm.f90:257).
    type(cluster_t), intent(in) :: clu
    type(tmatrix_t), intent(in) :: tmat
    complex(wp), intent(in) :: tg_mat(:, :)
    integer(i32), intent(in) :: offsets(:)
    integer(i32), intent(in) :: lf1, lf2, n_scat
    complex(wp), allocatable, intent(out) :: tau_out(:, :, :)
    integer(i32), intent(out) :: ierr

    integer(i32) :: n_tot, nat, abs_idx, abs_typ, lmax_g, nlm_g, nlm_f
    integer(i32) :: lf, mf, idx_f, col_rhs, s, k_at, k_typ, lk_max, nlm_k, row0, alloc_stat
    complex(wp), allocatable :: x_curr(:, :), x_next(:, :), x_sum(:, :)
    complex(wp) :: tl_0

    nat = clu%n_atoms
    n_tot = size(tg_mat, 1)
    abs_idx = clu%absorber_idx
    abs_typ = clu%atom_type(abs_idx)
    lmax_g = tmat%lmax_global
    nlm_g = (lmax_g + 1_i32) * (lmax_g + 1_i32)
    nlm_f = (lf2 + 1_i32) * (lf2 + 1_i32)

    if (lf1 < 0_i32 .or. lf2 < lf1 .or. lf2 > tmat%lmax_type(abs_typ) .or. n_scat < 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    col_rhs = 0_i32
    do lf = lf1, lf2
      col_rhs = col_rhs + (2_i32 * lf + 1_i32)
    end do

    allocate(x_curr(n_tot, col_rhs), x_next(n_tot, col_rhs), x_sum(n_tot, col_rhs), &
             tau_out(nlm_g, nlm_f, nat), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if

    x_curr = C_ZERO
    col_rhs = 0_i32
    do lf = lf1, lf2
      do mf = -lf, lf
        idx_f = lf * (lf + 1_i32) + mf + 1_i32
        col_rhs = col_rhs + 1_i32
        x_curr(offsets(abs_idx) + idx_f - 1_i32, col_rhs) = C_ONE
      end do
    end do
    x_sum = x_curr

    do s = 1_i32, n_scat
      call zgemm('N', 'N', n_tot, col_rhs, n_tot, C_ONE, tg_mat, n_tot, &
                 x_curr, n_tot, C_ZERO, x_next, n_tot)
      x_sum = x_sum + x_next
      x_curr = x_next
    end do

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
          tau_out(1:nlm_k, idx_f, k_at) = x_sum(row0:row0 + nlm_k - 1_i32, col_rhs) * tl_0
        end do
      end do
    end do

    ierr = MSSPEC_OK
  end subroutine solve_tau_sm

end module spec_tau_sm
