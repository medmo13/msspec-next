module spec_block_gmres_ortho
  ! Two-pass Kahan-Parlett MGS and incremental Givens QR helpers for Block-GMRES.
  use spec_kinds, only: wp, i32
  use spec_constants, only: C_ZERO, C_ONE
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_NUMERIC
  implicit none
  private

  interface
    subroutine zgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
      import :: wp, i32
      character(len=1), intent(in) :: transa, transb
      integer(i32), intent(in) :: m, n, k, lda, ldb, ldc
      complex(wp), intent(in) :: alpha, beta
      complex(wp), intent(in) :: a(lda, *), b(ldb, *)
      complex(wp), intent(inout) :: c(ldc, *)
    end subroutine zgemm

    subroutine ztrtrs(uplo, trans, diag, n, nrhs, a, lda, b, ldb, info)
      import :: wp, i32
      character(len=1), intent(in) :: uplo, trans, diag
      integer(i32), intent(in) :: n, nrhs, lda, ldb
      complex(wp), intent(in) :: a(lda, *)
      complex(wp), intent(inout) :: b(ldb, *)
      integer(i32), intent(out) :: info
    end subroutine ztrtrs

    subroutine zgels(trans, m, n, nrhs, a, lda, b, ldb, work, lwork, info)
      import :: wp, i32
      character(len=1), intent(in) :: trans
      integer(i32), intent(in) :: m, n, nrhs, lda, ldb, lwork
      complex(wp), intent(inout) :: a(lda, *), b(ldb, *)
      complex(wp), intent(out) :: work(*)
      integer(i32), intent(out) :: info
    end subroutine zgels

    subroutine zlartg(f, g, cs, sn, r)
      import :: wp
      complex(wp), intent(in) :: f, g
      real(wp), intent(out) :: cs
      complex(wp), intent(out) :: sn, r
    end subroutine zlartg
  end interface

  public :: orthonormalize_block_mgs
  public :: update_givens_qr
  public :: solve_hessenberg_ls

contains

  subroutine orthonormalize_block_mgs(w_in, n_rows, n_cols, norm_thresh, q_out, r_out, ld_r, &
                                      rank_out, ref_norms)
    ! Two-pass Kahan-Parlett modified Gram-Schmidt with rank-revealing column deflation.
    integer(i32), intent(in) :: n_rows, n_cols, ld_r
    complex(wp), intent(inout) :: w_in(n_rows, n_cols)
    real(wp), intent(in) :: norm_thresh
    complex(wp), intent(out) :: q_out(n_rows, n_cols), r_out(ld_r, n_cols)
    integer(i32), intent(out) :: rank_out
    real(wp), intent(in), optional :: ref_norms(n_cols)

    integer(i32) :: j, i
    real(wp) :: nrm, col_thresh
    complex(wp) :: dot_val

    r_out(1:ld_r, 1:n_cols) = C_ZERO
    q_out = C_ZERO
    rank_out = 0_i32
    do j = 1_i32, n_cols
      if (present(ref_norms)) then
        col_thresh = max(norm_thresh * ref_norms(j), 1.0e-30_wp)
      else
        col_thresh = norm_thresh
      end if
      do i = 1_i32, rank_out
        dot_val = dot_product(q_out(:, i), w_in(:, j))
        r_out(i, j) = dot_val
        w_in(:, j) = w_in(:, j) - dot_val * q_out(:, i)
      end do
      do i = 1_i32, rank_out
        dot_val = dot_product(q_out(:, i), w_in(:, j))
        r_out(i, j) = r_out(i, j) + dot_val
        w_in(:, j) = w_in(:, j) - dot_val * q_out(:, i)
      end do
      nrm = sqrt(real(dot_product(w_in(:, j), w_in(:, j)), wp))
      if (nrm > col_thresh) then
        rank_out = rank_out + 1_i32
        q_out(:, rank_out) = w_in(:, j) / nrm
        r_out(rank_out, j) = cmplx(nrm, 0.0_wp, kind=wp)
      end if
    end do
  end subroutine orthonormalize_block_mgs

  subroutine update_givens_qr(s_cur, r_cur, n_rows_h, p_act, ld_h, h_mat, r_tri_h, g_vec, &
                              n_giv, max_giv, giv_i, giv_j, giv_c, giv_s, qr_ok)
    ! Incrementally reduce newly appended block Hessenberg columns via Givens rotations.
    integer(i32), intent(in) :: s_cur, r_cur, n_rows_h, p_act, ld_h, max_giv
    complex(wp), intent(in) :: h_mat(ld_h, *)
    complex(wp), intent(inout) :: r_tri_h(ld_h, *), g_vec(ld_h, p_act)
    integer(i32), intent(inout) :: n_giv, giv_i(max_giv), giv_j(max_giv)
    real(wp), intent(inout) :: giv_c(max_giv)
    complex(wp), intent(inout) :: giv_s(max_giv)
    logical, intent(inout) :: qr_ok

    integer(i32) :: j, j_end, m, i1, i2, row, jj, c
    real(wp) :: cs
    complex(wp) :: sn, r_new, x_val, y_val

    if (.not. qr_ok) return
    j_end = s_cur + r_cur - 1_i32
    do j = s_cur, j_end
      r_tri_h(1:n_rows_h, j) = h_mat(1:n_rows_h, j)
      do m = 1_i32, n_giv
        i1 = giv_i(m)
        i2 = giv_j(m)
        cs = giv_c(m)
        sn = giv_s(m)
        x_val = r_tri_h(i1, j)
        y_val = r_tri_h(i2, j)
        r_tri_h(i1, j) = cs * x_val + sn * y_val
        r_tri_h(i2, j) = -conjg(sn) * x_val + cs * y_val
      end do
      do row = j + 1_i32, n_rows_h
        if (abs(r_tri_h(row, j)) <= 1.0e-30_wp) cycle
        if (n_giv >= max_giv) then
          qr_ok = .false.
          return
        end if
        call zlartg(r_tri_h(j, j), r_tri_h(row, j), cs, sn, r_new)
        r_tri_h(j, j) = r_new
        r_tri_h(row, j) = C_ZERO
        n_giv = n_giv + 1_i32
        giv_i(n_giv) = j
        giv_j(n_giv) = row
        giv_c(n_giv) = cs
        giv_s(n_giv) = sn
        do jj = j + 1_i32, j_end
          x_val = r_tri_h(j, jj)
          y_val = r_tri_h(row, jj)
          r_tri_h(j, jj) = cs * x_val + sn * y_val
          r_tri_h(row, jj) = -conjg(sn) * x_val + cs * y_val
        end do
        do c = 1_i32, p_act
          x_val = g_vec(j, c)
          y_val = g_vec(row, c)
          g_vec(j, c) = cs * x_val + sn * y_val
          g_vec(row, c) = -conjg(sn) * x_val + cs * y_val
        end do
      end do
    end do
  end subroutine update_givens_qr

  subroutine solve_hessenberg_ls(k_cols, n_rows_h, p_act, ld_h, ld_y, r_tri_h, g_vec, &
                                 h_mat, b0_mat, r_init, h_work, g_work, work, lwork, &
                                 qr_ok, y_sol, ierr)
    integer(i32), intent(in) :: k_cols, n_rows_h, p_act, ld_h, ld_y, r_init, lwork
    complex(wp), intent(in) :: r_tri_h(ld_h, *), g_vec(ld_h, p_act)
    complex(wp), intent(in) :: h_mat(ld_h, *), b0_mat(p_act, p_act)
    complex(wp), intent(inout) :: h_work(ld_h, *), g_work(ld_h, p_act), work(lwork)
    logical, intent(in) :: qr_ok
    complex(wp), intent(out) :: y_sol(ld_y, p_act)
    integer(i32), intent(out) :: ierr

    integer(i32) :: j, info
    real(wp) :: min_diag, max_diag, d_abs

    ierr = MSSPEC_OK
    y_sol(1:k_cols, 1:p_act) = C_ZERO
    if (k_cols <= 0_i32) return

    if (qr_ok) then
      max_diag = 0.0_wp
      min_diag = huge(1.0_wp)
      do j = 1_i32, k_cols
        d_abs = abs(r_tri_h(j, j))
        if (d_abs > max_diag) max_diag = d_abs
        if (d_abs < min_diag) min_diag = d_abs
      end do
      if (max_diag > 0.0_wp .and. min_diag > 1.0e-12_wp * max_diag) then
        y_sol(1:k_cols, 1:p_act) = g_vec(1:k_cols, 1:p_act)
        call ztrtrs("U", "N", "N", k_cols, p_act, r_tri_h, ld_h, y_sol, ld_y, info)
        if (info == 0_i32) return
      end if
    end if

    h_work(1:n_rows_h, 1:k_cols) = h_mat(1:n_rows_h, 1:k_cols)
    g_work(1:n_rows_h, 1:p_act) = C_ZERO
    g_work(1:r_init, 1:p_act) = b0_mat(1:r_init, 1:p_act)
    call zgels("N", n_rows_h, k_cols, p_act, h_work, ld_h, g_work, ld_h, work, lwork, info)
    if (info /= 0_i32) then
      ierr = MSSPEC_ERR_NUMERIC
      return
    end if
    y_sol(1:k_cols, 1:p_act) = g_work(1:k_cols, 1:p_act)
  end subroutine solve_hessenberg_ls

end module spec_block_gmres_ortho
