module spec_eig
  ! Spectral radius estimators for the multiple-scattering propagator T*G:
  !   method = 0 : power iteration (legacy baseline)
  !   method = 1 : restarted Block-Arnoldi with two-pass Kahan-Parlett MGS and LAPACK zgeev
  use spec_kinds, only: wp, i32
  use spec_constants, only: C_ZERO, C_ONE
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC, MSSPEC_ERR_NUMERIC
  implicit none
  private

  public :: spectral_radius_power
  public :: spectral_radius_arnoldi
  public :: spectral_radius_dense

  interface
    subroutine zgemv(trans, m, n, alpha, a, lda, x, incx, beta, y, incy)
      import :: wp, i32
      character(len=1), intent(in) :: trans
      integer(i32), intent(in) :: m, n, lda, incx, incy
      complex(wp), intent(in) :: alpha, beta
      complex(wp), intent(in) :: a(lda, *), x(*)
      complex(wp), intent(inout) :: y(*)
    end subroutine zgemv

    subroutine zgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
      import :: wp, i32
      character(len=1), intent(in) :: transa, transb
      integer(i32), intent(in) :: m, n, k, lda, ldb, ldc
      complex(wp), intent(in) :: alpha, beta
      complex(wp), intent(in) :: a(lda, *), b(ldb, *)
      complex(wp), intent(inout) :: c(ldc, *)
    end subroutine zgemm

    subroutine zgeev(jobvl, jobvr, n, a, lda, w, vl, ldvl, vr, ldvr, work, lwork, rwork, info)
      import :: wp, i32
      character(len=1), intent(in) :: jobvl, jobvr
      integer(i32), intent(in) :: n, lda, ldvl, ldvr, lwork
      complex(wp), intent(inout) :: a(lda, *)
      complex(wp), intent(out) :: w(*), vl(ldvl, *), vr(ldvr, *), work(*)
      real(wp), intent(out) :: rwork(*)
      integer(i32), intent(out) :: info
    end subroutine zgeev
  end interface

contains

  subroutine spectral_radius_power(tg_mat, max_iter, tol, rho_out, n_iter_out, ierr)
    ! Estimates the spectral radius rho(T*G) by power iteration with deterministic seed.
    complex(wp), intent(in) :: tg_mat(:, :)
    integer(i32), intent(in) :: max_iter
    real(wp), intent(in) :: tol
    real(wp), intent(out) :: rho_out
    integer(i32), intent(out) :: n_iter_out
    integer(i32), intent(out) :: ierr

    integer(i32) :: n, i, iter, alloc_stat
    real(wp) :: norm_v, rho_prev, rho_curr
    complex(wp), allocatable :: v(:), w(:)
    complex(wp) :: rayleigh

    n = size(tg_mat, 1)
    if (n <= 0_i32 .or. size(tg_mat, 2) /= n .or. max_iter <= 0_i32) then
      rho_out = 0.0_wp
      n_iter_out = 0_i32
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    allocate(v(n), w(n), stat=alloc_stat)
    if (alloc_stat /= 0) then
      rho_out = 0.0_wp
      n_iter_out = 0_i32
      ierr = MSSPEC_ERR_ALLOC
      return
    end if

    do i = 1_i32, n
      v(i) = cmplx(1.0_wp / sqrt(real(n, wp)) * (1.0_wp + 0.1_wp * sin(real(i, wp))), &
                   0.05_wp * cos(real(2_i32 * i, wp)) / sqrt(real(n, wp)), kind=wp)
    end do
    norm_v = sqrt(sum(real(v * conjg(v), kind=wp)))
    v = v / norm_v

    rho_prev = 0.0_wp
    rho_curr = 0.0_wp
    n_iter_out = 0_i32
    do iter = 1_i32, max_iter
      call zgemv('N', n, n, C_ONE, tg_mat, n, v, 1_i32, C_ZERO, w, 1_i32)
      norm_v = sqrt(sum(real(w * conjg(w), kind=wp)))
      if (norm_v <= tiny(1.0_wp)) then
        rho_curr = 0.0_wp
        n_iter_out = iter
        exit
      end if
      rayleigh = sum(conjg(v) * w)
      rho_curr = abs(rayleigh)
      v = w / norm_v
      n_iter_out = iter
      if (iter > 1_i32 .and. abs(rho_curr - rho_prev) <= tol * max(1.0_wp, rho_curr)) exit
      rho_prev = rho_curr
    end do

    rho_out = rho_curr
    ierr = MSSPEC_OK
  end subroutine spectral_radius_power

  subroutine mgs_block_ortho(w_in, n_rows, n_cols, q_out, r_out, ld_r, rank_out)
    integer(i32), intent(in) :: n_rows, n_cols, ld_r
    complex(wp), intent(inout) :: w_in(n_rows, n_cols)
    complex(wp), intent(out) :: q_out(n_rows, n_cols), r_out(ld_r, n_cols)
    integer(i32), intent(out) :: rank_out

    integer(i32) :: j, i
    real(wp) :: nrm, raw_nrm, col_thresh
    complex(wp) :: dot_val

    r_out(1:ld_r, 1:n_cols) = C_ZERO
    q_out = C_ZERO
    rank_out = 0_i32
    do j = 1_i32, n_cols
      raw_nrm = sqrt(real(dot_product(w_in(:, j), w_in(:, j)), wp))
      col_thresh = max(1.0e-13_wp * raw_nrm, 1.0e-30_wp)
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
  end subroutine mgs_block_ortho

  subroutine spectral_radius_arnoldi(tg_mat, block_size, max_iter, tol, rho_out, n_iter_out, ierr)
    ! Estimates rho(T*G) using Block-Arnoldi with two-pass Kahan-Parlett MGS and zgeev.
    ! Accurately resolves degenerate eigenvalues on symmetric (O_h, C_4v) clusters.
    complex(wp), intent(in) :: tg_mat(:, :)
    integer(i32), intent(in) :: block_size, max_iter
    real(wp), intent(in) :: tol
    real(wp), intent(out) :: rho_out
    integer(i32), intent(out) :: n_iter_out
    integer(i32), intent(out) :: ierr

    integer(i32) :: n, k, m_max, max_steps, step, s_cur, r_cur, r_next, k_cols
    integer(i32) :: i, j, info, lwork, alloc_stat
    real(wp) :: rho_prev, rho_curr, w_abs
    complex(wp) :: neg_one, vl_dum(1, 1), vr_dum(1, 1), w_query(1)
    complex(wp), allocatable :: v_basis(:, :), w_blk(:, :), q_tmp(:, :), h_mat(:, :)
    complex(wp), allocatable :: h_work(:, :), h_blk(:, :), w_eig(:), work(:)
    real(wp), allocatable :: rwork(:)
    integer(i32), allocatable :: blk_start(:), blk_size(:)

    n = size(tg_mat, 1)
    rho_out = 0.0_wp
    n_iter_out = 0_i32
    if (n <= 0_i32 .or. size(tg_mat, 2) /= n .or. max_iter <= 0_i32 .or. tol <= 0.0_wp) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    k = min(max(block_size, 6_i32), n)
    m_max = min(n, max(k, 160_i32))
    max_steps = min(max_iter, max(1_i32, (m_max + k - 1_i32) / k))
    neg_one = (-1.0_wp, 0.0_wp)

    allocate(v_basis(n, m_max + k), w_blk(n, k), q_tmp(n, k), &
             h_mat(m_max + k, m_max), h_work(m_max + k, m_max), h_blk(k, k), &
             w_eig(m_max), rwork(2_i32 * m_max), &
             blk_start(max_steps + 2_i32), blk_size(max_steps + 2_i32), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if

    ! Query optimal zgeev workspace
    call zgeev('N', 'N', m_max, h_work, m_max + k, w_eig, vl_dum, 1_i32, vr_dum, 1_i32, &
               w_query, -1_i32, rwork, info)
    lwork = max(2_i32 * m_max, int(real(w_query(1), wp), i32) + 16_i32)
    allocate(work(lwork), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if

    ! Deterministic linearly independent multi-phase initial block
    w_blk = C_ZERO
    do j = 1_i32, k
      do i = 1_i32, n
        w_blk(i, j) = cmplx(cos(real(i * j, wp) * 0.618033988749895_wp) + &
                            0.15_wp * sin(real(i + 3_i32 * j, wp)), &
                            sin(real(i * (j + 1_i32), wp) * 0.381966011250105_wp), kind=wp)
      end do
    end do
    call mgs_block_ortho(w_blk, n, k, q_tmp, h_blk, k, r_cur)
    if (r_cur == 0_i32) then
      ierr = MSSPEC_OK
      return
    end if

    v_basis(:, 1:r_cur) = q_tmp(:, 1:r_cur)
    h_mat = C_ZERO
    blk_start(1) = 1_i32
    blk_size(1) = r_cur
    k_cols = r_cur
    rho_prev = 0.0_wp
    rho_curr = 0.0_wp

    do step = 1_i32, max_steps
      s_cur = blk_start(step)
      r_cur = blk_size(step)
      n_iter_out = step

      call zgemm('N', 'N', n, r_cur, n, C_ONE, tg_mat, n, &
                 v_basis(:, s_cur:s_cur + r_cur - 1_i32), n, C_ZERO, w_blk, n)

      ! Two-pass Kahan-Parlett block MGS against V(:, 1:k_cols)
      call zgemm('C', 'N', k_cols, r_cur, n, C_ONE, v_basis, n, &
                 w_blk, n, C_ZERO, h_mat(1, s_cur), m_max + k)
      call zgemm('N', 'N', n, r_cur, k_cols, neg_one, v_basis, n, &
                 h_mat(1, s_cur), m_max + k, C_ONE, w_blk, n)
      call zgemm('C', 'N', k_cols, r_cur, n, C_ONE, v_basis, n, &
                 w_blk, n, C_ZERO, h_work(1, s_cur), m_max + k)
      call zgemm('N', 'N', n, r_cur, k_cols, neg_one, v_basis, n, &
                 h_work(1, s_cur), m_max + k, C_ONE, w_blk, n)
      h_mat(1:k_cols, s_cur:s_cur + r_cur - 1_i32) = &
          h_mat(1:k_cols, s_cur:s_cur + r_cur - 1_i32) + &
          h_work(1:k_cols, s_cur:s_cur + r_cur - 1_i32)

      call mgs_block_ortho(w_blk(:, 1:r_cur), n, r_cur, q_tmp, h_blk, k, r_next)
      if (r_next > 0_i32 .and. k_cols + r_next <= m_max + k) then
        v_basis(:, k_cols + 1_i32:k_cols + r_next) = q_tmp(:, 1:r_next)
        h_mat(k_cols + 1_i32:k_cols + r_next, s_cur:s_cur + r_cur - 1_i32) = &
            h_blk(1:r_next, 1:r_cur)
      end if

      ! Compute Ritz values of H(1:k_cols, 1:k_cols)
      h_work(1:k_cols, 1:k_cols) = h_mat(1:k_cols, 1:k_cols)
      call zgeev('N', 'N', k_cols, h_work, m_max + k, w_eig, vl_dum, 1_i32, vr_dum, 1_i32, &
                 work, lwork, rwork, info)
      if (info /= 0_i32) then
        ierr = MSSPEC_ERR_NUMERIC
        return
      end if
      rho_curr = 0.0_wp
      do i = 1_i32, k_cols
        w_abs = abs(w_eig(i))
        if (w_abs > rho_curr) rho_curr = w_abs
      end do

      if (r_next == 0_i32 .or. k_cols >= n) exit
      if (step >= 2_i32 .and. abs(rho_curr - rho_prev) <= tol * max(1.0_wp, rho_curr)) exit
      if (k_cols + r_next > m_max) exit

      rho_prev = rho_curr
      blk_start(step + 1_i32) = k_cols + 1_i32
      blk_size(step + 1_i32) = r_next
      k_cols = k_cols + r_next
    end do

    rho_out = rho_curr
    ierr = MSSPEC_OK
  end subroutine spectral_radius_arnoldi

  subroutine spectral_radius_dense(tg_mat, rho_out, n_iter_out, ierr)
    ! Exact spectral radius rho(T*G) via LAPACK zgeev (for EIG method="inversion").
    complex(wp), intent(in) :: tg_mat(:, :)
    real(wp), intent(out) :: rho_out
    integer(i32), intent(out) :: n_iter_out, ierr

    integer(i32) :: n, i, lwork, info, alloc_stat
    real(wp) :: w_abs
    real(wp), allocatable :: rwork(:)
    complex(wp) :: work_q(1), vl_dum(1, 1), vr_dum(1, 1)
    complex(wp), allocatable :: a_copy(:, :), w_eig(:), work(:)

    rho_out = 0.0_wp
    n_iter_out = 1_i32
    n = size(tg_mat, 1, kind=i32)
    if (n <= 0_i32 .or. size(tg_mat, 2) /= n) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    allocate(a_copy(n, n), w_eig(n), rwork(2_i32 * n), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    a_copy = tg_mat
    call zgeev('N', 'N', n, a_copy, n, w_eig, vl_dum, 1_i32, vr_dum, 1_i32, &
               work_q, -1_i32, rwork, info)
    lwork = max(1_i32, int(real(work_q(1), wp), i32))
    allocate(work(lwork), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    call zgeev('N', 'N', n, a_copy, n, w_eig, vl_dum, 1_i32, vr_dum, 1_i32, &
               work, lwork, rwork, info)
    if (info /= 0_i32) then
      ierr = MSSPEC_ERR_NUMERIC
      return
    end if
    do i = 1_i32, n
      w_abs = abs(w_eig(i))
      if (w_abs > rho_out) rho_out = w_abs
    end do
    ierr = MSSPEC_OK
  end subroutine spectral_radius_dense

end module spec_eig
