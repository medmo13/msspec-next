module spec_block_gmres_scalar
  ! Right multi-block Jacobi preconditioned Block-GMRES(m) solver in the scalar (l, m) basis.
  use spec_kinds, only: wp, i32
  use spec_constants, only: C_ZERO, C_ONE
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC, &
                        MSSPEC_ERR_NUMERIC, MSSPEC_ERR_NOT_CONVERGED
  use spec_basis, only: basis_t, BASIS_SCALAR, basis_n_channels
  use spec_types, only: cluster_t, tmatrix_t
  use spec_block_gmres_precond, only: block_lu_t, partition_spatial_blocks, &
                                      build_scalar_multiblock_precond, &
                                      apply_multiblock_precond
  use spec_block_gmres_ortho, only: orthonormalize_block_mgs, update_givens_qr, &
                                    solve_hessenberg_ls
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

  public :: solve_tau_scalar_gmres

contains

  subroutine solve_tau_scalar_gmres(clu, tmat, tg_mat, offsets, lf1, lf2, istep_lf, &
                                    restart_m, tol, tau, ierr)
    ! Right full-cluster multi-block Jacobi preconditioned restarted Block-GMRES(m) solver
    ! for scalar (l, m) multiple scattering (I - T*G) * tau = T.
    type(cluster_t), intent(in) :: clu
    type(tmatrix_t), intent(in) :: tmat
    complex(wp), intent(in) :: tg_mat(:, :)
    integer(i32), intent(in) :: offsets(:), lf1, lf2, istep_lf, restart_m
    real(wp), intent(in) :: tol
    complex(wp), allocatable, intent(out) :: tau(:, :, :)
    integer(i32), intent(out) :: ierr

    type(basis_t) :: basis
    type(block_lu_t), allocatable :: blocks(:)
    integer(i32) :: nat, abs_idx, abs_typ, n_tot, lmax_g, nlm_g, nlm_f, p_act
    integer(i32) :: l_val, m_val, ind_f, col, c_idx, j_at, j_typ, nlm_j, step_l
    integer(i32) :: max_basis, max_blk_steps, max_cycles, max_iter, cyc, n_blk, k_cols
    integer(i32) :: r_cur, r_next, s_cur, n_rows_h, lwork, info, total_iters
    integer(i32) :: n_blocks, max_nd, n_giv, max_giv, ld_h, alloc_stat
    real(wp) :: nrm_c, max_rel_res, res_c, rel_thresh
    logical :: qr_ok
    complex(wp) :: neg_one, work_query(1)
    complex(wp), allocatable :: rhs(:, :), b_act(:, :), x_blk(:, :), ax_blk(:, :), z_blk(:, :)
    complex(wp), allocatable :: w_blk(:, :), q_tmp(:, :), v_basis(:, :), h_mat(:, :)
    complex(wp), allocatable :: r_tri_h(:, :), h_blk(:, :), b0_mat(:, :), g_vec(:, :)
    complex(wp), allocatable :: h_work(:, :), g_work(:, :), work(:), y_sol(:, :), r_tri(:, :)
    complex(wp), allocatable :: pre_tmp(:, :), giv_s(:)
    real(wp), allocatable :: b_norms(:), w_raw_norms(:), unit_norms(:), giv_c(:)
    integer(i32), allocatable :: act_cols(:), blk_start(:), blk_size(:), giv_i(:), giv_j(:)

    ierr = MSSPEC_OK
    nat = clu%n_atoms
    n_tot = size(tg_mat, 1)
    if (nat <= 0_i32 .or. n_tot <= 0_i32 .or. tol <= 0.0_wp .or. &
        clu%absorber_idx < 1_i32 .or. clu%absorber_idx > nat) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    abs_idx = clu%absorber_idx
    abs_typ = clu%atom_type(abs_idx)
    lmax_g = tmat%lmax_global
    basis%kind = BASIS_SCALAR
    basis%lmax = lmax_g
    nlm_g = basis_n_channels(basis%kind, lmax_g)
    nlm_f = basis_n_channels(basis%kind, lf2)
    step_l = max(1_i32, istep_lf)

    allocate(rhs(n_tot, nlm_f), act_cols(nlm_f), tau(nlm_g, nlm_f, nat), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    rhs = C_ZERO
    tau = C_ZERO

    do l_val = lf1, lf2, step_l
      if (l_val > tmat%lmax_type(abs_typ)) cycle
      do m_val = -l_val, l_val
        ind_f = l_val * (l_val + 1_i32) + m_val + 1_i32
        rhs(offsets(abs_idx) + ind_f - 1_i32, ind_f) = tmat%tl(l_val, abs_typ)
      end do
    end do

    p_act = 0_i32
    do col = 1_i32, nlm_f
      nrm_c = sqrt(real(dot_product(rhs(:, col), rhs(:, col)), wp))
      if (nrm_c > 1.0e-30_wp) then
        p_act = p_act + 1_i32
        act_cols(p_act) = col
      end if
    end do
    if (p_act == 0_i32) return

    call build_scalar_multiblock_precond(clu, tmat, tg_mat, offsets, n_blocks, blocks, max_nd, ierr)
    if (ierr /= MSSPEC_OK) return

    allocate(b_act(n_tot, p_act), x_blk(n_tot, p_act), ax_blk(n_tot, p_act), &
             z_blk(n_tot, p_act), w_blk(n_tot, p_act), pre_tmp(max_nd, p_act), &
             b_norms(p_act), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if

    do c_idx = 1_i32, p_act
      b_norms(c_idx) = sqrt(real(dot_product(rhs(:, act_cols(c_idx)), &
                                             rhs(:, act_cols(c_idx))), wp))
      b_act(:, c_idx) = rhs(:, act_cols(c_idx)) / b_norms(c_idx)
    end do

    call apply_multiblock_precond(n_tot, p_act, n_blocks, blocks, max_nd, &
                                  b_act, x_blk, pre_tmp, ierr)
    if (ierr /= MSSPEC_OK) return

    if (n_blocks > 1_i32) then
      rel_thresh = 1.0e-14_wp
      neg_one = (-1.0_wp, 0.0_wp)
      max_blk_steps = max(2_i32, restart_m)
      max_iter = max(200_i32, 6_i32 * max_blk_steps)
      max_basis = min(n_tot, max(2_i32 * p_act, min(max_blk_steps * p_act, 2048_i32)))
      max_blk_steps = max(1_i32, max_basis / p_act)
      max_cycles = max(1_i32, (max(max_iter, max_blk_steps) + max_blk_steps - 1_i32) / &
                       max_blk_steps)
      ld_h = max_basis + p_act
      max_giv = ld_h * min(ld_h, 2_i32 * p_act + 2_i32)

      allocate(q_tmp(n_tot, p_act), r_tri(p_act, p_act), &
               w_raw_norms(p_act), unit_norms(p_act), &
               v_basis(n_tot, ld_h), h_mat(ld_h, max_basis), r_tri_h(ld_h, max_basis), &
               h_blk(p_act, p_act), b0_mat(p_act, p_act), g_vec(ld_h, p_act), &
               h_work(ld_h, max_basis), g_work(ld_h, p_act), y_sol(max_basis, p_act), &
               blk_start(max_blk_steps + 2_i32), blk_size(max_blk_steps + 2_i32), &
               giv_i(max_giv), giv_j(max_giv), giv_c(max_giv), giv_s(max_giv), stat=alloc_stat)
      if (alloc_stat /= 0) then
        ierr = MSSPEC_ERR_ALLOC
        return
      end if
      unit_norms = 1.0_wp
      h_work = C_ZERO
      g_work = C_ZERO
      call zgels("N", ld_h, max_basis, p_act, h_work, ld_h, g_work, ld_h, work_query, -1_i32, info)
      lwork = max(1_i32, int(real(work_query(1), wp), i32) + p_act)
      allocate(work(lwork), stat=alloc_stat)
      if (alloc_stat /= 0) then
        ierr = MSSPEC_ERR_ALLOC
        return
      end if

      total_iters = 0_i32
      max_rel_res = 1.0_wp
      do cyc = 1_i32, max_cycles
        call zgemm("N", "N", n_tot, p_act, n_tot, C_ONE, tg_mat, n_tot, &
                   x_blk, n_tot, C_ZERO, ax_blk, n_tot)
        w_blk = b_act - (x_blk - ax_blk)
        max_rel_res = 0.0_wp
        do c_idx = 1_i32, p_act
          res_c = sqrt(real(dot_product(w_blk(:, c_idx), w_blk(:, c_idx)), wp))
          if (res_c > max_rel_res) max_rel_res = res_c
        end do
        if (max_rel_res <= tol) exit

        call orthonormalize_block_mgs(w_blk, n_tot, p_act, rel_thresh, q_tmp, r_tri, p_act, &
                                      r_cur, unit_norms)
        if (r_cur == 0_i32) exit

        v_basis(:, 1:r_cur) = q_tmp(:, 1:r_cur)
        b0_mat = C_ZERO
        b0_mat(1:r_cur, 1:p_act) = r_tri(1:r_cur, 1:p_act)
        g_vec = C_ZERO
        g_vec(1:r_cur, 1:p_act) = b0_mat(1:r_cur, 1:p_act)
        h_mat = C_ZERO
        r_tri_h = C_ZERO
        y_sol = C_ZERO
        n_giv = 0_i32
        qr_ok = .true.
        blk_start(1) = 1_i32
        blk_size(1) = r_cur
        k_cols = r_cur
        n_blk = 0_i32

        do while (n_blk < max_blk_steps .and. k_cols <= max_basis .and. total_iters < max_iter)
          n_blk = n_blk + 1_i32
          total_iters = total_iters + 1_i32
          s_cur = blk_start(n_blk)
          r_cur = blk_size(n_blk)

          call apply_multiblock_precond(n_tot, r_cur, n_blocks, blocks, max_nd, &
                                        v_basis(:, s_cur:s_cur + r_cur - 1_i32), &
                                        z_blk(:, 1:r_cur), pre_tmp(:, 1:r_cur), ierr)
          if (ierr /= MSSPEC_OK) return
          call zgemm("N", "N", n_tot, r_cur, n_tot, C_ONE, tg_mat, n_tot, &
                     z_blk, n_tot, C_ZERO, ax_blk, n_tot)
          w_blk(:, 1:r_cur) = z_blk(:, 1:r_cur) - ax_blk(:, 1:r_cur)
          do c_idx = 1_i32, r_cur
            w_raw_norms(c_idx) = sqrt(real(dot_product(w_blk(:, c_idx), w_blk(:, c_idx)), wp))
          end do

          call zgemm("C", "N", k_cols, r_cur, n_tot, C_ONE, v_basis, n_tot, &
                     w_blk, n_tot, C_ZERO, h_mat(1, s_cur), ld_h)
          call zgemm("N", "N", n_tot, r_cur, k_cols, neg_one, v_basis, n_tot, &
                     h_mat(1, s_cur), ld_h, C_ONE, w_blk, n_tot)
          call zgemm("C", "N", k_cols, r_cur, n_tot, C_ONE, v_basis, n_tot, &
                     w_blk, n_tot, C_ZERO, h_work(1, s_cur), ld_h)
          call zgemm("N", "N", n_tot, r_cur, k_cols, neg_one, v_basis, n_tot, &
                     h_work(1, s_cur), ld_h, C_ONE, w_blk, n_tot)
          h_mat(1:k_cols, s_cur:s_cur + r_cur - 1_i32) = &
              h_mat(1:k_cols, s_cur:s_cur + r_cur - 1_i32) + &
              h_work(1:k_cols, s_cur:s_cur + r_cur - 1_i32)

          call orthonormalize_block_mgs(w_blk, n_tot, r_cur, rel_thresh, &
                                        q_tmp, h_blk, p_act, r_next, w_raw_norms(1:r_cur))
          if (r_next > 0_i32) then
            v_basis(:, k_cols + 1_i32:k_cols + r_next) = q_tmp(:, 1:r_next)
            h_mat(k_cols + 1_i32:k_cols + r_next, s_cur:s_cur + r_cur - 1_i32) = &
                h_blk(1:r_next, 1:r_cur)
          end if

          n_rows_h = k_cols + r_next
          blk_start(n_blk + 1_i32) = k_cols + 1_i32
          blk_size(n_blk + 1_i32) = r_next

          call update_givens_qr(s_cur, r_cur, n_rows_h, p_act, ld_h, h_mat, r_tri_h, g_vec, &
                                n_giv, max_giv, giv_i, giv_j, giv_c, giv_s, qr_ok)

          max_rel_res = 0.0_wp
          if (qr_ok) then
            if (n_rows_h > k_cols) then
              do c_idx = 1_i32, p_act
                res_c = sqrt(real(dot_product(g_vec(k_cols + 1_i32:n_rows_h, c_idx), &
                                              g_vec(k_cols + 1_i32:n_rows_h, c_idx)), wp))
                if (res_c > max_rel_res) max_rel_res = res_c
              end do
            end if
          else
            max_rel_res = 1.0_wp
          end if

          if (max_rel_res <= tol .or. r_next == 0_i32 .or. n_blk >= max_blk_steps .or. &
              k_cols + r_next > max_basis .or. total_iters >= max_iter) then
            call solve_hessenberg_ls(k_cols, n_rows_h, p_act, ld_h, max_basis, r_tri_h, g_vec, &
                                     h_mat, b0_mat, blk_size(1), h_work, g_work, work, lwork, &
                                     qr_ok, y_sol, ierr)
            if (ierr /= MSSPEC_OK) return
            if (.not. qr_ok .and. n_rows_h > k_cols) then
              max_rel_res = 0.0_wp
              do c_idx = 1_i32, p_act
                res_c = sqrt(real(dot_product(g_work(k_cols + 1_i32:n_rows_h, c_idx), &
                                              g_work(k_cols + 1_i32:n_rows_h, c_idx)), wp))
                if (res_c > max_rel_res) max_rel_res = res_c
              end do
            end if
            exit
          end if
          k_cols = k_cols + r_next
        end do

        if (k_cols > 0_i32) then
          call zgemm("N", "N", n_tot, p_act, k_cols, C_ONE, v_basis, n_tot, &
                     y_sol, max_basis, C_ZERO, w_blk, n_tot)
          call apply_multiblock_precond(n_tot, p_act, n_blocks, blocks, max_nd, &
                                        w_blk, z_blk, pre_tmp, ierr)
          if (ierr /= MSSPEC_OK) return
          x_blk = x_blk + z_blk
        end if

        if (max_rel_res <= tol .or. total_iters >= max_iter) exit
      end do
    end if

    call zgemm("N", "N", n_tot, p_act, n_tot, C_ONE, tg_mat, n_tot, &
               x_blk, n_tot, C_ZERO, ax_blk, n_tot)
    w_blk = b_act - (x_blk - ax_blk)
    max_rel_res = 0.0_wp
    do c_idx = 1_i32, p_act
      res_c = sqrt(real(dot_product(w_blk(:, c_idx), w_blk(:, c_idx)), wp))
      if (res_c > max_rel_res) max_rel_res = res_c
    end do
    if (max_rel_res > tol) ierr = MSSPEC_ERR_NOT_CONVERGED

    do c_idx = 1_i32, p_act
      col = act_cols(c_idx)
      do j_at = 1_i32, nat
        j_typ = clu%atom_type(j_at)
        nlm_j = (tmat%lmax_type(j_typ) + 1_i32) * (tmat%lmax_type(j_typ) + 1_i32)
        tau(1:nlm_j, col, j_at) = b_norms(c_idx) * &
            x_blk(offsets(j_at):offsets(j_at) + nlm_j - 1_i32, c_idx)
      end do
    end do
  end subroutine solve_tau_scalar_gmres

end module spec_block_gmres_scalar
