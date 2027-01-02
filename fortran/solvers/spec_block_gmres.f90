module spec_block_gmres
  ! Right full-cluster multi-block Jacobi preconditioned restarted Block-GMRES(m) solvers
  ! for Dirac (kappa, mu) and scalar (l, m) bases (public facade re-exporting helpers).
  use spec_kinds, only: wp, i32
  use spec_constants, only: C_ZERO, C_ONE
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC, &
                        MSSPEC_ERR_NUMERIC, MSSPEC_ERR_NOT_CONVERGED
  use spec_basis, only: basis_t, BASIS_DIRAC, basis_n_channels
  use spec_types, only: cluster_t, ped_request_t
  use spec_spin_angular, only: n_dirac_channels
  use spec_tau_se_re, only: compute_renorm_coeffs
  use spec_propagator_dirac, only: dirac_tmatrix_t, cg_table_t, dirac_ws_t, &
                                   build_dirac_offsets, build_scalar_g, fill_emitter_rhs, &
                                   build_cg_table, apply_td_gd_batch, &
                                   solve_tau_dirac_mi, solve_tau_dirac_se_re
  use spec_rehr_albers_dirac, only: apply_tg_dirac_ra_batch
  use spec_block_gmres_precond, only: block_lu_t, partition_spatial_blocks, &
                                      build_dirac_multiblock_precond, &
                                      build_dirac_ra_multiblock_precond, &
                                      apply_multiblock_precond
  use spec_block_gmres_ortho, only: orthonormalize_block_mgs, update_givens_qr, &
                                    solve_hessenberg_ls
  use spec_block_gmres_scalar, only: solve_tau_scalar_gmres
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
  public :: solve_tau_dirac_gmres
  public :: solve_tau_scalar_gmres
  public :: solve_tau_dirac

contains

  subroutine solve_tau_dirac_gmres(clu, dtmat, k_eff, lf_max, restart_m, max_iter, tol, &
                                   legacy_compat, tau_dirac, d_offsets, ierr, lf1_in, istep_in, &
                                   ra_cutoff_in, ra_damping_in)
    ! Right full-cluster multi-block Jacobi preconditioned restarted Block-GMRES(m)
    ! solver for (I - T_dirac * G_dirac) * tau = T_dirac with incremental Givens QR.
    ! When ra_cutoff_in >= 1 (or clu%ra_cutoff_atom is allocated), runs strictly
    ! matrix-free via spec_rehr_albers_dirac without allocating dense g_sc.
    type(cluster_t), intent(in) :: clu
    type(dirac_tmatrix_t), intent(in) :: dtmat
    complex(wp), intent(in) :: k_eff
    integer(i32), intent(in) :: lf_max, restart_m, max_iter, legacy_compat
    real(wp), intent(in) :: tol
    complex(wp), allocatable, intent(out) :: tau_dirac(:, :)
    integer(i32), allocatable, intent(out) :: d_offsets(:)
    integer(i32), intent(out) :: ierr
    integer(i32), intent(in), optional :: lf1_in, istep_in, ra_cutoff_in
    real(wp), intent(in), optional :: ra_damping_in

    type(basis_t) :: basis
    type(block_lu_t), allocatable :: blocks(:)
    complex(wp), allocatable :: g_sc(:, :), rhs(:, :), b_act(:, :), x_blk(:, :), ax_blk(:, :)
    complex(wp), allocatable :: z_blk(:, :), w_blk(:, :), q_tmp(:, :), v_basis(:, :)
    complex(wp), allocatable :: h_mat(:, :), r_tri_h(:, :), h_blk(:, :), b0_mat(:, :)
    complex(wp), allocatable :: g_vec(:, :), h_work(:, :), g_work(:, :), work(:), y_sol(:, :)
    complex(wp), allocatable :: r_tri(:, :), pre_tmp(:, :), giv_s(:)
    real(wp), allocatable :: b_norms(:), w_raw_norms(:), unit_norms(:), giv_c(:)
    integer(i32), allocatable :: sc_offsets(:), act_cols(:), blk_start(:), blk_size(:)
    integer(i32), allocatable :: giv_i(:), giv_j(:)
    integer(i32) :: nat, n_tot_d, n_sc, abs_typ, nch_f, p_act, col, c_idx, alloc_stat
    integer(i32) :: max_basis, max_blk_steps, max_cycles, cyc, n_blk, k_cols, r_cur, r_next
    integer(i32) :: s_cur, n_rows_h, lwork, info, total_iters, n_blocks, max_nd
    integer(i32) :: n_giv, max_giv, ld_h
    real(wp) :: nrm_c, max_rel_res, res_c, rel_thresh, ra_damp_use
    integer(i32) :: ra_cut_use, basis_mem_cap
    logical :: qr_ok, use_ra
    complex(wp) :: neg_one, work_query(1)
    type(cg_table_t) :: cg_tbl
    type(dirac_ws_t) :: ws

    ierr = MSSPEC_OK
    nat = clu%n_atoms
    ra_cut_use = 0_i32
    if (present(ra_cutoff_in)) ra_cut_use = ra_cutoff_in
    ra_damp_use = 0.0_wp
    if (present(ra_damping_in)) ra_damp_use = max(0.0_wp, ra_damping_in)
    use_ra = (ra_cut_use >= 1_i32 .or. allocated(clu%ra_cutoff_atom))
    if (nat <= 0_i32 .or. dtmat%n_types <= 0_i32 .or. tol <= 0.0_wp .or. &
        clu%absorber_idx < 1_i32 .or. clu%absorber_idx > nat) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    abs_typ = clu%atom_type(clu%absorber_idx)
    basis%kind = BASIS_DIRAC
    basis%lmax = min(lf_max, dtmat%lmax_type(abs_typ))
    nch_f = basis_n_channels(basis%kind, basis%lmax)

    allocate(d_offsets(nat + 1_i32), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    call build_dirac_offsets(clu, dtmat, d_offsets, n_tot_d)

    if (.not. use_ra) then
      call build_scalar_g(clu, dtmat, k_eff, legacy_compat, g_sc, sc_offsets, ierr)
      if (ierr /= MSSPEC_OK) return
    end if

    allocate(rhs(n_tot_d, nch_f), tau_dirac(n_tot_d, nch_f), act_cols(nch_f), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    call fill_emitter_rhs(clu, dtmat, lf_max, d_offsets, rhs, lf1_in, istep_in)
    tau_dirac = C_ZERO

    p_act = 0_i32
    do col = 1_i32, nch_f
      nrm_c = sqrt(real(dot_product(rhs(:, col), rhs(:, col)), wp))
      if (nrm_c > 1.0e-30_wp) then
        p_act = p_act + 1_i32
        act_cols(p_act) = col
      end if
    end do
    if (p_act == 0_i32) return

    call build_cg_table(dtmat%lmax_global, cg_tbl)
    if (use_ra) then
      n_sc = 1_i32
      call build_dirac_ra_multiblock_precond(clu, dtmat, k_eff, legacy_compat, d_offsets, cg_tbl, &
                                             n_blocks, blocks, max_nd, ierr)
    else
      n_sc = size(g_sc, 1)
      call build_dirac_multiblock_precond(clu, dtmat, g_sc, sc_offsets, d_offsets, cg_tbl, &
                                          n_blocks, blocks, max_nd, ierr)
    end if
    if (ierr /= MSSPEC_OK) return

    allocate(b_act(n_tot_d, p_act), x_blk(n_tot_d, p_act), ax_blk(n_tot_d, p_act), &
             z_blk(n_tot_d, p_act), w_blk(n_tot_d, p_act), pre_tmp(max_nd, p_act), &
             b_norms(p_act), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    if (.not. use_ra) then
      allocate(ws%x_sc(n_sc, 2_i32 * p_act), ws%y_sc(n_sc, 2_i32 * p_act), stat=alloc_stat)
      if (alloc_stat /= 0) then
        ierr = MSSPEC_ERR_ALLOC
        return
      end if
      if (dtmat%is_magnetic) then
        allocate(ws%y_tmp(size(dtmat%t_mat_mag, 1), p_act), &
                 ws%y_blk(size(dtmat%t_mat_mag, 1), p_act), stat=alloc_stat)
        if (alloc_stat /= 0) then
          ierr = MSSPEC_ERR_ALLOC
          return
        end if
      end if
    end if

    do c_idx = 1_i32, p_act
      b_norms(c_idx) = sqrt(real(dot_product(rhs(:, act_cols(c_idx)), &
                                             rhs(:, act_cols(c_idx))), wp))
      b_act(:, c_idx) = rhs(:, act_cols(c_idx)) / b_norms(c_idx)
    end do

    ! Initial guess X_0 = M^{-1} B_act (exact block-local MS across all atoms)
    call apply_multiblock_precond(n_tot_d, p_act, n_blocks, blocks, max_nd, &
                                  b_act, x_blk, pre_tmp, ierr)
    if (ierr /= MSSPEC_OK) return

    if (n_blocks > 1_i32) then
      rel_thresh = 1.0e-14_wp
      neg_one = (-1.0_wp, 0.0_wp)
      max_blk_steps = max(2_i32, restart_m)
      if (use_ra) then
        ! Cap Krylov basis storage to ~128 MB so N=200, lmax=8 stays well under 512 MB RSS
        basis_mem_cap = max(p_act, (128_i32 * 1024_i32 * 1024_i32) / max(n_tot_d * 16_i32, 1_i32))
        max_basis = min(n_tot_d, max(p_act, min(max_blk_steps * p_act, basis_mem_cap)))
      else
        max_basis = min(n_tot_d, max(2_i32 * p_act, min(max_blk_steps * p_act, 2048_i32)))
      end if
      max_blk_steps = max(1_i32, max_basis / p_act)
      max_cycles = max(1_i32, (max(max_iter, max_blk_steps) + max_blk_steps - 1_i32) / &
                       max_blk_steps)
      ld_h = max_basis + p_act
      max_giv = ld_h * min(ld_h, 2_i32 * p_act + 2_i32)

      allocate(q_tmp(n_tot_d, p_act), r_tri(p_act, p_act), &
               w_raw_norms(p_act), unit_norms(p_act), &
               v_basis(n_tot_d, ld_h), h_mat(ld_h, max_basis), r_tri_h(ld_h, max_basis), &
               h_blk(p_act, p_act), b0_mat(p_act, p_act), g_vec(ld_h, p_act), &
               h_work(ld_h, max_basis), g_work(ld_h, p_act), y_sol(max_basis, p_act), &
               blk_start(max_blk_steps + 2_i32), blk_size(max_blk_steps + 2_i32), &
               giv_i(max_giv), giv_j(max_giv), giv_c(max_giv), giv_s(max_giv), stat=alloc_stat)
      if (alloc_stat /= 0) then
        ierr = MSSPEC_ERR_ALLOC
        return
      end if

      unit_norms = 1.0_wp
      y_sol = C_ZERO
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
        if (use_ra) then
          call apply_tg_dirac_ra_batch(clu, dtmat, k_eff, ra_cut_use, ra_damp_use, &
                                       legacy_compat, d_offsets, cg_tbl, &
                                       x_blk, ax_blk, ierr)
          if (ierr /= MSSPEC_OK) return
        else
          call apply_td_gd_batch(clu, dtmat, g_sc, sc_offsets, d_offsets, x_blk, ax_blk, cg_tbl, ws)
        end if
        w_blk = b_act - (x_blk - ax_blk)

        max_rel_res = 0.0_wp
        do c_idx = 1_i32, p_act
          res_c = sqrt(real(dot_product(w_blk(:, c_idx), w_blk(:, c_idx)), wp))
          if (res_c > max_rel_res) max_rel_res = res_c
        end do
        if (max_rel_res <= tol) exit

        call orthonormalize_block_mgs(w_blk, n_tot_d, p_act, rel_thresh, q_tmp, r_tri, p_act, &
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

          ! Right preconditioning: Z = M^{-1} V_cur, W = (I - T_D G_D) Z
          call apply_multiblock_precond(n_tot_d, r_cur, n_blocks, blocks, max_nd, &
                                        v_basis(:, s_cur:s_cur + r_cur - 1_i32), &
                                        z_blk(:, 1:r_cur), pre_tmp(:, 1:r_cur), ierr)
          if (ierr /= MSSPEC_OK) return
          if (use_ra) then
            call apply_tg_dirac_ra_batch(clu, dtmat, k_eff, ra_cut_use, ra_damp_use, &
                                         legacy_compat, d_offsets, cg_tbl, &
                                         z_blk(:, 1:r_cur), ax_blk(:, 1:r_cur), ierr)
            if (ierr /= MSSPEC_OK) return
          else
            call apply_td_gd_batch(clu, dtmat, g_sc, sc_offsets, d_offsets, &
                                   z_blk(:, 1:r_cur), ax_blk(:, 1:r_cur), cg_tbl, ws)
          end if
          w_blk(:, 1:r_cur) = z_blk(:, 1:r_cur) - ax_blk(:, 1:r_cur)
          do c_idx = 1_i32, r_cur
            w_raw_norms(c_idx) = sqrt(real(dot_product(w_blk(:, c_idx), w_blk(:, c_idx)), wp))
          end do

          ! Two-pass Kahan-Parlett block MGS via BLAS-3 zgemm
          call zgemm("C", "N", k_cols, r_cur, n_tot_d, C_ONE, v_basis, n_tot_d, &
                     w_blk, n_tot_d, C_ZERO, h_mat(1, s_cur), ld_h)
          call zgemm("N", "N", n_tot_d, r_cur, k_cols, neg_one, v_basis, n_tot_d, &
                     h_mat(1, s_cur), ld_h, C_ONE, w_blk, n_tot_d)

          call zgemm("C", "N", k_cols, r_cur, n_tot_d, C_ONE, v_basis, n_tot_d, &
                     w_blk, n_tot_d, C_ZERO, h_work(1, s_cur), ld_h)
          call zgemm("N", "N", n_tot_d, r_cur, k_cols, neg_one, v_basis, n_tot_d, &
                     h_work(1, s_cur), ld_h, C_ONE, w_blk, n_tot_d)
          h_mat(1:k_cols, s_cur:s_cur + r_cur - 1_i32) = &
              h_mat(1:k_cols, s_cur:s_cur + r_cur - 1_i32) + &
              h_work(1:k_cols, s_cur:s_cur + r_cur - 1_i32)

          call orthonormalize_block_mgs(w_blk, n_tot_d, r_cur, rel_thresh, &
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
          call zgemm("N", "N", n_tot_d, p_act, k_cols, C_ONE, v_basis, n_tot_d, &
                     y_sol, max_basis, C_ZERO, w_blk, n_tot_d)
          call apply_multiblock_precond(n_tot_d, p_act, n_blocks, blocks, max_nd, &
                                        w_blk, z_blk, pre_tmp, ierr)
          if (ierr /= MSSPEC_OK) return
          x_blk = x_blk + z_blk
        end if

        if (max_rel_res <= tol .or. total_iters >= max_iter) exit
      end do
    end if

    ! Final true residual check (always executed, including single-block direct solves)
    if (use_ra) then
      call apply_tg_dirac_ra_batch(clu, dtmat, k_eff, ra_cut_use, ra_damp_use, legacy_compat, &
                                   d_offsets, cg_tbl, x_blk, ax_blk, ierr)
      if (ierr /= MSSPEC_OK) return
    else
      call apply_td_gd_batch(clu, dtmat, g_sc, sc_offsets, d_offsets, x_blk, ax_blk, cg_tbl, ws)
    end if
    w_blk = b_act - (x_blk - ax_blk)
    max_rel_res = 0.0_wp
    do c_idx = 1_i32, p_act
      res_c = sqrt(real(dot_product(w_blk(:, c_idx), w_blk(:, c_idx)), wp))
      if (res_c > max_rel_res) max_rel_res = res_c
    end do
    if (max_rel_res > tol) ierr = MSSPEC_ERR_NOT_CONVERGED

    do c_idx = 1_i32, p_act
      tau_dirac(:, act_cols(c_idx)) = b_norms(c_idx) * x_blk(:, c_idx)
    end do
  end subroutine solve_tau_dirac_gmres

  subroutine solve_tau_dirac(clu, dtmat, req, k_eff, tau_dirac, d_offsets, ierr)
    ! Unified dispatcher for Dirac MS solvers:
    !   0 = MI (dense LU), 2 = SE, 3 = RE (modes 0..5), 5 = preconditioned Block-GMRES(m).
    type(cluster_t), intent(in) :: clu
    type(dirac_tmatrix_t), intent(in) :: dtmat
    type(ped_request_t), intent(in) :: req
    complex(wp), intent(in) :: k_eff
    complex(wp), allocatable, intent(out) :: tau_dirac(:, :)
    integer(i32), allocatable, intent(out) :: d_offsets(:)
    integer(i32), intent(out) :: ierr

    complex(wp), allocatable :: c_ren(:)
    integer(i32) :: max_it

    select case (req%algorithm)
    case (0_i32)
      call solve_tau_dirac_mi(clu, dtmat, k_eff, req%lf2, req%legacy_compat, &
                              tau_dirac, d_offsets, ierr)
    case (2_i32)
      call compute_renorm_coeffs(0_i32, 0_i32, req%n_scat, req%ren_omega, c_ren, ierr)
      if (ierr /= MSSPEC_OK) return
      call solve_tau_dirac_se_re(clu, dtmat, k_eff, req%lf2, req%n_scat, c_ren, &
                                 req%legacy_compat, tau_dirac, d_offsets, ierr, &
                                 req%lf1, req%istep_lf)
    case (3_i32)
      call compute_renorm_coeffs(req%i_ren, req%n_ren, req%n_scat, req%ren_omega, c_ren, ierr)
      if (ierr /= MSSPEC_OK) return
      call solve_tau_dirac_se_re(clu, dtmat, k_eff, req%lf2, req%n_scat, c_ren, &
                                 req%legacy_compat, tau_dirac, d_offsets, ierr, &
                                 req%lf1, req%istep_lf)
    case (5_i32)
      max_it = max(200_i32, 6_i32 * max(req%gmres_restart, 2_i32))
      call solve_tau_dirac_gmres(clu, dtmat, k_eff, req%lf2, max(req%gmres_restart, 2_i32), &
                                 max_it, req%gmres_tol, req%legacy_compat, &
                                 tau_dirac, d_offsets, ierr, req%lf1, req%istep_lf, &
                                 req%ra_cutoff, req%ra_cutoff_damping)
    case default
      ierr = MSSPEC_ERR_INVALID_ARG
    end select
  end subroutine solve_tau_dirac

end module spec_block_gmres
