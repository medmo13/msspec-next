module spec_block_gmres
  ! Right full-cluster multi-block Jacobi preconditioned restarted Block-GMRES(m) solvers
  ! with two-pass Kahan-Parlett MGS, incremental Givens QR residual tracking,
  ! and flexible basis capacity for both Dirac (kappa, mu) and scalar (l, m) bases.
  use spec_kinds, only: wp, i32
  use spec_constants, only: C_ZERO, C_ONE
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC, &
                        MSSPEC_ERR_NUMERIC, MSSPEC_ERR_NOT_CONVERGED
  use spec_basis, only: basis_t, BASIS_SCALAR, BASIS_DIRAC, basis_n_channels
  use spec_types, only: cluster_t, tmatrix_t, ped_request_t
  use spec_spin_angular, only: n_dirac_channels
  use spec_tau_se_re, only: compute_renorm_coeffs
  use spec_propagator_dirac, only: dirac_tmatrix_t, cg_table_t, dirac_ws_t, &
                                   build_dirac_offsets, build_scalar_g, fill_emitter_rhs, &
                                   build_cg_table, apply_td_gd_batch, &
                                   solve_tau_dirac_mi, solve_tau_dirac_se_re
  use spec_rehr_albers_dirac, only: compute_exact_pair_g_sc, apply_tg_dirac_ra_batch
  implicit none
  private

  type :: block_lu_t
    integer(i32) :: n_d = 0_i32
    integer(i32), allocatable :: rows(:)
    complex(wp), allocatable :: mat(:, :)
    integer(i32), allocatable :: ipiv(:)
  end type block_lu_t

  interface
    subroutine zgetrf(m, n, a, lda, ipiv, info)
      import :: wp, i32
      integer(i32), intent(in) :: m, n, lda
      complex(wp), intent(inout) :: a(lda, *)
      integer(i32), intent(out) :: ipiv(*), info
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

  subroutine partition_spatial_blocks(clu, max_block_atoms, n_blocks, blk_sizes, blk_atoms)
    ! Greedily partition all nat atoms into disjoint spatial blocks of size <= max_block_atoms.
    ! Block 1 is seeded at absorber_idx; subsequent blocks seed at the unassigned atom closest
    ! to absorber_idx, growing each block with its nearest unassigned neighbors.
    type(cluster_t), intent(in) :: clu
    integer(i32), intent(in) :: max_block_atoms
    integer(i32), intent(out) :: n_blocks
    integer(i32), allocatable, intent(out) :: blk_sizes(:), blk_atoms(:, :)

    integer(i32) :: nat, abs_idx, assigned_cnt, seed, i, best_i, cnt
    real(wp) :: best_d2, d2, dx, dy, dz
    logical, allocatable :: assigned(:)

    nat = clu%n_atoms
    abs_idx = clu%absorber_idx
    n_blocks = (nat + max_block_atoms - 1_i32) / max_block_atoms
    allocate(blk_sizes(n_blocks), blk_atoms(max_block_atoms, n_blocks), assigned(nat))
    blk_sizes = 0_i32
    blk_atoms = 0_i32
    assigned = .false.
    assigned_cnt = 0_i32
    n_blocks = 0_i32

    do while (assigned_cnt < nat)
      n_blocks = n_blocks + 1_i32
      if (n_blocks == 1_i32) then
        seed = abs_idx
      else
        seed = 0_i32
        best_d2 = huge(1.0_wp)
        do i = 1_i32, nat
          if (assigned(i)) cycle
          dx = clu%coords(1, i) - clu%coords(1, abs_idx)
          dy = clu%coords(2, i) - clu%coords(2, abs_idx)
          dz = clu%coords(3, i) - clu%coords(3, abs_idx)
          d2 = dx * dx + dy * dy + dz * dz
          if (d2 < best_d2) then
            best_d2 = d2
            seed = i
          end if
        end do
      end if

      cnt = 1_i32
      blk_atoms(1, n_blocks) = seed
      assigned(seed) = .true.
      assigned_cnt = assigned_cnt + 1_i32

      do while (cnt < max_block_atoms .and. assigned_cnt < nat)
        best_i = 0_i32
        best_d2 = huge(1.0_wp)
        do i = 1_i32, nat
          if (assigned(i)) cycle
          dx = clu%coords(1, i) - clu%coords(1, seed)
          dy = clu%coords(2, i) - clu%coords(2, seed)
          dz = clu%coords(3, i) - clu%coords(3, seed)
          d2 = dx * dx + dy * dy + dz * dz
          if (d2 < best_d2) then
            best_d2 = d2
            best_i = i
          end if
        end do
        if (best_i == 0_i32) exit
        cnt = cnt + 1_i32
        blk_atoms(cnt, n_blocks) = best_i
        assigned(best_i) = .true.
        assigned_cnt = assigned_cnt + 1_i32
      end do
      blk_sizes(n_blocks) = cnt
    end do
  end subroutine partition_spatial_blocks

  subroutine build_dirac_multiblock_precond(clu, dtmat, g_sc, sc_offsets, d_offsets, cg_tbl, &
                                            n_blocks, blocks, max_nd, ierr)
    ! Assemble and LU-factor disjoint spatial blocks covering all nat atoms:
    ! M_b = (I - T_D G_D)_{S_b, S_b}.
    type(cluster_t), intent(in) :: clu
    type(dirac_tmatrix_t), intent(in) :: dtmat
    complex(wp), intent(in) :: g_sc(:, :)
    integer(i32), intent(in) :: sc_offsets(:), d_offsets(:)
    type(cg_table_t), intent(in) :: cg_tbl
    integer(i32), intent(out) :: n_blocks, max_nd
    type(block_lu_t), allocatable, intent(out) :: blocks(:)
    integer(i32), intent(out) :: ierr

    integer(i32) :: nat, abs_typ, nch_abs, n_shell, nb, n_at_b, i, a, b, k_at, j_at, k_typ, j_typ
    integer(i32) :: nch_k, nch_j, ok_sc, oj_sc, ok_d, r_off, c_off, ch_k, ch_j, n_d_b
    integer(i32) :: lm_ku, lm_kd, lm_ju, lm_jd, nch_max, info, alloc_stat
    integer(i32), allocatable :: blk_sizes(:), blk_atoms(:, :), s_off(:)
    complex(wp), allocatable :: g_blk(:, :)
    complex(wp) :: g_sum, tl_val

    ierr = MSSPEC_OK
    nat = clu%n_atoms
    abs_typ = clu%atom_type(clu%absorber_idx)
    nch_abs = n_dirac_channels(dtmat%lmax_type(abs_typ))
    if (nat <= 15_i32 .and. nat * nch_abs <= 1200_i32) then
      n_shell = nat
    else
      n_shell = min(nat, max(1_i32, min(15_i32, 480_i32 / max(nch_abs, 1_i32))))
    end if

    call partition_spatial_blocks(clu, n_shell, n_blocks, blk_sizes, blk_atoms)
    allocate(blocks(n_blocks), s_off(n_shell + 1_i32), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if

    nch_max = 0_i32
    if (dtmat%is_magnetic) nch_max = size(dtmat%t_mat_mag, 1)
    max_nd = 0_i32

    do nb = 1_i32, n_blocks
      n_at_b = blk_sizes(nb)
      s_off(1) = 1_i32
      do a = 1_i32, n_at_b
        k_at = blk_atoms(a, nb)
        k_typ = clu%atom_type(k_at)
        s_off(a + 1_i32) = s_off(a) + n_dirac_channels(dtmat%lmax_type(k_typ))
      end do
      n_d_b = s_off(n_at_b + 1_i32) - 1_i32
      blocks(nb)%n_d = n_d_b
      if (n_d_b > max_nd) max_nd = n_d_b

      allocate(blocks(nb)%rows(n_d_b), blocks(nb)%mat(n_d_b, n_d_b), blocks(nb)%ipiv(n_d_b), &
               stat=alloc_stat)
      if (alloc_stat /= 0) then
        ierr = MSSPEC_ERR_ALLOC
        return
      end if

      do a = 1_i32, n_at_b
        k_at = blk_atoms(a, nb)
        k_typ = clu%atom_type(k_at)
        nch_k = n_dirac_channels(dtmat%lmax_type(k_typ))
        ok_d = d_offsets(k_at) - 1_i32
        r_off = s_off(a) - 1_i32
        do ch_k = 1_i32, nch_k
          blocks(nb)%rows(r_off + ch_k) = ok_d + ch_k
        end do
      end do

      blocks(nb)%mat = C_ZERO
      do i = 1_i32, n_d_b
        blocks(nb)%mat(i, i) = C_ONE
      end do

      do b = 1_i32, n_at_b
        j_at = blk_atoms(b, nb)
        j_typ = clu%atom_type(j_at)
        nch_j = n_dirac_channels(dtmat%lmax_type(j_typ))
        oj_sc = sc_offsets(j_at) - 1_i32
        c_off = s_off(b) - 1_i32

        do a = 1_i32, n_at_b
          if (a == b) cycle
          k_at = blk_atoms(a, nb)
          k_typ = clu%atom_type(k_at)
          nch_k = n_dirac_channels(dtmat%lmax_type(k_typ))
          ok_sc = sc_offsets(k_at) - 1_i32
          r_off = s_off(a) - 1_i32

          if (dtmat%is_magnetic) then
            allocate(g_blk(nch_k, nch_j))
            do ch_j = 1_i32, nch_j
              lm_ju = cg_tbl%lm_up(ch_j)
              lm_jd = cg_tbl%lm_dn(ch_j)
              do ch_k = 1_i32, nch_k
                g_sum = C_ZERO
                lm_ku = cg_tbl%lm_up(ch_k)
                if (lm_ku > 0_i32 .and. lm_ju > 0_i32) then
                  g_sum = g_sum + (cg_tbl%cg_up(ch_k) * cg_tbl%cg_up(ch_j)) * &
                          g_sc(ok_sc + lm_ku, oj_sc + lm_ju)
                end if
                lm_kd = cg_tbl%lm_dn(ch_k)
                if (lm_kd > 0_i32 .and. lm_jd > 0_i32) then
                  g_sum = g_sum + (cg_tbl%cg_dn(ch_k) * cg_tbl%cg_dn(ch_j)) * &
                          g_sc(ok_sc + lm_kd, oj_sc + lm_jd)
                end if
                g_blk(ch_k, ch_j) = g_sum
              end do
            end do
            call zgemm("N", "N", nch_k, nch_j, nch_k, (-1.0_wp, 0.0_wp), &
                       dtmat%t_mat_mag(1, 1, k_typ), nch_max, g_blk, nch_k, &
                       C_ZERO, blocks(nb)%mat(r_off + 1_i32, c_off + 1_i32), n_d_b)
            deallocate(g_blk)
          else
            do ch_j = 1_i32, nch_j
              lm_ju = cg_tbl%lm_up(ch_j)
              lm_jd = cg_tbl%lm_dn(ch_j)
              do ch_k = 1_i32, nch_k
                g_sum = C_ZERO
                lm_ku = cg_tbl%lm_up(ch_k)
                if (lm_ku > 0_i32 .and. lm_ju > 0_i32) then
                  g_sum = g_sum + (cg_tbl%cg_up(ch_k) * cg_tbl%cg_up(ch_j)) * &
                          g_sc(ok_sc + lm_ku, oj_sc + lm_ju)
                end if
                lm_kd = cg_tbl%lm_dn(ch_k)
                if (lm_kd > 0_i32 .and. lm_jd > 0_i32) then
                  g_sum = g_sum + (cg_tbl%cg_dn(ch_k) * cg_tbl%cg_dn(ch_j)) * &
                          g_sc(ok_sc + lm_kd, oj_sc + lm_jd)
                end if
                tl_val = dtmat%tl_kappa(cg_tbl%ik_of_ch(ch_k), k_typ)
                blocks(nb)%mat(r_off + ch_k, c_off + ch_j) = -tl_val * g_sum
              end do
            end do
          end if
        end do
      end do

      call zgetrf(n_d_b, n_d_b, blocks(nb)%mat, n_d_b, blocks(nb)%ipiv, info)
      if (info /= 0_i32) then
        ierr = MSSPEC_ERR_NUMERIC
        return
      end if
    end do
  end subroutine build_dirac_multiblock_precond

  subroutine build_scalar_multiblock_precond(clu, tmat, tg_mat, offsets, n_blocks, blocks, &
                                             max_nd, ierr)
    type(cluster_t), intent(in) :: clu
    type(tmatrix_t), intent(in) :: tmat
    complex(wp), intent(in) :: tg_mat(:, :)
    integer(i32), intent(in) :: offsets(:)
    integer(i32), intent(out) :: n_blocks, max_nd
    type(block_lu_t), allocatable, intent(out) :: blocks(:)
    integer(i32), intent(out) :: ierr

    integer(i32) :: nat, abs_typ, nlm_abs, n_shell, nb, n_at_b, a, i, j, k_at, k_typ, nlm_k
    integer(i32) :: r_off, ok_sc, n_d_b, info, alloc_stat
    integer(i32), allocatable :: blk_sizes(:), blk_atoms(:, :), s_off(:)

    ierr = MSSPEC_OK
    nat = clu%n_atoms
    abs_typ = clu%atom_type(clu%absorber_idx)
    nlm_abs = (tmat%lmax_type(abs_typ) + 1_i32) * (tmat%lmax_type(abs_typ) + 1_i32)
    if (nat <= 15_i32 .and. nat * nlm_abs <= 1200_i32) then
      n_shell = nat
    else
      n_shell = min(nat, max(1_i32, min(15_i32, 480_i32 / max(nlm_abs, 1_i32))))
    end if

    call partition_spatial_blocks(clu, n_shell, n_blocks, blk_sizes, blk_atoms)
    allocate(blocks(n_blocks), s_off(n_shell + 1_i32), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if

    max_nd = 0_i32
    do nb = 1_i32, n_blocks
      n_at_b = blk_sizes(nb)
      s_off(1) = 1_i32
      do a = 1_i32, n_at_b
        k_at = blk_atoms(a, nb)
        k_typ = clu%atom_type(k_at)
        nlm_k = (tmat%lmax_type(k_typ) + 1_i32) * (tmat%lmax_type(k_typ) + 1_i32)
        s_off(a + 1_i32) = s_off(a) + nlm_k
      end do
      n_d_b = s_off(n_at_b + 1_i32) - 1_i32
      blocks(nb)%n_d = n_d_b
      if (n_d_b > max_nd) max_nd = n_d_b

      allocate(blocks(nb)%rows(n_d_b), blocks(nb)%mat(n_d_b, n_d_b), blocks(nb)%ipiv(n_d_b), &
               stat=alloc_stat)
      if (alloc_stat /= 0) then
        ierr = MSSPEC_ERR_ALLOC
        return
      end if
      do a = 1_i32, n_at_b
        k_at = blk_atoms(a, nb)
        k_typ = clu%atom_type(k_at)
        nlm_k = (tmat%lmax_type(k_typ) + 1_i32) * (tmat%lmax_type(k_typ) + 1_i32)
        ok_sc = offsets(k_at) - 1_i32
        r_off = s_off(a) - 1_i32
        do i = 1_i32, nlm_k
          blocks(nb)%rows(r_off + i) = ok_sc + i
        end do
      end do

      do j = 1_i32, n_d_b
        do i = 1_i32, n_d_b
          blocks(nb)%mat(i, j) = -tg_mat(blocks(nb)%rows(i), blocks(nb)%rows(j))
        end do
        blocks(nb)%mat(j, j) = blocks(nb)%mat(j, j) + C_ONE
      end do

      call zgetrf(n_d_b, n_d_b, blocks(nb)%mat, n_d_b, blocks(nb)%ipiv, info)
      if (info /= 0_i32) then
        ierr = MSSPEC_ERR_NUMERIC
        return
      end if
    end do
  end subroutine build_scalar_multiblock_precond

  subroutine apply_multiblock_precond(n_tot, ncols, n_blocks, blocks, max_nd, x_in, z_out, &
                                      tmp_buf, ierr)
    integer(i32), intent(in) :: n_tot, ncols, n_blocks, max_nd
    type(block_lu_t), intent(in) :: blocks(n_blocks)
    complex(wp), intent(in) :: x_in(n_tot, ncols)
    complex(wp), intent(out) :: z_out(n_tot, ncols)
    complex(wp), intent(inout) :: tmp_buf(max_nd, ncols)
    integer(i32), intent(out) :: ierr

    integer(i32) :: nb, n_d_b, c, i, info

    ierr = MSSPEC_OK
    do nb = 1_i32, n_blocks
      n_d_b = blocks(nb)%n_d
      do c = 1_i32, ncols
        do i = 1_i32, n_d_b
          tmp_buf(i, c) = x_in(blocks(nb)%rows(i), c)
        end do
      end do
      call zgetrs("N", n_d_b, ncols, blocks(nb)%mat, n_d_b, blocks(nb)%ipiv, &
                  tmp_buf, max_nd, info)
      if (info /= 0_i32) then
        ierr = MSSPEC_ERR_NUMERIC
        return
      end if
      do c = 1_i32, ncols
        do i = 1_i32, n_d_b
          z_out(blocks(nb)%rows(i), c) = tmp_buf(i, c)
        end do
      end do
    end do
  end subroutine apply_multiblock_precond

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

  subroutine build_dirac_ra_multiblock_precond(clu, dtmat, k_eff, legacy_compat, d_offsets, &
                                               cg_tbl, n_blocks, blocks, max_nd, ierr)
    ! Matrix-free disjoint spatial multi-block Jacobi LU preconditioner (never allocates g_sc).
    type(cluster_t), intent(in) :: clu
    type(dirac_tmatrix_t), intent(in) :: dtmat
    complex(wp), intent(in) :: k_eff
    integer(i32), intent(in) :: legacy_compat, d_offsets(:)
    type(cg_table_t), intent(in) :: cg_tbl
    integer(i32), intent(out) :: n_blocks, max_nd
    type(block_lu_t), allocatable, intent(out) :: blocks(:)
    integer(i32), intent(out) :: ierr

    integer(i32) :: nat, abs_typ, nch_abs, n_shell, nb, n_at_b, i, a, b, k_at, j_at, k_typ, j_typ
    integer(i32) :: nch_k, nch_j, ok_d, r_off, c_off, ch_k, ch_j, n_d_b
    integer(i32) :: lm_ku, lm_kd, lm_ju, lm_jd, nch_max, info, alloc_stat, nlm_g, lk_max, lj_max
    integer(i32), allocatable :: blk_sizes(:), blk_atoms(:, :), s_off(:)
    complex(wp), allocatable :: g_pair(:, :), g_blk(:, :)
    real(wp) :: r_vec(3)
    complex(wp) :: g_sum, tl_val

    ierr = MSSPEC_OK
    nat = clu%n_atoms
    abs_typ = clu%atom_type(clu%absorber_idx)
    nch_abs = n_dirac_channels(dtmat%lmax_type(abs_typ))
    nlm_g = (dtmat%lmax_global + 1_i32) * (dtmat%lmax_global + 1_i32)
    if (nat <= 15_i32 .and. nat * nch_abs <= 1200_i32) then
      n_shell = nat
    else
      n_shell = min(nat, max(1_i32, min(15_i32, 360_i32 / max(nch_abs, 1_i32))))
    end if

    call partition_spatial_blocks(clu, n_shell, n_blocks, blk_sizes, blk_atoms)
    allocate(blocks(n_blocks), s_off(n_shell + 1_i32), g_pair(nlm_g, nlm_g), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    nch_max = 0_i32
    if (dtmat%is_magnetic) nch_max = size(dtmat%t_mat_mag, 1)
    max_nd = 0_i32

    do nb = 1_i32, n_blocks
      n_at_b = blk_sizes(nb)
      s_off(1) = 1_i32
      do a = 1_i32, n_at_b
        k_at = blk_atoms(a, nb)
        k_typ = clu%atom_type(k_at)
        s_off(a + 1_i32) = s_off(a) + n_dirac_channels(dtmat%lmax_type(k_typ))
      end do
      n_d_b = s_off(n_at_b + 1_i32) - 1_i32
      blocks(nb)%n_d = n_d_b
      if (n_d_b > max_nd) max_nd = n_d_b
      allocate(blocks(nb)%rows(n_d_b), blocks(nb)%mat(n_d_b, n_d_b), blocks(nb)%ipiv(n_d_b), &
               stat=alloc_stat)
      if (alloc_stat /= 0) then
        ierr = MSSPEC_ERR_ALLOC
        return
      end if
      do a = 1_i32, n_at_b
        k_at = blk_atoms(a, nb)
        k_typ = clu%atom_type(k_at)
        nch_k = n_dirac_channels(dtmat%lmax_type(k_typ))
        ok_d = d_offsets(k_at) - 1_i32
        r_off = s_off(a) - 1_i32
        do ch_k = 1_i32, nch_k
          blocks(nb)%rows(r_off + ch_k) = ok_d + ch_k
        end do
      end do

      blocks(nb)%mat = C_ZERO
      do i = 1_i32, n_d_b
        blocks(nb)%mat(i, i) = C_ONE
      end do

      do b = 1_i32, n_at_b
        j_at = blk_atoms(b, nb)
        j_typ = clu%atom_type(j_at)
        lj_max = dtmat%lmax_type(j_typ)
        nch_j = n_dirac_channels(lj_max)
        c_off = s_off(b) - 1_i32
        do a = 1_i32, n_at_b
          if (a == b) cycle
          k_at = blk_atoms(a, nb)
          k_typ = clu%atom_type(k_at)
          lk_max = dtmat%lmax_type(k_typ)
          nch_k = n_dirac_channels(lk_max)
          r_off = s_off(a) - 1_i32
          r_vec = clu%coords(:, k_at) - clu%coords(:, j_at)
          call compute_exact_pair_g_sc(r_vec, k_eff, lk_max, lj_max, legacy_compat, &
                                       g_pair, nlm_g, ierr)
          if (ierr /= MSSPEC_OK) return
          if (dtmat%is_magnetic) then
            allocate(g_blk(nch_k, nch_j))
            do ch_j = 1_i32, nch_j
              lm_ju = cg_tbl%lm_up(ch_j); lm_jd = cg_tbl%lm_dn(ch_j)
              do ch_k = 1_i32, nch_k
                g_sum = C_ZERO
                lm_ku = cg_tbl%lm_up(ch_k)
                if (lm_ku > 0_i32 .and. lm_ju > 0_i32) then
                  g_sum = g_sum + (cg_tbl%cg_up(ch_k) * cg_tbl%cg_up(ch_j)) * g_pair(lm_ku, lm_ju)
                end if
                lm_kd = cg_tbl%lm_dn(ch_k)
                if (lm_kd > 0_i32 .and. lm_jd > 0_i32) then
                  g_sum = g_sum + (cg_tbl%cg_dn(ch_k) * cg_tbl%cg_dn(ch_j)) * g_pair(lm_kd, lm_jd)
                end if
                g_blk(ch_k, ch_j) = g_sum
              end do
            end do
            call zgemm("N", "N", nch_k, nch_j, nch_k, (-1.0_wp, 0.0_wp), &
                       dtmat%t_mat_mag(1, 1, k_typ), nch_max, g_blk, nch_k, &
                       C_ZERO, blocks(nb)%mat(r_off + 1_i32, c_off + 1_i32), n_d_b)
            deallocate(g_blk)
          else
            do ch_j = 1_i32, nch_j
              lm_ju = cg_tbl%lm_up(ch_j); lm_jd = cg_tbl%lm_dn(ch_j)
              do ch_k = 1_i32, nch_k
                g_sum = C_ZERO
                lm_ku = cg_tbl%lm_up(ch_k)
                if (lm_ku > 0_i32 .and. lm_ju > 0_i32) then
                  g_sum = g_sum + (cg_tbl%cg_up(ch_k) * cg_tbl%cg_up(ch_j)) * g_pair(lm_ku, lm_ju)
                end if
                lm_kd = cg_tbl%lm_dn(ch_k)
                if (lm_kd > 0_i32 .and. lm_jd > 0_i32) then
                  g_sum = g_sum + (cg_tbl%cg_dn(ch_k) * cg_tbl%cg_dn(ch_j)) * g_pair(lm_kd, lm_jd)
                end if
                tl_val = dtmat%tl_kappa(cg_tbl%ik_of_ch(ch_k), k_typ)
                blocks(nb)%mat(r_off + ch_k, c_off + ch_j) = -tl_val * g_sum
              end do
            end do
          end if
        end do
      end do
      call zgetrf(n_d_b, n_d_b, blocks(nb)%mat, n_d_b, blocks(nb)%ipiv, info)
      if (info /= 0_i32) then
        ierr = MSSPEC_ERR_NUMERIC
        return
      end if
    end do
  end subroutine build_dirac_ra_multiblock_precond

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
