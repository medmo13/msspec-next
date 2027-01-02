module spec_block_gmres_precond
  ! Spatial block-Jacobi preconditioners and Block-GMRES orthogonalization helpers.
  use spec_kinds, only: wp, i32
  use spec_constants, only: C_ZERO, C_ONE
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_ALLOC, MSSPEC_ERR_NUMERIC
  use spec_types, only: cluster_t, tmatrix_t
  use spec_spin_angular, only: n_dirac_channels
  use spec_propagator_dirac, only: dirac_tmatrix_t, cg_table_t, build_scalar_g
  use spec_rehr_albers_dirac, only: compute_exact_pair_g_sc
  implicit none
  private

  type, public :: block_lu_t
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
  end interface

  public :: partition_spatial_blocks
  public :: build_dirac_multiblock_precond
  public :: build_scalar_multiblock_precond
  public :: apply_multiblock_precond
  public :: build_dirac_ra_multiblock_precond

contains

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

end module spec_block_gmres_precond
