module spec_propagator_dirac
  ! Relativistic (kappa, mu) propagator and multiple-scattering solvers:
  !   algorithm = 0 : dense matrix inversion (MI) via LAPACK zgetrf/zgetrs
  !   algorithm = 2 : matrix-free-in-Dirac series expansion (SE) via 4x-smaller G_sc
  !   algorithm = 3 : renormalized expansion (RE, modes i_ren = 0..5) via G_sc
  !   algorithm = 5 : restarted Block-GMRES(m) with Kahan-Parlett MGS via G_sc
  !
  ! All iterative solvers apply T_dirac * G_dirac * X through the exact sparse
  ! orthogonal Clebsch-Gordan transform C * (I_2 x G_sc) * C^T without allocating
  ! the dense (n_tot_d, n_tot_d) Dirac matrix (4x memory savings vs dense MI).
  use spec_kinds, only: wp, i32
  use spec_constants, only: C_ZERO, C_ONE
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC, &
                        MSSPEC_ERR_NUMERIC, MSSPEC_ERR_NOT_CONVERGED
  use spec_types, only: cluster_t, tmatrix_t, ped_request_t
  use spec_spin_angular, only: n_dirac_channels, n_dirac_kappa, index_to_kappa, &
                               kappa_to_l, kappa_to_two_j, dirac_channel_index, &
                               cg_spin_angular
  use spec_propagator, only: build_tg_matrix
  use spec_tau_se_re, only: compute_renorm_coeffs
  implicit none
  private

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

    subroutine zgels(trans, m, n, nrhs, a, lda, b, ldb, work, lwork, info)
      import :: wp, i32
      character(len=1), intent(in) :: trans
      integer(i32), intent(in) :: m, n, nrhs, lda, ldb, lwork
      complex(wp), intent(inout) :: a(lda, *), b(ldb, *)
      complex(wp), intent(out) :: work(*)
      integer(i32), intent(out) :: info
    end subroutine zgels
  end interface

  type, public :: dirac_tmatrix_t
    integer(i32) :: n_types = 0_i32
    integer(i32) :: lmax_global = 0_i32
    complex(wp) :: k_wave = (0.0_wp, 0.0_wp)
    integer(i32), allocatable :: lmax_type(:)       ! (n_types)
    complex(wp), allocatable :: tl_kappa(:, :)      ! (2*lmax_global+1, n_types)
    logical :: is_magnetic = .false.
    complex(wp), allocatable :: t_mat_mag(:, :, :)  ! (nch_max, nch_max, n_types)
    integer(i32) :: ipotc = 1_i32
  end type dirac_tmatrix_t

  type :: cg_table_t
    integer(i32) :: nch_max = 0_i32
    integer(i32), allocatable :: ik_of_ch(:)
    integer(i32), allocatable :: lm_up(:)
    integer(i32), allocatable :: lm_dn(:)
    real(wp), allocatable :: cg_up(:)
    real(wp), allocatable :: cg_dn(:)
  end type cg_table_t

  type :: dirac_ws_t
    complex(wp), allocatable :: x_sc(:, :)
    complex(wp), allocatable :: y_sc(:, :)
    complex(wp), allocatable :: y_tmp(:, :)
    complex(wp), allocatable :: y_blk(:, :)
  end type dirac_ws_t

  public :: build_dirac_offsets
  public :: apply_td_gd_batch
  public :: solve_tau_dirac_mi
  public :: solve_tau_dirac_se_re
  public :: solve_tau_dirac_gmres
  public :: solve_tau_dirac

contains

  pure subroutine build_dirac_offsets(clu, dtmat, offsets, total_dim)
    type(cluster_t), intent(in) :: clu
    type(dirac_tmatrix_t), intent(in) :: dtmat
    integer(i32), intent(out) :: offsets(clu%n_atoms + 1_i32)
    integer(i32), intent(out) :: total_dim

    integer(i32) :: j, ityp, lmax_j

    offsets(1) = 1_i32
    do j = 1_i32, clu%n_atoms
      ityp = clu%atom_type(j)
      lmax_j = dtmat%lmax_type(ityp)
      offsets(j + 1_i32) = offsets(j) + n_dirac_channels(lmax_j)
    end do
    total_dim = offsets(clu%n_atoms + 1_i32) - 1_i32
  end subroutine build_dirac_offsets

  subroutine build_scalar_g(clu, dtmat, k_eff, legacy_compat, g_sc, sc_offsets, ierr)
    type(cluster_t), intent(in) :: clu
    type(dirac_tmatrix_t), intent(in) :: dtmat
    complex(wp), intent(in) :: k_eff
    integer(i32), intent(in) :: legacy_compat
    complex(wp), allocatable, intent(out) :: g_sc(:, :)
    integer(i32), allocatable, intent(out) :: sc_offsets(:)
    integer(i32), intent(out) :: ierr

    type(tmatrix_t) :: unit_tmat
    integer(i32) :: alloc_stat

    unit_tmat%n_types = dtmat%n_types
    unit_tmat%lmax_global = dtmat%lmax_global
    unit_tmat%k_wave = dtmat%k_wave
    unit_tmat%ipotc = dtmat%ipotc
    allocate(unit_tmat%lmax_type(dtmat%n_types), &
             unit_tmat%tl(0:dtmat%lmax_global, dtmat%n_types), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    unit_tmat%lmax_type = dtmat%lmax_type
    unit_tmat%tl = C_ONE

    call build_tg_matrix(clu, unit_tmat, k_eff, legacy_compat, g_sc, sc_offsets, ierr)
  end subroutine build_scalar_g

  subroutine fill_emitter_rhs(clu, dtmat, lf_max, d_offsets, rhs_out, lf1_in, istep_in)
    type(cluster_t), intent(in) :: clu
    type(dirac_tmatrix_t), intent(in) :: dtmat
    integer(i32), intent(in) :: lf_max, d_offsets(:)
    complex(wp), intent(out) :: rhs_out(:, :)
    integer(i32), intent(in), optional :: lf1_in, istep_in

    integer(i32) :: abs_idx, abs_typ, nch_f, nch_abs, ok_d, ik, kap_k, lk, tj_k, mu_k, ch_k
    integer(i32) :: lf1_use, istep_use
    complex(wp) :: tl_val

    abs_idx = clu%absorber_idx
    abs_typ = clu%atom_type(abs_idx)
    nch_f = size(rhs_out, 2)
    lf1_use = 0_i32
    if (present(lf1_in)) lf1_use = lf1_in
    istep_use = 1_i32
    if (present(istep_in)) istep_use = max(1_i32, istep_in)
    rhs_out = C_ZERO
    ok_d = d_offsets(abs_idx) - 1_i32
    if (dtmat%is_magnetic) then
      nch_abs = n_dirac_channels(dtmat%lmax_type(abs_typ))
      do ik = 1_i32, n_dirac_kappa(min(lf_max, dtmat%lmax_type(abs_typ)))
        kap_k = index_to_kappa(ik)
        lk = kappa_to_l(kap_k)
        if (lk < lf1_use .or. mod(lk - lf1_use, istep_use) /= 0_i32) cycle
        tj_k = kappa_to_two_j(kap_k)
        do mu_k = -tj_k, tj_k, 2_i32
          ch_k = dirac_channel_index(kap_k, mu_k)
          if (ch_k <= nch_f) rhs_out(ok_d + 1_i32:ok_d + nch_abs, ch_k) = &
              dtmat%t_mat_mag(1:nch_abs, ch_k, abs_typ)
        end do
      end do
    else
      do ik = 1_i32, n_dirac_kappa(min(lf_max, dtmat%lmax_type(abs_typ)))
        kap_k = index_to_kappa(ik)
        lk = kappa_to_l(kap_k)
        if (lk < lf1_use .or. mod(lk - lf1_use, istep_use) /= 0_i32) cycle
        tj_k = kappa_to_two_j(kap_k)
        tl_val = dtmat%tl_kappa(ik, abs_typ)
        do mu_k = -tj_k, tj_k, 2_i32
          ch_k = dirac_channel_index(kap_k, mu_k)
          if (ch_k <= nch_f) rhs_out(ok_d + ch_k, ch_k) = tl_val
        end do
      end do
    end if
  end subroutine fill_emitter_rhs

  subroutine build_cg_table(lmax_max, tbl)
    ! Precomputes sparse spin-angular CG transform mapping each local Dirac channel
    ! ch = 1..n_dirac_channels(lmax_max) to its <= 2 (lm_sc, spin, cg_v) entries.
    integer(i32), intent(in) :: lmax_max
    type(cg_table_t), intent(out) :: tbl

    integer(i32) :: nch_max, ik, kap, l_val, tj, mu, ch_loc, m_val

    nch_max = n_dirac_channels(lmax_max)
    tbl%nch_max = nch_max
    allocate(tbl%ik_of_ch(nch_max), tbl%lm_up(nch_max), tbl%lm_dn(nch_max), &
             tbl%cg_up(nch_max), tbl%cg_dn(nch_max))
    tbl%ik_of_ch = 0_i32
    tbl%lm_up = 0_i32
    tbl%lm_dn = 0_i32
    tbl%cg_up = 0.0_wp
    tbl%cg_dn = 0.0_wp

    do ik = 1_i32, n_dirac_kappa(lmax_max)
      kap = index_to_kappa(ik)
      l_val = kappa_to_l(kap)
      tj = kappa_to_two_j(kap)
      do mu = -tj, tj, 2_i32
        ch_loc = dirac_channel_index(kap, mu)
        tbl%ik_of_ch(ch_loc) = ik
        m_val = (mu - 1_i32) / 2_i32
        if (abs(m_val) <= l_val) then
          tbl%lm_up(ch_loc) = l_val * (l_val + 1_i32) + m_val + 1_i32
          tbl%cg_up(ch_loc) = cg_spin_angular(kap, mu, 1_i32)
        end if
        m_val = (mu + 1_i32) / 2_i32
        if (abs(m_val) <= l_val) then
          tbl%lm_dn(ch_loc) = l_val * (l_val + 1_i32) + m_val + 1_i32
          tbl%cg_dn(ch_loc) = cg_spin_angular(kap, mu, -1_i32)
        end if
      end do
    end do
  end subroutine build_cg_table

  subroutine apply_td_gd_batch(clu, dtmat, g_sc, sc_offsets, d_offsets, x_in, y_out, &
                               cg_tbl_in, ws_in)
    ! Applies Y_out = T_dirac * G_dirac * X_in using sparse precomputed CG lookup tables
    ! and a single BLAS-3 zgemm on the 4x-smaller scalar propagator G_sc.
    type(cluster_t), intent(in) :: clu
    type(dirac_tmatrix_t), intent(in) :: dtmat
    complex(wp), intent(in) :: g_sc(:, :), x_in(:, :)
    integer(i32), intent(in) :: sc_offsets(:), d_offsets(:)
    complex(wp), intent(out) :: y_out(:, :)
    type(cg_table_t), intent(in), optional :: cg_tbl_in
    type(dirac_ws_t), intent(inout), target, optional :: ws_in

    integer(i32) :: nat, n_sc, ncols, j_at, j_typ, lj_max, oj_sc, oj_d, nch_j, nch_max
    integer(i32) :: ch, ch_d, c_idx, lm_u, lm_d
    real(wp) :: cg_u, cg_d
    complex(wp) :: tl_val, xv
    type(cg_table_t), target :: tbl_loc
    type(cg_table_t), pointer :: tbl
    complex(wp), allocatable, target :: x_sc_loc(:, :), y_sc_loc(:, :)
    complex(wp), allocatable, target :: y_tmp_loc(:, :), y_blk_loc(:, :)
    complex(wp), pointer :: x_sc(:, :), y_sc(:, :), y_tmp(:, :), y_blk(:, :)

    nat = clu%n_atoms
    n_sc = size(g_sc, 1)
    ncols = size(x_in, 2)

    if (present(cg_tbl_in)) then
      call build_cg_table_ptr(cg_tbl_in, tbl)
    else
      call build_cg_table(dtmat%lmax_global, tbl_loc)
      tbl => tbl_loc
    end if

    if (present(ws_in)) then
      x_sc => ws_in%x_sc
      y_sc => ws_in%y_sc
    else
      allocate(x_sc_loc(n_sc, 2_i32 * ncols), y_sc_loc(n_sc, 2_i32 * ncols))
      x_sc => x_sc_loc
      y_sc => y_sc_loc
    end if
    x_sc(:, 1:2_i32 * ncols) = C_ZERO

    ! 1) Transform Dirac (kappa, mu) -> spin-product (l, m, sigma) via sparse CG table
    do c_idx = 1_i32, ncols
      do j_at = 1_i32, nat
        j_typ = clu%atom_type(j_at)
        lj_max = dtmat%lmax_type(j_typ)
        nch_j = n_dirac_channels(lj_max)
        oj_sc = sc_offsets(j_at) - 1_i32
        oj_d = d_offsets(j_at) - 1_i32
        do ch = 1_i32, nch_j
          xv = x_in(oj_d + ch, c_idx)
          lm_u = tbl%lm_up(ch)
          if (lm_u > 0_i32) then
            x_sc(oj_sc + lm_u, c_idx) = x_sc(oj_sc + lm_u, c_idx) + tbl%cg_up(ch) * xv
          end if
          lm_d = tbl%lm_dn(ch)
          if (lm_d > 0_i32) then
            x_sc(oj_sc + lm_d, ncols + c_idx) = x_sc(oj_sc + lm_d, ncols + c_idx) + &
                                                tbl%cg_dn(ch) * xv
          end if
        end do
      end do
    end do

    ! 2) Multiply by scalar propagator G_sc (both spins in one BLAS-3 zgemm)
    call zgemm("N", "N", n_sc, 2_i32 * ncols, n_sc, C_ONE, g_sc, n_sc, &
               x_sc, n_sc, C_ZERO, y_sc, n_sc)

    ! 3) Transform back (l, m, sigma) -> (kappa, mu) and apply T_dirac
    y_out = C_ZERO
    if (dtmat%is_magnetic) then
      nch_max = size(dtmat%t_mat_mag, 1)
      if (present(ws_in)) then
        y_tmp => ws_in%y_tmp
        y_blk => ws_in%y_blk
      else
        allocate(y_tmp_loc(nch_max, ncols), y_blk_loc(nch_max, ncols))
        y_tmp => y_tmp_loc
        y_blk => y_blk_loc
      end if
      do j_at = 1_i32, nat
        j_typ = clu%atom_type(j_at)
        lj_max = dtmat%lmax_type(j_typ)
        nch_j = n_dirac_channels(lj_max)
        oj_sc = sc_offsets(j_at) - 1_i32
        oj_d = d_offsets(j_at) - 1_i32
        do c_idx = 1_i32, ncols
          do ch = 1_i32, nch_j
            xv = C_ZERO
            lm_u = tbl%lm_up(ch)
            if (lm_u > 0_i32) xv = xv + tbl%cg_up(ch) * y_sc(oj_sc + lm_u, c_idx)
            lm_d = tbl%lm_dn(ch)
            if (lm_d > 0_i32) xv = xv + tbl%cg_dn(ch) * y_sc(oj_sc + lm_d, ncols + c_idx)
            y_tmp(ch, c_idx) = xv
          end do
        end do
        call zgemm("N", "N", nch_j, ncols, nch_j, C_ONE, &
                   dtmat%t_mat_mag(1, 1, j_typ), nch_max, &
                   y_tmp, size(y_tmp, 1), C_ZERO, y_blk, size(y_blk, 1))
        y_out(oj_d + 1_i32:oj_d + nch_j, 1:ncols) = y_blk(1:nch_j, 1:ncols)
      end do
    else
      do c_idx = 1_i32, ncols
        do j_at = 1_i32, nat
          j_typ = clu%atom_type(j_at)
          lj_max = dtmat%lmax_type(j_typ)
          nch_j = n_dirac_channels(lj_max)
          oj_sc = sc_offsets(j_at) - 1_i32
          oj_d = d_offsets(j_at) - 1_i32
          do ch = 1_i32, nch_j
            ch_d = oj_d + ch
            tl_val = dtmat%tl_kappa(tbl%ik_of_ch(ch), j_typ)
            xv = C_ZERO
            lm_u = tbl%lm_up(ch)
            if (lm_u > 0_i32) then
              cg_u = tbl%cg_up(ch)
              xv = xv + cg_u * y_sc(oj_sc + lm_u, c_idx)
            end if
            lm_d = tbl%lm_dn(ch)
            if (lm_d > 0_i32) then
              cg_d = tbl%cg_dn(ch)
              xv = xv + cg_d * y_sc(oj_sc + lm_d, ncols + c_idx)
            end if
            y_out(ch_d, c_idx) = tl_val * xv
          end do
        end do
      end do
    end if
  contains
    subroutine build_cg_table_ptr(src, dst)
      type(cg_table_t), intent(in), target :: src
      type(cg_table_t), pointer, intent(out) :: dst
      dst => src
    end subroutine build_cg_table_ptr
  end subroutine apply_td_gd_batch

  subroutine solve_tau_dirac_mi(clu, dtmat, k_eff, lf_max, legacy_compat, &
                                tau_dirac, d_offsets, ierr)
    ! Solves (I - T_dirac * G_dirac) * tau = T_dirac via LAPACK zgetrf/zgetrs for all
    ! emitter columns (1..nch_f) on absorber clu%absorber_idx.
    type(cluster_t), intent(in) :: clu
    type(dirac_tmatrix_t), intent(in) :: dtmat
    complex(wp), intent(in) :: k_eff
    integer(i32), intent(in) :: lf_max, legacy_compat
    complex(wp), allocatable, intent(out) :: tau_dirac(:, :)
    integer(i32), allocatable, intent(out) :: d_offsets(:)
    integer(i32), intent(out) :: ierr

    complex(wp), allocatable :: g_sc(:, :), mat_d(:, :), g_blk(:, :)
    integer(i32), allocatable :: sc_offsets(:), ipiv(:)
    integer(i32) :: nat, n_tot_d, abs_idx, abs_typ, nch_f, i, alloc_stat, info
    integer(i32) :: k_at, j_at, k_typ, j_typ, lk_max, lj_max, nch_k, nch_j
    integer(i32) :: ok_sc, oj_sc, ok_d, oj_d, nlm_k, nlm_j
    integer(i32) :: ik, jk, kap_k, kap_j, lk, lj, tj_k, tj_j, mu_k, mu_j
    integer(i32) :: ch_k, ch_j, row_d, col_d, two_ms, mk, mj, lm_k, lm_j
    real(wp) :: cg_k, cg_j
    complex(wp) :: tl_val, g_sum

    ierr = MSSPEC_OK
    nat = clu%n_atoms
    if (nat <= 0_i32 .or. dtmat%n_types <= 0_i32 .or. &
        clu%absorber_idx < 1_i32 .or. clu%absorber_idx > nat) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    abs_idx = clu%absorber_idx
    abs_typ = clu%atom_type(abs_idx)
    nch_f = n_dirac_channels(min(lf_max, dtmat%lmax_type(abs_typ)))

    allocate(d_offsets(nat + 1_i32), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    call build_dirac_offsets(clu, dtmat, d_offsets, n_tot_d)

    call build_scalar_g(clu, dtmat, k_eff, legacy_compat, g_sc, sc_offsets, ierr)
    if (ierr /= MSSPEC_OK) return

    allocate(mat_d(n_tot_d, n_tot_d), tau_dirac(n_tot_d, nch_f), ipiv(n_tot_d), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if

    mat_d = C_ZERO
    do i = 1_i32, n_tot_d
      mat_d(i, i) = C_ONE
    end do

    do j_at = 1_i32, nat
      j_typ = clu%atom_type(j_at)
      lj_max = dtmat%lmax_type(j_typ)
      nch_j = n_dirac_channels(lj_max)
      nlm_j = (lj_max + 1_i32) * (lj_max + 1_i32)
      oj_sc = sc_offsets(j_at) - 1_i32
      oj_d = d_offsets(j_at) - 1_i32

      do k_at = 1_i32, nat
        if (k_at == j_at) cycle
        k_typ = clu%atom_type(k_at)
        lk_max = dtmat%lmax_type(k_typ)
        nch_k = n_dirac_channels(lk_max)
        nlm_k = (lk_max + 1_i32) * (lk_max + 1_i32)
        ok_sc = sc_offsets(k_at) - 1_i32
        ok_d = d_offsets(k_at) - 1_i32
        if (nch_k <= 0_i32 .or. nch_j <= 0_i32 .or. nlm_k <= 0_i32 .or. nlm_j <= 0_i32) cycle

        if (dtmat%is_magnetic) then
          allocate(g_blk(nch_k, nch_j))
          do ik = 1_i32, n_dirac_kappa(lk_max)
            kap_k = index_to_kappa(ik)
            lk = kappa_to_l(kap_k)
            tj_k = kappa_to_two_j(kap_k)
            do mu_k = -tj_k, tj_k, 2_i32
              ch_k = dirac_channel_index(kap_k, mu_k)
              do jk = 1_i32, n_dirac_kappa(lj_max)
                kap_j = index_to_kappa(jk)
                lj = kappa_to_l(kap_j)
                tj_j = kappa_to_two_j(kap_j)
                do mu_j = -tj_j, tj_j, 2_i32
                  ch_j = dirac_channel_index(kap_j, mu_j)
                  g_sum = C_ZERO
                  do two_ms = 1_i32, -1_i32, -2_i32
                    mk = (mu_k - two_ms) / 2_i32
                    mj = (mu_j - two_ms) / 2_i32
                    if (abs(mk) > lk .or. abs(mj) > lj) cycle
                    cg_k = cg_spin_angular(kap_k, mu_k, two_ms)
                    cg_j = cg_spin_angular(kap_j, mu_j, two_ms)
                    lm_k = ok_sc + lk * (lk + 1_i32) + mk + 1_i32
                    lm_j = oj_sc + lj * (lj + 1_i32) + mj + 1_i32
                    g_sum = g_sum + (cg_k * cg_j) * g_sc(lm_k, lm_j)
                  end do
                  g_blk(ch_k, ch_j) = g_sum
                end do
              end do
            end do
          end do
          mat_d(ok_d + 1_i32:ok_d + nch_k, oj_d + 1_i32:oj_d + nch_j) = &
              -matmul(dtmat%t_mat_mag(1:nch_k, 1:nch_k, k_typ), g_blk)
          deallocate(g_blk)
        else
          do ik = 1_i32, n_dirac_kappa(lk_max)
            kap_k = index_to_kappa(ik)
            lk = kappa_to_l(kap_k)
            tj_k = kappa_to_two_j(kap_k)
            tl_val = dtmat%tl_kappa(ik, k_typ)
            do mu_k = -tj_k, tj_k, 2_i32
              ch_k = dirac_channel_index(kap_k, mu_k)
              row_d = ok_d + ch_k
              do jk = 1_i32, n_dirac_kappa(lj_max)
                kap_j = index_to_kappa(jk)
                lj = kappa_to_l(kap_j)
                tj_j = kappa_to_two_j(kap_j)
                do mu_j = -tj_j, tj_j, 2_i32
                  ch_j = dirac_channel_index(kap_j, mu_j)
                  col_d = oj_d + ch_j
                  g_sum = C_ZERO
                  do two_ms = 1_i32, -1_i32, -2_i32
                    mk = (mu_k - two_ms) / 2_i32
                    mj = (mu_j - two_ms) / 2_i32
                    if (abs(mk) > lk .or. abs(mj) > lj) cycle
                    cg_k = cg_spin_angular(kap_k, mu_k, two_ms)
                    cg_j = cg_spin_angular(kap_j, mu_j, two_ms)
                    lm_k = ok_sc + lk * (lk + 1_i32) + mk + 1_i32
                    lm_j = oj_sc + lj * (lj + 1_i32) + mj + 1_i32
                    g_sum = g_sum + (cg_k * cg_j) * g_sc(lm_k, lm_j)
                  end do
                  mat_d(row_d, col_d) = -tl_val * g_sum
                end do
              end do
            end do
          end do
        end if
      end do
    end do

    call fill_emitter_rhs(clu, dtmat, lf_max, d_offsets, tau_dirac)

    call zgetrf(n_tot_d, n_tot_d, mat_d, n_tot_d, ipiv, info)
    if (info /= 0_i32) then
      ierr = MSSPEC_ERR_NUMERIC
      return
    end if
    call zgetrs("N", n_tot_d, nch_f, mat_d, n_tot_d, ipiv, tau_dirac, n_tot_d, info)
    if (info /= 0_i32) then
      ierr = MSSPEC_ERR_NUMERIC
      return
    end if
  end subroutine solve_tau_dirac_mi

  subroutine solve_tau_dirac_se_re(clu, dtmat, k_eff, lf_max, n_scat, c_ren, legacy_compat, &
                                   tau_dirac, d_offsets, ierr, lf1_in, istep_in)
    ! Matrix-free-in-Dirac Series / Renormalized Expansion (SE/RE) using 4x-smaller G_sc,
    ! precomputed sparse CG lookup table, hoisted workspace, and active-RHS filtering.
    type(cluster_t), intent(in) :: clu
    type(dirac_tmatrix_t), intent(in) :: dtmat
    complex(wp), intent(in) :: k_eff
    integer(i32), intent(in) :: lf_max, n_scat, legacy_compat
    complex(wp), intent(in) :: c_ren(0:n_scat)
    complex(wp), allocatable, intent(out) :: tau_dirac(:, :)
    integer(i32), allocatable, intent(out) :: d_offsets(:)
    integer(i32), intent(out) :: ierr
    integer(i32), intent(in), optional :: lf1_in, istep_in

    complex(wp), allocatable :: g_sc(:, :), rhs(:, :), x_cur(:, :), x_nxt(:, :), x_sum(:, :)
    integer(i32), allocatable :: sc_offsets(:), act_cols(:)
    integer(i32) :: nat, n_tot_d, abs_typ, nch_f, n_sc, p_act, col, c_idx, s, alloc_stat
    real(wp) :: nrm_c
    type(cg_table_t) :: cg_tbl
    type(dirac_ws_t) :: ws

    ierr = MSSPEC_OK
    nat = clu%n_atoms
    if (nat <= 0_i32 .or. dtmat%n_types <= 0_i32 .or. n_scat < 0_i32 .or. &
        clu%absorber_idx < 1_i32 .or. clu%absorber_idx > nat) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    abs_typ = clu%atom_type(clu%absorber_idx)
    nch_f = n_dirac_channels(min(lf_max, dtmat%lmax_type(abs_typ)))
    allocate(d_offsets(nat + 1_i32), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    call build_dirac_offsets(clu, dtmat, d_offsets, n_tot_d)

    call build_scalar_g(clu, dtmat, k_eff, legacy_compat, g_sc, sc_offsets, ierr)
    if (ierr /= MSSPEC_OK) return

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

    n_sc = size(g_sc, 1)
    call build_cg_table(dtmat%lmax_global, cg_tbl)
    allocate(x_cur(n_tot_d, p_act), x_nxt(n_tot_d, p_act), x_sum(n_tot_d, p_act), &
             ws%x_sc(n_sc, 2_i32 * p_act), ws%y_sc(n_sc, 2_i32 * p_act), stat=alloc_stat)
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

    do c_idx = 1_i32, p_act
      x_cur(:, c_idx) = rhs(:, act_cols(c_idx))
    end do
    x_sum = c_ren(0) * x_cur
    do s = 1_i32, n_scat
      call apply_td_gd_batch(clu, dtmat, g_sc, sc_offsets, d_offsets, x_cur, x_nxt, cg_tbl, ws)
      x_sum = x_sum + c_ren(s) * x_nxt
      x_cur = x_nxt
    end do
    do c_idx = 1_i32, p_act
      tau_dirac(:, act_cols(c_idx)) = x_sum(:, c_idx)
    end do
  end subroutine solve_tau_dirac_se_re

  subroutine orthonormalize_block_mgs(w_in, n_rows, n_cols, norm_thresh, q_out, r_out, ld_r, &
                                      rank_out, ref_norms)
    ! Two-pass Kahan-Parlett modified Gram-Schmidt with rank-revealing column deflation.
    ! Accepts explicit ld_r so callers can pass contiguous slices without copy-in/copy-out.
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

  subroutine solve_tau_dirac_gmres(clu, dtmat, k_eff, lf_max, restart_m, max_iter, tol, &
                                   legacy_compat, tau_dirac, d_offsets, ierr, lf1_in, istep_in)
    ! Restarted Block-GMRES(m) solver for (I - T_dirac * G_dirac) * tau = T_dirac.
    ! Solves all active emitter columns jointly using column-equilibrated RHS blocks,
    ! BLAS-3 apply_td_gd_batch on the 4x-smaller scalar propagator G_sc, rank-revealing
    ! two-pass Kahan-Parlett MGS, and LAPACK zgels for the block Hessenberg least-squares solve.
    type(cluster_t), intent(in) :: clu
    type(dirac_tmatrix_t), intent(in) :: dtmat
    complex(wp), intent(in) :: k_eff
    integer(i32), intent(in) :: lf_max, restart_m, max_iter, legacy_compat
    real(wp), intent(in) :: tol
    complex(wp), allocatable, intent(out) :: tau_dirac(:, :)
    integer(i32), allocatable, intent(out) :: d_offsets(:)
    integer(i32), intent(out) :: ierr
    integer(i32), intent(in), optional :: lf1_in, istep_in

    complex(wp), allocatable :: g_sc(:, :), rhs(:, :), b_act(:, :), x_blk(:, :), ax_blk(:, :)
    complex(wp), allocatable :: w_blk(:, :), q_tmp(:, :), v_basis(:, :), h_mat(:, :), h_blk(:, :)
    complex(wp), allocatable :: b0_mat(:, :), h_work(:, :), g_work(:, :), work(:), y_sol(:, :)
    complex(wp), allocatable :: r_tri(:, :)
    real(wp), allocatable :: b_norms(:), w_raw_norms(:), unit_norms(:)
    integer(i32), allocatable :: sc_offsets(:), act_cols(:), blk_start(:), blk_size(:)
    integer(i32) :: nat, n_tot_d, n_sc, abs_typ, nch_f, p_act, col, c_idx, alloc_stat
    integer(i32) :: max_basis, max_blk_steps, max_cycles, cyc, n_blk, k_cols, r_cur, r_next
    integer(i32) :: s_cur, n_rows_h, lwork, info, total_iters
    real(wp) :: nrm_c, max_rel_res, res_c, rel_thresh
    complex(wp) :: neg_one, work_query(1)
    type(cg_table_t) :: cg_tbl
    type(dirac_ws_t) :: ws

    ierr = MSSPEC_OK
    nat = clu%n_atoms
    if (nat <= 0_i32 .or. dtmat%n_types <= 0_i32 .or. tol <= 0.0_wp .or. &
        clu%absorber_idx < 1_i32 .or. clu%absorber_idx > nat) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    abs_typ = clu%atom_type(clu%absorber_idx)
    nch_f = n_dirac_channels(min(lf_max, dtmat%lmax_type(abs_typ)))
    allocate(d_offsets(nat + 1_i32), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    call build_dirac_offsets(clu, dtmat, d_offsets, n_tot_d)

    call build_scalar_g(clu, dtmat, k_eff, legacy_compat, g_sc, sc_offsets, ierr)
    if (ierr /= MSSPEC_OK) return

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

    rel_thresh = 1.0e-14_wp
    neg_one = (-1.0_wp, 0.0_wp)
    ! Honor caller restart_m up to bounded basis budget (no silent <= 12 clamp)
    max_blk_steps = max(2_i32, restart_m)
    max_basis = min(n_tot_d, max(2_i32 * p_act, min(max_blk_steps * p_act, 640_i32)))
    max_blk_steps = max(1_i32, max_basis / p_act)
    max_cycles = max(1_i32, (max(max_iter, max_blk_steps) + max_blk_steps - 1_i32) / max_blk_steps)

    n_sc = size(g_sc, 1)
    call build_cg_table(dtmat%lmax_global, cg_tbl)
    allocate(b_act(n_tot_d, p_act), x_blk(n_tot_d, p_act), ax_blk(n_tot_d, p_act), &
             w_blk(n_tot_d, p_act), q_tmp(n_tot_d, p_act), r_tri(p_act, p_act), &
             b_norms(p_act), w_raw_norms(p_act), unit_norms(p_act), &
             v_basis(n_tot_d, max_basis + p_act), &
             h_mat(max_basis + p_act, max_basis), h_blk(p_act, p_act), &
             b0_mat(p_act, p_act), h_work(max_basis + p_act, max_basis), &
             g_work(max_basis + p_act, p_act), y_sol(max_basis, p_act), &
             blk_start(max_blk_steps + 2_i32), blk_size(max_blk_steps + 2_i32), &
             ws%x_sc(n_sc, 2_i32 * p_act), ws%y_sc(n_sc, 2_i32 * p_act), stat=alloc_stat)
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

    ! Column-equilibrate active RHS columns so deflation thresholds are scale-invariant
    do c_idx = 1_i32, p_act
      b_norms(c_idx) = sqrt(real(dot_product(rhs(:, act_cols(c_idx)), &
                                             rhs(:, act_cols(c_idx))), wp))
      b_act(:, c_idx) = rhs(:, act_cols(c_idx)) / b_norms(c_idx)
    end do
    unit_norms = 1.0_wp
    ! Initial guess X_0 = B_act (exact single-scattering solution)
    x_blk = b_act
    y_sol = C_ZERO
    h_work = C_ZERO
    g_work = C_ZERO

    ! Query optimal zgels workspace once
    call zgels("N", max_basis + p_act, max_basis, p_act, h_work, max_basis + p_act, &
               g_work, max_basis + p_act, work_query, -1_i32, info)
    lwork = max(1_i32, int(real(work_query(1), wp), i32) + p_act)
    allocate(work(lwork), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if

    total_iters = 0_i32
    max_rel_res = 1.0_wp
    do cyc = 1_i32, max_cycles
      call apply_td_gd_batch(clu, dtmat, g_sc, sc_offsets, d_offsets, x_blk, ax_blk, cg_tbl, ws)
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
      h_mat = C_ZERO
      y_sol = C_ZERO
      blk_start(1) = 1_i32
      blk_size(1) = r_cur
      k_cols = r_cur
      n_blk = 0_i32

      do while (n_blk < max_blk_steps .and. k_cols <= max_basis .and. total_iters < max_iter)
        n_blk = n_blk + 1_i32
        total_iters = total_iters + 1_i32
        s_cur = blk_start(n_blk)
        r_cur = blk_size(n_blk)

        ! Single batched operator application for the current Krylov block
        call apply_td_gd_batch(clu, dtmat, g_sc, sc_offsets, d_offsets, &
                               v_basis(:, s_cur:s_cur + r_cur - 1_i32), ax_blk(:, 1:r_cur), &
                               cg_tbl, ws)
        w_blk(:, 1:r_cur) = v_basis(:, s_cur:s_cur + r_cur - 1_i32) - ax_blk(:, 1:r_cur)
        do c_idx = 1_i32, r_cur
          w_raw_norms(c_idx) = sqrt(real(dot_product(w_blk(:, c_idx), w_blk(:, c_idx)), wp))
        end do

        ! Two-pass Kahan-Parlett block MGS via BLAS-3 zgemm against all previous basis columns
        call zgemm("C", "N", k_cols, r_cur, n_tot_d, C_ONE, v_basis, n_tot_d, &
                   w_blk, n_tot_d, C_ZERO, h_mat(1, s_cur), max_basis + p_act)
        call zgemm("N", "N", n_tot_d, r_cur, k_cols, neg_one, v_basis, n_tot_d, &
                   h_mat(1, s_cur), max_basis + p_act, C_ONE, w_blk, n_tot_d)

        call zgemm("C", "N", k_cols, r_cur, n_tot_d, C_ONE, v_basis, n_tot_d, &
                   w_blk, n_tot_d, C_ZERO, h_work(1, s_cur), max_basis + p_act)
        call zgemm("N", "N", n_tot_d, r_cur, k_cols, neg_one, v_basis, n_tot_d, &
                   h_work(1, s_cur), max_basis + p_act, C_ONE, w_blk, n_tot_d)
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

        ! Solve small least-squares problem periodically (and on exit) to cut zgels overhead
        if (r_next == 0_i32 .or. n_blk >= max_blk_steps .or. k_cols + r_next > max_basis .or. &
            mod(n_blk, 2_i32) == 0_i32 .or. total_iters >= max_iter) then
          h_work(1:n_rows_h, 1:k_cols) = h_mat(1:n_rows_h, 1:k_cols)
          g_work(1:n_rows_h, 1:p_act) = C_ZERO
          g_work(1:blk_size(1), 1:p_act) = b0_mat(1:blk_size(1), 1:p_act)
          call zgels("N", n_rows_h, k_cols, p_act, h_work, max_basis + p_act, &
                     g_work, max_basis + p_act, work, lwork, info)
          if (info /= 0_i32) then
            ierr = MSSPEC_ERR_NUMERIC
            return
          end if
          y_sol(1:k_cols, 1:p_act) = g_work(1:k_cols, 1:p_act)

          max_rel_res = 0.0_wp
          if (n_rows_h > k_cols) then
            do c_idx = 1_i32, p_act
              res_c = sqrt(real(dot_product(g_work(k_cols + 1_i32:n_rows_h, c_idx), &
                                            g_work(k_cols + 1_i32:n_rows_h, c_idx)), wp))
              if (res_c > max_rel_res) max_rel_res = res_c
            end do
          end if
          if (max_rel_res <= tol) exit
        end if

        if (r_next == 0_i32 .or. n_blk >= max_blk_steps .or. k_cols + r_next > max_basis .or. &
            total_iters >= max_iter) exit
        k_cols = k_cols + r_next
      end do

      ! Update X_blk = X_blk + V(:, 1:k_cols) * Y_sol(1:k_cols, 1:p_act)
      if (k_cols > 0_i32) then
        call zgemm("N", "N", n_tot_d, p_act, k_cols, C_ONE, v_basis, n_tot_d, &
                   y_sol, max_basis, C_ONE, x_blk, n_tot_d)
      end if

      if (max_rel_res <= tol .or. total_iters >= max_iter) exit
    end do

    ! Final true residual check so non-convergence is never silently masked
    call apply_td_gd_batch(clu, dtmat, g_sc, sc_offsets, d_offsets, x_blk, ax_blk, cg_tbl, ws)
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
    !   0 = MI (dense LU), 2 = SE, 3 = RE (modes 0..5), 5 = restarted GMRES(m).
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
                                 tau_dirac, d_offsets, ierr, req%lf1, req%istep_lf)
    case default
      ierr = MSSPEC_ERR_INVALID_ARG
    end select
  end subroutine solve_tau_dirac

end module spec_propagator_dirac