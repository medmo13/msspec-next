module spec_propagator_dirac
  ! Relativistic (kappa, mu) propagator and multiple-scattering solvers:
  !   algorithm = 0 : dense matrix inversion (MI) via LAPACK zgetrf/zgetrs
  !   algorithm = 2 : matrix-free-in-Dirac series expansion (SE) via 4x-smaller G_sc
  !   algorithm = 3 : renormalized expansion (RE, modes i_ren = 0..5) via G_sc
  !   algorithm = 5 : restarted GMRES(m) with Kahan-Parlett MGS via G_sc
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

  subroutine fill_emitter_rhs(clu, dtmat, lf_max, d_offsets, rhs_out)
    type(cluster_t), intent(in) :: clu
    type(dirac_tmatrix_t), intent(in) :: dtmat
    integer(i32), intent(in) :: lf_max, d_offsets(:)
    complex(wp), intent(out) :: rhs_out(:, :)

    integer(i32) :: abs_idx, abs_typ, nch_f, nch_abs, ok_d, ik, kap_k, tj_k, mu_k, ch_k
    complex(wp) :: tl_val

    abs_idx = clu%absorber_idx
    abs_typ = clu%atom_type(abs_idx)
    nch_f = size(rhs_out, 2)
    rhs_out = C_ZERO
    ok_d = d_offsets(abs_idx) - 1_i32
    if (dtmat%is_magnetic) then
      nch_abs = n_dirac_channels(dtmat%lmax_type(abs_typ))
      rhs_out(ok_d + 1_i32:ok_d + nch_abs, 1:nch_f) = &
          dtmat%t_mat_mag(1:nch_abs, 1:nch_f, abs_typ)
    else
      do ik = 1_i32, n_dirac_kappa(min(lf_max, dtmat%lmax_type(abs_typ)))
        kap_k = index_to_kappa(ik)
        tj_k = kappa_to_two_j(kap_k)
        tl_val = dtmat%tl_kappa(ik, abs_typ)
        do mu_k = -tj_k, tj_k, 2_i32
          ch_k = dirac_channel_index(kap_k, mu_k)
          if (ch_k <= nch_f) rhs_out(ok_d + ch_k, ch_k) = tl_val
        end do
      end do
    end if
  end subroutine fill_emitter_rhs

  subroutine apply_td_gd_batch(clu, dtmat, g_sc, sc_offsets, d_offsets, x_in, y_out)
    ! Applies Y_out = T_dirac * G_dirac * X_in using sparse CG transforms and a single
    ! BLAS zgemm on the 4x-smaller scalar propagator G_sc.
    type(cluster_t), intent(in) :: clu
    type(dirac_tmatrix_t), intent(in) :: dtmat
    complex(wp), intent(in) :: g_sc(:, :), x_in(:, :)
    integer(i32), intent(in) :: sc_offsets(:), d_offsets(:)
    complex(wp), intent(out) :: y_out(:, :)

    integer(i32) :: nat, n_sc, ncols, j_at, j_typ, lj_max, oj_sc, oj_d, nch_j
    integer(i32) :: ik, kap, l_val, tj, mu, ch_loc, ch_d, two_ms, m_val, lm_sc, col_sc, c_idx
    real(wp) :: cg_v
    complex(wp) :: tl_val
    complex(wp), allocatable :: x_sc(:, :), y_sc(:, :), y_tmp(:, :), y_blk(:, :)

    nat = clu%n_atoms
    n_sc = size(g_sc, 1)
    ncols = size(x_in, 2)
    allocate(x_sc(n_sc, 2_i32 * ncols), y_sc(n_sc, 2_i32 * ncols))
    x_sc = C_ZERO

    ! 1) Transform Dirac (kappa, mu) -> spin-product (l, m, sigma)
    do j_at = 1_i32, nat
      j_typ = clu%atom_type(j_at)
      lj_max = dtmat%lmax_type(j_typ)
      oj_sc = sc_offsets(j_at) - 1_i32
      oj_d = d_offsets(j_at) - 1_i32
      do ik = 1_i32, n_dirac_kappa(lj_max)
        kap = index_to_kappa(ik)
        l_val = kappa_to_l(kap)
        tj = kappa_to_two_j(kap)
        do mu = -tj, tj, 2_i32
          ch_d = oj_d + dirac_channel_index(kap, mu)
          do two_ms = 1_i32, -1_i32, -2_i32
            m_val = (mu - two_ms) / 2_i32
            if (abs(m_val) > l_val) cycle
            cg_v = cg_spin_angular(kap, mu, two_ms)
            lm_sc = oj_sc + l_val * (l_val + 1_i32) + m_val + 1_i32
            col_sc = merge(0_i32, ncols, two_ms == 1_i32)
            do c_idx = 1_i32, ncols
              x_sc(lm_sc, col_sc + c_idx) = x_sc(lm_sc, col_sc + c_idx) + cg_v * x_in(ch_d, c_idx)
            end do
          end do
        end do
      end do
    end do

    ! 2) Multiply by scalar propagator G_sc (both spins in one zgemm)
    call zgemm("N", "N", n_sc, 2_i32 * ncols, n_sc, C_ONE, g_sc, n_sc, &
               x_sc, n_sc, C_ZERO, y_sc, n_sc)

    ! 3) Transform back (l, m, sigma) -> (kappa, mu) and apply T_dirac
    y_out = C_ZERO
    do j_at = 1_i32, nat
      j_typ = clu%atom_type(j_at)
      lj_max = dtmat%lmax_type(j_typ)
      nch_j = n_dirac_channels(lj_max)
      oj_sc = sc_offsets(j_at) - 1_i32
      oj_d = d_offsets(j_at) - 1_i32
      if (dtmat%is_magnetic) then
        allocate(y_tmp(nch_j, ncols), y_blk(nch_j, ncols))
        y_tmp = C_ZERO
        do ik = 1_i32, n_dirac_kappa(lj_max)
          kap = index_to_kappa(ik)
          l_val = kappa_to_l(kap)
          tj = kappa_to_two_j(kap)
          do mu = -tj, tj, 2_i32
            ch_loc = dirac_channel_index(kap, mu)
            do two_ms = 1_i32, -1_i32, -2_i32
              m_val = (mu - two_ms) / 2_i32
              if (abs(m_val) > l_val) cycle
              cg_v = cg_spin_angular(kap, mu, two_ms)
              lm_sc = oj_sc + l_val * (l_val + 1_i32) + m_val + 1_i32
              col_sc = merge(0_i32, ncols, two_ms == 1_i32)
              do c_idx = 1_i32, ncols
                y_tmp(ch_loc, c_idx) = y_tmp(ch_loc, c_idx) + cg_v * y_sc(lm_sc, col_sc + c_idx)
              end do
            end do
          end do
        end do
        call zgemm("N", "N", nch_j, ncols, nch_j, C_ONE, &
                   dtmat%t_mat_mag(1, 1, j_typ), size(dtmat%t_mat_mag, 1), &
                   y_tmp, nch_j, C_ZERO, y_blk, nch_j)
        y_out(oj_d + 1_i32:oj_d + nch_j, 1:ncols) = y_blk
        deallocate(y_tmp, y_blk)
      else
        do ik = 1_i32, n_dirac_kappa(lj_max)
          kap = index_to_kappa(ik)
          l_val = kappa_to_l(kap)
          tj = kappa_to_two_j(kap)
          tl_val = dtmat%tl_kappa(ik, j_typ)
          do mu = -tj, tj, 2_i32
            ch_d = oj_d + dirac_channel_index(kap, mu)
            do two_ms = 1_i32, -1_i32, -2_i32
              m_val = (mu - two_ms) / 2_i32
              if (abs(m_val) > l_val) cycle
              cg_v = cg_spin_angular(kap, mu, two_ms)
              lm_sc = oj_sc + l_val * (l_val + 1_i32) + m_val + 1_i32
              col_sc = merge(0_i32, ncols, two_ms == 1_i32)
              do c_idx = 1_i32, ncols
                y_out(ch_d, c_idx) = y_out(ch_d, c_idx) + &
                                     (tl_val * cg_v) * y_sc(lm_sc, col_sc + c_idx)
              end do
            end do
          end do
        end do
      end if
    end do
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
                                   tau_dirac, d_offsets, ierr)
    ! Matrix-free-in-Dirac Series / Renormalized Expansion (SE/RE) using 4x-smaller G_sc.
    type(cluster_t), intent(in) :: clu
    type(dirac_tmatrix_t), intent(in) :: dtmat
    complex(wp), intent(in) :: k_eff
    integer(i32), intent(in) :: lf_max, n_scat, legacy_compat
    complex(wp), intent(in) :: c_ren(0:n_scat)
    complex(wp), allocatable, intent(out) :: tau_dirac(:, :)
    integer(i32), allocatable, intent(out) :: d_offsets(:)
    integer(i32), intent(out) :: ierr

    complex(wp), allocatable :: g_sc(:, :), x_cur(:, :), x_nxt(:, :)
    integer(i32), allocatable :: sc_offsets(:)
    integer(i32) :: nat, n_tot_d, abs_typ, nch_f, s, alloc_stat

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

    allocate(x_cur(n_tot_d, nch_f), x_nxt(n_tot_d, nch_f), &
             tau_dirac(n_tot_d, nch_f), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if

    call fill_emitter_rhs(clu, dtmat, lf_max, d_offsets, x_cur)
    tau_dirac = c_ren(0) * x_cur
    do s = 1_i32, n_scat
      call apply_td_gd_batch(clu, dtmat, g_sc, sc_offsets, d_offsets, x_cur, x_nxt)
      tau_dirac = tau_dirac + c_ren(s) * x_nxt
      x_cur = x_nxt
    end do
  end subroutine solve_tau_dirac_se_re

  subroutine solve_tau_dirac_gmres(clu, dtmat, k_eff, lf_max, restart_m, max_iter, tol, &
                                   legacy_compat, tau_dirac, d_offsets, ierr)
    ! Restarted GMRES(m) solver for (I - T_dirac * G_dirac) * tau = T_dirac using the
    ! 4x-smaller scalar propagator G_sc and two-pass Kahan-Parlett MGS orthogonalization.
    type(cluster_t), intent(in) :: clu
    type(dirac_tmatrix_t), intent(in) :: dtmat
    complex(wp), intent(in) :: k_eff
    integer(i32), intent(in) :: lf_max, restart_m, max_iter, legacy_compat
    real(wp), intent(in) :: tol
    complex(wp), allocatable, intent(out) :: tau_dirac(:, :)
    integer(i32), allocatable, intent(out) :: d_offsets(:)
    integer(i32), intent(out) :: ierr

    complex(wp), allocatable :: g_sc(:, :), rhs(:, :), v_basis(:, :), h_mat(:, :)
    complex(wp), allocatable :: x_col(:, :), ax_col(:, :), w_col(:, :), g_vec(:), y_vec(:), cs(:)
    real(wp), allocatable :: sn(:)
    integer(i32), allocatable :: sc_offsets(:)
    integer(i32) :: nat, n_tot_d, abs_typ, nch_f, m_eff, max_cycles, alloc_stat
    integer(i32) :: col, cyc, j, i, k_end, total_iters
    real(wp) :: b_norm, beta, h_norm, rho, target_tol, res_norm
    complex(wp) :: tmp, dh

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

    m_eff = max(2_i32, min(restart_m, n_tot_d))
    max_cycles = max(1_i32, (max(max_iter, m_eff) + m_eff - 1_i32) / m_eff)

    allocate(rhs(n_tot_d, nch_f), tau_dirac(n_tot_d, nch_f), &
             v_basis(n_tot_d, m_eff + 1_i32), h_mat(m_eff + 1_i32, m_eff), &
             x_col(n_tot_d, 1), ax_col(n_tot_d, 1), w_col(n_tot_d, 1), &
             g_vec(m_eff + 1_i32), y_vec(m_eff), cs(m_eff), sn(m_eff), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if

    call fill_emitter_rhs(clu, dtmat, lf_max, d_offsets, rhs)
    tau_dirac = C_ZERO

    do col = 1_i32, nch_f
      b_norm = sqrt(real(dot_product(rhs(:, col), rhs(:, col)), wp))
      if (b_norm <= 1.0e-30_wp) cycle
      target_tol = tol * b_norm
      x_col(:, 1) = rhs(:, col)
      total_iters = 0_i32
      res_norm = b_norm

      do cyc = 1_i32, max_cycles
        call apply_td_gd_batch(clu, dtmat, g_sc, sc_offsets, d_offsets, x_col, ax_col)
        w_col(:, 1) = rhs(:, col) - (x_col(:, 1) - ax_col(:, 1))
        beta = sqrt(real(dot_product(w_col(:, 1), w_col(:, 1)), wp))
        res_norm = beta
        if (beta <= target_tol) exit

        v_basis(:, 1) = w_col(:, 1) / beta
        g_vec = C_ZERO
        g_vec(1) = cmplx(beta, 0.0_wp, kind=wp)
        h_mat = C_ZERO
        k_end = 0_i32

        do j = 1_i32, m_eff
          total_iters = total_iters + 1_i32
          call apply_td_gd_batch(clu, dtmat, g_sc, sc_offsets, d_offsets, &
                                 v_basis(:, j:j), ax_col)
          w_col(:, 1) = v_basis(:, j) - ax_col(:, 1)

          ! Two-pass Kahan-Parlett modified Gram-Schmidt
          do i = 1_i32, j
            h_mat(i, j) = dot_product(v_basis(:, i), w_col(:, 1))
            w_col(:, 1) = w_col(:, 1) - h_mat(i, j) * v_basis(:, i)
          end do
          do i = 1_i32, j
            dh = dot_product(v_basis(:, i), w_col(:, 1))
            w_col(:, 1) = w_col(:, 1) - dh * v_basis(:, i)
            h_mat(i, j) = h_mat(i, j) + dh
          end do

          h_norm = sqrt(real(dot_product(w_col(:, 1), w_col(:, 1)), wp))
          h_mat(j + 1_i32, j) = cmplx(h_norm, 0.0_wp, kind=wp)
          if (h_norm > 1.0e-15_wp * b_norm) then
            v_basis(:, j + 1_i32) = w_col(:, 1) / h_norm
          else
            v_basis(:, j + 1_i32) = C_ZERO
          end if

          ! Apply previous Givens rotations
          do i = 1_i32, j - 1_i32
            tmp = conjg(cs(i)) * h_mat(i, j) + sn(i) * h_mat(i + 1_i32, j)
            h_mat(i + 1_i32, j) = -sn(i) * h_mat(i, j) + cs(i) * h_mat(i + 1_i32, j)
            h_mat(i, j) = tmp
          end do

          ! Construct new complex Givens rotation to eliminate h(j+1, j)
          rho = sqrt(real(h_mat(j, j) * conjg(h_mat(j, j)), wp) + h_norm * h_norm)
          if (rho > 0.0_wp) then
            cs(j) = h_mat(j, j) / rho
            sn(j) = h_norm / rho
          else
            cs(j) = C_ONE
            sn(j) = 0.0_wp
          end if
          h_mat(j, j) = cmplx(rho, 0.0_wp, kind=wp)
          h_mat(j + 1_i32, j) = C_ZERO
          tmp = conjg(cs(j)) * g_vec(j)
          g_vec(j + 1_i32) = -sn(j) * g_vec(j)
          g_vec(j) = tmp
          k_end = j

          if (abs(g_vec(j + 1_i32)) <= target_tol .or. h_norm <= 1.0e-15_wp * b_norm) exit
        end do

        ! Back-substitute upper triangular H(1:k_end, 1:k_end) * y = g(1:k_end)
        y_vec = C_ZERO
        do i = k_end, 1_i32, -1_i32
          tmp = g_vec(i)
          do j = i + 1_i32, k_end
            tmp = tmp - h_mat(i, j) * y_vec(j)
          end do
          if (abs(h_mat(i, i)) > 0.0_wp) then
            y_vec(i) = tmp / h_mat(i, i)
          else
            y_vec(i) = C_ZERO
          end if
        end do
        do i = 1_i32, k_end
          x_col(:, 1) = x_col(:, 1) + y_vec(i) * v_basis(:, i)
        end do

        res_norm = abs(g_vec(k_end + 1_i32))
        if (res_norm <= target_tol .or. total_iters >= max_iter) exit
      end do

      tau_dirac(:, col) = x_col(:, 1)
      if (total_iters >= max_iter .and. res_norm > target_tol) then
        ierr = MSSPEC_ERR_NOT_CONVERGED
      end if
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
                                 req%legacy_compat, tau_dirac, d_offsets, ierr)
    case (3_i32)
      call compute_renorm_coeffs(req%i_ren, req%n_ren, req%n_scat, req%ren_omega, c_ren, ierr)
      if (ierr /= MSSPEC_OK) return
      call solve_tau_dirac_se_re(clu, dtmat, k_eff, req%lf2, req%n_scat, c_ren, &
                                 req%legacy_compat, tau_dirac, d_offsets, ierr)
    case (5_i32)
      max_it = max(200_i32, 6_i32 * max(req%gmres_restart, 2_i32))
      call solve_tau_dirac_gmres(clu, dtmat, k_eff, req%lf2, max(req%gmres_restart, 2_i32), &
                                 max_it, req%gmres_tol, req%legacy_compat, &
                                 tau_dirac, d_offsets, ierr)
    case default
      ierr = MSSPEC_ERR_INVALID_ARG
    end select
  end subroutine solve_tau_dirac

end module spec_propagator_dirac