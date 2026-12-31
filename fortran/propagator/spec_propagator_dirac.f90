module spec_propagator_dirac
  ! Relativistic (kappa, mu) propagator and matrix-inversion scattering path operator.
  ! Reuses the verified scalar propagator G_LL' and applies the exact sparse orthogonal
  ! Clebsch-Gordan transformation G_dirac = C * (I_2 x G_scalar) * C^T.
  use spec_kinds, only: wp, i32
  use spec_constants, only: C_ZERO, C_ONE
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC, MSSPEC_ERR_NUMERIC
  use spec_types, only: cluster_t, tmatrix_t
  use spec_spin_angular, only: n_dirac_channels, n_dirac_kappa, index_to_kappa, &
                               kappa_to_l, kappa_to_two_j, dirac_channel_index, &
                               cg_spin_angular
  use spec_propagator, only: build_tg_matrix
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
  end interface

  type, public :: dirac_tmatrix_t
    integer(i32) :: n_types = 0_i32
    integer(i32) :: lmax_global = 0_i32
    complex(wp) :: k_wave = (0.0_wp, 0.0_wp)
    integer(i32), allocatable :: lmax_type(:)       ! (n_types)
    complex(wp), allocatable :: tl_kappa(:, :)      ! (2*lmax_global+1, n_types)
    integer(i32) :: ipotc = 1_i32
  end type dirac_tmatrix_t

  public :: build_dirac_offsets
  public :: solve_tau_dirac_mi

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

  subroutine solve_tau_dirac_mi(clu, dtmat, k_eff, lf_max, legacy_compat, &
                                tau_dirac, d_offsets, ierr)
    ! Solves (I - T_dirac * G_dirac) * tau = T_dirac via LAPACK zgetrf/zgetrs for all
    ! emitter columns (1..nch_f) on absorber clu%absorber_idx.
    ! Output tau_dirac(row_tot, col_f) stores tau_{(j,Lambda_j),(abs,Lambda_f)}^{j,abs}.
    type(cluster_t), intent(in) :: clu
    type(dirac_tmatrix_t), intent(in) :: dtmat
    complex(wp), intent(in) :: k_eff
    integer(i32), intent(in) :: lf_max, legacy_compat
    complex(wp), allocatable, intent(out) :: tau_dirac(:, :)
    integer(i32), allocatable, intent(out) :: d_offsets(:)
    integer(i32), intent(out) :: ierr

    type(tmatrix_t) :: unit_tmat
    complex(wp), allocatable :: g_sc(:, :), mat_d(:, :)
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

    ! Build pure free-electron scalar propagator G_sc via unit T-matrix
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

    ! Assemble (I - T_dirac * G_dirac) using exact sparse CG transform (at most 2 terms per index)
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
      end do
    end do

    ! Right-hand side: absorber T_dirac diagonal for columns 1..nch_f
    tau_dirac = C_ZERO
    ok_d = d_offsets(abs_idx) - 1_i32
    do ik = 1_i32, n_dirac_kappa(min(lf_max, dtmat%lmax_type(abs_typ)))
      kap_k = index_to_kappa(ik)
      tj_k = kappa_to_two_j(kap_k)
      tl_val = dtmat%tl_kappa(ik, abs_typ)
      do mu_k = -tj_k, tj_k, 2_i32
        ch_k = dirac_channel_index(kap_k, mu_k)
        if (ch_k <= nch_f) tau_dirac(ok_d + ch_k, ch_k) = tl_val
      end do
    end do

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

end module spec_propagator_dirac
