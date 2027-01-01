module spec_propagator
  use spec_kinds, only: wp, i32
  use spec_constants, only: FOUR_PI, TWO_PI, C_I, C_ZERO, C_ONE, LEGACY_PI
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC
  use spec_math, only: ylm_all, sph_hankel1, gauss_legendre, normalized_plm_row
  use spec_types, only: cluster_t, tmatrix_t
  implicit none
  private

  public :: build_tg_matrix
  public :: build_atom_offsets

contains

  pure subroutine build_atom_offsets(clu, tmat, offsets, total_dim)
    type(cluster_t), intent(in) :: clu
    type(tmatrix_t), intent(in) :: tmat
    integer(i32), intent(out) :: offsets(clu%n_atoms + 1_i32)
    integer(i32), intent(out) :: total_dim

    integer(i32) :: j, ityp, lmax_j

    offsets(1) = 1_i32
    do j = 1_i32, clu%n_atoms
      ityp = clu%atom_type(j)
      lmax_j = tmat%lmax_type(ityp)
      offsets(j + 1_i32) = offsets(j) + (lmax_j + 1_i32) * (lmax_j + 1_i32)
    end do
    total_dim = offsets(clu%n_atoms + 1_i32) - 1_i32
  end subroutine build_atom_offsets

  pure function m_sign(m) result(s)
    integer(i32), intent(in) :: m
    real(wp) :: s
    if (m < 0_i32 .and. mod(abs(m), 2_i32) /= 0_i32) then
      s = -1.0_wp
    else
      s = 1.0_wp
    end if
  end function m_sign

  subroutine build_tg_matrix(clu, tmat, k_eff, legacy_compat, tg_mat, offsets, ierr)
    ! Builds the multiple-scattering operator M = T * G of exact size (N_tot, N_tot),
    ! where M_{(k,Lk),(j,Lj)} = t_{lk}^{(k)} * G_{Lk,Lj}^{kj}, for k /= j (0 for k == j).
    !
    ! Uses exact Gauss-Legendre factorization of the Gaunt sum:
    !   sum_L F_{L,M} G(lj,mj; lk,mk; L,M)
    !     = 2*pi * sgn(mj)*sgn(mk)*sgn(M) * sum_q w_q Pbar_{lj}^{|mj|}(x_q) Pbar_{lk}^{|mk|}(x_q)
    !       * [sum_{L same parity as lj+lk} F_{L,M} Pbar_L^{|M|}(x_q)]
    ! Because deg <= 4*lmax, ng = 2*lmax + 1 integrates EVERY term to machine precision (~1e-14)
    ! while cutting assembly complexity from O(lmax^5) to O(lmax^4) and computing Y_L^M & h_L^(1)
    ! strictly ONCE per atom pair (k, j).
    type(cluster_t), intent(in) :: clu
    type(tmatrix_t), intent(in) :: tmat
    complex(wp), intent(in) :: k_eff
    integer(i32), intent(in) :: legacy_compat
    complex(wp), allocatable, intent(out) :: tg_mat(:, :)
    integer(i32), allocatable, intent(out) :: offsets(:)
    integer(i32), intent(out) :: ierr

    integer(i32) :: nat, n_tot, lmax_g, l2_max, ng, alloc_stat, dummy_err
    logical :: had_err
    integer(i32) :: q, k_at, j_at, k_typ, j_typ, lk_max, lj_max
    integer(i32) :: lk, mk, lj, mj, l_val, m_val, am, amk, amj
    integer(i32) :: ik, ij, row_k, col_j, row_j_neg, col_k_neg, idx_lm, il_pair, parity
    real(wp) :: rkj_vec(3), rkj, theta, phi, att_kj, k_re, k_im, pi4_use, two_pi_use
    real(wp) :: x, sx, sgn_mk, sgn_mj, sgn_m, swap_sgn
    real(wp), allocatable :: nodes(:), weights(:), plm_tmp(:, :), wplm(:, :, :), plm_q(:, :, :)
    complex(wp) :: g_val, tl_k, tl_j, i_pow(0:4)
    complex(wp), allocatable :: ylm(:), h1(:), ih1(:)
    complex(wp), allocatable :: s_par(:, :, :)  ! (ng, -l2_max:l2_max, 0:1)

    nat = clu%n_atoms
    if (nat <= 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    allocate(offsets(nat + 1_i32), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    call build_atom_offsets(clu, tmat, offsets, n_tot)

    lmax_g = tmat%lmax_global
    l2_max = 2_i32 * lmax_g
    ng = 2_i32 * lmax_g + 1_i32
    if (legacy_compat /= 0_i32) then
      pi4_use = 4.0_wp * LEGACY_PI
      two_pi_use = 2.0_wp * LEGACY_PI
    else
      pi4_use = FOUR_PI
      two_pi_use = TWO_PI
    end if

    allocate(tg_mat(n_tot, n_tot), ylm((l2_max + 1_i32) * (l2_max + 1_i32)), &
             h1(0:l2_max), ih1(0:l2_max), nodes(ng), weights(ng), &
             plm_tmp(0:l2_max, 0:l2_max), plm_q(ng, 0:l2_max, 0:l2_max), &
             wplm(ng, 0:lmax_g, 0:lmax_g), s_par(ng, -l2_max:l2_max, 0:1), &
             stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    tg_mat = C_ZERO

    ! Precompute exact Gauss-Legendre nodes, weights, and Pbar_l^m(x_q) ONCE
    call gauss_legendre(ng, nodes, weights)
    do q = 1_i32, ng
      x = nodes(q)
      sx = sqrt(max(0.0_wp, 1.0_wp - x * x))
      call normalized_plm_row(l2_max, x, sx, plm_tmp, dummy_err)
      plm_q(q, 0:l2_max, 0:l2_max) = plm_tmp(0:l2_max, 0:l2_max)
      do lj = 0_i32, lmax_g
        do mj = 0_i32, lj
          wplm(q, lj, mj) = (two_pi_use * weights(q)) * plm_tmp(lj, mj)
        end do
      end do
    end do

    i_pow(0) = C_ONE
    i_pow(1) = C_I
    i_pow(2) = -C_ONE
    i_pow(3) = -C_I
    i_pow(4) = C_ONE

    k_re = real(k_eff, kind=wp)
    k_im = aimag(k_eff)

    ! Outer loop over unordered pairs (j_at < k_at) using inversion/time-reversal symmetry:
    !   G^{jk}_{lj,-mj; lk,-mk} = (-1)^{lj+lk+mj+mk} * G^{kj}_{lk,mk; lj,mj}
    ! Halves Y_L^M, h_L^(1), parity-split kernel, and Gauss-Legendre contraction work.
    had_err = .false.
    !$omp parallel do schedule(dynamic) default(shared) &
    !$omp private(j_at, k_at, j_typ, k_typ, lj_max, lk_max, rkj_vec, rkj, theta, phi, &
    !$omp         il_pair, ylm, h1, ih1, att_kj, l_val, s_par, parity, m_val, am, idx_lm, q, &
    !$omp         lj, mj, ij, col_j, row_j_neg, amj, sgn_mj, tl_j, &
    !$omp         lk, mk, ik, row_k, col_k_neg, amk, sgn_mk, tl_k, sgn_m, swap_sgn, g_val, ierr) &
    !$omp reduction(.or.: had_err) if(nat >= 8)
    do j_at = 1_i32, nat - 1_i32
      j_typ = clu%atom_type(j_at)
      lj_max = tmat%lmax_type(j_typ)
      do k_at = j_at + 1_i32, nat
        k_typ = clu%atom_type(k_at)
        lk_max = tmat%lmax_type(k_typ)

        rkj_vec = clu%coords(:, k_at) - clu%coords(:, j_at)
        rkj = sqrt(rkj_vec(1) * rkj_vec(1) + rkj_vec(2) * rkj_vec(2) + rkj_vec(3) * rkj_vec(3))
        if (rkj <= 1.0e-12_wp) then
          had_err = .true.
          cycle
        end if

        theta = acos(max(-1.0_wp, min(1.0_wp, rkj_vec(3) / rkj)))
        phi = atan2(rkj_vec(2), rkj_vec(1))
        il_pair = lk_max + lj_max

        call ylm_all(il_pair, theta, phi, ylm, ierr)
        if (ierr /= MSSPEC_OK) then
          had_err = .true.
          cycle
        end if

        call sph_hankel1(il_pair, cmplx(k_re * rkj, 0.0_wp, kind=wp), h1(0:il_pair), ierr)
        if (ierr /= MSSPEC_OK) then
          had_err = .true.
          cycle
        end if

        att_kj = exp(-k_im * rkj) * pi4_use
        do l_val = 0_i32, il_pair
          ih1(l_val) = (att_kj * C_I) * i_pow(mod(l_val, 4_i32)) * h1(l_val)
        end do

        ! Build parity-split contracted kernel S_par(q, M, parity)
        s_par = C_ZERO
        do l_val = 0_i32, il_pair
          parity = mod(l_val, 2_i32)
          do m_val = -l_val, l_val
            am = abs(m_val)
            idx_lm = l_val * (l_val + 1_i32) + m_val + 1_i32
            do q = 1_i32, ng
              s_par(q, m_val, parity) = s_par(q, m_val, parity) + &
                                        ih1(l_val) * ylm(idx_lm) * plm_q(q, l_val, am)
            end do
          end do
        end do

        do lj = 0_i32, lj_max
          tl_j = tmat%tl(lj, j_typ)
          do mj = -lj, lj
            ij = lj * (lj + 1_i32) + mj + 1_i32
            col_j = offsets(j_at) + ij - 1_i32
            row_j_neg = offsets(j_at) + (lj * (lj + 1_i32) - mj)
            amj = abs(mj)
            sgn_mj = m_sign(mj)
            do lk = 0_i32, lk_max
              tl_k = tmat%tl(lk, k_typ)
              parity = mod(lj + lk, 2_i32)
              do mk = -lk, lk
                ik = lk * (lk + 1_i32) + mk + 1_i32
                row_k = offsets(k_at) + ik - 1_i32
                col_k_neg = offsets(k_at) + (lk * (lk + 1_i32) - mk)
                amk = abs(mk)
                sgn_mk = m_sign(mk)
                m_val = mj - mk
                sgn_m = sgn_mj * sgn_mk * m_sign(m_val)
                swap_sgn = merge(-1.0_wp, 1.0_wp, mod(abs(lj + lk + mj + mk), 2_i32) /= 0_i32)
                g_val = C_ZERO
                do q = 1_i32, ng
                  g_val = g_val + (wplm(q, lj, amj) * plm_q(q, lk, amk)) * &
                          s_par(q, m_val, parity)
                end do
                g_val = sgn_m * g_val
                tg_mat(row_k, col_j) = tl_k * g_val
                tg_mat(row_j_neg, col_k_neg) = tl_j * (swap_sgn * g_val)
              end do
            end do
          end do
        end do

      end do
    end do
    !$omp end parallel do

    if (had_err) then
      ierr = MSSPEC_ERR_INVALID_ARG
    else
      ierr = MSSPEC_OK
    end if
  end subroutine build_tg_matrix

end module spec_propagator
