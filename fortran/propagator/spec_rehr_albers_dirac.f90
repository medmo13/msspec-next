module spec_rehr_albers_dirac
  ! Matrix-free hybrid Dirac Rehr-Albers propagator operator.
  ! Never allocates dense (N_tot, N_tot) scalar or Dirac propagator matrices.
  !
  ! For each unordered atom pair (k < j):
  !   - IMFP skip: skip pair when exp(-Im(k_eff) * r_kj) <= 1e-10.
  !   - Near-field exact guard: when |k_eff| * r_kj < max(2.0, 0.5 * lmax_pair),
  !     apply exact parity-split free-space propagator G^{kj}_exact on-the-fly.
  !   - Far-field Rehr-Albers: apply distance-adaptive separable RA factorization
  !     G^{kj}_RA = pref * L(k, nu, mu) * R(nu, mu, j) via batched zgemm in (l, m, m_s).
  !   - Pair symmetry: apply both (k <- j) and (j <- k) from a single pair evaluation.
  use spec_kinds, only: wp, i32
  use spec_constants, only: PI, LEGACY_PI, C_I, C_ZERO, C_ONE
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC
  use spec_math, only: ylm_all, sph_hankel1, gauss_legendre, normalized_plm_row, wigner_d
  use spec_types, only: cluster_t
  use spec_spin_angular, only: n_dirac_channels
  use spec_propagator_dirac, only: dirac_tmatrix_t, cg_table_t
  use spec_rehr_albers, only: polhan
  implicit none
  private

  public :: compute_exact_pair_g_sc
  public :: apply_tg_dirac_ra_batch

  interface
    subroutine zgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
      import :: wp, i32
      character(len=1), intent(in) :: transa, transb
      integer(i32), intent(in) :: m, n, k, lda, ldb, ldc
      complex(wp), intent(in) :: alpha, beta
      complex(wp), intent(in) :: a(lda, *), b(ldb, *)
      complex(wp), intent(inout) :: c(ldc, *)
    end subroutine zgemm
  end interface

contains

  pure subroutine compute_log_fac(nmax, log_fac)
    integer(i32), intent(in) :: nmax
    real(wp), intent(out) :: log_fac(0:nmax)
    integer(i32) :: n
    log_fac(0) = 0.0_wp
    do n = 1_i32, nmax
      log_fac(n) = log_fac(n - 1_i32) + log(real(n, wp))
    end do
  end subroutine compute_log_fac

  subroutine compute_exact_pair_g_sc(r_vec, k_eff, lk_max, lj_max, legacy_compat, g_kj, ld_g, ierr)
    ! Exact scalar free-space propagator block G^{kj}_{lm_k, lm_j} matching
    ! spec_propagator::build_tg_matrix bit-for-bit on a single atom pair.
    real(wp), intent(in) :: r_vec(3)
    complex(wp), intent(in) :: k_eff
    integer(i32), intent(in) :: lk_max, lj_max, legacy_compat, ld_g
    complex(wp), intent(out) :: g_kj(ld_g, *)
    integer(i32), intent(out) :: ierr

    integer(i32) :: lmax_p, il_max, ng, nlm_il, q, l_val, m_val, am, parity, idx_lm, dummy_err
    integer(i32) :: lk, lj, mk, mj, row_k, col_j, amj, amk, nlm_k, nlm_j
    real(wp) :: rkj, theta, phi, k_re, k_im, pi4_use, two_pi_use, att_kj, sgn_mj, sgn_mk, sgn_m
    real(wp) :: x_val, sx_val
    real(wp), allocatable :: xq(:), wq(:), plm_q(:, :, :), wplm(:, :, :), plm_tmp(:, :)
    complex(wp) :: i_pow(0:3), g_val
    complex(wp), allocatable :: ylm(:), h1(:), ih1(:), s_par(:, :, :)

    nlm_k = (lk_max + 1_i32) * (lk_max + 1_i32)
    nlm_j = (lj_max + 1_i32) * (lj_max + 1_i32)
    g_kj(1:nlm_k, 1:nlm_j) = C_ZERO
    rkj = sqrt(r_vec(1) * r_vec(1) + r_vec(2) * r_vec(2) + r_vec(3) * r_vec(3))
    if (rkj <= 1.0e-12_wp) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    k_re = real(k_eff, wp)
    k_im = aimag(k_eff)
    pi4_use = 4.0_wp * merge(LEGACY_PI, PI, legacy_compat /= 0_i32)
    two_pi_use = 0.5_wp * pi4_use

    lmax_p = max(lk_max, lj_max)
    il_max = lk_max + lj_max
    ng = il_max + 1_i32
    nlm_il = (il_max + 1_i32) * (il_max + 1_i32)
    i_pow(0) = C_ONE; i_pow(1) = C_I; i_pow(2) = -C_ONE; i_pow(3) = -C_I

    allocate(xq(ng), wq(ng), plm_q(ng, 0:il_max, 0:il_max), wplm(ng, 0:lmax_p, 0:lmax_p), &
             plm_tmp(0:il_max, 0:il_max), ylm(nlm_il), h1(0:il_max), ih1(0:il_max), &
             s_par(ng, -il_max:il_max, 0:1))
    call gauss_legendre(ng, xq, wq)
    plm_q = 0.0_wp
    wplm = 0.0_wp
    do q = 1_i32, ng
      x_val = xq(q)
      sx_val = sqrt(max(0.0_wp, 1.0_wp - x_val * x_val))
      call normalized_plm_row(il_max, x_val, sx_val, plm_tmp, dummy_err)
      plm_q(q, 0:il_max, 0:il_max) = plm_tmp(0:il_max, 0:il_max)
      do lj = 0_i32, lmax_p
        do mj = 0_i32, lj
          wplm(q, lj, mj) = (two_pi_use * wq(q)) * plm_tmp(lj, mj)
        end do
      end do
    end do

    theta = acos(max(-1.0_wp, min(1.0_wp, r_vec(3) / rkj)))
    phi = atan2(r_vec(2), r_vec(1))
    call ylm_all(il_max, theta, phi, ylm, ierr)
    if (ierr /= MSSPEC_OK) return
    call sph_hankel1(il_max, cmplx(k_re * rkj, 0.0_wp, kind=wp), h1, ierr)
    if (ierr /= MSSPEC_OK) return

    att_kj = exp(-k_im * rkj) * pi4_use
    do l_val = 0_i32, il_max
      ih1(l_val) = (att_kj * C_I) * i_pow(mod(l_val, 4_i32)) * h1(l_val)
    end do

    s_par = C_ZERO
    do l_val = 0_i32, il_max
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
      do mj = -lj, lj
        col_j = lj * (lj + 1_i32) + mj + 1_i32
        amj = abs(mj)
        sgn_mj = merge(-1.0_wp, 1.0_wp, mj < 0_i32 .and. mod(amj, 2_i32) /= 0_i32)
        do lk = 0_i32, lk_max
          parity = mod(lj + lk, 2_i32)
          do mk = -lk, lk
            row_k = lk * (lk + 1_i32) + mk + 1_i32
            amk = abs(mk)
            sgn_mk = merge(-1.0_wp, 1.0_wp, mk < 0_i32 .and. mod(amk, 2_i32) /= 0_i32)
            m_val = mj - mk
            sgn_m = sgn_mj * sgn_mk * &
                    merge(-1.0_wp, 1.0_wp, m_val < 0_i32 .and. mod(abs(m_val), 2_i32) /= 0_i32)
            g_val = C_ZERO
            do q = 1_i32, ng
              g_val = g_val + (wplm(q, lj, amj) * plm_q(q, lk, amk)) * s_par(q, m_val, parity)
            end do
            g_kj(row_k, col_j) = sgn_m * g_val
          end do
        end do
      end do
    end do
    ierr = MSSPEC_OK
  end subroutine compute_exact_pair_g_sc

  subroutine build_ra_factors_pair(r_vec, k_eff, lk_max, lj_max, n_eff, ra_damping, &
                                   norm_lk, norm_lj, hlm, d_flat, e_phi, dtmp, &
                                   pref, left, left_rev, ld_l, right, right_rev, ld_r, n_lam, ierr)
    ! Computes BOTH +r (k <- j) and -r (j <- k) Rehr-Albers factors in one pass
    ! with ZERO inner-loop heap allocations, using exact inversion symmetry:
    !   d^l_{m,mu}(pi - theta) * exp(+-i m (phi + pi)) = (-1)^l d^l_{m,-mu}(theta) * exp(+-i m phi)
    real(wp), intent(in) :: r_vec(3), ra_damping
    real(wp), intent(in) :: norm_lk(0:, 0:), norm_lj(0:, 0:)
    complex(wp), intent(in) :: k_eff
    integer(i32), intent(in) :: lk_max, lj_max, n_eff, ld_l, ld_r
    complex(wp), intent(inout) :: hlm(0:, 0:), e_phi(:)
    real(wp), intent(inout) :: d_flat(:, :, :), dtmp(:, :)
    complex(wp), intent(out) :: pref
    complex(wp), intent(out) :: left(ld_l, *), left_rev(ld_l, *)
    complex(wp), intent(out) :: right(ld_r, *), right_rev(ld_r, *)
    integer(i32), intent(out) :: n_lam, ierr

    integer(i32) :: lmax_p, il, nu, mu, am, l, lk, mk, lj, mj, row, col, d_err, m2
    integer(i32) :: nlm_k, nlm_j, lmax_g_p, n_d
    real(wp) :: r_dist, theta, phi, k_re, k_im, rho_r, w_damp, sgn_l
    complex(wp) :: rho

    r_dist = sqrt(r_vec(1) * r_vec(1) + r_vec(2) * r_vec(2) + r_vec(3) * r_vec(3))
    lmax_p = max(lk_max, lj_max)
    lmax_g_p = size(e_phi) / 2_i32
    n_lam = (n_eff + 1_i32) * (n_eff + 1_i32)
    nlm_k = (lk_max + 1_i32) * (lk_max + 1_i32)
    nlm_j = (lj_max + 1_i32) * (lj_max + 1_i32)

    theta = acos(max(-1.0_wp, min(1.0_wp, r_vec(3) / r_dist)))
    phi = atan2(r_vec(2), r_vec(1))
    k_re = real(k_eff, wp)
    k_im = aimag(k_eff)
    rho_r = k_re * r_dist
    rho = cmplx(rho_r, 0.0_wp, kind=wp)
    pref = exp(-k_im * r_dist) * exp(C_I * rho) / rho
    call polhan(n_eff, lmax_p, rho, hlm(0:n_eff, 0:lmax_p))

    e_phi(lmax_g_p + 1_i32) = C_ONE
    if (lmax_p >= 1_i32) then
      e_phi(lmax_g_p + 2_i32) = exp(C_I * phi)
      e_phi(lmax_g_p) = conjg(e_phi(lmax_g_p + 2_i32))
      do l = 2_i32, lmax_p
        e_phi(lmax_g_p + 1_i32 + l) = e_phi(lmax_g_p + l) * e_phi(lmax_g_p + 2_i32)
        e_phi(lmax_g_p + 1_i32 - l) = conjg(e_phi(lmax_g_p + 1_i32 + l))
      end do
    end if

    do l = 0_i32, lmax_p
      n_d = 2_i32 * l + 1_i32
      call wigner_d(l, theta, dtmp(1:n_d, 1:n_d), d_err)
      if (d_err /= MSSPEC_OK) then
        ierr = d_err
        return
      end if
      d_flat(1:n_d, 1:n_d, l + 1_i32) = dtmp(1:n_d, 1:n_d)
    end do

    left(1:nlm_k, 1:n_lam) = C_ZERO
    right(1:n_lam, 1:nlm_j) = C_ZERO
    left_rev(1:nlm_j, 1:n_lam) = C_ZERO
    right_rev(1:n_lam, 1:nlm_k) = C_ZERO
    il = 0_i32
    do nu = 0_i32, n_eff
      do mu = -(n_eff - nu), (n_eff - nu)
        am = abs(mu)
        il = il + 1_i32
        w_damp = 1.0_wp
        if (ra_damping > 0.0_wp) w_damp = exp(-ra_damping * real(am + nu, wp))
        do lk = am + nu, lk_max
          sgn_l = merge(-1.0_wp, 1.0_wp, mod(lk, 2_i32) /= 0_i32)
          m2 = lk + 1_i32 + mu
          do mk = -lk, lk
            row = lk * (lk + 1_i32) + mk + 1_i32
            left(row, il) = w_damp * (norm_lk(lk, am) * hlm(am + nu, lk)) * &
                            d_flat(lk + 1_i32 + mk, m2, lk + 1_i32) * &
                            e_phi(lmax_g_p + 1_i32 - mk)
            if (lk >= nu) then
              right_rev(il, row) = sgn_l * (norm_lj(lk, am) * hlm(nu, lk)) * &
                                   d_flat(lk + 1_i32 + mk, lk + 1_i32 - mu, lk + 1_i32) * &
                                   e_phi(lmax_g_p + 1_i32 + mk)
            end if
          end do
        end do
        do lk = am, min(lk_max, am + nu - 1_i32)
          if (lk < nu) cycle
          sgn_l = merge(-1.0_wp, 1.0_wp, mod(lk, 2_i32) /= 0_i32)
          do mk = -lk, lk
            row = lk * (lk + 1_i32) + mk + 1_i32
            right_rev(il, row) = sgn_l * (norm_lj(lk, am) * hlm(nu, lk)) * &
                                 d_flat(lk + 1_i32 + mk, lk + 1_i32 - mu, lk + 1_i32) * &
                                 e_phi(lmax_g_p + 1_i32 + mk)
          end do
        end do
        do lj = max(am, nu), lj_max
          sgn_l = merge(-1.0_wp, 1.0_wp, mod(lj, 2_i32) /= 0_i32)
          m2 = lj + 1_i32 + mu
          do mj = -lj, lj
            col = lj * (lj + 1_i32) + mj + 1_i32
            right(il, col) = (norm_lj(lj, am) * hlm(nu, lj)) * &
                             d_flat(lj + 1_i32 + mj, m2, lj + 1_i32) * &
                             e_phi(lmax_g_p + 1_i32 + mj)
            if (lj >= am + nu) then
              left_rev(col, il) = sgn_l * w_damp * (norm_lk(lj, am) * hlm(am + nu, lj)) * &
                                  d_flat(lj + 1_i32 + mj, lj + 1_i32 - mu, lj + 1_i32) * &
                                  e_phi(lmax_g_p + 1_i32 - mj)
            end if
          end do
        end do
        do lj = am + nu, min(lj_max, nu - 1_i32)
          sgn_l = merge(-1.0_wp, 1.0_wp, mod(lj, 2_i32) /= 0_i32)
          do mj = -lj, lj
            col = lj * (lj + 1_i32) + mj + 1_i32
            left_rev(col, il) = sgn_l * w_damp * (norm_lk(lj, am) * hlm(am + nu, lj)) * &
                                d_flat(lj + 1_i32 + mj, lj + 1_i32 - mu, lj + 1_i32) * &
                                e_phi(lmax_g_p + 1_i32 - mj)
          end do
        end do
      end do
    end do
    ierr = MSSPEC_OK
  end subroutine build_ra_factors_pair

  subroutine apply_tg_dirac_ra_batch(clu, dtmat, k_eff, ra_cutoff, ra_damping, legacy_compat, &
                                     d_offsets, cg_tbl, x_in, y_out, ierr)
    ! Matrix-free Y_out = T_dirac * G_dirac_hybrid_RA * X_in in O(N * lmax^2 * n_rhs) memory.
    type(cluster_t), intent(in) :: clu
    type(dirac_tmatrix_t), intent(in) :: dtmat
    complex(wp), intent(in) :: k_eff
    integer(i32), intent(in) :: ra_cutoff, legacy_compat
    real(wp), intent(in) :: ra_damping
    integer(i32), intent(in) :: d_offsets(:)
    type(cg_table_t), intent(in) :: cg_tbl
    complex(wp), intent(in) :: x_in(:, :)
    complex(wp), intent(out) :: y_out(:, :)
    integer(i32), intent(out) :: ierr

    integer(i32) :: nat, lmax_g, nlm_g, n_rhs, n_eff_g, n_lam_g, n_lam, nch_max
    integer(i32) :: j_at, k_at, j_typ, k_typ, lj_max, lk_max, lmax_p, nlm_j, nlm_k, nch_j
    integer(i32) :: oj_d, c_idx, ch, lm_u, lm_d, l, am, n_eff_p
    integer(i32) :: lk, mk, lj, mj, rk, cj, rjn, ckn, alloc_stat, err_loc, first_err
    logical :: had_err
    real(wp) :: r_vec(3), r_dist, k_abs, k_im, near_thresh, sgn_mu, swap_sgn, damp_use
    real(wp), allocatable :: log_fac(:), norm_lk(:, :), norm_lj(:, :)
    complex(wp) :: pref, xv, tl_val
    complex(wp), allocatable :: x_sc(:, :, :, :), y_sc(:, :, :, :)
    complex(wp), allocatable :: y_tmp(:, :), y_blk(:, :)

    ierr = MSSPEC_OK
    nat = clu%n_atoms
    lmax_g = dtmat%lmax_global
    nlm_g = (lmax_g + 1_i32) * (lmax_g + 1_i32)
    n_rhs = size(x_in, 2)
    k_abs = abs(k_eff)
    k_im = aimag(k_eff)
    damp_use = max(0.0_wp, ra_damping)
    if (allocated(clu%ra_cutoff_atom)) then
      n_eff_g = min(max(ra_cutoff, maxval(clu%ra_cutoff_atom)), lmax_g)
    else
      n_eff_g = min(max(ra_cutoff, 1_i32), lmax_g)
    end if
    n_lam_g = (n_eff_g + 1_i32) * (n_eff_g + 1_i32)

    allocate(x_sc(nlm_g, 2_i32 * n_rhs, 1, nat), y_sc(nlm_g, 2_i32 * n_rhs, 1, nat), &
             log_fac(0:2_i32 * lmax_g), norm_lk(0:lmax_g, 0:n_eff_g), &
             norm_lj(0:lmax_g, 0:n_eff_g), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    x_sc = C_ZERO
    y_sc = C_ZERO

    call compute_log_fac(2_i32 * lmax_g, log_fac)
    norm_lk = 0.0_wp
    norm_lj = 0.0_wp
    do am = 0_i32, n_eff_g
      sgn_mu = merge(-1.0_wp, 1.0_wp, mod(am, 2_i32) /= 0_i32)
      do l = am, lmax_g
        norm_lk(l, am) = sgn_mu * sqrt(real(2_i32 * l + 1_i32, wp)) * &
                         exp(0.5_wp * (log_fac(l - am) - log_fac(l + am)))
        norm_lj(l, am) = sqrt(real(2_i32 * l + 1_i32, wp)) * &
                         exp(0.5_wp * (log_fac(l + am) - log_fac(l - am)))
      end do
    end do

    ! 1) Transform Dirac (kappa, mu) -> spin-product (l, m, m_s)
    do j_at = 1_i32, nat
      j_typ = clu%atom_type(j_at)
      nch_j = n_dirac_channels(dtmat%lmax_type(j_typ))
      oj_d = d_offsets(j_at) - 1_i32
      do c_idx = 1_i32, n_rhs
        do ch = 1_i32, nch_j
          xv = x_in(oj_d + ch, c_idx)
          lm_u = cg_tbl%lm_up(ch)
          if (lm_u > 0_i32) then
            x_sc(lm_u, c_idx, 1, j_at) = x_sc(lm_u, c_idx, 1, j_at) + cg_tbl%cg_up(ch) * xv
          end if
          lm_d = cg_tbl%lm_dn(ch)
          if (lm_d > 0_i32) then
            x_sc(lm_d, n_rhs + c_idx, 1, j_at) = &
                x_sc(lm_d, n_rhs + c_idx, 1, j_at) + cg_tbl%cg_dn(ch) * xv
          end if
        end do
      end do
    end do

    ! 2) Pairwise hybrid exact / Rehr-Albers propagation (k < j symmetry, Level-B OpenMP)
    had_err = .false.
    first_err = MSSPEC_OK
    !$omp parallel default(shared) &
    !$omp private(j_at, j_typ, lj_max, nlm_j, k_at, k_typ, lk_max, nlm_k, lmax_p, &
    !$omp         r_vec, r_dist, near_thresh, err_loc, alloc_stat, &
    !$omp         lj, mj, cj, rjn, lk, mk, rk, ckn, swap_sgn, n_eff_p, pref, n_lam) &
    !$omp reduction(.or.: had_err) if(nat >= 8)
    block
      complex(wp), allocatable :: g_kj_t(:, :), g_jk_t(:, :), left_t(:, :), left_r_t(:, :)
      complex(wp), allocatable :: right_t(:, :), right_r_t(:, :), u_buf_t(:, :)
      complex(wp), allocatable :: y_loc_t(:, :, :, :), hlm_t(:, :), e_phi_t(:)
      real(wp), allocatable :: d_flat_t(:, :, :), dtmp_t(:, :)
      integer(i32) :: nd_max
      nd_max = 2_i32 * lmax_g + 1_i32
      allocate(g_kj_t(nlm_g, nlm_g), g_jk_t(nlm_g, nlm_g), &
               left_t(nlm_g, n_lam_g), left_r_t(nlm_g, n_lam_g), &
               right_t(n_lam_g, nlm_g), right_r_t(n_lam_g, nlm_g), &
               u_buf_t(n_lam_g, 2_i32 * n_rhs), &
               y_loc_t(nlm_g, 2_i32 * n_rhs, 1, nat), &
               hlm_t(0:n_eff_g, 0:lmax_g), e_phi_t(nd_max), &
               d_flat_t(nd_max, nd_max, lmax_g + 1_i32), dtmp_t(nd_max, nd_max), &
               stat=alloc_stat)
      if (alloc_stat /= 0) then
        had_err = .true.
        !$omp critical(ra_dirac_err)
        if (first_err == MSSPEC_OK) first_err = MSSPEC_ERR_ALLOC
        !$omp end critical(ra_dirac_err)
      else
        y_loc_t = C_ZERO
        !$omp do schedule(dynamic)
        do j_at = 1_i32, nat
          if (had_err) cycle
          j_typ = clu%atom_type(j_at)
          lj_max = dtmat%lmax_type(j_typ)
          nlm_j = (lj_max + 1_i32) * (lj_max + 1_i32)
          do k_at = 1_i32, j_at - 1_i32
            k_typ = clu%atom_type(k_at)
            lk_max = dtmat%lmax_type(k_typ)
            nlm_k = (lk_max + 1_i32) * (lk_max + 1_i32)
            lmax_p = max(lk_max, lj_max)

            r_vec = clu%coords(:, k_at) - clu%coords(:, j_at)
            r_dist = sqrt(r_vec(1) * r_vec(1) + r_vec(2) * r_vec(2) + r_vec(3) * r_vec(3))
            if (r_dist <= 1.0e-12_wp) cycle
            if (exp(-k_im * r_dist) <= 1.0e-10_wp) cycle

            near_thresh = max(2.0_wp, 0.5_wp * real(lmax_p, wp))
            if (k_abs * r_dist < near_thresh) then
              call compute_exact_pair_g_sc(r_vec, k_eff, lk_max, lj_max, legacy_compat, &
                                           g_kj_t, nlm_g, err_loc)
              if (err_loc /= MSSPEC_OK) then
                had_err = .true.
                !$omp critical(ra_dirac_err)
                if (first_err == MSSPEC_OK) first_err = err_loc
                !$omp end critical(ra_dirac_err)
                exit
              end if
              call zgemm("N", "N", nlm_k, 2_i32 * n_rhs, nlm_j, C_ONE, &
                         g_kj_t, nlm_g, x_sc(1, 1, 1, j_at), nlm_g, C_ONE, &
                         y_loc_t(1, 1, 1, k_at), nlm_g)
              do lj = 0_i32, lj_max
                do mj = -lj, lj
                  cj = lj * (lj + 1_i32) + mj + 1_i32
                  rjn = lj * (lj + 1_i32) - mj + 1_i32
                  do lk = 0_i32, lk_max
                    do mk = -lk, lk
                      rk = lk * (lk + 1_i32) + mk + 1_i32
                      ckn = lk * (lk + 1_i32) - mk + 1_i32
                      swap_sgn = merge(-1.0_wp, 1.0_wp, mod(abs(lk + lj + mk + mj), 2_i32) /= 0_i32)
                      g_jk_t(rjn, ckn) = swap_sgn * g_kj_t(rk, cj)
                    end do
                  end do
                end do
              end do
              call zgemm("N", "N", nlm_j, 2_i32 * n_rhs, nlm_k, C_ONE, &
                         g_jk_t, nlm_g, x_sc(1, 1, 1, k_at), nlm_g, C_ONE, &
                         y_loc_t(1, 1, 1, j_at), nlm_g)
            else
              n_eff_p = min(n_eff_g, lmax_p)
              if (allocated(clu%ra_cutoff_atom)) then
                n_eff_p = min(max(ra_cutoff, max(clu%ra_cutoff_atom(k_at), &
                                                 clu%ra_cutoff_atom(j_at))), lmax_p)
              end if
              call build_ra_factors_pair(r_vec, k_eff, lk_max, lj_max, n_eff_p, damp_use, &
                                         norm_lk, norm_lj, hlm_t, d_flat_t, e_phi_t, dtmp_t, &
                                         pref, left_t, left_r_t, nlm_g, right_t, right_r_t, &
                                         n_lam_g, n_lam, err_loc)
              if (err_loc /= MSSPEC_OK) then
                had_err = .true.
                !$omp critical(ra_dirac_err)
                if (first_err == MSSPEC_OK) first_err = err_loc
                !$omp end critical(ra_dirac_err)
                exit
              end if
              call zgemm("N", "N", n_lam, 2_i32 * n_rhs, nlm_j, C_ONE, &
                         right_t, n_lam_g, x_sc(1, 1, 1, j_at), nlm_g, C_ZERO, u_buf_t, n_lam_g)
              call zgemm("N", "N", nlm_k, 2_i32 * n_rhs, n_lam, pref, &
                         left_t, nlm_g, u_buf_t, n_lam_g, C_ONE, y_loc_t(1, 1, 1, k_at), nlm_g)

              call zgemm("N", "N", n_lam, 2_i32 * n_rhs, nlm_k, C_ONE, &
                         right_r_t, n_lam_g, x_sc(1, 1, 1, k_at), nlm_g, C_ZERO, u_buf_t, n_lam_g)
              call zgemm("N", "N", nlm_j, 2_i32 * n_rhs, n_lam, pref, &
                         left_r_t, nlm_g, u_buf_t, n_lam_g, C_ONE, y_loc_t(1, 1, 1, j_at), nlm_g)
            end if
          end do
        end do
        !$omp end do
        !$omp critical(ra_dirac_merge)
        y_sc = y_sc + y_loc_t
        !$omp end critical(ra_dirac_merge)
      end if
      if (allocated(g_kj_t)) deallocate(g_kj_t)
      if (allocated(g_jk_t)) deallocate(g_jk_t)
      if (allocated(left_t)) deallocate(left_t)
      if (allocated(left_r_t)) deallocate(left_r_t)
      if (allocated(right_t)) deallocate(right_t)
      if (allocated(right_r_t)) deallocate(right_r_t)
      if (allocated(u_buf_t)) deallocate(u_buf_t)
      if (allocated(y_loc_t)) deallocate(y_loc_t)
      if (allocated(hlm_t)) deallocate(hlm_t)
      if (allocated(e_phi_t)) deallocate(e_phi_t)
      if (allocated(d_flat_t)) deallocate(d_flat_t)
      if (allocated(dtmp_t)) deallocate(dtmp_t)
    end block
    !$omp end parallel
    if (had_err) then
      ierr = first_err
      return
    end if

    ! 3) Transform back (l, m, m_s) -> (kappa, mu) and apply T_dirac
    y_out = C_ZERO
    if (dtmat%is_magnetic) then
      nch_max = size(dtmat%t_mat_mag, 1)
      allocate(y_tmp(nch_max, n_rhs), y_blk(nch_max, n_rhs))
      do j_at = 1_i32, nat
        j_typ = clu%atom_type(j_at)
        nch_j = n_dirac_channels(dtmat%lmax_type(j_typ))
        oj_d = d_offsets(j_at) - 1_i32
        do c_idx = 1_i32, n_rhs
          do ch = 1_i32, nch_j
            xv = C_ZERO
            lm_u = cg_tbl%lm_up(ch)
            if (lm_u > 0_i32) xv = xv + cg_tbl%cg_up(ch) * y_sc(lm_u, c_idx, 1, j_at)
            lm_d = cg_tbl%lm_dn(ch)
            if (lm_d > 0_i32) xv = xv + cg_tbl%cg_dn(ch) * y_sc(lm_d, n_rhs + c_idx, 1, j_at)
            y_tmp(ch, c_idx) = xv
          end do
        end do
        call zgemm("N", "N", nch_j, n_rhs, nch_j, C_ONE, &
                   dtmat%t_mat_mag(1, 1, j_typ), nch_max, &
                   y_tmp, nch_max, C_ZERO, y_blk, nch_max)
        y_out(oj_d + 1_i32:oj_d + nch_j, 1:n_rhs) = y_blk(1:nch_j, 1:n_rhs)
      end do
    else
      do j_at = 1_i32, nat
        j_typ = clu%atom_type(j_at)
        nch_j = n_dirac_channels(dtmat%lmax_type(j_typ))
        oj_d = d_offsets(j_at) - 1_i32
        do c_idx = 1_i32, n_rhs
          do ch = 1_i32, nch_j
            tl_val = dtmat%tl_kappa(cg_tbl%ik_of_ch(ch), j_typ)
            xv = C_ZERO
            lm_u = cg_tbl%lm_up(ch)
            if (lm_u > 0_i32) xv = xv + cg_tbl%cg_up(ch) * y_sc(lm_u, c_idx, 1, j_at)
            lm_d = cg_tbl%lm_dn(ch)
            if (lm_d > 0_i32) xv = xv + cg_tbl%cg_dn(ch) * y_sc(lm_d, n_rhs + c_idx, 1, j_at)
            y_out(oj_d + ch, c_idx) = tl_val * xv
          end do
        end do
      end do
    end if
    ierr = MSSPEC_OK
  end subroutine apply_tg_dirac_ra_batch

end module spec_rehr_albers_dirac
