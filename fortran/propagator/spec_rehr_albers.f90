module spec_rehr_albers
  use spec_kinds, only: wp, i32
  use spec_constants, only: C_I, C_ZERO, C_ONE
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC
  use spec_math, only: wigner_d
  use spec_types, only: cluster_t, tmatrix_t
  implicit none
  private

  public :: polhan
  public :: build_ra_pair_matrix
  public :: solve_tau_ra_se_re

  type :: dmat_l_t
    real(wp), allocatable :: m(:, :)
  end type dmat_l_t

  type :: pair_geom_t
    complex(wp) :: pref = (0.0_wp, 0.0_wp)
    complex(wp), allocatable :: hlm(:, :)
    complex(wp), allocatable :: e_phi(:)
    type(dmat_l_t), allocatable :: d_mats(:)
  end type pair_geom_t

contains

  pure subroutine polhan(no, nc, rho, hlm)
    ! Hankel polynomial table HLM(m, l) for 0 <= m <= no, m <= l <= nc.
    ! Exact match to MsSpec Hankel_polynomials.f90 with z = -i / rho.
    integer(i32), intent(in) :: no, nc
    complex(wp), intent(in) :: rho
    complex(wp), intent(out) :: hlm(0:no, 0:nc)

    integer(i32) :: l, m
    complex(wp) :: z

    hlm = C_ZERO
    z = -C_I / rho

    hlm(0, 0) = C_ONE
    if (nc >= 1_i32) then
      hlm(0, 1) = C_ONE - z
    end if
    do l = 2_i32, nc
      hlm(0, l) = hlm(0, l - 2_i32) - real(2_i32 * l - 1_i32, wp) * z * hlm(0, l - 1_i32)
    end do

    do m = 1_i32, no
      if (m <= nc) then
        hlm(m, m) = -z * hlm(m - 1_i32, m - 1_i32) * real(2_i32 * m - 1_i32, wp)
      end if
      if (m + 1_i32 <= nc) then
        hlm(m, m + 1_i32) = hlm(m, m) * real(2_i32 * m + 1_i32, wp) * &
                            (C_ONE - z * real(m + 1_i32, wp))
      end if
      do l = m + 2_i32, nc
        hlm(m, l) = hlm(m, l - 2_i32) - real(2_i32 * l - 1_i32, wp) * z * &
                    (hlm(m, l - 1_i32) + hlm(m - 1_i32, l - 1_i32))
      end do
    end do
  end subroutine polhan

  pure subroutine compute_log_fac(nmax, log_fac)
    integer(i32), intent(in) :: nmax
    real(wp), intent(out) :: log_fac(0:nmax)
    integer(i32) :: n

    log_fac(0) = 0.0_wp
    do n = 1_i32, nmax
      log_fac(n) = log_fac(n - 1_i32) + log(real(n, wp))
    end do
  end subroutine compute_log_fac

  subroutine build_ra_pair_matrix(r_vec, k_eff, lk_max, lj_max, n_ra, g_ra, ierr)
    ! Builds the single-pair Rehr-Albers (1990, PRB 41, 8139) propagator block
    ! G^{kj}_{RA} of shape ((lk_max+1)^2, (lj_max+1)^2) for unit-testing convergence
    ! against spec_propagator::build_tg_matrix.
    real(wp), intent(in) :: r_vec(3)
    complex(wp), intent(in) :: k_eff
    integer(i32), intent(in) :: lk_max, lj_max, n_ra
    complex(wp), allocatable, intent(out) :: g_ra(:, :)
    integer(i32), intent(out) :: ierr

    integer(i32) :: lmax_p, nlm_k, nlm_j, n_eff, n_lam, il, mu, nu, am
    integer(i32) :: l, lk, mk, lj, mj, row, col, alloc_stat, d_err
    real(wp) :: r_dist, theta, phi, k_re, k_im, rho_r, sgn_mu
    real(wp), allocatable :: log_fac(:), norm_lk(:, :), norm_lj(:, :), d_flat(:, :, :)
    real(wp), allocatable :: dtmp(:, :)
    complex(wp) :: rho, pref
    complex(wp), allocatable :: hlm(:, :), e_phi(:), left(:, :), right(:, :)

    r_dist = sqrt(r_vec(1) * r_vec(1) + r_vec(2) * r_vec(2) + r_vec(3) * r_vec(3))
    if (r_dist <= 1.0e-12_wp .or. lk_max < 0_i32 .or. lj_max < 0_i32 .or. n_ra < 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    lmax_p = max(lk_max, lj_max)
    n_eff = min(n_ra, lmax_p)
    nlm_k = (lk_max + 1_i32) * (lk_max + 1_i32)
    nlm_j = (lj_max + 1_i32) * (lj_max + 1_i32)
    n_lam = (n_eff + 1_i32) * (n_eff + 1_i32)

    allocate(g_ra(nlm_k, nlm_j), hlm(0:n_eff, 0:lmax_p), log_fac(0:2_i32 * lmax_p), &
             norm_lk(0:lmax_p, 0:n_eff), norm_lj(0:lmax_p, 0:n_eff), &
             d_flat(-lmax_p:lmax_p, -lmax_p:lmax_p, 0:lmax_p), &
             e_phi(-lmax_p:lmax_p), left(nlm_k, n_lam), right(n_lam, nlm_j), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if

    call compute_log_fac(2_i32 * lmax_p, log_fac)
    norm_lk = 0.0_wp
    norm_lj = 0.0_wp
    do am = 0_i32, n_eff
      sgn_mu = 1.0_wp
      if (mod(am, 2_i32) /= 0_i32) sgn_mu = -1.0_wp
      do l = am, lmax_p
        norm_lk(l, am) = sgn_mu * sqrt(real(2_i32 * l + 1_i32, wp)) * &
                         exp(0.5_wp * (log_fac(l - am) - log_fac(l + am)))
        norm_lj(l, am) = sqrt(real(2_i32 * l + 1_i32, wp)) * &
                         exp(0.5_wp * (log_fac(l + am) - log_fac(l - am)))
      end do
    end do

    theta = acos(max(-1.0_wp, min(1.0_wp, r_vec(3) / r_dist)))
    phi = atan2(r_vec(2), r_vec(1))
    k_re = real(k_eff, kind=wp)
    k_im = aimag(k_eff)
    rho_r = k_re * r_dist
    rho = cmplx(rho_r, 0.0_wp, kind=wp)
    pref = exp(-k_im * r_dist) * exp(C_I * rho) / rho

    call polhan(n_eff, lmax_p, rho, hlm)

    e_phi(0) = C_ONE
    if (lmax_p >= 1_i32) then
      e_phi(1) = exp(C_I * phi)
      e_phi(-1) = conjg(e_phi(1))
      do l = 2_i32, lmax_p
        e_phi(l) = e_phi(l - 1_i32) * e_phi(1)
        e_phi(-l) = conjg(e_phi(l))
      end do
    end if

    d_flat = 0.0_wp
    do l = 0_i32, lmax_p
      allocate(dtmp(2_i32 * l + 1_i32, 2_i32 * l + 1_i32), stat=alloc_stat)
      if (alloc_stat /= 0) then
        ierr = MSSPEC_ERR_ALLOC
        return
      end if
      call wigner_d(l, theta, dtmp, d_err)
      if (d_err /= MSSPEC_OK) then
        ierr = d_err
        deallocate(dtmp)
        return
      end if
      d_flat(-l:l, -l:l, l) = dtmp
      deallocate(dtmp)
    end do

    left = C_ZERO
    right = C_ZERO
    il = 0_i32
    do nu = 0_i32, n_eff
      do mu = -(n_eff - nu), (n_eff - nu)
        am = abs(mu)
        il = il + 1_i32
        do lk = am + nu, lk_max
          do mk = -lk, lk
            row = lk * (lk + 1_i32) + mk + 1_i32
            left(row, il) = (norm_lk(lk, am) * hlm(am + nu, lk)) * &
                            d_flat(mk, mu, lk) * e_phi(-mk)
          end do
        end do
        do lj = max(am, nu), lj_max
          do mj = -lj, lj
            col = lj * (lj + 1_i32) + mj + 1_i32
            right(il, col) = (norm_lj(lj, am) * hlm(nu, lj)) * &
                             d_flat(mj, mu, lj) * e_phi(mj)
          end do
        end do
      end do
    end do

    g_ra = pref * matmul(left, right)
    ierr = MSSPEC_OK
  end subroutine build_ra_pair_matrix

  subroutine solve_tau_ra_se_re(clu, tmat, k_eff, n_ra, n_scat, c_ren, lf1, lf2, tau_out, ierr, &
                                ra_cutoff_damping)
    ! Matrix-free Rehr-Albers separable propagator SE/RE solver on absorber columns.
    ! Memory: O(N * (lmax+1)^2 * n_rhs) -- NEVER allocates an N_tot x N_tot dense matrix.
    ! Complexity per pair per iteration: O(lmax^2 * n_ra * n_rhs) via factored Wigner-d rotations.
    type(cluster_t), intent(in) :: clu
    type(tmatrix_t), intent(in) :: tmat
    complex(wp), intent(in) :: k_eff
    integer(i32), intent(in) :: n_ra, n_scat, lf1, lf2
    complex(wp), intent(in) :: c_ren(0:n_scat)
    complex(wp), allocatable, intent(out) :: tau_out(:, :, :)
    integer(i32), intent(out) :: ierr
    real(wp), intent(in), optional :: ra_cutoff_damping

    integer(i32) :: nat, abs_idx, abs_typ, lmax_g, nlm_g, nlm_f, n_eff, n_rhs, n_pair
    integer(i32) :: lf, mf, idx_f, col_rhs, s, k_at, j_at, k_typ, j_typ, lk_max, lj_max, lmax_p
    integer(i32) :: l, lk, lj, mk, mj, mu, am, nu, row, col, nlm_k, d_err, alloc_stat
    real(wp) :: k_re, k_im, r_vec(3), r_dist, theta, phi, rho_r, sgn_mu, damp_use, w_damp
    real(wp), allocatable :: log_fac(:), norm_lk(:, :), norm_lj(:, :)
    complex(wp) :: rho, pref, tl_0, tl_k, acc
    complex(wp), allocatable :: x_curr(:, :, :), x_next(:, :, :), x_sum(:, :, :)
    type(pair_geom_t), allocatable :: pair_cache(:, :)
    logical :: had_err, use_cache, has_atom_ra
    integer(i32) :: cache_bytes_per_pair, max_cache_bytes, n_pairs_est, l2_sum

    nat = clu%n_atoms
    abs_idx = clu%absorber_idx
    abs_typ = clu%atom_type(abs_idx)
    lmax_g = tmat%lmax_global
    nlm_g = (lmax_g + 1_i32) * (lmax_g + 1_i32)
    nlm_f = (lf2 + 1_i32) * (lf2 + 1_i32)
    has_atom_ra = allocated(clu%ra_cutoff_atom)
    damp_use = 0.0_wp
    if (present(ra_cutoff_damping)) damp_use = max(0.0_wp, ra_cutoff_damping)
    if (has_atom_ra) then
      if (n_ra >= 1_i32) then
        n_eff = min(max(n_ra, maxval(clu%ra_cutoff_atom)), lmax_g)
      else
        n_eff = min(maxval(clu%ra_cutoff_atom), lmax_g)
      end if
    else
      n_eff = min(n_ra, lmax_g)
    end if

    if (nat <= 0_i32 .or. n_eff < 0_i32 .or. (n_ra < 1_i32 .and. .not. has_atom_ra) .or. &
        n_scat < 0_i32 .or. lf1 < 0_i32 .or. lf2 < lf1 .or. &
        lf2 > tmat%lmax_type(abs_typ)) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    n_rhs = 0_i32
    do lf = lf1, lf2
      n_rhs = n_rhs + (2_i32 * lf + 1_i32)
    end do

    allocate(x_curr(nlm_g, n_rhs, nat), x_next(nlm_g, n_rhs, nat), x_sum(nlm_g, n_rhs, nat), &
             tau_out(nlm_g, nlm_f, nat), log_fac(0:2_i32 * lmax_g), &
             norm_lk(0:lmax_g, 0:n_eff), norm_lj(0:lmax_g, 0:n_eff), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if

    call compute_log_fac(2_i32 * lmax_g, log_fac)
    norm_lk = 0.0_wp
    norm_lj = 0.0_wp
    do am = 0_i32, n_eff
      sgn_mu = 1.0_wp
      if (mod(am, 2_i32) /= 0_i32) sgn_mu = -1.0_wp
      do l = am, lmax_g
        norm_lk(l, am) = sgn_mu * sqrt(real(2_i32 * l + 1_i32, wp)) * &
                         exp(0.5_wp * (log_fac(l - am) - log_fac(l + am)))
        norm_lj(l, am) = sqrt(real(2_i32 * l + 1_i32, wp)) * &
                         exp(0.5_wp * (log_fac(l + am) - log_fac(l - am)))
      end do
    end do

    k_re = real(k_eff, kind=wp)
    k_im = aimag(k_eff)

    x_curr = C_ZERO
    col_rhs = 0_i32
    do lf = lf1, lf2
      do mf = -lf, lf
        idx_f = lf * (lf + 1_i32) + mf + 1_i32
        col_rhs = col_rhs + 1_i32
        x_curr(idx_f, col_rhs, abs_idx) = C_ONE
      end do
    end do
    x_sum = c_ren(0) * x_curr

    ! Precompute pair-geometry cache (pref, hlm, e_phi, Wigner d) once across orders
    ! when n_scat >= 2 and total cache footprint stays within 128 MB (nat <= 64).
    use_cache = .false.
    if (n_scat >= 2_i32 .and. nat >= 2_i32 .and. nat <= 64_i32) then
      l2_sum = 0_i32
      do l = 0_i32, lmax_g
        l2_sum = l2_sum + (2_i32 * l + 1_i32) * (2_i32 * l + 1_i32)
      end do
      cache_bytes_per_pair = 16_i32 * ((n_eff + 1_i32) * (lmax_g + 1_i32) + &
                                       (2_i32 * lmax_g + 1_i32)) + 8_i32 * l2_sum
      max_cache_bytes = 134217728_i32
      n_pairs_est = nat * (nat - 1_i32)
      if (cache_bytes_per_pair > 0_i32 .and. &
          n_pairs_est <= max_cache_bytes / cache_bytes_per_pair) then
        allocate(pair_cache(nat, nat), stat=alloc_stat)
        if (alloc_stat == 0) then
          use_cache = .true.
          had_err = .false.
          !$omp parallel do collapse(2) default(shared) &
          !$omp private(k_at, k_typ, lk_max, j_at, j_typ, lj_max, lmax_p, r_vec, r_dist, &
          !$omp         theta, phi, rho_r, rho, l, d_err) &
          !$omp reduction(.or.: had_err) if(nat >= 4)
          do k_at = 1_i32, nat
            do j_at = 1_i32, nat
              if (j_at == k_at) cycle
              k_typ = clu%atom_type(k_at)
              lk_max = tmat%lmax_type(k_typ)
              j_typ = clu%atom_type(j_at)
              lj_max = tmat%lmax_type(j_typ)
              lmax_p = max(lk_max, lj_max)

              r_vec = clu%coords(:, k_at) - clu%coords(:, j_at)
              r_dist = sqrt(r_vec(1) * r_vec(1) + r_vec(2) * r_vec(2) + r_vec(3) * r_vec(3))
              if (r_dist <= 1.0e-12_wp) then
                had_err = .true.
                cycle
              end if

              theta = acos(max(-1.0_wp, min(1.0_wp, r_vec(3) / r_dist)))
              phi = atan2(r_vec(2), r_vec(1))
              rho_r = k_re * r_dist
              rho = cmplx(rho_r, 0.0_wp, kind=wp)
              pair_cache(k_at, j_at)%pref = exp(-k_im * r_dist) * exp(C_I * rho) / rho

              allocate(pair_cache(k_at, j_at)%hlm(0:n_eff, 0:lmax_p), &
                       pair_cache(k_at, j_at)%e_phi(-lmax_p:lmax_p), &
                       pair_cache(k_at, j_at)%d_mats(0:lmax_p))
              call polhan(n_eff, lmax_p, rho, pair_cache(k_at, j_at)%hlm)

              pair_cache(k_at, j_at)%e_phi(0) = C_ONE
              if (lmax_p >= 1_i32) then
                pair_cache(k_at, j_at)%e_phi(1) = exp(C_I * phi)
                pair_cache(k_at, j_at)%e_phi(-1) = conjg(pair_cache(k_at, j_at)%e_phi(1))
                do l = 2_i32, lmax_p
                  pair_cache(k_at, j_at)%e_phi(l) = &
                      pair_cache(k_at, j_at)%e_phi(l - 1_i32) * pair_cache(k_at, j_at)%e_phi(1)
                  pair_cache(k_at, j_at)%e_phi(-l) = conjg(pair_cache(k_at, j_at)%e_phi(l))
                end do
              end if

              do l = 0_i32, lmax_p
                allocate(pair_cache(k_at, j_at)%d_mats(l)%m(-l:l, -l:l))
                call wigner_d(l, theta, pair_cache(k_at, j_at)%d_mats(l)%m, d_err)
                if (d_err /= MSSPEC_OK) then
                  had_err = .true.
                  exit
                end if
              end do
            end do
          end do
          !$omp end parallel do
          if (had_err) then
            ierr = MSSPEC_ERR_INVALID_ARG
            return
          end if
        end if
      end if
    end if

    do s = 1_i32, n_scat
      x_next = C_ZERO
      had_err = .false.
      !$omp parallel default(shared) &
      !$omp private(k_at, k_typ, lk_max, j_at, j_typ, lj_max, lmax_p, n_pair, w_damp, r_vec, r_dist, &
      !$omp         theta, phi, rho_r, rho, pref, d_err, &
      !$omp         l, lk, lj, mk, mj, mu, am, nu, row, col, tl_k, acc, alloc_stat) &
      !$omp reduction(.or.: had_err) if(nat >= 4)
      block
        complex(wp), allocatable :: hlm_t(:, :), e_phi_t(:), u_j_t(:, :, :), u_k_t(:, :, :)
        complex(wp), allocatable :: v_nu_t(:, :)
        type(dmat_l_t), allocatable :: d_mats_t(:)
        allocate(hlm_t(0:n_eff, 0:lmax_g), e_phi_t(-lmax_g:lmax_g), &
                 d_mats_t(0:lmax_g), &
                 u_j_t(0:lmax_g, -n_eff:n_eff, n_rhs), &
                 u_k_t(0:lmax_g, -n_eff:n_eff, n_rhs), &
                 v_nu_t(0:n_eff, n_rhs), stat=alloc_stat)
        if (alloc_stat /= 0) then
          had_err = .true.
        else
          do l = 0_i32, lmax_g
            allocate(d_mats_t(l)%m(-l:l, -l:l))
          end do
          !$omp do schedule(static)
          do k_at = 1_i32, nat
            if (had_err) cycle
            k_typ = clu%atom_type(k_at)
            lk_max = tmat%lmax_type(k_typ)

            do j_at = 1_i32, nat
              if (j_at == k_at) cycle
              j_typ = clu%atom_type(j_at)
              lj_max = tmat%lmax_type(j_typ)
              lmax_p = max(lk_max, lj_max)

              if (use_cache) then
                pref = pair_cache(k_at, j_at)%pref
                hlm_t(0:n_eff, 0:lmax_p) = pair_cache(k_at, j_at)%hlm(0:n_eff, 0:lmax_p)
                e_phi_t(-lmax_p:lmax_p) = pair_cache(k_at, j_at)%e_phi(-lmax_p:lmax_p)
                do l = 0_i32, lmax_p
                  d_mats_t(l)%m(-l:l, -l:l) = pair_cache(k_at, j_at)%d_mats(l)%m(-l:l, -l:l)
                end do
              else
                r_vec = clu%coords(:, k_at) - clu%coords(:, j_at)
                r_dist = sqrt(r_vec(1) * r_vec(1) + r_vec(2) * r_vec(2) + r_vec(3) * r_vec(3))
                if (r_dist <= 1.0e-12_wp) then
                  had_err = .true.
                  exit
                end if

                theta = acos(max(-1.0_wp, min(1.0_wp, r_vec(3) / r_dist)))
                phi = atan2(r_vec(2), r_vec(1))
                rho_r = k_re * r_dist
                rho = cmplx(rho_r, 0.0_wp, kind=wp)
                pref = exp(-k_im * r_dist) * exp(C_I * rho) / rho

                call polhan(n_eff, lmax_p, rho, hlm_t(0:n_eff, 0:lmax_p))

                e_phi_t(0) = C_ONE
                if (lmax_p >= 1_i32) then
                  e_phi_t(1) = exp(C_I * phi)
                  e_phi_t(-1) = conjg(e_phi_t(1))
                  do l = 2_i32, lmax_p
                    e_phi_t(l) = e_phi_t(l - 1_i32) * e_phi_t(1)
                    e_phi_t(-l) = conjg(e_phi_t(l))
                  end do
                end if

                do l = 0_i32, lmax_p
                  call wigner_d(l, theta, d_mats_t(l)%m, d_err)
                  if (d_err /= MSSPEC_OK) then
                    had_err = .true.
                    exit
                  end if
                end do
                if (had_err) exit
              end if

              ! Step 1: Rotate source atom j_at amplitudes into the bond frame
              n_pair = min(n_eff, lmax_p)
              if (has_atom_ra) then
                n_pair = min(n_pair, max(0_i32, min(clu%ra_cutoff_atom(k_at), &
                                                    clu%ra_cutoff_atom(j_at))))
              end if
              u_j_t = C_ZERO
              do lj = 0_i32, lj_max
                do mu = -min(n_pair, lj), min(n_pair, lj)
                  do col = 1_i32, n_rhs
                    acc = C_ZERO
                    do mj = -lj, lj
                      row = lj * (lj + 1_i32) + mj + 1_i32
                      acc = acc + d_mats_t(lj)%m(mj, mu) * e_phi_t(mj) * x_curr(row, col, j_at)
                    end do
                    u_j_t(lj, mu, col) = acc
                  end do
                end do
              end do

              ! Step 2: Contract over lj and expand onto lk in the bond frame
              u_k_t = C_ZERO
              do mu = -n_pair, n_pair
                am = abs(mu)
                if (am > lk_max .or. am > lj_max) cycle
                v_nu_t = C_ZERO
                do nu = 0_i32, n_pair - am
                  w_damp = 1.0_wp
                  if (damp_use > 0.0_wp) w_damp = exp(-damp_use * real(am + nu, wp))
                  do lj = max(am, nu), lj_max
                    do col = 1_i32, n_rhs
                      v_nu_t(nu, col) = v_nu_t(nu, col) + &
                                        (w_damp * norm_lj(lj, am) * hlm_t(nu, lj)) * &
                                        u_j_t(lj, mu, col)
                    end do
                  end do
                end do
                do lk = am, lk_max
                  do nu = 0_i32, min(n_pair - am, lk - am)
                    do col = 1_i32, n_rhs
                      u_k_t(lk, mu, col) = u_k_t(lk, mu, col) + &
                                           (norm_lk(lk, am) * hlm_t(am + nu, lk)) * &
                                           v_nu_t(nu, col)
                    end do
                  end do
                end do
              end do

              ! Step 3: Multiply by t_lk * pref and rotate back to lab frame
              do lk = 0_i32, lk_max
                tl_k = tmat%tl(lk, k_typ) * pref
                do mk = -lk, lk
                  row = lk * (lk + 1_i32) + mk + 1_i32
                  do col = 1_i32, n_rhs
                    acc = C_ZERO
                    do mu = -min(n_pair, lk), min(n_pair, lk)
                      acc = acc + d_mats_t(lk)%m(mk, mu) * u_k_t(lk, mu, col)
                    end do
                    x_next(row, col, k_at) = x_next(row, col, k_at) + (tl_k * e_phi_t(-mk)) * acc
                  end do
                end do
              end do

            end do
          end do
          !$omp end do
          do l = 0_i32, lmax_g
            deallocate(d_mats_t(l)%m)
          end do
          deallocate(hlm_t, e_phi_t, d_mats_t, u_j_t, u_k_t, v_nu_t)
        end if
      end block
      !$omp end parallel

      if (had_err) then
        ierr = MSSPEC_ERR_INVALID_ARG
        return
      end if

      x_sum = x_sum + c_ren(s) * x_next
      x_curr = x_next
    end do

    tau_out = C_ZERO
    col_rhs = 0_i32
    do lf = lf1, lf2
      tl_0 = tmat%tl(lf, abs_typ)
      do mf = -lf, lf
        idx_f = lf * (lf + 1_i32) + mf + 1_i32
        col_rhs = col_rhs + 1_i32
        do k_at = 1_i32, nat
          k_typ = clu%atom_type(k_at)
          lk_max = tmat%lmax_type(k_typ)
          nlm_k = (lk_max + 1_i32) * (lk_max + 1_i32)
          tau_out(1:nlm_k, idx_f, k_at) = x_sum(1:nlm_k, col_rhs, k_at) * tl_0
        end do
      end do
    end do

    ierr = MSSPEC_OK
  end subroutine solve_tau_ra_se_re

end module spec_rehr_albers