module spec_tau_se_re
  use spec_kinds, only: wp, i32
  use spec_constants, only: C_ZERO, C_ONE
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC
  use spec_types, only: cluster_t, tmatrix_t
  implicit none
  private

  public :: compute_renorm_coeffs
  public :: solve_tau_se_re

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

  subroutine compute_renorm_coeffs(i_ren, n_ren, n_scat, omega, c_ren, ierr)
    ! Unified renormalization coefficients matching renormalization.f90:
    !   i_ren = 0 : unrenormalized SE (all ones)
    !   i_ren = 1 : (g_n, G_n)
    !   i_ren = 2 : (s_n, Sigma_n)
    !   i_ren = 3 : (zeta_n, Z_n)
    !   i_ren = 4 : Loewdin Pi_1
    !   i_ren = 5 : Loewdin L_n
    integer(i32), intent(in) :: i_ren, n_ren, n_scat
    complex(wp), intent(in) :: omega
    complex(wp), allocatable, intent(out) :: c_ren(:)
    integer(i32), intent(out) :: ierr

    integer(i32) :: j, k, m, n, n_scat2, k_half, alloc_stat
    real(wp), allocatable :: binom(:, :)
    complex(wp) :: ren2, coef1, coef2, power
    complex(wp), allocatable :: y1(:, :), x_mat(:, :)

    if (n_scat < 0_i32 .or. i_ren < 0_i32 .or. i_ren > 5_i32 .or. n_ren < 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    allocate(c_ren(0:n_scat), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    c_ren = C_ZERO

    if (i_ren == 0_i32) then
      c_ren = C_ONE
      ierr = MSSPEC_OK
      return
    end if

    allocate(binom(0:n_scat, 0:n_scat), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    binom = 0.0_wp
    binom(0, 0) = 1.0_wp
    if (n_scat >= 1_i32) then
      binom(1, 0) = 1.0_wp
      binom(1, 1) = 1.0_wp
    end if
    do n = 2_i32, n_scat
      binom(n, 0) = 1.0_wp
      binom(n, n) = 1.0_wp
      do k = 1_i32, n - 1_i32
        binom(n, k) = binom(n - 1_i32, k) + binom(n - 1_i32, k - 1_i32)
      end do
    end do

    if (i_ren <= 3_i32) then
      if (i_ren == 1_i32) then
        ren2 = omega**n_ren
      else if (i_ren == 2_i32) then
        if (abs(C_ONE - omega) <= 1.0e-14_wp) then
          ren2 = C_ONE
        else
          ren2 = (C_ONE - omega**(n_ren + 1_i32)) / &
                 (real(n_ren + 1_i32, wp) * (C_ONE - omega))
        end if
      else
        ren2 = -((C_ONE - omega)**(n_ren + 1_i32))
      end if

      do k = 0_i32, n_scat
        c_ren(k) = C_ZERO
        do j = k, n_scat
          c_ren(k) = c_ren(k) + binom(j, k) * ((C_ONE - ren2)**(j - k))
        end do
        c_ren(k) = c_ren(k) * (ren2**(k + 1_i32))
      end do
    else if (i_ren == 4_i32) then
      n_scat2 = max(0_i32, (n_scat - 1_i32) / 2_i32)
      allocate(y1(0:n_scat2, 0:max(1_i32, n_scat)), stat=alloc_stat)
      if (alloc_stat /= 0) then
        ierr = MSSPEC_ERR_ALLOC
        return
      end if
      y1 = C_ZERO
      coef1 = C_ONE - omega
      y1(0, 0) = C_ONE
      y1(0, 1) = omega
      do k = 1_i32, n_scat2
        y1(k, k) = coef1**k
        do m = k + 1_i32, min(2_i32 * k, n_scat)
          coef2 = (omega**(m - k)) * (coef1**(2_i32 * k - m))
          y1(k, m) = coef2 * (binom(k, m - k) + coef1 * binom(k, m - k - 1_i32))
        end do
        if (2_i32 * k + 1_i32 <= n_scat) then
          y1(k, 2_i32 * k + 1_i32) = omega**(k + 1_i32)
        end if
      end do
      c_ren(0) = C_ONE
      if (n_scat >= 1_i32) c_ren(1) = C_ONE
      do k = 2_i32, n_scat
        k_half = k / 2_i32
        c_ren(k) = C_ZERO
        do m = k_half, n_scat2
          c_ren(k) = c_ren(k) + y1(m, k)
        end do
      end do
    else
      allocate(x_mat(0:n_scat, 0:n_scat), stat=alloc_stat)
      if (alloc_stat /= 0) then
        ierr = MSSPEC_ERR_ALLOC
        return
      end if
      x_mat = C_ZERO
      power = C_ONE
      do n = 0_i32, n_scat
        if (n == 0_i32) then
          power = C_ONE
          x_mat(0, 0) = C_ONE
        else
          power = power * omega
          x_mat(n, 0) = C_ZERO
          do k = 1_i32, n
            if (k == n) then
              x_mat(n, k) = power * x_mat(n - 1_i32, k - 1_i32)
            else
              x_mat(n, k) = x_mat(n - 1_i32, k) * (omega - power) + &
                            power * x_mat(n - 1_i32, k - 1_i32)
            end if
          end do
        end if
      end do
      do n = 0_i32, n_scat
        c_ren(n) = sum(x_mat(n:n_scat, n))
      end do
    end if

    ierr = MSSPEC_OK
  end subroutine compute_renorm_coeffs

  subroutine solve_tau_se_re(clu, tmat, tg_mat, offsets, lf1, lf2, n_scat, c_ren, tau_out, ierr)
    ! Unified Series Expansion (SE) and Renormalized Expansion (RE) solver on the
    ! absorber block columns ONLY:
    !   X_0 = E_0,  X_s = (T*G) * X_{s-1},  X_sum = sum_{s=0}^{n_scat} c_ren(s) * X_s
    !   TAU(lin_k, lin_f, k_at) = X_sum(row_k, col_f) * t_{lf}^{(0)}
    ! Eliminates the 4,300-line legacy SE/RE duplication.
    type(cluster_t), intent(in) :: clu
    type(tmatrix_t), intent(in) :: tmat
    complex(wp), intent(in) :: tg_mat(:, :)
    integer(i32), intent(in) :: offsets(:)
    integer(i32), intent(in) :: lf1, lf2, n_scat
    complex(wp), intent(in) :: c_ren(0:n_scat)
    complex(wp), allocatable, intent(out) :: tau_out(:, :, :)
    integer(i32), intent(out) :: ierr

    integer(i32) :: n_tot, nat, abs_idx, abs_typ, lmax_g, nlm_g, nlm_f
    integer(i32) :: lf, mf, idx_f, col_rhs, s, k_at, k_typ, lk_max, nlm_k, row0, alloc_stat
    complex(wp), allocatable :: x_curr(:, :), x_next(:, :), x_sum(:, :)
    complex(wp) :: tl_0

    nat = clu%n_atoms
    n_tot = size(tg_mat, 1)
    abs_idx = clu%absorber_idx
    abs_typ = clu%atom_type(abs_idx)
    lmax_g = tmat%lmax_global
    nlm_g = (lmax_g + 1_i32) * (lmax_g + 1_i32)
    nlm_f = (lf2 + 1_i32) * (lf2 + 1_i32)

    if (lf1 < 0_i32 .or. lf2 < lf1 .or. lf2 > tmat%lmax_type(abs_typ) .or. n_scat < 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    col_rhs = 0_i32
    do lf = lf1, lf2
      col_rhs = col_rhs + (2_i32 * lf + 1_i32)
    end do

    allocate(x_curr(n_tot, col_rhs), x_next(n_tot, col_rhs), x_sum(n_tot, col_rhs), &
             tau_out(nlm_g, nlm_f, nat), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if

    x_curr = C_ZERO
    col_rhs = 0_i32
    do lf = lf1, lf2
      do mf = -lf, lf
        idx_f = lf * (lf + 1_i32) + mf + 1_i32
        col_rhs = col_rhs + 1_i32
        x_curr(offsets(abs_idx) + idx_f - 1_i32, col_rhs) = C_ONE
      end do
    end do
    x_sum = c_ren(0) * x_curr

    do s = 1_i32, n_scat
      call zgemm('N', 'N', n_tot, col_rhs, n_tot, C_ONE, tg_mat, n_tot, &
                 x_curr, n_tot, C_ZERO, x_next, n_tot)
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
          row0 = offsets(k_at)
          tau_out(1:nlm_k, idx_f, k_at) = x_sum(row0:row0 + nlm_k - 1_i32, col_rhs) * tl_0
        end do
      end do
    end do

    ierr = MSSPEC_OK
  end subroutine solve_tau_se_re

end module spec_tau_se_re
