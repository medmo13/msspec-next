module spec_eig
  use spec_kinds, only: wp, i32
  use spec_constants, only: C_ZERO, C_ONE
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC
  implicit none
  private

  public :: spectral_radius_power

  interface
    subroutine zgemv(trans, m, n, alpha, a, lda, x, incx, beta, y, incy)
      import :: wp, i32
      character(len=1), intent(in) :: trans
      integer(i32), intent(in) :: m, n, lda, incx, incy
      complex(wp), intent(in) :: alpha, beta
      complex(wp), intent(in) :: a(lda, *), x(*)
      complex(wp), intent(inout) :: y(*)
    end subroutine zgemv
  end interface

contains

  subroutine spectral_radius_power(tg_mat, max_iter, tol, rho_out, n_iter_out, ierr)
    ! Estimates the spectral radius rho(T*G) by power iteration with deterministic seed.
    complex(wp), intent(in) :: tg_mat(:, :)
    integer(i32), intent(in) :: max_iter
    real(wp), intent(in) :: tol
    real(wp), intent(out) :: rho_out
    integer(i32), intent(out) :: n_iter_out
    integer(i32), intent(out) :: ierr

    integer(i32) :: n, i, iter, alloc_stat
    real(wp) :: norm_v, rho_prev, rho_curr
    complex(wp), allocatable :: v(:), w(:)
    complex(wp) :: rayleigh

    n = size(tg_mat, 1)
    if (n <= 0_i32 .or. size(tg_mat, 2) /= n .or. max_iter <= 0_i32) then
      rho_out = 0.0_wp
      n_iter_out = 0_i32
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    allocate(v(n), w(n), stat=alloc_stat)
    if (alloc_stat /= 0) then
      rho_out = 0.0_wp
      n_iter_out = 0_i32
      ierr = MSSPEC_ERR_ALLOC
      return
    end if

    ! Deterministic non-uniform seed orthogonal to trivial symmetries
    do i = 1_i32, n
      v(i) = cmplx(1.0_wp / sqrt(real(n, wp)) * (1.0_wp + 0.1_wp * sin(real(i, wp))), &
                   0.05_wp * cos(real(2_i32 * i, wp)) / sqrt(real(n, wp)), kind=wp)
    end do
    norm_v = sqrt(sum(real(v * conjg(v), kind=wp)))
    v = v / norm_v

    rho_prev = 0.0_wp
    rho_curr = 0.0_wp
    n_iter_out = 0_i32
    do iter = 1_i32, max_iter
      call zgemv('N', n, n, C_ONE, tg_mat, n, v, 1_i32, C_ZERO, w, 1_i32)
      norm_v = sqrt(sum(real(w * conjg(w), kind=wp)))
      if (norm_v <= tiny(1.0_wp)) then
        rho_curr = 0.0_wp
        n_iter_out = iter
        exit
      end if
      rayleigh = sum(conjg(v) * w)
      rho_curr = abs(rayleigh)
      v = w / norm_v
      n_iter_out = iter
      if (iter > 1_i32 .and. abs(rho_curr - rho_prev) <= tol * max(1.0_wp, rho_curr)) exit
      rho_prev = rho_curr
    end do

    rho_out = rho_curr
    ierr = MSSPEC_OK
  end subroutine spectral_radius_power

end module spec_eig
