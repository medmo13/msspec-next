module spec_math
  use spec_kinds, only: wp, i32
  use spec_constants, only: PI, SQRT4PI_INV, C_I, C_ZERO, C_ONE
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC, MSSPEC_ERR_NUMERIC
  implicit none
  private

  public :: ylm_all
  public :: sph_hankel1
  public :: wigner_d
  public :: wigner_3j
  public :: gaunt_coeff
  public :: snell_refract
  public :: gauss_legendre
  public :: normalized_plm_row

  interface
    subroutine zheev(jobz, uplo, n, a, lda, w, work, lwork, rwork, info)
      import :: wp, i32
      character(len=1), intent(in) :: jobz, uplo
      integer(i32), intent(in) :: n, lda, lwork
      complex(wp), intent(inout) :: a(lda, *)
      real(wp), intent(out) :: w(*)
      complex(wp), intent(inout) :: work(*)
      real(wp), intent(out) :: rwork(*)
      integer(i32), intent(out) :: info
    end subroutine zheev
  end interface

contains

  pure subroutine normalized_plm_row(lmax, x, sx, plm, ierr)
    ! Computes normalized associated Legendre functions Pbar_l^m(x) including
    ! Condon-Shortley phase (-1)^m and 1/sqrt(4*pi) factor for 0 <= m <= l <= lmax.
    ! Exact at poles (sx = 0) with no artificial angle snapping and no factorials.
    integer(i32), intent(in) :: lmax
    real(wp), intent(in) :: x, sx
    real(wp), intent(out) :: plm(0:lmax, 0:lmax)
    integer(i32), intent(out) :: ierr

    integer(i32) :: l, m
    real(wp) :: f_curr, f_prev

    ierr = MSSPEC_OK
    plm = 0.0_wp
    plm(0, 0) = SQRT4PI_INV

    do m = 1_i32, lmax
      plm(m, m) = -sqrt(real(2_i32 * m + 1_i32, wp) / real(2_i32 * m, wp)) * sx * plm(m - 1_i32, m - 1_i32)
    end do

    do m = 0_i32, lmax - 1_i32
      plm(m + 1_i32, m) = x * sqrt(real(2_i32 * m + 3_i32, wp)) * plm(m, m)
    end do

    do m = 0_i32, lmax - 2_i32
      do l = m + 2_i32, lmax
        f_curr = sqrt(real(4_i32 * l * l - 1_i32, wp) / real(l * l - m * m, wp))
        f_prev = sqrt(real((l - 1_i32) * (l - 1_i32) - m * m, wp) / &
                      real(4_i32 * (l - 1_i32) * (l - 1_i32) - 1_i32, wp))
        plm(l, m) = f_curr * (x * plm(l - 1_i32, m) - f_prev * plm(l - 2_i32, m))
      end do
    end do
  end subroutine normalized_plm_row

  subroutine ylm_all(lmax, theta, phi, ylm, ierr)
    ! Computes Y_l^m(theta, phi) with Condon-Shortley phase matching
    ! scipy.special.sph_harm_y(l, m, theta, phi).
    ! Packed output index: lm = l*(l+1) + m + 1 (1-based), length (lmax+1)^2.
    integer(i32), intent(in) :: lmax
    real(wp), intent(in) :: theta, phi
    complex(wp), intent(out) :: ylm(:)
    integer(i32), intent(out) :: ierr

    integer(i32) :: l, m, idx_pos, idx_neg, nlm, alloc_stat
    real(wp) :: x, sx, sgn
    real(wp), allocatable :: plm(:, :)
    complex(wp), allocatable :: eim(:)

    if (lmax < 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    nlm = (lmax + 1_i32) * (lmax + 1_i32)
    if (size(ylm) < nlm) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    allocate(plm(0:lmax, 0:lmax), eim(0:lmax), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if

    x = cos(theta)
    sx = sin(theta)
    if (abs(sx) < 1.0e-15_wp) sx = 0.0_wp
    ! Clamp x slightly only if cosine exceeds 1 due to rounding
    if (x > 1.0_wp) x = 1.0_wp
    if (x < -1.0_wp) x = -1.0_wp

    call normalized_plm_row(lmax, x, sx, plm, ierr)
    if (ierr /= MSSPEC_OK) return

    eim(0) = C_ONE
    if (lmax >= 1_i32) then
      do m = 1_i32, lmax
        eim(m) = cmplx(cos(real(m, wp) * phi), sin(real(m, wp) * phi), kind=wp)
      end do
    end if

    do l = 0_i32, lmax
      ylm(l * (l + 1_i32) + 1_i32) = cmplx(plm(l, 0), 0.0_wp, kind=wp)
      sgn = -1.0_wp
      do m = 1_i32, l
        idx_pos = l * (l + 1_i32) + m + 1_i32
        idx_neg = l * (l + 1_i32) - m + 1_i32
        ylm(idx_pos) = plm(l, m) * eim(m)
        ylm(idx_neg) = sgn * conjg(ylm(idx_pos))
        sgn = -sgn
      end do
    end do

    ierr = MSSPEC_OK
  end subroutine ylm_all

  pure subroutine sph_hankel1(lmax, z, h, ierr)
    ! Computes complex spherical Hankel functions of the first kind:
    !   h_l^(1)(z) = j_l(z) + i * y_l(z),  for l = 0 .. lmax.
    ! Upward recurrence is stable for h_l^(1)(z) for Re(z) > 0, Im(z) >= 0.
    integer(i32), intent(in) :: lmax
    complex(wp), intent(in) :: z
    complex(wp), intent(out) :: h(:)
    integer(i32), intent(out) :: ierr

    integer(i32) :: l
    complex(wp) :: expiz, invz

    if (lmax < 0_i32 .or. size(h) < lmax + 1_i32 .or. abs(z) <= tiny(1.0_wp)) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    expiz = exp(C_I * z)
    invz = C_ONE / z
    h(1) = -C_I * expiz * invz
    if (lmax >= 1_i32) then
      h(2) = (-C_ONE - C_I * invz) * expiz * invz
    end if
    do l = 2_i32, lmax
      h(l + 1_i32) = real(2_i32 * l - 1_i32, wp) * invz * h(l) - h(l - 1_i32)
    end do

    ierr = MSSPEC_OK
  end subroutine sph_hankel1

  subroutine wigner_d(l, beta, dmat, ierr)
    ! Computes the real Wigner small-d matrix d^l_{m',m}(beta) = <l,m'|exp(-i*beta*J_y)|l,m>
    ! with row/col index 1..2*l+1 corresponding to m = -l .. +l.
    ! Uses exact Hermitian diagonalization of J_y via LAPACK ZHEEV: zero factorial
    ! overflow, zero alternating-sum cancellation, machine-precision unitarity.
    integer(i32), intent(in) :: l
    real(wp), intent(in) :: beta
    real(wp), intent(out) :: dmat(:, :)
    integer(i32), intent(out) :: ierr

    integer(i32) :: n, i, j, k, lwork, info, alloc_stat
    real(wp) :: m_val, c_val
    real(wp), allocatable :: evals(:), rwork(:)
    complex(wp), allocatable :: jy(:, :), work(:), phase(:), tmp(:, :), res_c(:, :)

    if (l < 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    n = 2_i32 * l + 1_i32
    if (size(dmat, 1) < n .or. size(dmat, 2) < n) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    if (l == 0_i32) then
      dmat(1, 1) = 1.0_wp
      ierr = MSSPEC_OK
      return
    end if

    lwork = max(1_i32, 2_i32 * n - 1_i32)
    allocate(jy(n, n), evals(n), rwork(max(1_i32, 3_i32 * n - 2_i32)), &
             work(lwork), phase(n), tmp(n, n), res_c(n, n), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if

    jy = C_ZERO
    do i = 1_i32, n - 1_i32
      m_val = real(-l + (i - 1_i32), wp)
      c_val = 0.5_wp * sqrt(real(l * (l + 1_i32), wp) - m_val * (m_val + 1.0_wp))
      ! (J_y)_{m+1, m} = -i * c_val,  (J_y)_{m, m+1} = +i * c_val
      jy(i + 1_i32, i) = cmplx(0.0_wp, -c_val, kind=wp)
      jy(i, i + 1_i32) = cmplx(0.0_wp, c_val, kind=wp)
    end do

    call zheev('V', 'U', n, jy, n, evals, work, lwork, rwork, info)
    if (info /= 0_i32) then
      ierr = MSSPEC_ERR_NUMERIC
      return
    end if

    do k = 1_i32, n
      phase(k) = cmplx(cos(-beta * evals(k)), sin(-beta * evals(k)), kind=wp)
    end do

    do k = 1_i32, n
      do i = 1_i32, n
        tmp(i, k) = jy(i, k) * phase(k)
      end do
    end do

    res_c = matmul(tmp, conjg(transpose(jy)))
    do j = 1_i32, n
      do i = 1_i32, n
        dmat(i, j) = real(res_c(i, j), kind=wp)
      end do
    end do

    ierr = MSSPEC_OK
  end subroutine wigner_d

  pure function log_fact(n) result(val)
    integer(i32), intent(in) :: n
    real(wp) :: val
    val = log_gamma(real(n + 1_i32, wp))
  end function log_fact

  pure function wigner_3j(l1, l2, l3, m1, m2, m3) result(val)
    ! Computes Wigner 3j symbol (l1 l2 l3 / m1 m2 m3) via log-gamma Racah sum.
    integer(i32), intent(in) :: l1, l2, l3, m1, m2, m3
    real(wp) :: val

    integer(i32) :: t, tmin, tmax
    real(wp) :: pref_log, denom_log, sgn, sum_val

    val = 0.0_wp
    if (l1 < 0_i32 .or. l2 < 0_i32 .or. l3 < 0_i32) return
    if (abs(m1) > l1 .or. abs(m2) > l2 .or. abs(m3) > l3) return
    if (m1 + m2 + m3 /= 0_i32) return
    if (l3 < abs(l1 - l2) .or. l3 > l1 + l2) return

    tmin = max(0_i32, l2 - l3 - m1, l1 - l3 + m2)
    tmax = min(l1 + l2 - l3, l1 - m1, l2 + m2)
    if (tmin > tmax) return

    pref_log = 0.5_wp * (log_fact(l1 + l2 - l3) + log_fact(l1 - l2 + l3) + &
                         log_fact(-l1 + l2 + l3) - log_fact(l1 + l2 + l3 + 1_i32) + &
                         log_fact(l1 + m1) + log_fact(l1 - m1) + &
                         log_fact(l2 + m2) + log_fact(l2 - m2) + &
                         log_fact(l3 + m3) + log_fact(l3 - m3))

    sum_val = 0.0_wp
    do t = tmin, tmax
      denom_log = log_fact(t) + log_fact(l3 - l2 + t + m1) + &
                  log_fact(l3 - l1 + t - m2) + log_fact(l1 + l2 - l3 - t) + &
                  log_fact(l1 - t - m1) + log_fact(l2 - t + m2)
      if (mod(t, 2_i32) == 0_i32) then
        sgn = 1.0_wp
      else
        sgn = -1.0_wp
      end if
      sum_val = sum_val + sgn * exp(pref_log - denom_log)
    end do

    if (mod(abs(l1 - l2 - m3), 2_i32) == 0_i32) then
      val = sum_val
    else
      val = -sum_val
    end if
  end function wigner_3j

  pure subroutine gauss_legendre(n, nodes, weights)
    ! Computes n-point Gauss-Legendre nodes and weights on [-1, 1] via Newton iteration.
    integer(i32), intent(in) :: n
    real(wp), intent(out) :: nodes(n), weights(n)

    integer(i32) :: i, j, m, iter
    real(wp) :: z, z1, p1, p2, p3, pp

    m = (n + 1_i32) / 2_i32
    do i = 1_i32, m
      z = cos(PI * (real(i, wp) - 0.25_wp) / (real(n, wp) + 0.5_wp))
      do iter = 1_i32, 100_i32
        p1 = 1.0_wp
        p2 = 0.0_wp
        do j = 1_i32, n
          p3 = p2
          p2 = p1
          p1 = (real(2_i32 * j - 1_i32, wp) * z * p2 - real(j - 1_i32, wp) * p3) / real(j, wp)
        end do
        pp = real(n, wp) * (z * p1 - p2) / (z * z - 1.0_wp)
        z1 = z
        z = z1 - p1 / pp
        if (abs(z - z1) <= 1.0e-15_wp) exit
      end do
      nodes(i) = -z
      nodes(n + 1_i32 - i) = z
      weights(i) = 2.0_wp / ((1.0_wp - z * z) * pp * pp)
      weights(n + 1_i32 - i) = weights(i)
    end do
  end subroutine gauss_legendre

  pure function gaunt_coeff(l1, m1, l2, m2, l3, m3) result(val)
    ! Computes Gaunt integral G(l1,m1; l2,m2; l3,m3) = int Y_{l1,m1}^* Y_{l2,m2} Y_{l3,m3} dOmega.
    ! Uses exact Gauss-Legendre quadrature on [-1, 1] of degree <= l1+l2+l3 so there is
    ! zero factorial overflow and zero Racah alternating-sum cancellation up to large L.
    integer(i32), intent(in) :: l1, m1, l2, m2, l3, m3
    real(wp) :: val

    integer(i32) :: lmax, ng, i, am1, am2, am3, err_dummy
    real(wp) :: sgn, x, sx, acc
    real(wp), allocatable :: nodes(:), weights(:), plm(:, :)

    val = 0.0_wp
    if (l1 < 0_i32 .or. l2 < 0_i32 .or. l3 < 0_i32) return
    if (abs(m1) > l1 .or. abs(m2) > l2 .or. abs(m3) > l3) return
    if (m1 /= m2 + m3) return
    if (l3 < abs(l1 - l2) .or. l3 > l1 + l2) return
    if (mod(l1 + l2 + l3, 2_i32) /= 0_i32) return

    am1 = abs(m1)
    am2 = abs(m2)
    am3 = abs(m3)
    lmax = max(l1, l2, l3)
    ng = (l1 + l2 + l3) / 2_i32 + 1_i32

    allocate(nodes(ng), weights(ng), plm(0:lmax, 0:lmax))
    call gauss_legendre(ng, nodes, weights)

    acc = 0.0_wp
    do i = 1_i32, ng
      x = nodes(i)
      sx = sqrt(max(0.0_wp, 1.0_wp - x * x))
      call normalized_plm_row(lmax, x, sx, plm, err_dummy)
      acc = acc + weights(i) * plm(l1, am1) * plm(l2, am2) * plm(l3, am3)
    end do

    ! Account for P_l^{-m} = (-1)^m P_l^{m} (since normalized_plm_row uses |m| and CS phase)
    sgn = 1.0_wp
    if (m1 < 0_i32 .and. mod(am1, 2_i32) /= 0_i32) sgn = -sgn
    if (m2 < 0_i32 .and. mod(am2, 2_i32) /= 0_i32) sgn = -sgn
    if (m3 < 0_i32 .and. mod(am3, 2_i32) /= 0_i32) sgn = -sgn

    ! Multiply by 2*pi for azimuthal integral (since m1 = m2 + m3 cancels e^{i m phi})
    val = sgn * (2.0_wp * PI) * acc
  end function gaunt_coeff

  pure subroutine snell_refract(theta_ext, e_kin, v_int, theta_int, ierr)
    ! Surface refraction of outgoing electron angle (radians):
    !   sin(theta_int) = sqrt(e_kin / (e_kin + v_int)) * sin(theta_ext)
    real(wp), intent(in) :: theta_ext, e_kin, v_int
    real(wp), intent(out) :: theta_int
    integer(i32), intent(out) :: ierr

    real(wp) :: denom, s_int

    denom = e_kin + v_int
    if (e_kin <= 0.0_wp .or. denom <= 0.0_wp) then
      theta_int = 0.0_wp
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    s_int = sqrt(e_kin / denom) * sin(theta_ext)
    if (abs(s_int) > 1.0_wp) then
      theta_int = 0.0_wp
      ierr = MSSPEC_ERR_NUMERIC
      return
    end if

    theta_int = asin(s_int)
    ierr = MSSPEC_OK
  end subroutine snell_refract

end module spec_math
