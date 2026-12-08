!! Thermodynamics of the Sherrington-Kirkpatrick model for the figure of
!! Section "The Sherrington-Kirkpatrick spin glass" of thermo_dos.tex.
!!
!!     H = - sum_{i<j} J_ij x_i x_j ,   J_ij ~ N(0, J^2/N) ,   J = 1 .
!!
!! Two modes:
!!
!!   fig_sk_mc mc   N n_samples n_therm n_meas seed   (parallel tempering)
!!   fig_sk_mc enum N n_samples seed                  (exact enumeration, N <= 30)
!!
!! Both write, for beta = 0.1, 0.2, ..., 4.0, the averages over the samples of
!! the energy per spin u, of the heat capacity per spin
!! c = beta^2 (<E^2> - <E>^2)/N, and (mc only) of <q^2> and of the
!! distribution P(q) of the overlap q = (1/N) sum_i x_i^(1) x_i^(2) of two
!! independent copies with the same couplings.
!!
!! The mc mode also writes the distribution of the local fields
!! h_i = |sum_j J_ij x_j| in configurations that are stable against the
!! reversal of every single spin (x_i sum_j J_ij x_j > 0 for all i). These
!! are obtained from the configurations at the lowest temperature, every
!! quench_every steps, by reversing unstable spins until none is left. The
!! lowest energy found in this way is written as an estimate of the lowest
!! level of the sample.
!!
!! The Monte Carlo kernel (Metropolis sweep with local fields maintained
!! incrementally, two copies per sample) follows skglass.f90; added are the
!! exchange of configurations between neighbouring temperatures (parallel
!! tempering), without which the copies do not equilibrate below T = 1, the
!! second moment of the energy, and a random-number generator with an explicit
!! state, so that the samples run in parallel.
!!
!! Test of equilibration: for Gaussian couplings an integration by parts gives
!! the identity  u = -(beta/2) (1 - [<q^2>])  at every N; both sides are
!! written.
!!
!! Build (from dos/): gfortran -O2 -fwrapv -fopenmp -Jbuild -o build/fig_sk_mc code/fig_sk.f90
!! The output (standard output) is kept as code/results/fig_sk_N<N>.txt.

module sk_thermo
  implicit none
  integer, parameter :: f64 = selected_real_kind(15), i64 = selected_int_kind(18)
  integer, parameter :: nb = 40
  integer, parameter :: nh = 80, quench_every = 200
  real(f64), parameter :: dh = 0.05_f64
  real(f64), parameter :: dbeta = 0.1_f64

  type :: Rng
     integer(i64) :: s(4)
  end type Rng

contains

  ! splitmix64, used for seeding only
  function splitmix(x) result(z)
    integer(i64), intent(inout) :: x
    integer(i64) :: z
    x = x + (-7046029254386353131_i64)
    z = x
    z = ieor(z, ishft(z, -30)) * (-4658895280553007687_i64)
    z = ieor(z, ishft(z, -27)) * (-7723592293110705685_i64)
    z = ieor(z, ishft(z, -31))
  end function splitmix

  subroutine rngSeed(r, seed, stream)
    type(Rng), intent(out) :: r
    integer, intent(in) :: seed, stream
    integer(i64) :: x
    integer :: k
    x = int(seed, i64) * 1000003_i64 + int(stream, i64)
    do k = 1, 4
       r%s(k) = splitmix(x)
    end do
  end subroutine rngSeed

  ! xoshiro256+ ; uniform deviate in [0,1)
  function uniform(r) result(u)
    type(Rng), intent(inout) :: r
    real(f64) :: u
    integer(i64) :: res, t
    res = r%s(1) + r%s(4)
    t = ishft(r%s(2), 17)
    r%s(3) = ieor(r%s(3), r%s(1))
    r%s(4) = ieor(r%s(4), r%s(2))
    r%s(2) = ieor(r%s(2), r%s(3))
    r%s(1) = ieor(r%s(1), r%s(4))
    r%s(3) = ieor(r%s(3), t)
    r%s(4) = ishftc(r%s(4), 45)
    u = real(ishft(res, -11), f64) * (1.0_f64 / 9007199254740992.0_f64)
  end function uniform

  subroutine drawCouplings(r, n, coupling)
    type(Rng), intent(inout) :: r
    integer, intent(in) :: n
    real(f64), intent(out) :: coupling(n, n)
    real(f64), parameter :: two_pi = 6.283185307179586_f64
    real(f64) :: u1, u2, scale
    integer :: i, j
    scale = 1.0_f64 / sqrt(real(n, f64))
    coupling = 0.0_f64
    do i = 1, n
       do j = i + 1, n
          u1 = max(uniform(r), 1e-300_f64)
          u2 = uniform(r)
          coupling(i, j) = scale * sqrt(-2.0_f64 * log(u1)) * cos(two_pi * u2)
          coupling(j, i) = coupling(i, j)
       end do
    end do
  end subroutine drawCouplings

  ! One Metropolis sweep; dE = 2 x_i h_i with h_i = sum_j J_ij x_j.
  subroutine sweep(r, n, beta, coupling, spins, fields, energy)
    type(Rng), intent(inout) :: r
    integer, intent(in) :: n
    real(f64), intent(in) :: beta, coupling(n, n)
    integer, intent(inout) :: spins(n)
    real(f64), intent(inout) :: fields(n), energy
    integer :: i
    real(f64) :: dE
    logical :: flip
    do i = 1, n
       dE = 2.0_f64 * spins(i) * fields(i)
       if (dE <= 0.0_f64) then
          flip = .true.
       else
          flip = uniform(r) < exp(-beta * dE)
       end if
       if (flip) then
          fields = fields - 2.0_f64 * spins(i) * coupling(:, i)
          spins(i) = -spins(i)
          energy = energy + dE
       end if
    end do
  end subroutine sweep

  ! Reversal of unstable spins until the configuration is stable against the
  ! reversal of every single spin. The energy decreases at every reversal.
  subroutine quench(n, coupling, spins, fields, energy)
    integer, intent(in) :: n
    real(f64), intent(in) :: coupling(n, n)
    integer, intent(inout) :: spins(n)
    real(f64), intent(inout) :: fields(n), energy
    integer :: i
    logical :: changed
    do
       changed = .false.
       do i = 1, n
          if (spins(i) * fields(i) < 0.0_f64) then
             energy = energy + 2.0_f64 * spins(i) * fields(i)
             fields = fields - 2.0_f64 * spins(i) * coupling(:, i)
             spins(i) = -spins(i)
             changed = .true.
          end if
       end do
       if (.not. changed) exit
    end do
  end subroutine quench

  ! Parallel tempering for one sample. Returns the thermal averages of E, E^2,
  ! q^2 and the histogram of q at each beta, and the exchange rates.
  subroutine sampleMC(n, n_therm, n_meas, seed, stream, e1, e2, q2, hist, rate, hfld, e_min)
    integer, intent(in) :: n, n_therm, n_meas, seed, stream
    real(f64), intent(out) :: e1(nb), e2(nb), q2(nb), hist(0:n, nb), rate(nb - 1)
    real(f64), intent(out) :: hfld(0:nh - 1), e_min

    type(Rng) :: r
    real(f64), allocatable :: fq(:)
    integer, allocatable :: sq(:)
    real(f64) :: eq
    integer :: n_quench, j
    real(f64), allocatable :: coupling(:, :), fields(:, :, :)
    integer, allocatable :: spins(:, :, :)
    real(f64) :: energy(nb, 2), beta(nb), e, q
    integer :: slot(nb, 2), k, c, i, step, tmp, ov
    integer(i64) :: n_try, n_acc(nb - 1)

    allocate(coupling(n, n), fields(n, nb, 2), spins(n, nb, 2), fq(n), sq(n))
    hfld = 0; e_min = huge(1.0_f64); n_quench = 0
    call rngSeed(r, seed, stream)
    call drawCouplings(r, n, coupling)
    do k = 1, nb
       beta(k) = dbeta * k
    end do
    do c = 1, 2
       do k = 1, nb
          slot(k, c) = k
          do i = 1, n
             spins(i, k, c) = merge(1, -1, uniform(r) > 0.5_f64)
          end do
          fields(:, k, c) = matmul(coupling, real(spins(:, k, c), f64))
          energy(k, c) = -0.5_f64 * sum(spins(:, k, c) * fields(:, k, c))
       end do
    end do

    e1 = 0; e2 = 0; q2 = 0; hist = 0; n_acc = 0; n_try = 0
    do step = 1, n_therm + n_meas
       do c = 1, 2
          do k = 1, nb
             call sweep(r, n, beta(k), coupling, spins(:, slot(k, c), c), &
                  fields(:, slot(k, c), c), energy(slot(k, c), c))
          end do
          ! exchange of the configurations at neighbouring temperatures
          do k = 1 + mod(step, 2), nb - 1, 2
             e = (beta(k + 1) - beta(k)) &
                  * (energy(slot(k + 1, c), c) - energy(slot(k, c), c))
             if (step > n_therm) n_try = n_try + 1
             if (e >= 0.0_f64 .or. uniform(r) < exp(e)) then
                tmp = slot(k, c); slot(k, c) = slot(k + 1, c); slot(k + 1, c) = tmp
                if (step > n_therm) n_acc(k) = n_acc(k) + 1
             end if
          end do
       end do
       if (step <= n_therm) cycle
       do k = 1, nb
          do c = 1, 2
             e = energy(slot(k, c), c)
             e1(k) = e1(k) + 0.5_f64 * e
             e2(k) = e2(k) + 0.5_f64 * e * e
          end do
          ov = sum(spins(:, slot(k, 1), 1) * spins(:, slot(k, 2), 2))
          q = real(ov, f64) / n
          q2(k) = q2(k) + q * q
          hist((ov + n) / 2, k) = hist((ov + n) / 2, k) + 1.0_f64
       end do
       if (mod(step, quench_every) == 0) then
          do c = 1, 2
             sq = spins(:, slot(nb, c), c)
             fq = fields(:, slot(nb, c), c)
             eq = energy(slot(nb, c), c)
             call quench(n, coupling, sq, fq, eq)
             e_min = min(e_min, eq)
             n_quench = n_quench + 1
             do i = 1, n
                j = int(abs(fq(i)) / dh)
                if (j < nh) hfld(j) = hfld(j) + 1.0_f64
             end do
          end do
       end if
    end do
    hfld = hfld / (max(n_quench, 1) * real(n, f64) * dh)
    e1 = e1 / n_meas; e2 = e2 / n_meas; q2 = q2 / n_meas; hist = hist / n_meas
    ! each pair of neighbours is tried on every second step, in both copies
    rate = real(n_acc, f64) / max(real(n_meas, f64), 1.0_f64)
    deallocate(coupling, fields, spins, fq, sq)
  end subroutine sampleMC

  ! Exact enumeration of the 2^(n-1) configurations with x_n = +1 (the energy
  ! is even in x) in the order of the Gray code. Returns <E>, <E^2> at each
  ! beta and the lowest energy.
  subroutine sampleEnum(n, seed, stream, e1, e2, e_min)
    integer, intent(in) :: n, seed, stream
    real(f64), intent(out) :: e1(nb), e2(nb), e_min

    type(Rng) :: r
    real(f64), allocatable :: coupling(:, :), fields(:)
    integer, allocatable :: spins(:)
    real(f64) :: energy, z(nb), w, beta(nb), e_ref
    integer(i64) :: g, n_conf
    integer :: i, k, pass

    allocate(coupling(n, n), fields(n), spins(n))
    call rngSeed(r, seed, stream)
    call drawCouplings(r, n, coupling)
    do k = 1, nb
       beta(k) = dbeta * k
    end do
    n_conf = ishft(1_i64, n - 1)
    e_min = huge(1.0_f64)
    e_ref = 0.0_f64
    ! first pass: lowest energy; second pass: sums with weights relative to it
    do pass = 1, 2
       spins = 1
       fields = matmul(coupling, real(spins, f64))
       energy = -0.5_f64 * sum(spins * fields)
       z = 0; e1 = 0; e2 = 0
       do g = 1, n_conf
          if (pass == 1) then
             e_min = min(e_min, energy)
          else
             do k = 1, nb
                w = exp(-beta(k) * (energy - e_ref))
                z(k) = z(k) + w
                e1(k) = e1(k) + w * energy
                e2(k) = e2(k) + w * energy * energy
             end do
          end if
          if (g == n_conf) exit
          i = trailz(g) + 1
          energy = energy + 2.0_f64 * spins(i) * fields(i)
          fields = fields - 2.0_f64 * spins(i) * coupling(:, i)
          spins(i) = -spins(i)
       end do
       e_ref = e_min
    end do
    e1 = e1 / z; e2 = e2 / z
    deallocate(coupling, fields, spins)
  end subroutine sampleEnum

end module sk_thermo


program fig_sk
  use sk_thermo
  implicit none
  character(len=32) :: mode, arg
  integer :: n, n_samples, n_therm, n_meas, seed, s, k, m
  real(f64), allocatable :: hist(:, :), h(:, :)
  real(f64) :: e1(nb), e2(nb), q2(nb), rate(nb - 1), e_min, hf(0:nh - 1), hfld(0:nh - 1)
  real(f64) :: u(nb), u_sq(nb), cv(nb), cv_sq(nb), qq(nb), rr(nb - 1)
  real(f64) :: e0, e0_sq, beta, x, y
  logical :: mc

  call get_command_argument(1, mode)
  mc = trim(mode) == 'mc'
  call get_command_argument(2, arg); read(arg, *) n
  call get_command_argument(3, arg); read(arg, *) n_samples
  n_therm = 0; n_meas = 0
  if (mc) then
     call get_command_argument(4, arg); read(arg, *) n_therm
     call get_command_argument(5, arg); read(arg, *) n_meas
     call get_command_argument(6, arg); read(arg, *) seed
  else
     call get_command_argument(4, arg); read(arg, *) seed
  end if

  allocate(hist(0:n, nb), h(0:n, nb))
  u = 0; u_sq = 0; cv = 0; cv_sq = 0; qq = 0; rr = 0; hist = 0
  e0 = 0; e0_sq = 0; hfld = 0

  !$omp parallel do schedule(dynamic) default(shared) &
  !$omp   private(s, e1, e2, q2, h, rate, e_min, k, x, y, hf)
  do s = 1, n_samples
     if (mc) then
        call sampleMC(n, n_therm, n_meas, seed, s, e1, e2, q2, h, rate, hf, e_min)
     else
        call sampleEnum(n, seed, s, e1, e2, e_min)
        q2 = 0; h = 0; rate = 0; hf = 0
     end if
     !$omp critical
     do k = 1, nb
        x = e1(k) / n
        y = (dbeta * k) ** 2 * (e2(k) - e1(k) ** 2) / n
        u(k) = u(k) + x; u_sq(k) = u_sq(k) + x * x
        cv(k) = cv(k) + y; cv_sq(k) = cv_sq(k) + y * y
     end do
     qq = qq + q2; rr = rr + rate; hist = hist + h; hfld = hfld + hf
     e0 = e0 + e_min / n; e0_sq = e0_sq + (e_min / n) ** 2
     !$omp end critical
  end do
  !$omp end parallel do

  m = n_samples
  u = u / m; cv = cv / m; qq = qq / m; rr = rr / m; hist = hist / m
  u_sq = sqrt(max(u_sq / m - u ** 2, 0.0_f64) / max(m - 1, 1))
  cv_sq = sqrt(max(cv_sq / m - cv ** 2, 0.0_f64) / max(m - 1, 1))

  write(*, '(a,a,4(a,i0))') '# mode ', trim(mode), ' N ', n, ' samples ', m, &
       ' therm ', n_therm, ' meas ', n_meas
  e0 = e0 / m
  write(*, '(a,2f12.6)') '# e_min mean, error: ', e0, &
       sqrt(max(e0_sq / m - e0 ** 2, 0.0_f64) / max(m - 1, 1))
  write(*, '(a)') '# beta  u  err_u  c  err_c  q2  -(beta/2)(1-q2)  exchange_rate'
  do k = 1, nb
     beta = dbeta * k
     x = 0
     if (k < nb) x = rr(k)
     write(*, '(f6.2,7f12.6)') beta, u(k), u_sq(k), cv(k), cv_sq(k), qq(k), &
          -0.5_f64 * beta * (1.0_f64 - qq(k)), x
  end do
  if (mc) then
     write(*, '(a)') '# P(q): one line per beta, bins q = (2j - N)/N, j = 0..N'
     do k = 1, nb
        write(*, '(a,f6.2,*(es12.4))') 'P ', dbeta * k, hist(:, k)
     end do
     write(*, '(a,f6.3)') '# local fields of the stable configurations: h, density; bin width ', dh
     do k = 0, nh - 1
        write(*, '(a,f8.4,es14.5)') 'H ', (k + 0.5_f64) * dh, hfld(k) / m
     end do
  end if
end program fig_sk
