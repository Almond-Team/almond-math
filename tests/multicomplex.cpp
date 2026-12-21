#include "almond/math/calculus/multicomplex_step.hpp"
#include "almond/math/calculus/refinement.hpp"
#include "almond/math/linalg/quaternion.hpp"
#include "almond/math/numbers/multicomplex_functions.hpp"

namespace
{
	using namespace almond::math;
	using namespace numbers;
	using Z = Multicomplex<double, 2>;
	static_assert(std::same_as<Multicomplex<double, 1>, Complex<double>>);
	static_assert(!mc::Value<linalg::Quat<float>>);
	static_assert(sizeof(Multicomplex<float, 4>) == 16 * sizeof(float));
	static_assert(sizeof(Z) == 4 * sizeof(double));
	constexpr auto i = mc::basis<1, Z>(), j = mc::basis<2, Z>(), ij = mc::basis<3, Z>(), one = mc::embed<2>(1.);
	static_assert(i * j == j * i && j * i == ij && ij * ij == one && i * i == -one && j * j == -one);
	static_assert(mc::conjugate<2>(ij) == -ij && mc::conjugate<3>(ij) == ij);
	static_assert(mc::component<1>(i) == 1 && mc::component<3>(ij) == 1);
	static_assert(mc::embed<2>(Complex<double>{0, 1}) == i);
} // namespace

auto multicomplex() -> bool
{

	for (const auto factor : {one + ij, one - ij})
	{
		const auto invalid = try_inverse(factor);
		if (factor == Z{} || invalid || invalid.error() != NumericError::zero_divisor || try_powi(factor, -1))
			return false;
	}
	if ((one + ij) * (one - ij) != Z{})
		return false;
	const auto regular = one + i;
	const auto reciprocal = try_inverse(regular);
	if (!reciprocal || *reciprocal * regular != one || regular * *reciprocal != one ||
	    try_powi(regular, -1) != reciprocal || try_powi(j, 2) != -one ||
	    try_powi(j, std::numeric_limits<int>::min()) != one || mc::try_divide(regular * ij, regular) != ij)
		return false;
	const auto small = mc::embed<2>(std::numeric_limits<double>::denorm_min());
	const auto large = mc::embed<2>(std::numeric_limits<double>::max());
	const auto bad = try_inverse(small);
	const auto nan = try_inverse(mc::embed<2>(std::numeric_limits<double>::quiet_NaN()));
	if (bad || bad.error() != NumericError::out_of_range || nan || nan.error() != NumericError::non_finite ||
	    mc::try_divide(small, small) != one || mc::try_divide(large, large) != one || mc::try_divide(small, large))
		return false;

	const auto near = [](Z z)
	{
		return std::abs(z.real.real) + std::abs(z.real.imaginary) + std::abs(z.imaginary.real) +
		           std::abs(z.imaginary.imaginary) <
		       1e-13;
	};
	const Complex<double> c{1., .125};
	if (mc::try_log(c, {}) != try_log(c) || mc::try_sqrt(c, {}) != try_sqrt(c))
		return false;
	const Z z{c, {.25, -.0625}};
	for (auto branches : {mc::Branches<Z>{}, mc::Branches<Z>{{1, -2}}})
	{
		auto log = mc::try_log(z, branches), root = mc::try_sqrt(z, branches);
		if (!log || !root || !near(*root * *root - z))
			return false;
		auto recover = try_exp(*log);
		if (!recover || !near(*recover - z))
			return false;
	}
	const auto flipped = mc::try_sqrt(one, {{1, 0}});
	if (!flipped || *flipped != ij || mc::try_log(one + ij, {}) || mc::try_sqrt(one + ij, {}) ||
	    mc::try_sqrt(-one, {}) || mc::try_log(-one, {}) || !mc::try_log(-one, {{}, mc::Domain::boundary_value}))
		return false;
	const auto s = try_sin(z), r = try_cos(z);
	if (!s || !r || !near(*s * *s + *r * *r - one))
		return false;
	const auto small_step = try_sin(Z{{1., 0.}, {0x1p-90, 0.}});
	if (!small_step || std::abs(small_step->imaginary.real * 0x1p90 - std::cos(1.)) > 1.e-14)
		return false;

	using namespace calculus;
	constexpr auto analytic = Continuation::analytic;
	constexpr double h = 1. / 16;
	const auto p = at(2., 3.);
	const auto fn = [](auto x, auto y)
	{
		return x * x * y;
	};
	const auto second = multicomplex_partial<0, 1>(fn, p, std::array{h, h}, analytic);
	const auto third = multicomplex_partial<0, 0, 1>(fn, p, std::array{h, h, h}, analytic);
	const auto quartic = [](auto x, auto y)
	{
		return x * x * y * y;
	};
	const auto fourth = multicomplex_partial<1, 0, 1, 0>(quartic, p, std::array{h, h, h, h}, analytic);
	if (second.estimate != 4 || third.estimate != 2 || fourth.estimate != 4 ||
	    second.estimate != partial<0, 1>(fn, p) || third.estimate != partial<0, 0, 1>(fn, p) ||
	    fourth.estimate != partial<1, 0, 1, 0>(quartic, p) || fourth.steps[2] != h || fourth.evaluations != 1)
		return false;
	const auto mapped = multicomplex_step(
		[](auto x, auto y)
		{
			return linalg::make_vec(x * y, x * x);
		},
		p, std::array{along(1., 2.), along(3., 4.)}, std::array{h, h}, analytic);
	if (!mapped.estimate || (*mapped.estimate)[0] != 10 || (*mapped.estimate)[1] != 6)
		return false;
	const auto exponential = [](auto x)
	{
		return try_exp(x);
	};
	const auto first = multicomplex_partial<0>(exponential, at(1.), std::array{h}, analytic);
	const auto compare = complex_step(exponential, 1., h);
	if (!compare || first.estimate != *compare)
		return false;
	const auto high =
		multicomplex_partial<0, 0, 0, 0>(exponential, at(1.), std::array{1e-8, 1e-8, 1e-8, 1e-8}, analytic);
	if (!high.estimate || std::abs(*high.estimate - std::exp(1.)) > 1.e-13)
		return false;
	const auto cube = [](auto x)
	{
		return x * x * x;
	};
	for (double delta : {h, h / 2})
	{
		auto estimate = multicomplex_partial<0>(cube, at(1.), std::array{delta}, analytic);
		if (estimate.estimate != 3 - delta * delta)
			return false;
	}
	for (double delta : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
	{
		auto estimate = multicomplex_partial<0>(cube, at(1.), std::array{delta}, analytic);
		if (estimate.estimate || estimate.estimate.error() != DifferenceError::invalid_step ||
		    estimate.evaluations != 0)
			return false;
	}
	auto lost = multicomplex_partial<0, 1>(fn, p, std::array{1e-250, 1.e-250}, analytic);
	auto rejected = multicomplex_partial<0>(
		[](auto x)
		{
			return numbers::conjugate(x);
		},
		at(0.), std::array{h}, Continuation::unavailable);
	auto cut = multicomplex_partial<0, 0>(
		[](auto x)
		{
			return mc::try_log(x, {});
		},
		at(-1.), std::array{h, h}, analytic);
	if (lost.estimate || lost.estimate.error() != DifferenceError::collapsed || rejected.estimate ||
	    rejected.evaluations != 0 || cut.estimate || cut.estimate.error() != DifferenceError::domain ||
	    cut.evaluations != 1)
		return false;
	return mc::conjugate<1>(i + j) == j - i;
}
