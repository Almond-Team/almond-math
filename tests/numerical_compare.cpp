#include <boost/math/tools/polynomial.hpp>
#include <boost/numeric/odeint/stepper/runge_kutta4.hpp>

#include "almond/math/interop/mpfr.hpp"
#include "almond/math/interop/multiprecision.hpp"
#include "cases/approximation.hpp"
#include "cases/interval_reference.hpp"

namespace
{
	namespace dynamic = almond::math::mpfr;
	using namespace almond::math::multiprecision;

	// Import a finite MPFR sample as a binary rational without a double intermediate.
	auto exact_reference(const dynamic::Real& value) -> Rational
	{
		std::array<char, 520> buffer{};
		mpfr_exp_t exponent{};
		const auto bits = static_cast<std::size_t>(value.bits());
		if (bits + 2 > buffer.size() || !mpfr_number_p(value.native()) ||
		    !mpfr_get_str(buffer.data(), &exponent, 2, bits, value.native(), MPFR_RNDN))
			throw std::runtime_error("invalid reference sample");
		BigInt numerator = 0;
		const std::string_view s{buffer.data()};
		for (char ch : s)
			if (ch != '-')
			{
				numerator <<= 1;
				numerator += ch - '0';
			}
		if (s.starts_with('-'))
			numerator = -numerator;
		const auto power = exponent - value.bits();
		if (power >= 0)
			return Rational{numerator << power};
		return Rational{numerator, BigInt{1} << -power};
	}

	template <unsigned Bits>
	auto compare_precision() -> bool
	{
		using F = BigFloat<Bits>;
		const dynamic::Precision ref{512};
		const dynamic::Real one{ref, 1}, two{ref, 2}, three{ref, 3};
		const auto lo = exact_reference(dynamic::divide({Bits, dynamic::Rounding::down}, one, three));
		const auto hi = exact_reference(dynamic::divide({Bits, dynamic::Rounding::up}, one, three));
		const Rational third{1, 3};
		if (!(lo < third && third < hi) || hi - lo != Rational{1, BigInt{1} << (Bits + 1)})
			return false;
		const std::array<F, 6> actual{F(1) / 3, sqrt(F(2)), exp(F(1)), log(F(2)), sin(F(1)), cos(F(1))};
		const std::array target{divide(ref, one, three), sqrt(ref, two), exp(ref, one),
		                        log(ref, two),           sin(ref, one),  cos(ref, one)};
		for (std::size_t i = 0; i < actual.size(); ++i)
		{
			const Rational sample = exact_reference(target[i]);
			const Rational quantized = actual[i].template convert_to<Rational>();
			if (abs(quantized - sample) > abs(sample) * 8 / (BigInt{1} << (Bits - 1)))
				return false;
		}
		return true;
	}
} // namespace

auto numerical_comparisons() -> bool
{
	using namespace almond::math::tests::approximation;
	Error errors{};
	if (!verify<Method::taylor>(errors) || !verify<Method::chebyshev>(errors) || !verify<Method::pade>(errors))
		return false;
	if (!compare_precision<53>() || !compare_precision<113>() || !compare_precision<128>() || !compare_precision<256>())
		return false;
	const boost::math::tools::polynomial<double> p{-1., 0., 1.};
	if (!almond::math::tests::ranges::verify())
		return false;
	boost::numeric::odeint::runge_kutta4<double> rk;
	double y = 0;
	rk.do_step(
		[](double, double& dy, double)
		{
			dy = 1.;
		},
		y, 0., 1.);
	return p(2.) == 3. && y > 0.999999 && y < 1.000001;
}
