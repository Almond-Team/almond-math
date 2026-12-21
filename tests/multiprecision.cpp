#include "almond/math/interop/multiprecision.hpp"
#include "almond/math/polynomial.hpp"

namespace
{
	using namespace almond::math::multiprecision;

	struct References
	{
		Rational exponential = 1, sine = 0, cosine = 1, logarithm = 0;
		References()
		{
			// exp(1/2), sin(1/2), cos(1/2), log(2) = 2 atanh(1/3).
			// Each absolute tail is below 2^-180 after these terms.
			Rational term = 1, log_term{2, 3};
			for (int n = 1; n <= 64; ++n)
			{
				term /= 2 * n;
				exponential += term;
				if (n % 4 == 0)
					cosine += term;
				if (n % 4 == 1)
					sine += term;
				if (n % 4 == 2)
					cosine -= term;
				if (n % 4 == 3)
					sine -= term;
				logarithm += log_term / (2 * n - 1);
				log_term /= 9;
			}
		}
	};

	template <unsigned Bits>
	auto static_precision(const References& ref) -> bool
	{
		using F = BigFloat<Bits>;
		static_assert(std::numeric_limits<F>::digits == Bits && std::numeric_limits<F>::radix == 2);
		const F one = 1, half = F{1} / 2, eps = ldexp(one, 1 - static_cast<int>(Bits));
		if (one + eps / 2 != one || (one + eps) + eps / 2 != one + 2 * eps ||
		    std::numeric_limits<F>::epsilon() != eps || (one + eps) * (one + eps) != one + 2 * eps ||
		    (one + eps) - one != eps)
			return false;
		const BigInt q = ((BigInt{1} << (Bits + 1)) + 1) / 3;
		if (one / 3 != ldexp(F(q), -int(Bits + 1)))
			return false;
		const F root = sqrt(F{2});
		const auto near = [eps](const F& result, const Rational& exact)
		{
			const F reference = F(numerator(exact)) / F(denominator(exact));
			return abs(result - reference) <= eps * 8 * abs(reference);
		};
		return abs(root * root - 2) <= 2 * eps && root > 0 && near(exp(half), ref.exponential) &&
		       near(sin(half), ref.sine) && near(cos(half), ref.cosine) && near(log(F{2}), ref.logarithm);
	}

	auto imports() -> bool
	{
		using namespace almond::math;
		using namespace multiprecision;
		using numbers::BF16;
		using numbers::F16;
		const auto decimal = from_decimal("0.1");
		const auto binary = from_binary(.1f);
		if (!decimal || *decimal != Rational{1, 10} || !binary || *binary != Rational{13421773, 134217728} ||
		    *binary == *decimal)
			return false;
		if (from_decimal("-12.50") != Rational{-25, 2} || from_decimal("+.5") != Rational{1, 2} || from_decimal(".") ||
		    from_decimal("1.2.3") || from_decimal("1e3"))
			return false;
		const auto tiny = [](int exponent)
		{
			return Rational{1, BigInt{1} << exponent};
		};
		if (from_binary(std::numeric_limits<double>::denorm_min()) != tiny(1074) ||
		    from_binary(-std::numeric_limits<float>::denorm_min()) != Rational{-tiny(149)} ||
		    from_binary(F16::from_bits(1)) != tiny(24) || from_binary(BF16::from_bits(1)) != tiny(133) ||
		    from_binary(-0.) != Rational{0} || from_binary(-0x1p200) != Rational{-(BigInt{1} << 200)})
			return false;
		return !from_binary(std::numeric_limits<double>::infinity()) &&
		       !from_binary(std::numeric_limits<float>::quiet_NaN()) && !from_binary(F16::from_bits(0xfc00)) &&
		       !from_binary(BF16::from_bits(0xff81));
	}
} // namespace

auto exact_numbers() -> bool
{
	using namespace almond::math;
	using namespace multiprecision;

	using Poly = polynomial::DynamicPolynomial<Rational>;
	const Poly poly{{Rational{1, 3}, Rational{-2, 5}, Rational{1, 7}}};
	const auto squared = polynomial::power(poly, 2);
	if (!squared || squared->coefficients != std::vector<Rational>{{1, 9}, {-4, 15}, {134, 525}, {-4, 35}, {1, 49}})
		return false;

	auto primitive = polynomial::primitive(poly, Rational{3, 5});
	if (!primitive)
		return false;
	auto restored = polynomial::derivative(*primitive);
	auto divided = polynomial::divmod(*squared, poly);
	if (!restored || restored->coefficients != poly.coefficients || !divided ||
	    polynomial::degree(divided->remainder) || divided->quotient.coefficients != poly.coefficients ||
	    polynomial::integral(poly, Rational{0}, Rational{1}) != Rational{19, 105})
		return false;

	polynomial::RationalFunction<Rational> removable{{{-1, 0, 1}}, {{-1, 1}}};
	auto hole = polynomial::evaluate(removable, 1);
	if (hole || hole.error() != polynomial::RationalError::removable ||
	    polynomial::evaluate(removable, 1, polynomial::ExtensionPolicy::extend_removable) != 2)
		return false;
	removable.numerator.coefficients = {1};
	auto pole = polynomial::evaluate(removable, 1);
	if (pole || pole.error() != polynomial::RationalError::pole)
		return false;
	removable.numerator.coefficients = {-1, 1};
	removable.denominator.coefficients = {1, -2, 1};
	auto excess = polynomial::evaluate(removable, 1, polynomial::ExtensionPolicy::extend_removable);
	if (excess || excess.error() != polynomial::RationalError::pole)
		return false;
	const BigInt high = BigInt{1} << 200;
	const auto third = rational(-3 * high, -9 * high);
	if (!third || numerator(*third) != 1 || denominator(*third) != 3 || *third * 3 != 1 ||
	    gcd(3 * high, -9 * high) != 3 * high)
		return false;
	const auto ratio = quotient(*third, Rational{-2});
	if (!ratio || *ratio != Rational{-1, 6} || *third + *ratio != -*ratio || *third - *ratio != Rational{1, 2})
		return false;
	if (rational(0, 0).error() != NumericError::zero_divisor || divmod(high, 0).error() != NumericError::zero_divisor ||
	    quotient(*third, 0).error() != NumericError::zero_divisor)
		return false;
	for (int a : {1, -1})
		for (int b : {2, -2})
		{
			const auto qr = divmod(a * (high + 1), b);
			if (!qr || qr->remainder != a || qr->quotient != (high >> 1) * a * (b / 2) ||
			    qr->quotient * b + qr->remainder != a * (high + 1))
				return false;
		}
	const References references;
	return imports() && static_precision<53>(references) && static_precision<113>(references) &&
	       static_precision<128>(references);
}
