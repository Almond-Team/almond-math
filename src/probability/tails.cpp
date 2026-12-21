#include "almond/math/probability/gamma.hpp"

namespace almond::math::probability::univariate
{
	namespace
	{
		constexpr unsigned limit = 100000;
		constexpr double tolerance = 4 * std::numeric_limits<double>::epsilon();

		auto rounded_tail(double log_value, bool complement) noexcept -> ScalarResult
		{
			if (std::isnan(log_value) || log_value > tolerance)
				return std::unexpected(NumericError::ill_conditioned);
			log_value = std::min(log_value, 0.);
			return complement ? -std::expm1(log_value) : std::exp(log_value);
		}

		// Modified Lentz updates. A zero denominator in an intermediate convergent is replaceable.
		auto safe(double x) noexcept -> double
		{
			constexpr auto minimum = std::numeric_limits<double>::min() / tolerance;
			return std::abs(x) < minimum ? std::copysign(minimum, x) : x;
		}
		struct Fraction
		{
			double c, d, value;
			explicit Fraction(double first) : c(1 / safe(0)), d(1 / safe(first)), value(d) {}
			auto step(double a, double b) noexcept -> double
			{
				c = safe(b + a / c);
				d = 1 / safe(b + a * d);
				const auto ratio = c * d;
				value *= ratio;
				return ratio;
			}
		};
	} // namespace

	auto gamma_tail(double shape, double x, bool upper) noexcept -> ScalarResult
	{
		if (std::isnan(x))
			return std::unexpected(NumericError::non_finite);
		if (x <= 0)
			return upper ? 1. : 0.;
		if (std::isinf(x))
			return upper ? 0. : 1.;
		if (shape == 1)
			return upper ? std::exp(-x) : -std::expm1(-x);
		const auto kernel = shape * std::log(x) - x;
		if (x < shape + 1)
		{
			// Lower incomplete gamma power series (DLMF 8.7.1).
			double term = 1, sum = 1;
			for (unsigned k = 1; k <= limit; ++k)
			{
				term *= x / (shape + k);
				sum += term;
				if (term <= sum * tolerance)
					return rounded_tail(kernel - std::lgamma(shape + 1) + std::log(sum), upper);
			}
		}
		else
		{
			// Upper incomplete gamma continued fraction (DLMF 8.9).
			const double b = x + 1 - shape;
			Fraction fraction{b};
			for (unsigned k = 1; k <= limit; ++k)
			{
				const auto ratio = fraction.step(k * (shape - k), b + 2. * k);
				if (std::abs(ratio - 1) <= tolerance)
					return rounded_tail(kernel - std::lgamma(shape) + std::log(fraction.value), !upper);
			}
		}
		return std::unexpected(NumericError::no_convergence);
	}

	auto beta_tail(double a, double b, double x, bool upper) noexcept -> ScalarResult
	{
		if (std::isnan(x))
			return std::unexpected(NumericError::non_finite);
		if (x <= 0)
			return upper ? 1. : 0.;
		if (x >= 1)
			return upper ? 0. : 1.;
		if (x == .5 && a == b)
			return .5;
		if (a == 1)
			return rounded_tail(b * std::log1p(-x), !upper);
		if (b == 1)
			return rounded_tail(a * std::log(x), upper);
		const auto kernel = a * std::log(x) + b * std::log1p(-x) + std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b);
		const bool flip = x > (a + 1) / (a + b + 2);
		if (flip)
		{
			std::swap(a, b);
			x = 1 - x;
		}
		// Regularized incomplete beta continued fraction (DLMF 8.17.22–23).
		Fraction fraction{1 - (a + b) * x / (a + 1)};
		// The beta fraction starts with 1 + d1/(1 + ...), so its first numerator remains one.
		fraction.c = 1;
		for (unsigned k = 1; k <= limit; ++k)
		{
			const double t = a + 2. * k;
			const auto even = fraction.step(k * (b - k) * x / ((t - 1) * t), 1.);
			const auto odd = fraction.step(-(a + k) * (a + b + k) * x / (t * (t + 1)), 1.);
			if (std::abs(even - 1) <= tolerance && std::abs(odd - 1) <= tolerance)
				return rounded_tail(kernel - std::log(a) + std::log(fraction.value), upper != flip);
		}
		return std::unexpected(NumericError::no_convergence);
	}
} // namespace almond::math::probability::univariate
