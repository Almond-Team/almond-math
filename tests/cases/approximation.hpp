#pragma once
#include "almond/math/calculus/multicomplex_step.hpp"
#include "almond/math/calculus/taylor.hpp"
#include "almond/math/interop/mpfr.hpp"
#include "almond/math/polynomial.hpp"

namespace almond::math::tests::approximation
{
	using namespace polynomial;
	enum class Method
	{
		taylor,
		chebyshev,
		pade
	};
	constexpr std::size_t count = 256;
	inline auto input(std::size_t i) -> double
	{
		return (2 * double(i) + 1 - 256) / 512;
	}

	template <Method M>
	auto prepare(double radius)
	{
		const Domain domain{-radius, radius};
		if constexpr (M == Method::chebyshev)
		{
			auto fit = fit_chebyshev(
				[](double x)
				{
					return std::exp(x);
				},
				domain, {Nodes::roots, 8, 17, {}});
			if (!fit || !fit->series || !fit->estimated_error)
				throw std::runtime_error("Chebyshev fit failed");
			return std::move(*fit->series);
		}
		else
		{
			auto expansion = calculus::maclaurin<8>(
				[](auto t)
				{
					return calculus::exp(t);
				},
				calculus::along(1.));
			if constexpr (M == Method::pade)
				return pade<4, 4>(std::span<const double>{expansion.coefficients}, 0., domain).value();
			else
				return expansion;
		}
	}
	template <Method M, class Model>
	auto sample(const Model& model, double x) -> double
	{
		if constexpr (M == Method::chebyshev)
			return clenshaw(model, x).value();
		else if constexpr (M == Method::pade)
			return model.evaluate(x).value();
		else
			return model.evaluate(x);
	}
	struct Error
	{
		double value{}, slope{}, step{};
	};
	template <Method M>
	auto verify(Error& error) -> bool
	{
		const auto model = prepare<M>(.5);
		const auto differentiate = [&]()
		{
			if constexpr (M == Method::chebyshev)
			{
				auto d = derivative(model).value();
				return [d](double x)
				{
					return clenshaw(d, x).value();
				};
			}
			else if constexpr (M == Method::pade)
				return [&](double x)
				{
					auto [p, dp] = value_derivative(model.local.numerator, x);
					auto [q, dq] = value_derivative(model.local.denominator, x);
					return (dp * q - p * dq) / (q * q);
				};
			else
				return [&](double x)
				{
					return value_derivative(model.local_polynomial(), x)[1];
				};
		}();
		constexpr mpfr::Precision precision{256};
		for (std::size_t i = 0; i < count; ++i)
		{
			const auto x = input(i);
			const double exact = mpfr::exp(precision, mpfr::Real{precision, x}).to_double();
			const auto probe = calculus::multicomplex_partial<0>(
				[](auto z)
				{
					return numbers::try_exp(z);
				},
				calculus::at(x), std::array{1.e-8}, calculus::Continuation::analytic);
			if (!probe.estimate)
				return false;
			const auto value = std::abs(sample<M>(model, x) - exact),
					   slope = std::abs(differentiate(x) - *probe.estimate), step = std::abs(*probe.estimate - exact);
			if (!(value < 1.e-8 && slope < 2.e-7 && step < 1.e-14))
				return false;
			error.value = std::max(error.value, value);
			error.slope = std::max(error.slope, slope);
			error.step = std::max(error.step, step);
		}
		return true;
	}
} // namespace almond::math::tests::approximation
