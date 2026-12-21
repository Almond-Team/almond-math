#pragma once
#include "almond/math/calculus/taylor.hpp"
#include "almond/math/roots/bracket.hpp"
namespace almond::math::roots
{
	template <std::size_t Order, polynomial::Power P>
	requires(Order == 1 || Order == 2)
	[[nodiscard]] auto polynomial_probe(P p)
	{
		return [p = std::move(p)](auto x)
		{
			return polynomial::derivatives<Order>(p, x);
		};
	}

	template <std::size_t Order, class F>
	requires(Order == 1 || Order == 2)
	[[nodiscard]] auto ad_probe(F f)
	{
		return [f = std::move(f)]<typename T>(T x) mutable
		{
			const auto series = calculus::taylor<Order>(f, calculus::at(x), calculus::along(T{1}));
			auto result = series.coefficients;
			if constexpr (Order == 2)
				result[2] *= T{2};
			return result;
		};
	}

	namespace iteration
	{
		template <std::size_t Order, class Probe, detail::SupportedCoefficient T>
		auto local(Probe& probe, T x, Options<T> options) -> Report<T>
		{
			Solver<T> s(options);
			if (!options.valid())
				return s;
			std::optional<T> distance;
			for (;;)
			{
				std::array<T, Order + 1> values;
				auto sample = [&](T t)
				{
					values = std::invoke(probe, t);
					++s.first_derivatives;
					if constexpr (Order == 2)
						++s.second_derivatives;
					return values[0];
				};
				auto y = s.sample(sample, x);
				if (!y || s.accept(x, *y, distance))
					return s;
				if (!std::isfinite(values[1]) || (Order == 2 && !std::isfinite(values[2])))
				{
					s.reason = Stop::non_finite;
					return s;
				}
				T denominator = values[1];
				if (denominator == 0)
				{
					s.reason = Stop::singular_step;
					return s;
				}
				if constexpr (Order == 2)
					denominator -= T{.5} * (*y / values[1]) * values[2];
				if (!std::isfinite(denominator) || denominator == 0)
				{
					s.reason = Stop::singular_step;
					return s;
				}
				const auto next = x - *y / denominator;
				if (next == x)
				{
					s.reason = Stop::stagnation;
					return s;
				}
				distance = std::abs(next - x);
				x = next;
				++s.iterations;
			}
		}
	} // namespace iteration
	template <class Probe, detail::SupportedCoefficient T>
	[[nodiscard]] auto newton(Probe&& probe, T initial, Options<T> options = {})
	{
		return iteration::local<1>(probe, initial, options);
	}
	template <class Probe, detail::SupportedCoefficient T>
	[[nodiscard]] auto halley(Probe&& probe, T initial, Options<T> options = {})
	{
		return iteration::local<2>(probe, initial, options);
	}
	template <class F, detail::SupportedCoefficient T>
	[[nodiscard]] auto secant(F&& f, T a, T b, Options<T> options = {}) -> Report<T>
	{
		iteration::Solver<T> s(options);
		if (!options.valid())
			return s;
		auto fa = s.sample(f, a);
		if (!fa || s.accept(a, *fa))
			return s;
		std::optional<T> distance;
		for (;;)
		{
			auto fb = s.sample(f, b);
			if (!fb || s.accept(b, *fb, distance))
				return s;
			const T difference = *fb - *fa;
			if (!std::isfinite(difference) || difference == 0 || a == b)
			{
				s.reason = Stop::singular_step;
				return s;
			}
			const T x = b - (*fb / difference) * (b - a);
			if (x == b)
			{
				s.reason = Stop::stagnation;
				return s;
			}
			distance = std::abs(x - b);
			a = b;
			fa = fb;
			b = x;
			++s.iterations;
		}
	}
} // namespace almond::math::roots
