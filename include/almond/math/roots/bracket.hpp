#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>

#include "almond/math/core/coefficient_traits.hpp"
namespace almond::math::roots
{
	enum class Stop
	{
		exact,
		argument,
		residual,
		both,
		budget,
		stagnation,
		invalid_domain,
		non_finite,
		not_bracketed,
		singular_step
	};
	enum class Criterion
	{
		argument,
		residual,
		both
	};
	template <detail::SupportedCoefficient T>
	struct Options
	{
		T absolute = T{8} * std::numeric_limits<T>::epsilon(), relative = T{8} * std::numeric_limits<T>::epsilon(),
		  residual{};
		std::size_t budget = 128;
		Criterion criterion = Criterion::argument;
		[[nodiscard]] auto valid() const noexcept -> bool
		{
			return absolute >= 0 && relative >= 0 && residual >= 0 && std::isfinite(absolute) &&
			       std::isfinite(relative) && std::isfinite(residual);
		}
	};
	template <typename T>
	struct Bracket
	{
		T lower, upper, width;
	};
	template <detail::SupportedCoefficient T>
	struct Report
	{
		std::optional<T> estimate, residual;
		std::optional<Bracket<T>> bracket;
		Stop reason{Stop::invalid_domain};
		std::size_t iterations{}, evaluations{}, first_derivatives{}, second_derivatives{}, bisections{};
		[[nodiscard]] auto converged() const noexcept -> bool
		{
			return reason == Stop::exact || reason == Stop::argument || reason == Stop::residual ||
			       reason == Stop::both;
		}
	};

	namespace iteration
	{
		template <detail::SupportedCoefficient T>
		struct Solver : Report<T>
		{
			Options<T> options;
			explicit Solver(Options<T> opt) : options(opt) {}
			template <class F>
			auto sample(F& f, T x) -> std::optional<T>
			{
				if (this->evaluations >= options.budget)
				{
					this->reason = Stop::budget;
					return {};
				}
				if (!std::isfinite(x))
				{
					this->reason = Stop::non_finite;
					return {};
				}
				++this->evaluations;
				auto y = std::invoke(f, x);
				T result{};
				if constexpr (std::convertible_to<decltype(y), T>)
					result = y;
				else
				{
					if (!y)
					{
						this->reason = Stop::invalid_domain;
						return {};
					}
					result = *y;
				}
				if (!std::isfinite(result))
				{
					this->reason = Stop::non_finite;
					return {};
				}
				return result;
			}
			auto accept(T x, T y, std::optional<T> width = {}) -> bool
			{
				this->estimate = x;
				this->residual = std::abs(y);
				if (y == 0)
				{
					this->reason = Stop::exact;
					if (this->bracket)
						this->bracket = Bracket<T>{x, x, 0};
					return true;
				}
				const bool small = std::abs(y) <= options.residual;
				const bool close =
					width && std::isfinite(*width) && *width <= options.absolute + options.relative * std::abs(x);
				if (options.criterion == Criterion::residual && small)
					this->reason = Stop::residual;
				else if (options.criterion == Criterion::argument && close)
					this->reason = Stop::argument;
				else if (options.criterion == Criterion::both && small && close)
					this->reason = Stop::both;
				else
					return false;
				return true;
			}
		};
		enum class Method
		{
			bisect,
			brent,
			newton
		};

		template <Method M, class F, detail::SupportedCoefficient T, class D = std::nullptr_t>
		auto bracketed(F& f, T a, T b, Options<T> options, D derivative = nullptr, T initial = {}) -> Report<T>
		{
			Solver<T> s(options);
			if (!options.valid() || !std::isfinite(a) || !std::isfinite(b) || a > b)
				return s;
			if constexpr (M == Method::newton)
				if (!(initial >= a && initial <= b))
					return s;
			const auto left = s.sample(f, a);
			if (!left)
				return s;
			if (*left == 0)
			{
				s.bracket = Bracket<T>{a, a, 0};
				s.accept(a, *left);
				return s;
			}
			s.estimate = a;
			s.residual = std::abs(*left);
			const auto right = a == b ? left : s.sample(f, b);
			if (!right)
				return s;
			T fa = *left, fb = *right;
			if (fb != 0 && std::signbit(fa) == std::signbit(fb))
			{
				s.reason = Stop::not_bracketed;
				return s;
			}
			auto order = [&]
			{
				if (std::abs(fa) < std::abs(fb))
				{
					std::swap(a, b);
					std::swap(fa, fb);
				}
			};
			order();
			T c = a, fc = fa, d = c;
			bool bisected = true;
			T current = initial;
			for (;;)
			{
				const auto [lo, hi] = std::minmax(a, b);
				s.bracket = Bracket<T>{lo, hi, hi - lo};
				if (s.accept(b, fb, hi - lo))
					return s;
				if (s.evaluations >= options.budget)
				{
					s.reason = Stop::budget;
					return s;
				}
				const auto middle = std::midpoint(a, b);
				if (middle == a || middle == b)
				{
					s.reason = Stop::stagnation;
					return s;
				}
				T next = middle;
				bool fallback = true;
				if constexpr (M == Method::brent)
				{
					T candidate{};
					if (fa != fc && fb != fc)
					{
						candidate = a * (fb / (fa - fb)) * (fc / (fa - fc)) + b * (fa / (fb - fa)) * (fc / (fb - fc)) +
						            c * (fa / (fc - fa)) * (fb / (fc - fb));
					}
					else
						candidate = b - (fb / (fb - fa)) * (b - a);
					// Probe the adjacent representable number before falling back to a long bisection.
					if (candidate == b)
						candidate = std::nextafter(b, a);
					const T edge = std::lerp(a, b, T{.25});
					const T prior = std::abs(bisected ? b - c : c - d);
					if (candidate > std::min(b, edge) && candidate < std::max(b, edge) &&
					    std::abs(candidate - b) < prior / 2 &&
					    prior > options.absolute + options.relative * std::abs(b))
					{
						next = candidate;
						fallback = false;
					}
				}
				else if constexpr (M == Method::newton)
				{
					std::optional<T> y;
					if (current == a)
						y = fa;
					else if (current == b)
						y = fb;
					else
						y = s.sample(f, current);
					if (!y)
						return s;
					if (*y == 0)
					{
						s.accept(current, *y);
						return s;
					}
					const auto slope = std::invoke(derivative, current);
					++s.first_derivatives;
					if (slope != 0 && std::isfinite(slope))
					{
						const auto proposal = current - *y / slope;
						if (proposal > lo && proposal < hi && proposal != current &&
						    std::abs(proposal - current) < (hi - lo) * T{.75})
						{
							next = proposal;
							fallback = false;
						}
					}
					if (current == next && current != a && current != b)
					{
						if (std::signbit(*y) == std::signbit(fa))
						{
							a = current;
							fa = *y;
						}
						else
						{
							b = current;
							fb = *y;
						}
						++s.iterations;
						++s.bisections;
						order();
						continue;
					}
				}
				const auto fn = s.sample(f, next);
				if (!fn)
					return s;
				++s.iterations;
				if (fallback)
					++s.bisections;
				bisected = fallback;
				d = c;
				c = b;
				fc = fb;
				current = next;
				if (std::signbit(*fn) == std::signbit(fa))
				{
					a = next;
					fa = *fn;
				}
				else
				{
					b = next;
					fb = *fn;
				}
				order();
			}
		}
	} // namespace iteration

	template <class F, detail::SupportedCoefficient T>
	[[nodiscard]] auto bisect(F&& f, T a, T b, Options<T> options = {})
	{
		return iteration::bracketed<iteration::Method::bisect>(f, a, b, options);
	}
	template <class F, detail::SupportedCoefficient T>
	[[nodiscard]] auto brent(F&& f, T a, T b, Options<T> options = {})
	{
		return iteration::bracketed<iteration::Method::brent>(f, a, b, options);
	}
	template <class F, class D, detail::SupportedCoefficient T>
	[[nodiscard]] auto safeguarded_newton(F&& f, D&& derivative, T a, T b, T initial, Options<T> options = {})
	{
		return iteration::bracketed<iteration::Method::newton>(f, a, b, options, std::ref(derivative), initial);
	}
} // namespace almond::math::roots
