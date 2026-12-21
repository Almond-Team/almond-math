#pragma once

#include <cmath>

#include "almond/math/calculus/higher.hpp"
#include "almond/math/polynomial/arithmetic.hpp"
#include "almond/math/polynomial/evaluate.hpp"

namespace almond::math::calculus
{
	template <detail::SupportedCoefficient T, std::size_t K>
	struct Taylor
	{
		std::array<T, K + 1> coefficients{};
		constexpr Taylor() noexcept = default;
		explicit constexpr Taylor(T x, T step = T{}) noexcept
		{
			coefficients[0] = x;
			if constexpr (K > 0)
				coefficients[1] = step;
		}
		constexpr auto operator[](std::size_t i) const -> T
		{
			return coefficients.at(i);
		}
		constexpr auto operator[](std::size_t i) -> T&
		{
			return coefficients.at(i);
		}
		friend auto operator+(Taylor a, const Taylor& b) noexcept -> Taylor
		{
			for (std::size_t i = 0; i <= K; ++i)
				a[i] += b[i];
			return a;
		}
		friend auto operator-(Taylor a) noexcept -> Taylor
		{
			for (auto& x : a.coefficients)
				x = -x;
			return a;
		}
		friend auto operator-(Taylor a, const Taylor& b) noexcept -> Taylor
		{
			return a + (-b);
		}
		friend auto operator*(const Taylor& a, const Taylor& b) noexcept -> Taylor
		{
			Taylor r;
			polynomial::algebra::convolve(r.coefficients, a.coefficients, b.coefficients);
			return r;
		}
		friend auto operator*(const Taylor& a, T k) noexcept -> Taylor
		{
			return a * Taylor{k};
		}
		friend auto operator*(T k, const Taylor& a) noexcept -> Taylor
		{
			return a * k;
		}
		friend auto operator/(const Taylor& a, const Taylor& b) noexcept -> Taylor
		{
			Taylor r;
			for (std::size_t n = 0; n <= K; ++n)
			{
				T x = a[n];
				for (std::size_t i = 1; i <= n; ++i)
					x -= b[i] * r[n - i];
				r[n] = x / b[0];
			}
			return r;
		}
	};
	template <detail::SupportedCoefficient T, std::size_t K>
	auto exp(const Taylor<T, K>& x) noexcept
	{
		Taylor<T, K> y{std::exp(x[0])};
		for (std::size_t n = 1; n <= K; ++n)
		{
			for (std::size_t i = 1; i <= n; ++i)
				y[n] += static_cast<T>(i) * x[i] * y[n - i];
			y[n] /= static_cast<T>(n);
		}
		return y;
	}
	template <detail::SupportedCoefficient T, std::size_t K>
	auto log(const Taylor<T, K>& x) noexcept
	{
		Taylor<T, K> y{std::log(x[0])};
		for (std::size_t n = 1; n <= K; ++n)
		{
			T d = static_cast<T>(n) * x[n];
			for (std::size_t i = 1; i < n; ++i)
				d -= static_cast<T>(i) * y[i] * x[n - i];
			y[n] = d / (static_cast<T>(n) * x[0]);
		}
		return y;
	}
	template <detail::SupportedCoefficient T, std::size_t K>
	auto sqrt(const Taylor<T, K>& x) noexcept
	{
		Taylor<T, K> y{std::sqrt(x[0])};
		for (std::size_t n = 1; n <= K; ++n)
		{
			T d = x[n];
			for (std::size_t i = 1; i < n; ++i)
				d -= y[i] * y[n - i];
			y[n] = d / (T{2} * y[0]);
		}
		return y;
	}
	template <detail::SupportedCoefficient T, std::size_t K>
	auto sincos(const Taylor<T, K>& x) noexcept
	{
		Taylor<T, K> s{std::sin(x[0])}, c{std::cos(x[0])};
		for (std::size_t n = 1; n <= K; ++n)
		{
			for (std::size_t i = 1; i <= n; ++i)
			{
				auto d = static_cast<T>(i) * x[i];
				s[n] += d * c[n - i];
				c[n] -= d * s[n - i];
			}
			s[n] /= static_cast<T>(n);
			c[n] /= static_cast<T>(n);
		}
		return std::pair{s, c};
	}
	template <detail::SupportedCoefficient T, std::size_t K>
	auto sin(const Taylor<T, K>& x) noexcept
	{
		return sincos(x).first;
	}
	template <detail::SupportedCoefficient T, std::size_t K>
	auto cos(const Taylor<T, K>& x) noexcept
	{
		return sincos(x).second;
	}
} // namespace almond::math::calculus
namespace almond::math
{
	template <detail::SupportedCoefficient T, std::size_t K>
	struct coefficient_traits<calculus::Taylor<T, K>>
	{
		using storage_type = calculus::Taylor<T, K>;
		static constexpr bool smooth = true;
		static constexpr auto zero() noexcept -> storage_type
		{
			return {};
		}
		static constexpr auto one() noexcept -> storage_type
		{
			return storage_type{T{1}};
		}
	};
} // namespace almond::math

namespace almond::math::calculus
{
	template <typename Y, std::size_t K>
	struct Series
	{
		using T = detail::coefficient_type_t<Y>;
		std::array<Y, K + 1> coefficients;
		[[nodiscard]] auto derivative(std::size_t n) const -> std::expected<Y, NumericError>
		{
			if (n > K)
				return std::unexpected(NumericError::out_of_range);
			bool finite = true;
			auto result = ad::map(coefficients[n],
			                      [&](T c, std::size_t)
			                      {
									  for (std::size_t i = 2; i <= n; ++i)
										  c *= static_cast<T>(i);
									  finite = finite && std::isfinite(c);
									  return c;
								  });
			if (!finite)
				return std::unexpected(NumericError::non_finite);
			return result;
		}
		[[nodiscard]] auto evaluate(T step) const -> Y
		{
			return polynomial::algebra::horner_impl<polynomial::Fusion::ordinary>(coefficients, step);
		}
		/// The variable is the displacement along the original direction.
		[[nodiscard]] auto local_polynomial() const -> polynomial::Polynomial<Y, K>
		{
			return polynomial::Polynomial<Y, K>{coefficients};
		}
	};
	template <std::size_t K, typename F, typename... X>
	auto taylor(F&& f, const Arguments<X...>& p, const Direction<X...>& v)
	{
		auto d = ad::flatten(v);
		auto args = ad::lift_each(p,
		                          [&](auto x, auto i)
		                          {
									  return Taylor<decltype(x), K>{x, d[i]};
								  });
		auto y = std::apply(f, args);
		auto coefficient = [&](std::size_t n)
		{
			return ad::map(y,
			               [&](auto c, std::size_t)
			               {
							   if constexpr (requires { c.coefficients; })
								   return c[n];
							   else
								   return n == 0 ? c : decltype(c){};
						   });
		};
		Series<decltype(coefficient(0)), K> result;
		for (std::size_t n = 0; n <= K; ++n)
			result.coefficients[n] = coefficient(n);
		return result;
	}
	template <std::size_t K, typename F, typename... X>
	auto maclaurin(F&& f, const Direction<X...>& v)
	{
		return taylor<K>(f, Arguments<X...>{}, v);
	}
	template <std::size_t K, polynomial::Power P>
	[[nodiscard]] auto truncate(const P& p) -> Series<typename P::value_type, K>
	{
		Series<typename P::value_type, K> result{};
		for (std::size_t i = 0; i < std::min(K + 1, p.size()); ++i)
			result.coefficients[i] = p[i];
		return result;
	}
	template <std::size_t K, typename Y, std::size_t N>
	requires(K <= N)
	[[nodiscard]] auto truncate(const Series<Y, N>& s) -> Series<Y, K>
	{
		return truncate<K>(s.local_polynomial());
	}
} // namespace almond::math::calculus
