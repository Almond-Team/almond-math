#pragma once
#include <bit>
#include <cstddef>
#include <limits>
#include <numeric>
#include <type_traits>

#include "almond/math/numbers/arithmetic.hpp"

namespace almond::math::numbers
{
	namespace mc
	{
		template <typename T, std::size_t K>
		struct tower
		{
			using type = Extension<typename tower<T, K - 1>::type, -1>;
		};
		template <typename T>
		struct tower<T, 0>
		{
			using type = T;
		};
		template <typename Z>
		struct traits {};
		template <detail::SupportedCoefficient T>
		struct traits<T>
		{
			using scalar = T;
			static constexpr std::size_t order = 0;
		};
		template <class B>
		requires requires { typename traits<B>::scalar; }
		struct traits<Extension<B, -1>> : traits<B>
		{
			static constexpr std::size_t order = 1 + traits<B>::order;
		};
		template <class Z>
		concept Value = requires {
			typename traits<Z>::scalar;
			requires traits<Z>::order > 0;
		};
		template <typename Z>
		using scalar_t = typename traits<Z>::scalar;
		template <typename Z>
		inline constexpr std::size_t count = std::size_t{1} << traits<Z>::order;
	} // namespace mc

	template <detail::SupportedCoefficient T, std::size_t K>
	requires(K > 0 && K < std::numeric_limits<std::size_t>::digits)
	using Multicomplex = typename mc::tower<T, K>::type;

	namespace mc
	{
		template <std::size_t K, class V>
		requires requires { typename traits<V>::scalar; } && (K >= traits<V>::order)
		[[nodiscard]] constexpr auto embed(const V& value) noexcept -> Multicomplex<scalar_t<V>, K>
		{
			if constexpr (K == traits<V>::order)
				return value;
			else if constexpr (K == 1)
				return Complex<V>{value};
			else
				return Multicomplex<scalar_t<V>, K>{embed<K - 1>(value)};
		}

		template <std::size_t Mask, typename Z>
		requires Value<std::remove_const_t<Z>> && (Mask < count<std::remove_const_t<Z>>)
		[[nodiscard]] constexpr auto component(Z& z) noexcept -> auto&
		{
			constexpr auto half = count<std::remove_const_t<Z>> / 2;
			auto& part = Mask < half ? z.real : z.imaginary;
			if constexpr (half == 1)
				return part;
			else
				return component<Mask % half>(part);
		}

		template <std::size_t Mask, Value Z>
		requires(Mask < count<Z>)
		[[nodiscard]] constexpr auto conjugate(const Z& z) noexcept -> Z
		{
			constexpr auto half = count<Z> / 2;
			if constexpr (half == 1)
				return Mask == 1 ? numbers::conjugate(z) : z;
			else
			{
				auto b = conjugate<Mask % half>(z.imaginary);
				return {conjugate<Mask % half>(z.real), Mask >= half ? -b : b};
			}
		}

		template <std::size_t Mask, Value Z>
		requires(Mask < count<Z>)
		[[nodiscard]] constexpr auto basis() noexcept -> Z
		{
			Z result{};
			component<Mask>(result) = 1;
			return result;
		}
	} // namespace mc

	template <mc::Value B>
	[[nodiscard]] auto is_finite(const Extension<B, -1>& z) noexcept -> bool
	{
		return is_finite(z.real) && is_finite(z.imaginary);
	}

	namespace mc
	{
		namespace spectral
		{
			template <typename V>
			auto mean(const V& a, const V& b) noexcept -> V
			{
				if constexpr (Value<V>)
					return {mean(a.real, b.real), mean(a.imaginary, b.imaginary)};
				else
					return std::midpoint(a, b);
			}

			// At each level evaluate i_k at +i_1 and -i_1. The leaf index records negative choices.
			template <Value Z, class F>
			auto apply(const Z& x, const Z& y, const F& f, std::size_t index = 0) -> std::expected<Z, NumericError>
			{
				if (!is_finite(x) || !is_finite(y))
					return std::unexpected(NumericError::out_of_range);
				if constexpr (traits<Z>::order == 1)
					return f(x, y, index);
				else
				{
					using B = typename Z::base_type;
					constexpr B unit = basis<1, B>();
					const auto b = unit * x.imaginary, d = unit * y.imaginary;
					const auto plus = apply(x.real + b, y.real + d, f, index);
					if (!plus)
						return std::unexpected(plus.error());
					const auto minus = apply(x.real - b, y.real - d, f, index + count<Z> / 4);
					if (!minus)
						return std::unexpected(minus.error());
					return Z{mean(*plus, *minus), unit * mean(*minus, -*plus)};
				}
			}
		} // namespace spectral

		template <Value Z>
		[[nodiscard]] auto try_divide(const Z& x, const Z& y) -> std::expected<Z, NumericError>
		{
			if (!is_finite(x) || !is_finite(y))
				return std::unexpected(NumericError::non_finite);
			using T = scalar_t<Z>;
			using C = Complex<T>;
			return spectral::apply(x, y,
			                       [](C a, C b, std::size_t) -> std::expected<C, NumericError>
			                       {
									   if (b == C{})
										   return std::unexpected(NumericError::zero_divisor);
									   if (a == C{})
										   return C{};
									   const auto scale = [](C& z)
									   {
										   const int e = std::ilogb(std::max(std::abs(z.real), std::abs(z.imaginary)));
										   z = {std::ldexp(z.real, -e), std::ldexp(z.imaginary, -e)};
										   return e;
									   };
									   const int e = scale(a) - scale(b);
									   const auto q = a * numbers::conjugate(b);
									   const T norm = b.real * b.real + b.imaginary * b.imaginary;
									   C answer{std::ldexp(q.real / norm, e), std::ldexp(q.imaginary / norm, e)};
									   if (answer == C{})
										   return std::unexpected(NumericError::out_of_range);
									   return checked_result(answer);
								   });
		}
	} // namespace mc

	template <mc::Value B>
	[[nodiscard]] auto try_inverse(const Extension<B, -1>& z) noexcept -> std::expected<Extension<B, -1>, NumericError>
	{
		return mc::try_divide(coefficient_traits<Extension<B, -1>>::one(), z);
	}
} // namespace almond::math::numbers
