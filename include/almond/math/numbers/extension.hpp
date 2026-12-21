#pragma once

#include <cstddef>
#include <type_traits>

#include "almond/math/core/algebra_traits.hpp"
#include "almond/math/core/coefficient_traits.hpp"

namespace almond::math
{
	template <typename Algebra, typename T = float>
	using Number = typename algebra_traits<Algebra>::template number_type<T>;

	namespace numbers
	{
		template <int Square>
		requires(Square >= -1 && Square <= 1)
		struct Quadratic {};

		/// The generator commutes with the base. Products of base values remain ordered.
		template <typename B, int Square>
		requires(Square >= -1 && Square <= 1)
		struct Extension
		{
			using base_type = B;
			static constexpr int square = Square;
			B real{}, imaginary{};
			constexpr Extension() = default;
			explicit constexpr Extension(B a) noexcept(std::is_nothrow_copy_constructible_v<B> &&
			                                           std::is_nothrow_default_constructible_v<B>)
				: real(a)
			{}
			constexpr Extension(B a, B b) noexcept(std::is_nothrow_copy_constructible_v<B>) : real(a), imaginary(b) {}

			friend constexpr auto operator+(const Extension& x, const Extension& y) noexcept(AdditiveCoefficient<B>)
				-> Extension
			{
				return {x.real + y.real, x.imaginary + y.imaginary};
			}
			friend constexpr auto operator-(const Extension& x, const Extension& y) noexcept(SubtractableCoefficient<B>)
				-> Extension
			{
				return {x.real - y.real, x.imaginary - y.imaginary};
			}
			friend constexpr auto operator-(const Extension& x) noexcept(NegatableCoefficient<B>) -> Extension
			{
				return {-x.real, -x.imaginary};
			}
			friend constexpr auto operator*(const Extension& x, const Extension& y) noexcept(
				MultiplicativeCoefficient<B> && AdditiveCoefficient<B> && (Square != -1 || SubtractableCoefficient<B>))
				-> Extension
			{
				auto a = x.real * y.real;
				if constexpr (Square == 1)
					a = a + x.imaginary * y.imaginary;
				if constexpr (Square == -1)
					a = a - x.imaginary * y.imaginary;
				return {a, x.real * y.imaginary + x.imaginary * y.real};
			}
			friend constexpr auto operator*(const Extension& x, const B& y) noexcept(MultiplicativeCoefficient<B>)
				-> Extension
			{
				return {x.real * y, x.imaginary * y};
			}
			friend constexpr auto operator*(const B& x, const Extension& y) noexcept(MultiplicativeCoefficient<B>)
				-> Extension
			{
				return {x * y.real, x * y.imaginary};
			}
			constexpr auto operator==(const Extension&) const -> bool = default;
		};
		template <typename B, int S>
		[[nodiscard]] constexpr auto conjugate(const Extension<B, S>& x) noexcept(NegatableCoefficient<B>)
			-> Extension<B, S>
		{
			return {x.real, -x.imaginary};
		}
	} // namespace numbers

	template <int S>
	struct algebra_traits<numbers::Quadratic<S>>
	{
		static constexpr int generator_square = S;
		static constexpr std::size_t dimension = 2;
		template <detail::ValueCoefficient T>
		using number_type = numbers::Extension<T, S>;
	};

	template <detail::ValueCoefficient B, int S>
	struct coefficient_traits<numbers::Extension<B, S>>
	{
		using storage_type = numbers::Extension<B, S>;
		static constexpr bool commutative = CommutativeCoefficient<B>;
		static constexpr auto divide_by_count(const storage_type& value, std::size_t count) noexcept -> storage_type
		requires AverageCoefficient<B>
		{
			return {coefficient_traits<B>::divide_by_count(value.real, count),
			        coefficient_traits<B>::divide_by_count(value.imaginary, count)};
		}
		static constexpr bool smooth =
			S == 0 && (detail::SupportedCoefficient<B> || requires { requires coefficient_traits<B>::smooth; });
		static constexpr auto zero() noexcept -> storage_type
		{
			return {};
		}
		static constexpr auto one() noexcept -> storage_type
		requires UnitCoefficient<B>
		{
			return storage_type{coefficient_traits<B>::one()};
		}
		static constexpr auto conjugate(const storage_type& x) noexcept -> storage_type
		requires NegatableCoefficient<B>
		{
			return numbers::conjugate(x);
		}
	};

	namespace numbers
	{
		template <typename T = float>
		using Complex = Number<Quadratic<-1>, T>;
		template <typename T = float>
		using Dual = Number<Quadratic<0>, T>;
		template <typename T = float>
		using SplitComplex = Number<Quadratic<1>, T>;
	} // namespace numbers
} // namespace almond::math
