#pragma once

#include <algorithm>
#include <cmath>
#include <expected>
#include <span>
#include <type_traits>

#include "almond/math/numbers/arithmetic.hpp"
#include "almond/math/numbers/quaternion_rules.hpp"

namespace almond::math::numbers
{
	template <detail::SupportedCoefficient T = float>
	class SplitQuat
	{
	public:
		constexpr SplitQuat() noexcept = default;
		constexpr SplitQuat(T w, T x, T y, T z) noexcept : data_{linalg::make_vec(w, x, y, z)} {}
		constexpr SplitQuat(T w, const linalg::Vec3<T>& v) noexcept : SplitQuat(w, v[0], v[1], v[2]) {}
		explicit constexpr SplitQuat(linalg::Vec4<T> data) noexcept : data_{data} {}
		[[nodiscard]] constexpr auto coefficients() const& noexcept -> const linalg::Vec4<T>&
		{
			return data_;
		}
		[[nodiscard]] constexpr auto real() const noexcept -> T
		{
			return data_[0];
		}
		[[nodiscard]] constexpr auto imaginary() const noexcept -> linalg::Vec3<T>
		{
			return linalg::make_vec(data_[1], data_[2], data_[3]);
		}

		friend constexpr auto operator+(const SplitQuat& a, const SplitQuat& b) noexcept -> SplitQuat
		{
			return SplitQuat{a.data_ + b.data_};
		}
		friend constexpr auto operator-(const SplitQuat& a, const SplitQuat& b) noexcept -> SplitQuat
		{
			return SplitQuat{a.data_ - b.data_};
		}
		friend constexpr auto operator-(const SplitQuat& a) noexcept -> SplitQuat
		{
			return SplitQuat{-a.data_};
		}
		friend constexpr auto operator*(const SplitQuat& a, T b) noexcept -> SplitQuat
		{
			return SplitQuat{a.data_ * b};
		}
		friend constexpr auto operator*(T a, const SplitQuat& b) noexcept -> SplitQuat
		{
			return b * a;
		}
		friend constexpr auto operator*(const SplitQuat& a, const SplitQuat& b) noexcept -> SplitQuat
		{
			return quaternion_detail::product<1>(a, b);
		}
		friend constexpr auto operator==(const SplitQuat& a, const SplitQuat& b) noexcept -> bool
		{
			return std::ranges::equal(std::span{a.data_.coefficients().data(), 4},
			                          std::span{b.data_.coefficients().data(), 4});
		}

	private:
		linalg::Vec4<T> data_;
	};

	template <detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto conjugate(const SplitQuat<T>& x) noexcept -> SplitQuat<T>
	{
		return quaternion_detail::conjugated(x);
	}
	template <detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto quadratic_form(const SplitQuat<T>& q) noexcept -> T
	{
		const auto& c = q.coefficients();
		return (c[0] - c[2]) * (c[0] + c[2]) + (c[1] - c[3]) * (c[1] + c[3]);
	}
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto is_finite(const SplitQuat<T>& q) noexcept -> bool
	{
		return std::ranges::all_of(std::span{q.coefficients().coefficients().data(), 4},
		                           [](T v)
		                           {
									   return std::isfinite(v);
								   });
	}
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto try_inverse(const SplitQuat<T>& q) noexcept -> std::expected<SplitQuat<T>, NumericError>
	{
		if (!is_finite(q))
			return std::unexpected(NumericError::non_finite);
		T maximum{};
		for (auto value : std::span{q.coefficients().coefficients().data(), 4})
			maximum = std::max(maximum, std::abs(value));
		if (maximum == T{})
			return std::unexpected(NumericError::zero_divisor);
		const auto e = std::ilogb(maximum);
		const auto& c = q.coefficients();
		const auto scaled = [&](std::size_t i)
		{
			return std::ldexp(static_cast<double>(c.at({i})), -e);
		};
		const auto a = scaled(0), b = scaled(1), y = scaled(2), z = scaled(3);
		const auto form = (a - y) * (a + y) + (b - z) * (b + z);
		if (form == 0)
			return std::unexpected(NumericError::zero_divisor);
		const auto divide = [&](double v)
		{
			return static_cast<T>(std::ldexp(v / form, -e));
		};
		return checked_result(SplitQuat<T>{divide(a), divide(-b), divide(-y), divide(-z)});
	}
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto is_invertible(const SplitQuat<T>& q) noexcept -> bool
	{
		const auto result = try_inverse(q);
		return result || result.error() == NumericError::out_of_range;
	}
} // namespace almond::math::numbers
namespace almond::math
{
	template <detail::SupportedCoefficient T>
	struct coefficient_traits<numbers::SplitQuat<T>>
	    : numbers::quaternion_detail::QuaternionCoefficient<numbers::SplitQuat<T>> {};
	template <>
	struct algebra_traits<numbers::QuaternionAlgebra<1>>
	{
		static constexpr std::size_t dimension = 4;
		template <detail::SupportedCoefficient T>
		using number_type = numbers::SplitQuat<T>;
	};
} // namespace almond::math
