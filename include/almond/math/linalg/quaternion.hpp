#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <expected>
#include <limits>
#include <span>
#include <type_traits>

#include "almond/math/core/algebra_traits.hpp"
#include "almond/math/linalg/matrix.hpp"
#include "almond/math/linalg/vector_ops.hpp"
#include "almond/math/numbers/quaternion_rules.hpp"

namespace almond::math::linalg
{
	template <detail::SupportedCoefficient T = float>
	class Quat
	{
	public:
		constexpr Quat() noexcept = default;
		constexpr Quat(T real, T x, T y, T z) noexcept : coefficients_{make_vec(real, x, y, z)} {}
		explicit constexpr Quat(Vec4<T> coefficients) noexcept : coefficients_{coefficients} {}
		constexpr Quat(T real, const Vec3<T>& imaginary) noexcept
			// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			: Quat(real, imaginary[0], imaginary[1], imaginary[2])
		{}

		[[nodiscard]] constexpr auto coefficients() const& noexcept -> const Vec4<T>&
		{
			return coefficients_;
		}

		// The scalar is the first of exactly four coefficients.
		// NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
		[[nodiscard]] constexpr auto real() const noexcept -> T
		{
			return coefficients_[0];
		}
		[[nodiscard]] constexpr auto imaginary() const noexcept -> Vec3<T>
		{
			return make_vec(coefficients_[1], coefficients_[2], coefficients_[3]);
		}
		// NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)

	private:
		Vec4<T> coefficients_;
	};

	template <detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto hamilton_product(const Quat<T>& lhs, const Quat<T>& rhs) noexcept -> Quat<T>
	{
		return numbers::quaternion_detail::product<-1>(lhs, rhs);
	}

	template <detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto conjugate(const Quat<T>& value) noexcept -> Quat<T>
	{
		return numbers::quaternion_detail::conjugated(value);
	}

	template <detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto operator*(const Quat<T>& a, const Quat<T>& b) noexcept -> Quat<T>
	{
		return hamilton_product(a, b);
	}
	template <detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto operator*(std::type_identity_t<T> factor, const Quat<T>& a) noexcept -> Quat<T>
	{
		return Quat<T>{scale(a.coefficients(), factor)};
	}
	template <detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto operator==(const Quat<T>& a, const Quat<T>& b) noexcept -> bool
	{
		return std::ranges::equal(std::span{a.coefficients().coefficients().data(), 4},
		                          std::span{b.coefficients().coefficients().data(), 4});
	}
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto is_finite(const Quat<T>& x) noexcept -> bool
	{
		return detail::finite(x.coefficients());
	}
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto is_invertible(const Quat<T>& x) noexcept -> bool
	{
		return is_finite(x) && x != Quat<T>{};
	}

	template <detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto operator+(const Quat<T>& a, const Quat<T>& b) noexcept -> Quat<T>
	{
		return Quat<T>{a.coefficients() + b.coefficients()};
	}

	template <detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto operator-(const Quat<T>& a, const Quat<T>& b) noexcept -> Quat<T>
	{
		return Quat<T>{a.coefficients() - b.coefficients()};
	}

	template <detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto operator-(const Quat<T>& value) noexcept -> Quat<T>
	{
		return Quat<T>{-value.coefficients()};
	}

	template <detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto operator*(const Quat<T>& a, std::type_identity_t<T> factor) noexcept -> Quat<T>
	{
		return Quat<T>{scale(a.coefficients(), factor)};
	}

	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto norm(const Quat<T>& value) noexcept -> T
	{
		return length(value.coefficients());
	}

	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto try_inverse(const Quat<T>& value) noexcept -> std::expected<Quat<T>, NumericError>
	{
		if (!detail::finite(value.coefficients()))
		{
			return std::unexpected(NumericError::non_finite);
		}
		const auto coefficients = std::span{value.coefficients().coefficients().data(), 4};
		const auto maximum = std::abs(std::ranges::max(coefficients, {},
		                                               [](T x)
		                                               {
														   return std::abs(x);
													   }));
		if (maximum == T{})
		{
			return std::unexpected(NumericError::zero_length);
		}
		const auto scaled = value.coefficients() / maximum;
		const auto output = (conjugate(Quat<T>{scaled}).coefficients() / dot(scaled, scaled)) / maximum;
		if (!detail::finite(output))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		return Quat<T>{output};
	}

	/// A proper rotation between ordered orthonormal coordinate frames.
	template <detail::SupportedCoefficient T = float, typename From = void, typename To = From>
	class UnitQuat
	{
	public:
		[[nodiscard]] static constexpr auto identity() noexcept -> UnitQuat
		requires std::same_as<From, To>
		{
			return UnitQuat{Quat<T>{T{1}, T{}, T{}, T{}}};
		}

		[[nodiscard]] static auto from_quat(const Quat<T>& raw) noexcept -> std::expected<UnitQuat, NumericError>
		{
			const auto normalized = try_normalize(raw.coefficients());
			if (!normalized)
			{
				return std::unexpected(normalized.error());
			}
			return UnitQuat{Quat<T>{*normalized}};
		}

		[[nodiscard]] static auto from_axis_angle(const Vec3<T, From>& axis, T radians) noexcept
			-> std::expected<UnitQuat, NumericError>
		{
			if (!std::isfinite(radians))
			{
				return std::unexpected(NumericError::non_finite);
			}
			const auto direction = try_normalize(axis);
			if (!direction)
			{
				return std::unexpected(direction.error());
			}
			const auto half = radians / T{2};
			const auto imaginary = scale(*direction, std::sin(half));
			// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			return from_quat(Quat<T>{std::cos(half), imaginary[0], imaginary[1], imaginary[2]});
		}

		[[nodiscard]] constexpr auto raw() const& noexcept -> const Quat<T>&
		{
			return value_;
		}

	private:
		explicit constexpr UnitQuat(Quat<T> checked) noexcept : value_{checked} {}

		Quat<T> value_;
	};

	template <detail::SupportedCoefficient T, typename From, typename Intermediate, typename To>
	[[nodiscard]] auto compose(const UnitQuat<T, Intermediate, To>& after,
	                           const UnitQuat<T, From, Intermediate>& before) noexcept -> UnitQuat<T, From, To>
	{
		// The product of unit quaternions is finite and nonzero. Normalize to remove rounding drift.
		return *UnitQuat<T, From, To>::from_quat(hamilton_product(after.raw(), before.raw()));
	}

	template <detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto inverse(const UnitQuat<T, From, To>& rotation) noexcept -> UnitQuat<T, To, From>
	{
		return *UnitQuat<T, To, From>::from_quat(conjugate(rotation.raw()));
	}

	template <detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] constexpr auto rotate(const UnitQuat<T, From, To>& rotation, const Vec3<T, From>& value) noexcept
		-> Vec3<T, To>
	{
		const auto xyz = rotation.raw().imaginary();
		// NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
		const auto axis = make_vec<T, From>(xyz[0], xyz[1], xyz[2]);
		const auto offset = scale(cross(axis, value), T{2});
		const auto result = value + scale(offset, rotation.raw().real()) + cross(axis, offset);
		return make_vec<T, To>(result[0], result[1], result[2]);
		// NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
	}

	template <detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] constexpr auto to_matrix(const UnitQuat<T, From, To>& rotation) noexcept
		-> LinearMap<VectorSpace<3, From>, VectorSpace<3, To>, T>
	{
		LinearMap<VectorSpace<3, From>, VectorSpace<3, To>, T> result;
		constexpr auto dimension = Vec3<T>::shape_type::size;
		for (std::size_t column = 0; column < dimension; ++column)
		{
			Vec3<T, From> basis;
			// NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			basis[column] = T{1};
			const auto image = rotate(rotation, basis);
			for (std::size_t row = 0; row < dimension; ++row)
			{
				result(row, column) = image[row];
			}
			// NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
		}
		return result;
	}

	template <detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto try_rotation(const LinearMap<VectorSpace<3, From>, VectorSpace<3, To>, T>& matrix) noexcept
		-> std::expected<UnitQuat<T, From, To>, NumericError>
	{
		if (!detail::finite(matrix))
		{
			return std::unexpected(NumericError::non_finite);
		}
		constexpr auto tolerance = T{64} * std::numeric_limits<T>::epsilon();
		constexpr auto dimension = Vec3<T>::shape_type::size;
		const auto gram = compose(transpose(matrix), matrix);
		for (std::size_t row = 0; row < dimension; ++row)
		{
			for (std::size_t column = 0; column < dimension; ++column)
			{
				const auto difference = gram(row, column) - (row == column ? T{1} : T{});
				if (!(std::abs(difference) <= tolerance))
				{
					return std::unexpected(NumericError::invalid_argument);
				}
			}
		}
		if (determinant(matrix) <= T{})
		{
			return std::unexpected(NumericError::invalid_argument);
		}
		const auto trace = matrix(0, 0) + matrix(1, 1) + matrix(2, 2);
		if (trace > T{})
		{
			const auto sum = T{2} * std::sqrt(T{1} + trace);
			return UnitQuat<T, From, To>::from_quat(Quat<T>{sum / T{4}, (matrix(2, 1) - matrix(1, 2)) / sum,
			                                                (matrix(0, 2) - matrix(2, 0)) / sum,
			                                                (matrix(1, 0) - matrix(0, 1)) / sum});
		}
		std::size_t axis = 0;
		for (std::size_t index = 1; index < dimension; ++index)
		{
			if (matrix(index, index) > matrix(axis, axis))
			{
				axis = index;
			}
		}
		const auto next = (axis + 1) % dimension;
		const auto last = (axis + 2) % dimension;
		const auto sum = T{2} * std::sqrt(T{1} + matrix(axis, axis) - matrix(next, next) - matrix(last, last));
		std::array<T, dimension> imaginary{};
		imaginary.at(axis) = sum / T{4};
		imaginary.at(next) = (matrix(next, axis) + matrix(axis, next)) / sum;
		imaginary.at(last) = (matrix(last, axis) + matrix(axis, last)) / sum;
		return UnitQuat<T, From, To>::from_quat(Quat<T>{(matrix(last, next) - matrix(next, last)) / sum,
		                                                imaginary.front(), std::get<1>(imaginary), imaginary.back()});
	}

	namespace rotation_detail
	{
		/// Choose the same representative for equally short WXYZ arcs.
		template <detail::SupportedCoefficient T>
		[[nodiscard]] constexpr auto canonical(const Quat<T>& q) noexcept -> Quat<T>
		{
			const auto values = std::span{q.coefficients().coefficients().data(), 4};
			for (const auto value : values)
			{
				if (value != T{})
				{
					return value < T{} ? Quat<T>{-q.coefficients()} : q;
				}
			}
			return q;
		}
	} // namespace rotation_detail

	template <detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto slerp(const UnitQuat<T, From, To>& first, const UnitQuat<T, From, To>& second,
	                         std::same_as<T> auto weight) noexcept -> std::expected<UnitQuat<T, From, To>, NumericError>
	{
		if (!std::isfinite(weight))
		{
			return std::unexpected(NumericError::non_finite);
		}
		if (weight < T{} || weight > T{1})
		{
			return std::unexpected(NumericError::invalid_argument);
		}
		const auto left = rotation_detail::canonical(first.raw()).coefficients();
		const auto right = rotation_detail::canonical(second.raw()).coefficients();
		const auto signed_dot = dot(left, right);
		const auto aligned = scale(right, signed_dot < T{} ? T{-1} : T{1});
		const auto cosine = std::min(T{1}, std::abs(signed_dot));
		constexpr auto nearly_aligned = T{8} * std::numeric_limits<T>::epsilon();
		if (T{1} - cosine <= nearly_aligned)
		{
			return UnitQuat<T, From, To>::from_quat(Quat<T>{mix(left, aligned, weight)});
		}
		const auto angle = std::acos(cosine);
		const auto sine = std::sin(angle);
		return UnitQuat<T, From, To>::from_quat(Quat<T>{scale(left, std::sin((T{1} - weight) * angle) / sine) +
		                                                scale(aligned, std::sin(weight * angle) / sine)});
	}
} // namespace almond::math::linalg

namespace almond::math
{
	template <detail::SupportedCoefficient T>
	struct coefficient_traits<linalg::Quat<T>> : numbers::quaternion_detail::QuaternionCoefficient<linalg::Quat<T>> {};
	template <>
	struct algebra_traits<numbers::QuaternionAlgebra<-1>>
	{
		static constexpr std::size_t dimension = 4;
		template <detail::SupportedCoefficient T>
		using number_type = linalg::Quat<T>;
	};
} // namespace almond::math
