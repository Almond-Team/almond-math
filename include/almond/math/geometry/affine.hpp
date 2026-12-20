#pragma once

#include <cmath>
#include <expected>
#include <utility>

#include "almond/math/geometry/primitives.hpp"
#include "almond/math/linalg/inverse.hpp"
#include "almond/math/linalg/quaternion.hpp"

namespace almond::math::geometry
{
	template <detail::SupportedCoefficient T = float, typename From = void, typename To = From, std::size_t N = 3>
	struct Affine
	{
		linalg::LinearMap<VectorSpace<N, From>, VectorSpace<N, To>, T> linear;
		Displacement<T, To, N> translation;
	};

	template <detail::SupportedCoefficient T = float, typename From = void, typename To = From>
	struct Rigid
	{
		linalg::UnitQuat<T, From, To> rotation;
		Displacement<T, To> translation;
	};

	template <detail::SupportedCoefficient T = float, typename From = void, typename To = From>
	class Similarity
	{
	public:
		[[nodiscard]] static auto make(Rigid<T, From, To> rigid, T factor) noexcept
			-> std::expected<Similarity, NumericError>
		{
			if (!std::isfinite(factor) || !detail::finite(rigid.translation.coordinates()))
			{
				return std::unexpected(NumericError::non_finite);
			}
			if (factor <= T{})
			{
				return std::unexpected(NumericError::invalid_argument);
			}
			return Similarity{rigid, factor};
		}

		[[nodiscard]] constexpr auto rigid() const noexcept -> Rigid<T, From, To>
		{
			return rigid_;
		}
		[[nodiscard]] constexpr auto factor() const noexcept -> T
		{
			return factor_;
		}

	private:
		constexpr Similarity(Rigid<T, From, To> rigid, T factor) noexcept : rigid_{rigid}, factor_{factor} {}
		Rigid<T, From, To> rigid_;
		T factor_;
	};

	template <detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] constexpr auto to_affine(const Rigid<T, From, To>& value) noexcept -> Affine<T, From, To>
	{
		return {linalg::to_matrix(value.rotation), value.translation};
	}

	template <detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] constexpr auto to_affine(const Similarity<T, From, To>& value) noexcept -> Affine<T, From, To>
	{
		return {scale(linalg::to_matrix(value.rigid().rotation), value.factor()), value.rigid().translation};
	}

	template <detail::SupportedCoefficient T, typename From, typename Middle, typename To, std::size_t N>
	[[nodiscard]] constexpr auto compose(const Affine<T, Middle, To, N>& after,
	                                     const Affine<T, From, Middle, N>& before) noexcept -> Affine<T, From, To, N>
	{
		return {linalg::compose(after.linear, before.linear),
		        Displacement<T, To, N>{linalg::apply(after.linear, before.translation.coordinates()) +
		                               after.translation.coordinates()}};
	}

	template <detail::SupportedCoefficient T, typename From, typename Middle, typename To>
	[[nodiscard]] auto compose(const Rigid<T, Middle, To>& after, const Rigid<T, From, Middle>& before) noexcept
		-> Rigid<T, From, To>
	{
		return {linalg::compose(after.rotation, before.rotation),
		        Displacement<T, To>{linalg::rotate(after.rotation, before.translation.coordinates()) +
		                            after.translation.coordinates()}};
	}

	template <detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto inverse(const Rigid<T, From, To>& value) noexcept -> Rigid<T, To, From>
	{
		const auto rotation = linalg::inverse(value.rotation);
		return {rotation,
		        Displacement<T, From>{scale(linalg::rotate(rotation, value.translation.coordinates()), T{-1})}};
	}

	template <detail::SupportedCoefficient T, typename From, typename To, std::size_t N>
	[[nodiscard]] auto try_inverse(const Affine<T, From, To, N>& value) noexcept
		-> std::expected<Affine<T, To, From, N>, NumericError>
	{
		if (!detail::finite(value.translation.coordinates()))
		{
			return std::unexpected(NumericError::non_finite);
		}
		const auto linear = linalg::try_inverse(value.linear);
		if (!linear)
		{
			return std::unexpected(linear.error());
		}
		const auto translation = scale(linalg::apply(*linear, value.translation.coordinates()), T{-1});
		if (!detail::finite(translation))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		return Affine<T, To, From, N>{*linear, Displacement<T, From, N>{translation}};
	}

	template <detail::SupportedCoefficient T, typename From, typename To, std::size_t N>
	[[nodiscard]] constexpr auto transform_point(const Affine<T, From, To, N>& map, Point<T, From, N> value) noexcept
		-> Point<T, To, N>
	{
		return Point<T, To, N>{linalg::apply(map.linear, value.coordinates()) + map.translation.coordinates()};
	}

	template <detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] constexpr auto transform_point(const Rigid<T, From, To>& map, Point<T, From> value) noexcept
		-> Point<T, To>
	{
		return Point<T, To>{linalg::rotate(map.rotation, value.coordinates()) + map.translation.coordinates()};
	}

	template <detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] constexpr auto transform_point(const Similarity<T, From, To>& map, Point<T, From> value) noexcept
		-> Point<T, To>
	{
		return Point<T, To>{scale(linalg::rotate(map.rigid().rotation, value.coordinates()), map.factor()) +
		                    map.rigid().translation.coordinates()};
	}

	template <detail::SupportedCoefficient T, typename From, typename To, std::size_t N>
	[[nodiscard]] constexpr auto transform_displacement(const Affine<T, From, To, N>& map,
	                                                    Displacement<T, From, N> value) noexcept
		-> Displacement<T, To, N>
	{
		return Displacement<T, To, N>{linalg::apply(map.linear, value.coordinates())};
	}

	template <detail::SupportedCoefficient T, typename From, typename To, std::size_t N>
	[[nodiscard]] constexpr auto transform_direction(const Affine<T, From, To, N>& map,
	                                                 Direction<T, From, N> value) noexcept -> Direction<T, To, N>
	{
		return Direction<T, To, N>{linalg::apply(map.linear, value.coordinates())};
	}

	/// This rule assumes the frame change is independent of time.
	template <detail::SupportedCoefficient T, typename From, typename To, std::size_t N>
	[[nodiscard]] constexpr auto transform_velocity(const Affine<T, From, To, N>& map,
	                                                Velocity<T, From, N> value) noexcept -> Velocity<T, To, N>
	{
		return Velocity<T, To, N>{linalg::apply(map.linear, value.coordinates())};
	}

	template <detail::SupportedCoefficient T, typename From, typename To, std::size_t N>
	[[nodiscard]] auto normal_matrix(const Affine<T, From, To, N>& map) noexcept
		-> std::expected<linalg::LinearMap<VectorSpace<N, From>, VectorSpace<N, To>, T>, NumericError>
	{
		const auto inverse = linalg::try_inverse(map.linear);
		if (!inverse)
		{
			return std::unexpected(inverse.error());
		}
		return linalg::transpose(*inverse);
	}

	template <detail::SupportedCoefficient T, typename From, typename To, std::size_t N>
	[[nodiscard]] auto transform_normal(const Affine<T, From, To, N>& map, Normal<T, From, N> value) noexcept
		-> std::expected<Normal<T, To, N>, NumericError>
	{
		if (!detail::finite(value.coordinates()))
		{
			return std::unexpected(NumericError::non_finite);
		}
		const auto matrix = normal_matrix(map);
		if (!matrix)
		{
			return std::unexpected(matrix.error());
		}
		const auto result = linalg::apply(*matrix, value.coordinates());
		if (!detail::finite(result))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		return Normal<T, To, N>{result};
	}

	template <detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto transform_plane(const Affine<T, From, To>& map, const Plane<T, From>& value) noexcept
		-> std::expected<Plane<T, To>, NumericError>
	{
		if (!detail::finite(map.translation.coordinates()))
		{
			return std::unexpected(NumericError::non_finite);
		}
		const auto normal = transform_normal(map, value.normal());
		if (!normal)
		{
			return std::unexpected(normal.error());
		}
		const auto offset = value.offset() - pair(*normal, map.translation);
		if (!std::isfinite(offset))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		return Plane<T, To>::make(*normal, offset);
	}
} // namespace almond::math::geometry
