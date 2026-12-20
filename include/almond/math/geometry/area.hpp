#pragma once
#include "almond/math/exterior/map.hpp"
#include "almond/math/geometry/affine.hpp"
namespace almond::math::geometry
{
	template <typename T, typename Frame = void, std::size_t N = 3>
	struct OrientedArea
	{
		exterior::KVector<VectorSpace<N, Frame>, 2, T> bivector;
	};
	template <typename T, typename From, typename To, std::size_t N>
	[[nodiscard]] constexpr auto transform_area(const Affine<T, From, To, N>& map,
	                                            const OrientedArea<T, From, N>& area) noexcept -> OrientedArea<T, To, N>
	{
		return {exterior::pushforward(map.linear, area.bivector)};
	}
	/// Euclidean 3D axial coordinates (23,31,12). Zero area is a valid result.
	template <typename T, typename Frame>
	[[nodiscard]] constexpr auto axial(const OrientedArea<T, Frame>& area) noexcept -> linalg::Vec3<T, Frame>
	{
		const auto& b = area.bivector;
		return linalg::make_vec<T, Frame>(b[2], -b[1], b[0]);
	}
} // namespace almond::math::geometry
