#pragma once

#include <expected>

#include "almond/math/batch.hpp"
#include "almond/math/ga/ega3.hpp"
#include "almond/math/ga/pga3.hpp"

namespace almond::math::batch
{
	template <typename T, typename Frame = void>
	using DirectionSetView = geometry::SpatialSetView<T, Frame, geometry::SpatialRole::direction>;

	template <almond::math::detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto rotate_directions(const ga::ega3::Rotor<T, From, To>& rotor,
	                                     const DirectionSetView<const T, From>& input,
	                                     const DirectionSetView<T, To>& output) noexcept
		-> std::expected<void, BatchError>
	{
		return detail::transform(geometry::Affine<T, From, To>{linalg::to_matrix(rotor.to_quaternion()), {}}, input,
		                         output);
	}

	/// Uses Cartesian coordinates of finite PGA points, with the homogeneous weight implicitly one.
	template <almond::math::detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto transform_points(const ga::pga3::Motor<T, From, To>& motor,
	                                    const geometry::PointSetView<const T, From>& input,
	                                    const geometry::PointSetView<T, To>& output) noexcept
		-> std::expected<void, BatchError>
	{
		return transform_points(geometry::to_affine(motor.to_rigid()), input, output);
	}

	/// Uses Cartesian coordinates of finite CGA points under the similarity subgroup.
	template <almond::math::detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto transform_cga_points(const geometry::Similarity<T, From, To>& similarity,
	                                        const geometry::PointSetView<const T, From>& input,
	                                        const geometry::PointSetView<T, To>& output) noexcept
		-> std::expected<void, BatchError>
	{
		return transform_points(geometry::to_affine(similarity), input, output);
	}
} // namespace almond::math::batch
