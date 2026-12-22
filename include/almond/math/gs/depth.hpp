#pragma once

#include <optional>

#include "almond/math/geometry/camera.hpp"

namespace almond::math::gs
{
	enum class SortMetric
	{
		camera_axis,
		squared_distance
	};

	template <typename T>
	struct DepthSample
	{
		T camera_z{}, ndc{}, viewport{}, radius_squared{};
		std::optional<T> ray_parameter;
		[[nodiscard]] auto sort_key(SortMetric metric) const -> T
		{
			return metric == SortMetric::camera_axis ? camera_z : radius_squared;
		}
	};

	template <typename T, geometry::ClipConvention C, typename Frame>
	[[nodiscard]] auto sample_depth(const geometry::Projective<T, C, Frame>& projection,
	                                geometry::Point<T, Frame> point,
	                                std::type_identity_t<std::optional<T>> ray_parameter = {})
		-> std::expected<DepthSample<T>, NumericError>
	{
		const auto ndc = geometry::to_ndc(geometry::to_clip(projection, point));
		if (!ndc)
			return std::unexpected(ndc.error());
		const auto& xyz = point.coordinates();
		const T r = linalg::dot(xyz, xyz);
		if (!std::isfinite(r) || (ray_parameter && !std::isfinite(*ray_parameter)))
			return std::unexpected(NumericError::out_of_range);
		const T z = ndc->coordinates()[2];
		return DepthSample<T>{C.handedness == geometry::Handedness::left ? xyz[2] : -xyz[2], z,
		                      C.depth == geometry::DepthRange::zero_to_one ? z : (z + 1) / 2, r, ray_parameter};
	}
} // namespace almond::math::gs
