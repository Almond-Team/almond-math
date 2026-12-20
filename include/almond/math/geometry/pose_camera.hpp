#pragma once
#include <optional>

#include "almond/math/geometry/differential_camera.hpp"
#include "almond/math/lie/differential.hpp"
namespace almond::math::geometry
{
	struct ActiveBlocks
	{
		bool pose = true, point = true, calibration = true;
	};
	template <ClipConvention C, lie::Side S, typename Family, typename T, typename World, typename Camera>
	struct PoseObservation
	{
		using Frame = lie::UpdateFrame<S, World, Camera>;
		using Pose = lie::Coordinates<Family, Frame>;
		using Range = PixelSpace<C, Camera>;
		using K = typename Observation<T, C, Camera>::Calibration;
		Element<Range, T> residual;
		T loss;
		std::optional<linalg::LinearMap<Pose, Range, T>> pose;
		std::optional<linalg::LinearMap<VectorSpace<3, World>, Range, T>> point;
		std::optional<linalg::LinearMap<K, Range, T>> calibration;
		[[nodiscard]] auto apply(const lie::Tangent<Family, T, Frame>& v) const -> std::optional<Element<Range, T>>
		{
			if (!pose)
				return {};
			return linalg::apply(*pose, v.data);
		}
		[[nodiscard]] auto pullback(const linalg::Covector<Range, T>& seed) const
			-> std::optional<lie::Cotangent<Family, T, Frame>>
		{
			if (!pose)
				return {};
			return lie::Cotangent<Family, T, Frame>{linalg::pullback(*pose, seed)};
		}
	};
	template <ClipConvention C, lie::Side S, typename Family, typename T, typename World, typename Camera>
	requires(std::same_as<Family, lie::Motion<3>> || std::same_as<Family, lie::Similarity<3>>)
	[[nodiscard]] auto observe_pose(const lie::Group<Family, T, World, Camera>& g, Point<T, World> p,
	                                CameraIntrinsics<T> camera, T near_plane, T far_plane, Viewport<T> viewport,
	                                const Element<PixelSpace<C, Camera>, T>& target, ActiveBlocks active = {})
		-> std::expected<PoseObservation<C, S, Family, T, World, Camera>, NumericError>
	{
		auto obs = observe<C>(camera, near_plane, far_plane, g.apply(p), viewport, target);
		if (!obs)
			return std::unexpected(obs.error());
		PoseObservation<C, S, Family, T, World, Camera> out{obs->residual, obs->loss, {}, {}, {}};
		if (active.pose)
		{
			out.pose = linalg::compose(obs->point.jacobian, lie::action_jacobian<S>(g, p));
			// A uniform left scale cancels analytically in the homogeneous divide.
			if constexpr (S == lie::Side::left && std::same_as<Family, lie::Similarity<3>>)
				(*out.pose)(0, 6) = (*out.pose)(1, 6) = T{};
			if (!detail::finite(*out.pose))
				return std::unexpected(NumericError::out_of_range);
		}
		if (active.point)
		{
			out.point = linalg::compose(obs->point.jacobian, g.linear());
			if (!detail::finite(*out.point))
				return std::unexpected(NumericError::out_of_range);
		}
		if (active.calibration)
			out.calibration = obs->intrinsics;
		return out;
	}
} // namespace almond::math::geometry
