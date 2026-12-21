#pragma once
#include "almond/math/discrete/shape_energy.hpp"
namespace almond::math::discrete
{
	struct FrameProjection
	{
		Spinors oriented;
		std::vector<Vec> edges;
		sp::Vector mismatch;
		Projection output;
	};
	SpinResult<FrameProjection> project_frames(const Complex&, const ShapeProblem&, std::span<const Quaternion>);
	SpinResult<Spinors> correct_frames(const Complex&, const Metric&, const FrameProjection&, double dt,
	                                   double penalty);
} // namespace almond::math::discrete
