#pragma once
#include "almond/math/discrete/shape_energy.hpp"
namespace almond::math::discrete
{
	struct ShapeOptions
	{
		std::vector<Stiffness> stages{{1, 1, 1, 1}, {1, .1, 1, .1}, {1, .01, 1, .1}, {1, 0, 1, .1}};
		Id descent_steps = 16, refinement_steps = 96;
		double step = 1, tolerance = 1e-8, bend_floor = .1, length_tolerance = 1e-6;
		std::optional<double> feedback;
	};
	enum class Stop
	{
		stationary,
		budget,
		singular,
		line_search,
		feedback_error
	};
	struct ShapeStep
	{
		double energy{}, stationarity{}, unit_error{}, dt{}, tangency{}, projection_error{};
		bool refinement{};
	};
	struct ShapeStage
	{
		Stiffness stiffness;
		Spinors initial, final_field;
		std::vector<ShapeStep> history;
		Stop stop = Stop::budget;
	};
	struct OptimizedFrames
	{
		Spinors frames;
		std::vector<ShapeStage> stages;
		Id factorizations{}, solves{}, projections{};
		std::optional<SpinFailure> issue;
		bool converged() const
		{
			return !stages.empty() && stages.back().stop == Stop::stationary;
		}
	};
	SpinResult<Spinors> quasi_newton(const ShapeProblem&, std::span<const Quaternion>, const FrameEnergy&);
	SpinResult<OptimizedFrames> optimize(const Complex&, const ShapeProblem&, const ShapeOptions& options = {});
} // namespace almond::math::discrete
