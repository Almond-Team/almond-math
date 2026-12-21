#pragma once
#include "almond/math/discrete/poisson.hpp"
#include "almond/math/discrete/surface.hpp"
namespace almond::math::discrete
{
	enum class TimeRule
	{
		absolute,
		mean_edge_squared
	};
	enum class HeatBoundary
	{
		insulated,
		zero,
		average
	};
	struct HeatOptions
	{
		double time = 1;
		TimeRule rule = TimeRule::mean_edge_squared;
		HeatBoundary boundary = HeatBoundary::insulated;
		double poisson_shift{};
		sp::Vector diagonal_mass;
	};
	struct Distance
	{
		sp::Vector heat, values;
		std::vector<Vec> directions;
		std::vector<bool> available, zero_gradient;
		double heat_residual{}, poisson_residual{}, heat_relative{}, poisson_relative{};
	};
	class HeatPlan
	{
		Revision revision_{};
		HeatOptions options_;
		sp::Vector times_;
		std::vector<Id> component_;
		std::vector<geometry::P1<2>> elements_;
		sp::Plan free_, zero_, poisson_;

	public:
		static sp::Result<HeatPlan> prepare(const Complex&, Positions, const HeatOptions& options = {});
		sp::Result<Distance> distance(const Complex&, std::span<const Source>) const;
		const auto& times() const
		{
			return times_;
		}
		Id factorizations() const
		{
			return free_.counters().factorizations + zero_.counters().factorizations +
			       poisson_.counters().factorizations;
		}
	};
} // namespace almond::math::discrete
