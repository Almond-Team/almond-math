#pragma once
#include "almond/math/discrete/spin_edges.hpp"
namespace almond::math::discrete
{
	struct Anchor
	{
		Id vertex;
		Vec position;
	};
	struct Projection
	{
		std::vector<Vec> positions, residuals, closure, periods, reactions;
		double linear_error{}, relative_error{};
		bool exact{};
	};
	class Reconstruction
	{
		Revision revision_{};
		sp::Vector weights_;
		std::vector<topology::Chain> cycles_;
		sp::Plan plan_;
		std::vector<Vec> fixed_;

	public:
		static SpinResult<Reconstruction> prepare(const Complex&, sp::Input weights,
		                                          std::span<const Anchor> anchors = {}, Positions origin = {});
		SpinResult<Projection> project(const Complex&, Positions edges, Positions targets = {},
		                               double tolerance = 1e-9) const;
		const auto& fixed_ids() const
		{
			return plan_.constraints().fixed;
		}
		auto counters() const
		{
			return plan_.counters();
		}
	};
	struct SpinEdit
	{
		EnergyField field;
		Differential differential;
		Projection output;
		Distortion quality;
	};
	SpinResult<SpinEdit> edit(const Complex&, const Metric&, Positions, sp::Input rho,
	                          std::span<const TangentCondition> boundary = {}, std::span<const Anchor> anchors = {},
	                          std::span<const Quaternion> reference = {}, sp::Input weights = {});
} // namespace almond::math::discrete
