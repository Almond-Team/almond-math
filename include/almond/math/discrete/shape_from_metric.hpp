#pragma once
#include "almond/math/discrete/shape_edges.hpp"
#include "almond/math/discrete/shape_solver.hpp"
namespace almond::math::discrete
{
	enum class ClassStatus
	{
		matched,
		changed,
		vertex_defect,
		ambiguous,
		collapsed
	};
	struct RimReport
	{
		ClassStatus status = ClassStatus::matched;
		std::vector<std::optional<bool>> xi;
		std::vector<Id> ambiguous_edges, defects;
		std::vector<int> original, recovered;
	};
	struct ComponentError
	{
		double maximum{}, rms{}, mismatch{}, closure{}, period{}, reaction{};
		Id count{};
	};
	struct ShapeQuality
	{
		std::vector<ComponentError> components;
		std::vector<Id> collapsed;
		RimReport rim;
		bool lengths_ok = true;
	};
	struct ShapeResult
	{
		std::vector<int> bits;
		std::uint32_t seed;
		OptimizedFrames optimization;
		FrameProjection geometry;
		ShapeQuality quality;
	};
	SpinResult<RimReport> rim_bits(const Complex&, const ShapeProblem&, std::span<const Quaternion> fitted);
	SpinResult<ShapeQuality> diagnose(const Complex&, const ShapeProblem&, const FrameProjection&, double tolerance);
	SpinResult<ShapeResult> recover(const Complex&, const ShapeProblem&, const ShapeOptions& options = {});
	SpinResult<ShapeResult> shape_from_metric(const Complex&, sp::Input lengths, const ShapeInput& input = {},
	                                          const ShapeOptions& options = {});
} // namespace almond::math::discrete
