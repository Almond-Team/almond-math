#pragma once
#include "almond/math/discrete/reconstruction.hpp"
namespace almond::math::discrete
{
	enum class PairWeights
	{
		positive,
		cotangent
	};
	struct Bend
	{
		Id edge;
		double angle;
	};
	struct ShapeInput
	{
		std::uint32_t seed = 42;
		std::vector<int> bits;
		Spinors field;
		std::vector<Vec> embedding;
		PairWeights weights = PairWeights::positive;
		std::vector<Anchor> anchors;
		std::vector<Bend> bends;
	};
	struct FramePair
	{
		Id edge, i, j;
		Quaternion transition, z;
		double weight;
		bool prescribed;
	};
	struct ShapeProblem
	{
		Metric metric;
		SpinStructure spin;
		std::vector<int> bits;
		std::uint32_t seed;
		Spinors initial;
		sp::Vector weights;
		std::vector<FramePair> pairs;
		std::vector<Id> roots;
		Reconstruction projection;
		std::vector<Anchor> anchors;
		static SpinResult<ShapeProblem> prepare(const Complex&, sp::Input lengths, const ShapeInput& input = {});
	};
	using Stiffness = std::array<double, 4>;
	struct PairEnergy
	{
		Quaternion mean;
		Stiffness terms;
	};
	struct FrameEnergy
	{
		double value{}, stationarity{};
		std::vector<PairEnergy> edges;
		Spinors gradient, tangent, correction;
		sp::Matrix frozen;
	};
	SpinResult<FrameEnergy> frame_energy(const ShapeProblem&, std::span<const Quaternion>, Stiffness,
	                                     double bend_floor = .1);
} // namespace almond::math::discrete
