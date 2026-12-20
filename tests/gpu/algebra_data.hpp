#pragma once
#include "almond/math/gpu/algebra.hpp"
namespace gpu_tests::algebra
{
	using namespace almond::math::gpu;
	struct Sample
	{
		std::array<Spin4Pair, 2> spins;
		std::array<RigidPair, 4> bones;
		Tensor234 tensor;
		Bivector3 area;
		Pose3 pose;
		PoseJacobian jac;
		Float4 point, weights;
		Uint4 indices;
	};
	static_assert(sizeof(Sample) == 512 && offsetof(Sample, tensor) == 192 && offsetof(Sample, jac) == 400 &&
	              offsetof(Sample, indices) == 496);
	inline auto schema() -> Field
	{
		constexpr auto l = Layout::std430;
		const auto v = Format{l, 4}.field();
		const auto u = Format{l, 4}.field(Scalar::uint);
		const auto pair = record(l, {v, v});
		// Slang lowers each fixed array to a one-member record.
		auto fixed = [&](Field f, unsigned n)
		{
			return record(l, {array(f, l, n)});
		};
		auto values = [&](unsigned n)
		{
			return fixed(Format{l, 1}.field(), n);
		};
		return record(l, {fixed(pair, 2), fixed(pair, 4), record(l, {values(36), u}), record(l, {v}), pair,
		                  record(l, {values(12), u}), v, v, u});
	}
} // namespace gpu_tests::algebra
