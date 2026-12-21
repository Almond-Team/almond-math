#include "almond/math/discrete/shape_energy.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool shape_pairs()
	{
		using namespace discrete;
		cases::Mesh input(cases::square());
		auto& c = input.c;
		auto lengths = edge_lengths(c, input.x).value();
		ShapeInput in;
		in.weights = PairWeights::cotangent;
		auto cot = ShapeProblem::prepare(c, lengths, in);
		if (cot || cot.error().reason != SpinError::weights)
			return false;
		auto p = ShapeProblem::prepare(c, lengths).value();
		auto e = p.pairs.front();
		auto q = p.initial;
		auto energy = frame_energy(p, q, {1, 1, 1, 1}).value();
		if (std::abs(e.weight * p.weights[e.edge] - 1) > 1e-12 || std::abs(length(energy.edges[0].mean) - 1) > 1e-12)
			return false;
		q[e.j] = -(e.transition * q[e.i]);
		if (frame_energy(p, q, {1, 1, 1, 1}).error().reason != SpinError::antipodal)
			return false;
		auto tri = Complex::surface(3, std::array<topology::Face, 1>{topology::Face{0, 1, 2}}).value();
		auto t = ShapeProblem::prepare(tri, sp::Vector{3, 4, 5}).value();
		return t.pairs.empty() && std::abs(t.metric.faces[0].area - 6) < 1e-12 &&
		       frame_energy(t, t.initial, {1, 1, 1, 1})->value == 0;
	}
} // namespace almond::math::tests
