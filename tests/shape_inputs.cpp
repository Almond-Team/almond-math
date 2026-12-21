#include "almond/math/discrete/shape_energy.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool shape_inputs()
	{
		using namespace discrete;
		cases::Mesh ring(cases::ring());
		auto& c = ring.c;
		auto lengths = edge_lengths(c, ring.x).value();
		ShapeInput in;
		in.bits = {1};
		auto a = ShapeProblem::prepare(c, lengths, in).value();
		auto b = ShapeProblem::prepare(c, lengths, in).value();
		if (pack(a.initial) != pack(b.initial) || a.bits != in.bits)
			return false;
		in.field = a.initial;
		in.seed = 13;
		if (pack(ShapeProblem::prepare(c, lengths, in)->initial) != pack(a.initial))
			return false;
		in.field.clear();
		if (pack(ShapeProblem::prepare(c, lengths, in)->initial) == pack(a.initial))
			return false;
		in.bits.clear();
		in.embedding = ring.x;
		auto d = ShapeProblem::prepare(c, lengths, in);
		if (!d || pack(d->initial) != pack(fit_frames(c, d->metric, ring.x).value()))
			return false;
		lengths[0] = 100;
		return !ShapeProblem::prepare(c, lengths);
	}
} // namespace almond::math::tests
