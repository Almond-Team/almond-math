#include "almond/math/discrete/spin_structure.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool surface_spin()
	{
		using namespace discrete;
		for (auto s : {cases::plane(2), cases::sphere(), cases::ring(), cases::torus()})
		{
			cases::Mesh input(s);
			auto& c = input.c;
			auto m = Metric::from_positions(c, input.x).value();
			auto t = SpinStructure::build(c, m);
			auto extracted = SpinStructure::extract(c, m, input.x);
			if (!t || !extracted)
				return false;
			for (Id i = 0; i < c.count(1); ++i)
			{
				auto& f = c.cell(1, i).cofaces;
				if (f.size() == 2)
				{
					auto a = f[0].id, b = f[1].id;
					auto q = t->lift(c, a, b).value();
					if (magnitude(q * q - m.transport(c, a, b).value()) > 1e-10 ||
					    magnitude(t->lift(c, b, a).value() * q - Phase{1}) > 1e-10)
						return false;
				}
			}
			Id rank = s.points.size() == 64 ? 2 : s.points.size() == 8 ? 1 : 0;
			std::vector<int> signs(c.count(2), 1);
			signs[0] = -1;
			auto changed = t->gauge(c, signs).value();
			if (t->compare(c, m, changed).value() != std::vector<int>(rank))
				return false;
			for (Id mask = 0; mask < (1uz << rank); ++mask)
			{
				std::vector<int> bits(rank);
				for (Id i = 0; i < rank; ++i)
					bits[i] = int((mask >> i) & 1);
				auto other = changed.select(c, m, bits).value();
				if (t->compare(c, m, other).value() != bits || other.select(c, m, bits)->tau != changed.tau)
					return false;
			}
			if (c.count(0) == 9)
			{
				auto loop = vertex_loop(c, 4).value();
				if (t->quadratic(c, m, loop).value())
					return false;
				auto e = common_edge(c, loop[0], loop[1]).value();
				t->tau[e] = -t->tau[e];
				if (t->check(c, m).error().reason != SpinError::vertex || !t->repair(c, m) ||
				    t->quadratic(c, m, loop).value())
					return false;
				t->tau[e] = Phase{.1};
				if (t->check(c, m).error().reason != SpinError::not_lifted)
					return false;
			}
			input.x[c.face(0)[0]] = input.x[c.face(0)[1]];
			if (SpinStructure::extract(c, m, input.x).error().reason != SpinError::rank)
				return false;
		}
		auto moebius =
			Complex::surface(
				6, std::array<topology::Face, 6>{{{0, 2, 3}, {0, 3, 1}, {2, 4, 5}, {2, 5, 3}, {4, 1, 0}, {4, 0, 5}}})
				.value();
		return SpinStructure::build(moebius, {}).error().reason == SpinError::topology;
	}
} // namespace almond::math::tests
