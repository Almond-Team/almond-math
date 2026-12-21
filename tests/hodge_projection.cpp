#include "almond/math/discrete/hodge.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool hodge_projection()
	{
		using namespace discrete;
		cases::Mesh ring(cases::ring());
		auto& c = ring.c;
		auto h = Hodge::prepare(c, ring.x).value();
		auto g = topology::tree_cotree(c).value();
		sp::Vector a;
		for (auto i : g.dual_cycles[0])
			a.push_back(double(i));
		auto r = h.decompose(c, 1, a, g.cycles).value();
		if (r.harmonic_dimension != 1 || r.orthogonality > 1e-10 || r.reconstruction > 1e-12 || r.closed > 1e-10 ||
		    r.coclosed > 1e-10 || std::abs(r.periods[0] - 1) > 1e-10 || sp::norm(r.coexact) > 1e-10)
			return false;
		cases::Mesh disk(cases::plane(2));
		auto& m = disk.c;
		auto absolute = Hodge::prepare(m, disk.x).value();
		sp::Vector v(m.count(1));
		for (Id i = 0; i < v.size(); ++i)
			v[i] = double(i % 3);
		auto decomp = absolute.decompose(m, 1, v).value();
		if (decomp.harmonic_dimension || sp::norm(decomp.harmonic) > 1e-10 || decomp.orthogonality > 1e-10)
			return false;
		auto rel = Relative::boundary(m).value();
		auto restricted = Hodge::prepare(m, disk.x, rel).value();
		sp::Vector u(m.count(0));
		u[4] = 1;
		for (Id i = 0; i < v.size(); ++i)
			if (rel.excluded(1, i))
				v[i] = 0;
		auto du = restricted.derivative(0).apply(u).value();
		auto dv = restricted.delta(1, v).value();
		if (std::abs(sp::dot(du, *restricted.mass(1).apply(v)) - sp::dot(u, *restricted.mass(0).apply(dv))) > 1e-10)
			return false;
		Degrees x{};
		x[0] = u;
		x[1].resize(v.size());
		x[2].resize(m.count(2));
		auto square = restricted.dirac(restricted.dirac(x).value()).value();
		return sp::norm(square[1]) < 1e-12 && sp::norm(square[2]) < 1e-12 &&
		       square[0] == restricted.laplacian(0, u).value() && square[0][4] > 0;
	}
} // namespace almond::math::tests
