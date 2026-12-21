#include "almond/math/discrete/spin_edges.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool edge_polynomials()
	{
		using namespace discrete;
		auto a = identity_spin(), q = unit(a + basis_spin(3));
		auto x = basis_spin(1).imaginary(), y = basis_spin(2).imaginary();
		for (auto [u, v, w] : {std::tuple{a, a, x},
		                       {a * 2., a * 2., x * 4.},
		                       {q, q, -y},
		                       {a, a * 2., x * (7. / 3)},
		                       {a, -a, x * (1. / 3)}})
		{
			auto e = integrate_edge(x, u, v);
			if (linalg::length(e.value - w) > 1e-12 || linalg::length(integrate_edge(x, -u, -v).value - w) > 1e-12)
				return false;
		}
		auto e = integrate_edge(x, a, -a);
		if (e.parameter != .5 || e.minimum != 0)
			return false;
		cases::Mesh input(cases::square());
		auto b = basis_spin(1);
		auto field = integrate_field(input.c, input.x, Spinors{a, b, -a - b, -a}).value();
		return !field.regular() && field.singular_faces == std::vector<Id>{0} && field.singular_edges.size() == 1;
	}
} // namespace almond::math::tests
