#include "almond/math/linalg/sparse/differentiation.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool implicit_solution()
	{
		using namespace linalg::sparse;
		Triplets entries{{0, 0, 2}, {0, 1, 3}, {0, 1, -2}, {1, 1, 1}};
		auto a = Matrix::assemble(2, 2, entries).value();
		Plan p;
		Vector b{4, 2}, w{2, 3}, db(2), da{0, 1, 0, 0};
		if (!p.prepare(a, {Method::lu}))
			return false;
		auto s = p.solve(b).value();
		auto l = Linearization::at(p, s, entries).value();
		auto dx = l.jvp(p, db, da).value();
		auto g = l.vjp(p, w).value();
		if (s.x != Vector{1, 2} || dx != Vector{-1, 0} || g.rhs != Vector{1, 2} || g.entries[1] != -2 ||
		    g.entries[2] != -2 || dot(w, dx) != dot(da, g.entries))
			return false;
		s.converged = false;
		if (Linearization::at(p, s, entries))
			return false;
		Constraints c;
		c.fixed = {1};
		if (!p.prepare(a, {Method::lu}, c) || l.vjp(p, w).error() != Error::stale)
			return false;
		auto fixed = Linearization::at(p, p.solve(b, Vector{2}).value(), entries).value();
		auto df = fixed.jvp(p, db, Vector(4), Vector{1}).value();
		auto v = fixed.vjp(p, w).value();
		if (df != Vector{-.5, 1} || dot(df, w) != v.prescribed[0] || v.rhs[1] != 0)
			return false;
		auto rank_loss = Matrix::diagonal(Vector{0, 1}).value();
		return !p.prepare(rank_loss, {Method::lu}) && !fixed.vjp(p, w);
	}
} // namespace almond::math::tests
