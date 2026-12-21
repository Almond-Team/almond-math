#include "almond/math/linalg/sparse/solve.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool sparse_systems()
	{
		using namespace linalg::sparse;
		auto eq = [](double a, double b)
		{
			return std::abs(a - b) < 1e-11;
		};
		auto mat = [](Triplets t)
		{
			return Matrix::assemble(2, 2, t).value();
		};
		auto a = mat({{0, 0, 4}, {0, 1, -1}, {1, 0, -1}, {1, 1, 2}});
		Vector b{2, 3};
		for (auto method : {Method::cholesky, Method::pcg, Method::cg, Method::lu, Method::qr})
		{
			auto s = solve(a, b, {method}).value();
			if (!s.converged || !eq(s.x[0], 1) || !eq(s.x[1], 2) || s.relative > 1e-13)
				return false;
		}
		if (solve(a, b, {Method::cg, 1e-13, 1}).error() != Error::iteration_limit ||
		    solve_with(nullptr, a, b).error() != Error::unavailable)
			return false;
		auto kkt = mat({{0, 0, 2}, {0, 1, 1}, {1, 0, 1}});
		if (solve(kkt, b).error() != Error::not_spd ||
		    solve(kkt, Vector{0, 1}, {Method::indefinite})->x != Vector{1, -2})
			return false;
		auto swap = mat({{0, 1, 2}, {1, 0, 1}, {1, 1, 3}});
		Plan lu;
		if (!lu.prepare(swap, {Method::lu}) || lu.solve(b)->x != Vector{0, 1} ||
		    lu.solve(b, {}, {}, true)->x != Vector{-1.5, 2})
			return false;
		auto fit = Matrix::assemble(2, 1, Triplets{{0, 0, 1}, {1, 0, 1}}).value();
		auto qr = solve(fit, Vector{1, 3}, {Method::qr}).value();
		if (!eq(qr.x[0], 2) || !eq(qr.residual, std::sqrt(2.)) || qr.stationarity > 1e-12 || !qr.converged)
			return false;
		auto k = mat({{0, 0, 1}, {0, 1, -1}, {1, 0, -1}, {1, 1, 1}});
		if (solve(k, b, {Method::qr}).error() != Error::rank || solve(k, b, {Method::lu}).error() != Error::rank)
			return false;
		Plan plan;
		Workspace work;
		if (!plan.prepare(a) || !plan.solve(b, work) || !plan.prepare(a) || !plan.solve(Vector{1, 2}, work) ||
		    work.counters.solves != 2 || plan.counters().factorizations != 1)
			return false;
		Constraints pin;
		pin.fixed = {0};
		if (!plan.prepare(k, {}, pin) || plan.counters().analyses != 2)
			return false;
		auto pinned = plan.solve(Vector{0, 2}, work, Vector{3}).value();
		if (!eq(pinned.x[1], 5) || !eq(pinned.reactions[0], -2) || !eq(pinned.residual, 0) || pinned.violation != 0)
			return false;
		if (!plan.prepare(a, {}, pin) || plan.counters().analyses != 2 || plan.counters().factorizations != 3)
			return false;
		auto diag = Matrix::diagonal(Vector{1, 1}).value();
		if (plan.factor(diag, pin).error() != Error::stale || plan.solve(b).error() != Error::stale ||
		    !plan.prepare(diag, {}, pin) || plan.counters().analyses != 3)
			return false;
		pin.fixed.push_back(0);
		if (plan.prepare(a, {}, pin).error() != Error::conflict)
			return false;
		Constraints constraint;
		constraint.equations = Matrix::assemble(1, 2, Triplets{{0, 0, 1}, {0, 1, 1}}).value();
		if (!plan.prepare(diag, {Method::indefinite}, constraint))
			return false;
		auto constrained = plan.solve(b, {}, Vector{1}).value();
		if (constrained.x != Vector{0, 1} || constrained.violation > 1e-11)
			return false;
		Constraints modes;
		modes.kernel = {{1, 1, 0, 0}, {0, 0, 1, 1}};
		Triplets t;
		k.each(
			[&](auto i, auto j, double v)
			{
				t.push_back({i, j, v});
				t.push_back({i + 2, j + 2, v});
			});
		if (!plan.prepare(Matrix::assemble(4, 4, t).value(), {Method::indefinite}, modes))
			return false;
		return plan.solve(Vector{2, -2, 4, -4})->x == Vector{1, -1, 2, -2} &&
		       plan.solve(Vector{2, -2, 4, -3}).error() == Error::conflict;
	}
} // namespace almond::math::tests
