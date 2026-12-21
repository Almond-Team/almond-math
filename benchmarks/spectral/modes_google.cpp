#include <benchmark/benchmark.h>
#include <chrono>
#include <map>

#include "../../tests/cases/discrete.hpp"
#include "almond/math/discrete/mass.hpp"
#include "almond/math/spectral/sh/basis.hpp"
#include "almond/math/spectral/surface.hpp"
namespace
{
	using namespace almond::math;
	namespace ss = surface_spectrum;
	namespace sp = linalg::sparse;
	using namespace tests::cases;
	Surface refine(Surface mesh)
	{
		auto faces = mesh.faces;
		mesh.faces.clear();
		std::map<topology::Edge, std::size_t> ids;
		auto mid = [&](auto a, auto b)
		{
			auto [it, inserted] = ids.emplace(topology::Edge{std::min(a, b), std::max(a, b)}, mesh.points.size());
			if (inserted)
			{
				auto x = mesh.points[a];
				for (int i = 0; i < 3; i++)
					x[i] += mesh.points[b][i];
				auto r = std::hypot(x[0], x[1], x[2]);
				for (auto& v : x)
					v /= r;
				mesh.points.push_back(x);
			}
			return it->second;
		};
		for (auto [a, b, c] : faces)
		{
			auto u = mid(a, b), v = mid(b, c), w = mid(c, a);
			mesh.faces.insert(mesh.faces.end(), {{a, u, w}, {b, v, u}, {c, w, v}, {u, v, w}});
		}
		return mesh;
	}
	void surface_case(benchmark::State& state, unsigned level, unsigned op)
	{
		auto mesh = sphere();
		for (unsigned i = 0; i < level; i++)
			mesh = refine(mesh);
		Mesh data(mesh);
		auto stars = discrete::triangle_stars(data.c, data.x).value();
		auto k = stars.stiffness(data.c).value(), m = sp::Matrix::diagonal(stars.weights[0]).value();
		auto n = m.rows();
		ss::Metric metric{data.c.revision(), 1, ss::Mass::lumped};
		auto prepare = [&]
		{
			return ss::prepare(k, m, {16, 10, 200, 1.e-4, 1.e-10}, ss::Cut::reject, metric);
		};
		auto p = prepare();
		if (!p)
		{
			state.SkipWithError("eigensolver");
			return;
		}
		auto& s = p->spectrum;
		sp::Vector x(n);
		double orth = 0, residual = 0;
		for (unsigned i = 0; i < 16; i++)
		{
			auto mass = m.apply(s.modes[i]).value(), stiff = k.apply(s.modes[i]).value();
			for (std::size_t j = 0; j < n; j++)
				stiff[j] -= s.values[i] * mass[j];
			residual = std::max(residual, sp::norm(stiff));
			for (unsigned j = 0; j < 16; j++)
				orth = std::max(orth, std::abs(sp::dot(mass, s.modes[j]) - (i == j)));
		}
		auto& counters = state.counters;
		counters["orthogonality"] = orth;
		counters["residual"] = residual;
		if (orth > 1e-8 || residual > 1e-6)
		{
			state.SkipWithError("invalid Ritz basis");
			return;
		}
		for (unsigned l = 0; l <= 3; l++)
		{
			double worst = 0, lambda = 0;
			unsigned a = l * l, b = (l + 1) * (l + 1);
			if (!std::ranges::binary_search(s.boundaries, b))
			{
				state.SkipWithError("split shell");
				return;
			}
			for (unsigned i = a; i < b; i++)
			{
				for (std::size_t j = 0; j < n; j++)
					x[j] = sh::low_basis(geometry::Direction<double>{data.x[j]}).value()[i];
				auto y = s.project(x, a, b).value();
				worst = std::max(worst, ss::error(s, x, y).value() / std::sqrt(sp::dot(x, m.apply(x).value())));
				lambda = std::max(lambda, std::abs(s.values[i] - double(l * (l + 1))));
			}
			if (worst > .3 || lambda > 3)
			{
				state.SkipWithError("sphere mismatch");
				return;
			}
			counters["eigen_error" + std::to_string(l)] = lambda;
			counters["projection_error" + std::to_string(l)] = worst;
		}
		for (std::size_t j = 0; j < n; ++j)
			x[j] = std::abs(data.x[j][0]);
		auto c = s.coefficients(x).value();
		auto heat = ss::Filter::heat(s, p->band, .1).value();
		counters["samples"] = double(n);
		counters["spectrum_bytes"] =
			double(s.mass.bytes() + sizeof(double) * (16 * n + 32) + sizeof(std::size_t) * s.boundaries.size());
		counters["truncation"] = ss::error(s, x, s.reconstruct(c).value()).value();
		for (auto _ : state)
		{
			auto t = std::chrono::steady_clock::now();
			if (op == 0)
			{
				auto result = prepare();
				benchmark::DoNotOptimize(result);
			}
			if (op == 1)
			{
				auto result = s.coefficients(x);
				benchmark::DoNotOptimize(result);
			}
			if (op == 2)
			{
				auto result = s.reconstruct(c);
				benchmark::DoNotOptimize(result);
			}
			if (op >= 3)
				for (unsigned j = 0; j < (op == 3 ? 1u : 8u); j++)
				{
					auto result = heat.apply(s, metric, x);
					benchmark::DoNotOptimize(result);
				}
			state.SetIterationTime(std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
		}
	}
	const auto registration = []
	{
		for (unsigned l : {2u, 3u})
		{
			unsigned op = 0;
			for (auto name : {"prepare", "project", "reconstruct", "heat", "channels8"})
				benchmark::RegisterBenchmark(("modes/" + std::string(name) + "/" + std::to_string(l)).c_str(),
				                             surface_case, l, op++)
					->UseManualTime();
		}
		return true;
	}();
} // namespace
