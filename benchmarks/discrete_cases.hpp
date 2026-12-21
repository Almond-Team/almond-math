#pragma once
#include "../tests/cases/discrete.hpp"
#include "almond/math/linalg/sparse/solve.hpp"

namespace almond::math::benchmarks
{
	namespace sp = linalg::sparse;
	struct SparseCase
	{
		static constexpr std::size_t n = 256;
		sp::Triplets entries;
		sp::Matrix matrix, updated;
		sp::Plan plan;
		sp::Workspace work;
		sp::Vector rhs;
		SparseCase() : rhs(n, 1)
		{
			for (std::size_t i = 0; i < n; ++i)
			{
				entries.push_back({i, i, 3});
				if (i)
				{
					entries.push_back({i, i - 1, -1});
					entries.push_back({i - 1, i, -1});
				}
			}
			matrix = assemble();
			auto copy = entries;
			copy[0].value = 4;
			updated = sp::Matrix::assemble(n, n, copy).value();
			plan.prepare(matrix).value();
		}
		sp::Matrix assemble() const
		{
			return sp::Matrix::assemble(n, n, entries).value();
		}
		bool valid()
		{
			for (auto* a : {&updated, &matrix})
			{
				plan.prepare(*a).value();
				for (double v : {1., 2.})
				{
					rhs[0] = v;
					auto r = plan.solve(rhs, work);
					if (!r || !r->converged || r->relative > 1e-13)
						return false;
				}
			}
			return plan.counters().analyses == 1 && plan.counters().factorizations == 3;
		}
	};
} // namespace almond::math::benchmarks

#include "almond/math/discrete/heat.hpp"
#include "almond/math/linalg/sparse/spectrum.hpp"
namespace almond::math::benchmarks
{
	struct HeatCase
	{
		tests::cases::Mesh mesh{tests::cases::plane(12)};
		std::vector<discrete::Vec> scaled = mesh.x;
		discrete::HeatPlan plan = discrete::HeatPlan::prepare(mesh.c, mesh.x).value();
		HeatCase()
		{
			for (auto& x : scaled)
				x = x * 2.;
		}
		auto cold(bool updated, std::size_t i) const
		{
			auto prepared = discrete::HeatPlan::prepare(mesh.c, updated ? scaled : mesh.x).value();
			return prepared.distance(mesh.c, std::array{discrete::Source::vertex(i)}).value();
		}
		auto query(std::size_t i) const
		{
			return plan.distance(mesh.c, std::array{discrete::Source::vertex(i)}).value();
		}
		bool valid() const
		{
			for (std::size_t i = 0; i < mesh.x.size(); ++i)
			{
				auto y = query(i);
				if (y.heat_relative > 1e-12 || y.poisson_relative > 1e-12 || std::abs(y.values[i]) > 1e-12)
					return false;
				for (std::size_t j = 0; j < mesh.x.size(); ++j)
					if (!(std::abs(y.values[j] - linalg::length(mesh.x[i] - mesh.x[j])) < .22))
						return false;
			}
			auto a = query(0), b = cold(true, 0);
			for (std::size_t i = 0; i < mesh.x.size(); ++i)
				if (std::abs(b.values[i] - 2 * a.values[i]) > 1e-10)
					return false;
			return plan.factorizations() == 2 && b.heat_relative < 1e-12 && b.poisson_relative < 1e-12;
		}
		auto spectrum() const
		{
			auto h = discrete::triangle_stars(mesh.c, mesh.x).value();
			return sp::spectrum(h.stiffness(mesh.c).value(), sp::Matrix::diagonal(h.weights[0]).value(),
			                    {4, 8, 150, .1, 1e-10})
			    .value();
		}
	};
} // namespace almond::math::benchmarks


#include "almond/math/discrete/mass.hpp"

namespace almond::math::benchmarks
{
	struct DecCase
	{
		tests::cases::Surface source = tests::cases::plane(12);
		tests::cases::Mesh mesh{source};
		sp::Vector x;
		sp::Matrix stiffness;
		DecCase()
		{
			for (auto& p : mesh.x)
				x.push_back(p[0]);
			stiffness = assemble();
		}
		auto snapshot() const
		{
			return topology::Complex::surface(source.points.size(), source.faces).value();
		}
		sp::Matrix assemble() const
		{
			return discrete::triangle_stars(mesh.c, mesh.x).value().stiffness(mesh.c).value();
		}
		bool valid() const
		{
			auto y = stiffness.apply(x).value();
			auto oracle = discrete::p1_stiffness(mesh.c, mesh.x).value().apply(x).value();
			if (std::abs(sp::dot(x, y) - 1) > 1e-10)
				return false;
			for (std::size_t i = 0; i < x.size(); ++i)
				if (std::abs(y[i] - oracle[i]) > 1e-11)
					return false;
			return true;
		}
	};
} // namespace almond::math::benchmarks
