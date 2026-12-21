#pragma once
#include "../tests/cases/refine.hpp"
#include "almond/math/discrete/reconstruction.hpp"
namespace almond::math::benchmarks
{
	struct EditCase
	{
		tests::cases::Mesh input{tests::cases::refine(tests::cases::sphere())};
		const topology::Complex& c = input.c;
		discrete::Metric m = discrete::Metric::from_positions(c, input.x).value();
		discrete::SurfaceDirac op = discrete::SurfaceDirac::prepare(c, m, input.x).value();
		discrete::sp::Vector rho = discrete::sp::Vector(c.count(2));
		discrete::SpinPencil assemble() const
		{
			return discrete::SpinPencil::prepare(c, op, rho).value();
		}
		discrete::SpinPencil pencil = assemble();
		discrete::EnergyField field = minimize(pencil).value();
		discrete::Differential integrate() const
		{
			return discrete::integrate_field(c, input.x, field.lambda).value();
		}
		discrete::Differential edges = integrate();
		discrete::Reconstruction plan = discrete::Reconstruction::prepare(c, m.weights, {}, input.x).value();
		bool valid() const
		{
			auto s = signed_spectrum(pencil);
			auto p = plan.project(c, edges.edges);
			return p && p->exact && s && s->modes.size() == 8 && field.eigen_residual.front() < 1e-8;
		}
	};
} // namespace almond::math::benchmarks
