#pragma once
#include "almond/math/gp/regression.hpp"
#include "suite.hpp"
namespace gpu_tests
{
	inline void fields_cases(Suite& s, const Path& dir)
	{
		using namespace almond::math;
		constexpr unsigned n = 69;
		Words in(21 * n);
		std::array<std::array<double, 4>, n> ref{};
		gp::Revision rev{7, 1, 1};
		gp::Model model;
		model.prepare(gp::Vector{1, 0, 0, 1}, gp::Vector{1, 3}, 0, rev).value();
		model.update(gp::Vector{2, 4}, gp::Vector{0, 0}, rev).value();
		for (unsigned i = 0; i < n; ++i)
		{
			auto k = 21 * i;
			in[k] = 7;
			in[k + 1] = i == n - 1 ? 6 : 7;
			in[k + 2] = 4;
			in[k + 3] = 2;
			auto put = [&](unsigned j, double d)
			{
				in[k + j] = std::bit_cast<unsigned>(float(d));
			};
			put(4, .25);
			put(5, 1.);
			put(6, .5);
			auto d = geometry::Direction<double>{linalg::make_vec(1., double(i) / n, .25)};
			auto b = gp::Features::spherical(std::span(&d, 1), gp::Vector{.5, 1}, 7).value();
			gp::Vector z{0, 2, 0, 0};
			if (i % 2)
				z = {1, .5, -1, 2};
			for (unsigned j = 0; j < 4; j++)
			{
				put(7 + 2 * j, b.row(0)[j]);
				put(8 + 2 * j, z[j]);
			}
			gp::Vector cross{double(i) / n, .25};
			for (unsigned j = 0; j < 2; j++)
			{
				put(15 + 3 * j, cross[j]);
				put(16 + 3 * j, model.alpha()[j]);
				put(17 + 3 * j, cross[j] / std::sqrt(2. + 2 * j));
			}
			auto f = model.predict(cross, gp::Vector{1}, gp::Vector{.25}, gp::Vector{.5}, rev).value();
			ref[i] = {b.synthesize(z, 7).value()[0], f.mean[0], f.latent[0], f.observation[0]};
		}
		auto output = s.run({dir / "fields.spv"}, in, 5 * n, n);
		for (unsigned i = 0; i < n; i++)
		{
			double flag = i == n - 1 ? 1. : 0.;
			s.check({"field-status", "revision", Rule::category}, i, flag, output[5 * i], flag);
			if (!flag)
				for (unsigned j = 0; j < 4; j++)
					s.check({"field-value", "posterior"}, 4 * i + j, ref[i][j],
					        std::bit_cast<float>(output[5 * i + 1 + j]), ref[i][j]);
		}
	}
} // namespace gpu_tests
