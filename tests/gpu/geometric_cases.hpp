#pragma once
#include "almond/math/gpu/surface_sampling.hpp"
#include "suite.hpp"

namespace gpu_tests
{
	inline void geometric_cases(Suite& s, const Path& dir)
	{
		using namespace almond::math;
		using G = sampling::Geometric<>;
		using P = G::Point;
		using F = topology::Face;
		const std::array positions{linalg::make_vec(0., 0., 0.), linalg::make_vec(2., 0., 0.),
		                           linalg::make_vec(0., 1., 0.), linalg::make_vec(0., -3., 0.)};
		const std::array points{P{positions[0]}, P{positions[1]}, P{positions[2]}, P{positions[3]}};
		const auto tri = geometry::Simplex<2, double>::make({points[0], points[1], points[2]}).value();
		const auto active = topology::Complex::surface(4, std::array{F{1, 0, 3}, F{0, 1, 2}}).value();
		const auto metric = discrete::Metric::from_positions(active, positions).value();
		const discrete::Revisions revision{active.revision(), metric.version, 42, 7};
		const std::array<unsigned, 9> ids{0, 1, 2, 0, 0, 1, 1, 0, 3};
		const auto view =
			geometry::PointSetView<const double>::from_aos(*StridedSpan<const P>::make(std::span{points}, 4));
		const auto mesh = *geometry::MeshView<double>::make(view, std::span{ids});
		const auto plan = sampling::SurfaceTable<>::make(active, metric, mesh, revision).value();
		const auto records = gpu::surface_records(plan, mesh, revision).value();
		require(records.size() == 24 && records[1] == 0 && records[13] == 2 && !gpu::surface_records(plan, mesh, {}));
		struct Request
		{
			unsigned op;
			float u, v, p;
		};
		std::vector<Request> tests;
		for (unsigned op = 0; op < 7; ++op)
		{
			for (unsigned k = 0; k < 11; ++k)
				tests.push_back({op, float(k) / 11, float((7 * k) % 11) / 11, op == 0 ? 2.f : .75f});
			tests.push_back({op, 1, .25f, .5f});
		}
		tests.insert(tests.end(), {{0, .5f, .5f, 0},
		                           {2, .25f, 0, 1},
		                           {5, .25f, .5f, 0},
		                           {6, .25f, .5f, .125f},
		                           {6, .25f, .5f, .25f},
		                           {6, .25f, .5f, 1},
		                           {7, 0, 0, 0}});
		Words in;
		for (auto [op, u, v, p] : tests)
			in.insert(in.end(),
			          {op, std::bit_cast<unsigned>(u), std::bit_cast<unsigned>(v), std::bit_cast<unsigned>(p)});
		in.insert(in.end(), records.begin(), records.end());
		for (unsigned block : {32u, 64u})
		{
			const auto out = s.run({dir / (block == 32 ? "geometric_samples32.spv" : "geometric_samples.spv"), block},
			                       in, 10 * tests.size(), static_cast<unsigned>(tests.size()));
			for (std::size_t i = 0; i < tests.size(); ++i)
			{
				auto [op, u, v, p] = tests[i];
				const auto offset = i * 10;
				const auto category = [&](std::string id, unsigned j, unsigned value)
				{
					s.check({id, "geometry", Rule::category}, i, value, out[offset + j], value);
				};
				const auto numeric = [&](std::string id, unsigned j, double value)
				{
					s.check({id, "geometry"}, offset + j, value, std::bit_cast<float>(out[offset + j]), value);
				};
				const auto compare = [&](const auto& draw)
				{
					using Measure = probability::Measure;
					category("geometry-status", 0, draw ? 0u : 3u);
					category("geometry-measure", 1,
					         static_cast<unsigned>(op >= 1 && op <= 4 ? Measure::solid_angle : Measure::area));
					if (!draw)
						return;
					numeric("geometry-density", 2, draw->weight.value());
					const auto& value = draw->value;
					if constexpr (requires { value.face; })
						category("geometry-face", 3, static_cast<unsigned>(value.face));
					else
						category("geometry-face", 3, ~0u);
					const auto position = [&](auto& location)
					{
						for (unsigned j = 0; j < 3; ++j)
						{
							numeric("geometry-position", 4 + j, location.point.coordinates()[j]);
							numeric("geometry-barycentric", 7 + j, location.barycentric[j]);
						}
					};
					if constexpr (requires { value.location; })
						position(value.location);
					else if constexpr (requires { value.barycentric; })
						position(value);
					else
						for (unsigned j = 0; j < 3; ++j)
							numeric("geometry-coordinate", 4 + j, value.coordinates()[j]);
				};
				switch (op)
				{
					case 0:
						compare(G::disk({}, p, u, v));
						break;
					case 1:
						compare(G::sphere({}, u, v));
						break;
					case 2:
						compare(G::cone({}, p, u, v));
						break;
					case 3:
						compare(G::hemisphere({}, u, v));
						break;
					case 4:
						compare(G::cosine_hemisphere({}, u, v));
						break;
					case 5:
						compare(sampling::triangle({}, tri, u, v));
						break;
					case 6:
						compare(plan.sample(mesh, revision, p, u, v));
						break;
					default:
						category("geometry-short-buffer", 0, 3u);
						break;
				}
			}
		}
	}
} // namespace gpu_tests
