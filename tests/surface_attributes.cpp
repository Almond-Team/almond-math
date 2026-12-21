#include "almond/math/sampling/sobol.hpp"
#include "almond/math/sampling/surface_attributes.hpp"
#include "cases/mikk_reference.hpp"
#include "sampling_cases.hpp"

namespace almond::math::tests
{
	auto surface_attributes() -> bool
	{
		using namespace geometry;
		using enum fields::Site;
		mikk::Square square;
		square.uv[5] = square.uv[1];
		for (unsigned i = 3; i < 6; ++i)
			square.uv[i][0] += 2;
		std::array<CompactTangent<>, 6> tangents;
		if (!generate_tangents(*square.prepare(), std::span{tangents}))
			return false;
		std::array<discrete::Vec, 4> positions;
		auto axis = [](const auto& data)
		{
			return *StridedSpan<const float>::make(std::span{data}, 4);
		};
		for (unsigned i = 0; i < 4; ++i)
			positions[i] = linalg::make_vec(double(square.x[i]), double(square.y[i]), 0.);
		const auto view = *PointSetView<const float>::from_soa({axis(square.x), axis(square.y), axis(square.z)});
		const auto mesh = *MeshView<float>::make(view, std::span{square.ids});
		const auto c = topology::Complex::snapshot(mesh).value();
		const auto m = discrete::Metric::from_positions(c, positions).value();
		const discrete::Revisions revision{m.topology, m.version, 1, 1};
		const auto table = sampling::SurfaceTable<>::make(c, m, mesh, revision).value();
		const auto uv = mikk::channel<corner, mikk::Square::V>(square.uv);
		const auto ns = mikk::channel<corner, mikk::Square::N>(square.normals);
		const auto ts = mikk::channel<corner, CompactTangent<>>(tangents);
		for (unsigned i = 0; i < 2; ++i)
		{
			const auto hit = table.sample(mesh, revision, i ? .75 : .25, .25, .5).value().value;
			const auto coord = sampling::interpolate(hit, uv);
			const auto frame = sampling::surface_frame(hit, ns, ts);
			if (!coord || (*coord)[0] != .5f + 2.f * static_cast<float>(i) || (*coord)[1] != .25f || !frame ||
			    frame->sign != (i ? -1.f : 1.f) || frame->normal[2] != 1 || frame->tangent[i] != 1 ||
			    frame->bitangent[1 - i] != 1)
				return false;
			auto wrong = hit;
			++wrong.corner_order.version;
			if (sampling::interpolate(wrong, uv) || sampling::surface_frame(wrong, ns, ts))
				return false;
		}
		using Row = std::array<double, 4>;
		std::array<Row, 4> hat{}, mass{}, second{};
		Row first{};
		for (unsigned i = 0; i < 4; ++i)
			hat[i][i] = 1;
		for (unsigned f = 0; f < 2; ++f)
		{
			const auto p = discrete::element<2>(c, positions, f).value();
			const auto ids = c.face(f);
			for (unsigned i = 0; i < 3; ++i)
				for (unsigned j = 0; j < 3; ++j)
					mass[ids[i]][ids[j]] += p.mass[i][j];
		}
		constexpr unsigned n = 8192;
		for (unsigned i = 0; i < n; ++i)
		{
			auto u = [&](unsigned j)
			{
				return (double(*sampling::sobol_word(i, j)) + .5) * 0x1p-32;
			};
			const auto hit = table.sample(mesh, revision, u(0), u(1), u(2)).value().value;
			Row x;
			for (unsigned j = 0; j < 4; ++j)
			{
				x[j] = *sampling::interpolate(hit, mikk::channel<vertex, double>(hat[j]));
				first[j] += x[j] / n;
			}
			for (unsigned j = 0; j < 4; ++j)
				for (unsigned k = 0; k < 4; ++k)
					second[j][k] += x[j] * x[k] / n;
		}
		for (unsigned i = 0; i < 4; ++i)
		{
			if (std::abs(first[i] - m.area[i] / table.area()) > .001)
				return false;
			for (unsigned j = 0; j < 4; ++j)
				if (std::abs(second[i][j] - mass[i][j] / table.area()) > .001)
					return false;
		}
		return true;
	}
} // namespace almond::math::tests
