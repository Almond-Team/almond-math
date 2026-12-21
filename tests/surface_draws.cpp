#include "almond/math/sampling/surface.hpp"
#include "sampling_cases.hpp"

namespace almond::math::tests
{
	auto surface_draws() -> bool
	{
		using P = geometry::Point<double>;
		using Table = sampling::SurfaceTable<>;
		using topology::Face;
		const std::array positions{linalg::make_vec(0., 0., 0.), linalg::make_vec(2., 0., 0.),
		                           linalg::make_vec(0., 1., 0.), linalg::make_vec(0., -3., 0.)};
		std::array<P, 4> points;
		for (std::size_t i = 0; i < 4; ++i)
			points[i] = P{positions[i]};
		const auto active = topology::Complex::surface(4, std::array{Face{1, 0, 3}, Face{0, 1, 2}}).value();
		const auto metric = discrete::Metric::from_positions(active, positions).value();
		discrete::Revisions revision{active.revision(), metric.version, 42, 7};
		const std::array<unsigned, 9> ids{0, 1, 2, 0, 0, 1, 1, 0, 3};
		auto view =
			geometry::PointSetView<const double>::from_aos(*StridedSpan<const P>::make(std::span<const P>{points}, 4));
		const auto mesh = *geometry::MeshView<double>::make(view, std::span{ids});
		auto plan = Table::make(active, metric, mesh, revision);
		if (!plan || std::abs(plan->area() - 4) > 1e-12 || plan->source_faces().size() != 2 ||
		    plan->source_faces()[0] != 0 || plan->source_faces()[1] != 2)
			return false;
		unsigned count = 0;
		for (unsigned i = 0; i < 4096; ++i)
		{
			const auto sample = plan->sample(mesh, revision, (i + .5) / 4096, .25, .5);
			if (!sample || std::abs(sample->weight.value() - .25) > 1e-14)
				return false;
			const auto& x = sample->value;
			count += x.face == 0;
			if (x.face != (i < 1024 ? 0u : 2u) || x.location.point.coordinates()[1] != (i < 1024 ? .25 : -.75) ||
			    x.vertices != *mesh.face_indices(x.face))
				return false;
		}
		if (count != 1024 || plan->sample(mesh, revision, 1, 0, 0) || plan->sample(mesh, revision, 0, -1, 0))
			return false;
		auto changed = revision;
		++changed.attributes;
		if (plan->sample(mesh, changed, 0, 0, 0))
			return false;
		points[2] = P{linalg::make_vec(0., 2., 0.)};
		++revision.embedding;
		if (plan->sample(mesh, revision, 0, 0, 0) || Table::make(active, metric, mesh, revision))
			return false;
		++revision.metric;
		if (plan->sample(mesh, revision, 0, 0, 0) || Table::make(active, metric, mesh, revision))
			return false;
		--revision.metric;
		points.fill(P{});
		const auto empty = Table::make(active, metric, mesh, revision);
		return !empty && empty.error() == NumericError::zero_weight;
	}
} // namespace almond::math::tests
