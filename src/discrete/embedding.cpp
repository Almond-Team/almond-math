#include <atomic>

#include "almond/math/discrete/surface.hpp"
namespace almond::math::discrete
{
	namespace
	{
		bool same_lengths(sp::Input a, sp::Input b)
		{
			if (a.size() != b.size())
				return false;
			for (Id i = 0; i < a.size(); ++i)
				if (std::abs(a[i] - b[i]) > 64 * std::numeric_limits<double>::epsilon() * b[i])
					return false;
			return true;
		}
		double length3(const Vec& v)
		{
			return std::hypot(v[0], v[1], v[2]);
		}
	} // namespace
	SurfaceResult<Embedding> Embedding::prepare(const Complex& c, const Metric& m, Positions x, NormalWeight weighting)
	{
		if (c.revision() != m.topology)
			return std::unexpected(SurfaceFailure{SurfaceError::stale});
		auto lengths = edge_lengths(c, x);
		if (!lengths)
			return std::unexpected(lengths.error());
		if (!same_lengths(*lengths, m.lengths))
			return std::unexpected(SurfaceFailure{SurfaceError::inconsistent});
		static std::atomic<Revision> id{};
		Embedding r;
		r.topology = c.revision();
		r.metric = m.version;
		r.version = ++id;
		r.vertex_normals.resize(x.size());
		r.mean.resize(x.size());
		r.dihedral.resize(c.count(1));
		for (Id i = 0; i < c.count(2); ++i)
		{
			auto v = c.face(i);
			auto a = x[v[1]] - x[v[0]], b = x[v[2]] - x[v[0]];
			auto u = a * (1 / length3(a));
			auto n = linalg::cross(u, b);
			if (!(length3(n) > 0))
				return std::unexpected(SurfaceFailure{SurfaceError::normal, 2, i});
			n = n * (1 / length3(n));
			r.axis_x.push_back(u);
			r.axis_y.push_back(linalg::cross(n, u));
			r.normals.push_back(n);
			for (Id j = 0; j < 3; ++j)
				r.vertex_normals[v[j]] += n * (weighting == NormalWeight::area  ? m.faces[i].area :
				                               weighting == NormalWeight::angle ? m.faces[i].angles[j] :
				                                                                  1.);
		}
		for (Id e = 0; e < c.count(1); ++e)
		{
			auto [a, b] = c.edge(e);
			auto v = x[b] - x[a];
			r.mean[a] += v * m.weights[e];
			r.mean[b] -= v * m.weights[e];
			auto& pair = c.cell(1, e).cofaces;
			if (pair.size() == 2)
			{
				auto i = pair[0].id, j = pair[1].id;
				auto axis = v * (static_cast<double>(pair[0].sign) / m.lengths[e]);
				r.dihedral[e] = std::atan2(linalg::dot(axis, linalg::cross(r.normals[i], r.normals[j])),
				                           linalg::dot(r.normals[i], r.normals[j]));
			}
		}
		for (Id i = 0; i < x.size(); ++i)
		{
			auto& n = r.vertex_normals[i];
			auto l = length3(n);
			if (!(l > 0) || !std::isfinite(l))
				return std::unexpected(SurfaceFailure{SurfaceError::normal, 0, i});
			n = n * (1 / l);
			r.mean[i] = r.mean[i] * (.5 / m.area[i]);
			r.signed_mean.push_back(linalg::dot(n, r.mean[i]));
		}
		return r;
	}
	SurfaceResult<void> SurfacePlan::update(const Complex& c, Positions x, Revision attr)
	{
		bool topology_changed = metric_.topology != c.revision();
		bool moved = topology_changed || positions_.size() != x.size();
		if (!moved)
			for (Id i = 0; i < x.size(); ++i)
				for (Id j = 0; j < 3; ++j)
					moved |= x[i][j] != positions_[i][j];
		if (moved)
		{
			auto lengths = edge_lengths(c, x);
			if (!lengths)
				return std::unexpected(lengths.error());
			bool changed = topology_changed || !same_lengths(*lengths, metric_.lengths);
			std::optional<Metric> next;
			if (changed)
			{
				auto m = Metric::from_lengths(c, *lengths);
				if (!m)
					return std::unexpected(m.error());
				next = std::move(*m);
			}
			auto world = Embedding::prepare(c, changed ? *next : metric_, x);
			if (!world)
				return std::unexpected(world.error());
			if (changed)
			{
				metric_ = std::move(*next);
				++counts_.intrinsic;
			}
			embedding_ = std::move(*world);
			positions_.assign(x.begin(), x.end());
			++counts_.extrinsic;
			if (topology_changed)
				++counts_.connectivity;
		}
		if (attr != attributes_ || topology_changed)
		{
			attributes_ = attr;
			++counts_.attributes;
		}
		return {};
	}
} // namespace almond::math::discrete
