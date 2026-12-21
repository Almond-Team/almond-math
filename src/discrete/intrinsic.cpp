#include <atomic>
#include <numbers>

#include "almond/math/discrete/surface.hpp"
namespace almond::math::discrete
{
	namespace
	{
		auto fail(SurfaceError reason, Id k = 0, Id id = 0)
		{
			return std::unexpected(SurfaceFailure{reason, k, id});
		}
		SurfaceResult<FaceMetric> face_metric(Triple lengths, Id face)
		{
			auto order = lengths;
			std::ranges::sort(order);
			auto [small, mid, large] = order;
			if (small < large - mid)
				return fail(SurfaceError::triangle_inequality, 2, face);
			if (small == large - mid)
				return fail(SurfaceError::collapsed, 2, face);
			// Kahan's rearrangement of Heron's product, evaluated after scaling.
			double a = small / large, b = mid / large;
			double four = std::sqrt((1 + (b + a)) * ((small - (large - mid)) / large) * (a + (1 - b)) * (1 + (b - a)));
			FaceMetric r;
			r.area = (four * .25 * large) * large;
			if (!(r.area > 0) || !std::isfinite(r.area))
				return fail(SurfaceError::collapsed, 2, face);
			for (auto& x : lengths)
				x /= large;
			for (Id i = 0; i < 3; ++i)
			{
				double x = lengths[i], y = lengths[(i + 1) % 3], z = lengths[(i + 2) % 3];
				double numerator = y * y + z * z - x * x;
				r.angles[i] = std::atan2(four, numerator);
				r.cotangent[i] = numerator / four;
			}
			r.points[1] = Phase{lengths[2] * large};
			r.points[2] = phase(r.angles[0]) * (lengths[1] * large);
			for (Id i = 0; i < 3; ++i)
			{
				auto edge = r.points[(i + 2) % 3] - r.points[(i + 1) % 3];
				auto length = magnitude(edge);
				if (!(length > 0))
					return fail(SurfaceError::collapsed, 2, face);
				r.directions[i] = edge * (1 / length);
				r.gradients[i] = Phase{-edge.imaginary, edge.real} * (.5 / r.area);
			}
			return r;
		}
	} // namespace
	Phase phase(double a)
	{
		return {std::cos(a), std::sin(a)};
	}
	double angle(Phase z)
	{
		return std::atan2(z.imaginary, z.real);
	}
	double magnitude(Phase z)
	{
		return std::hypot(z.real, z.imaginary);
	}
	SurfaceResult<sp::Vector> edge_lengths(const Complex& c, Positions x)
	{
		if (c.count(0) != x.size())
			return fail(SurfaceError::size);
		sp::Vector lengths(c.count(1));
		for (Id i = 0; i < lengths.size(); ++i)
		{
			auto [a, b] = c.edge(i);
			auto v = x[b] - x[a];
			double d = std::hypot(v[0], v[1], v[2]);
			if (!(d > 0) || !std::isfinite(d))
				return fail(SurfaceError::length, 1, i);
			lengths[i] = d;
		}
		return lengths;
	}
	SurfaceResult<Metric> Metric::from_positions(const Complex& c, Positions x)
	{
		auto len = edge_lengths(c, x);
		if (!len)
			return std::unexpected(len.error());
		return from_lengths(c, *len);
	}
	SurfaceResult<Metric> Metric::from_faces(const Complex& c, std::span<const Triple> faces)
	{
		if (faces.size() != c.count(2))
			return fail(SurfaceError::size);
		sp::Vector lengths(c.count(1));
		for (Id i = 0; i < faces.size(); ++i)
			for (Id j = 0; j < 3; ++j)
			{
				auto k = c.cell(2, i).boundary[j].id;
				auto l = faces[i][j];
				if (!std::isfinite(l) || !(l > 0))
					return fail(SurfaceError::length, 1, k);
				if (lengths[k] != 0 && std::abs(lengths[k] - l) > 64 * std::numeric_limits<double>::epsilon() * l)
					return fail(SurfaceError::inconsistent, 1, k);
				lengths[k] = l;
			}
		return from_lengths(c, lengths);
	}
	SurfaceResult<Metric> Metric::from_lengths(const Complex& c, sp::Input lengths)
	{
		auto check = inspect(c);
		if (!check.valid())
		{
			auto d = check.defects.front();
			return fail(SurfaceError::topology, d.degree, d.id);
		}
		if (lengths.size() != c.count(1) || lengths.empty())
			return fail(SurfaceError::size);
		for (Id i = 0; i < lengths.size(); ++i)
			if (!(lengths[i] > 0) || !std::isfinite(lengths[i]))
				return fail(SurfaceError::length, 1, i);
		Metric m;
		static std::atomic<Revision> id{};
		m.topology = c.revision();
		m.version = ++id;
		m.lengths.assign(lengths.begin(), lengths.end());
		auto n = c.count(0);
		m.boundary.resize(n);
		m.area.resize(n);
		m.defect.resize(n);
		m.turn.resize(n);
		m.gaussian.resize(n);
		m.weights.resize(lengths.size());
		for (auto& loop : check.loops)
			for (Id i : loop)
				m.boundary[i] = true;
		sp::Vector sums(n);
		for (Id i = 0; i < c.count(2); ++i)
		{
			auto& f = c.cell(2, i);
			Triple l{};
			for (Id j = 0; j < 3; ++j)
				l[j] = lengths[f.boundary[j].id];
			auto r = face_metric(l, i);
			if (!r)
				return std::unexpected(r.error());
			m.faces.push_back(*r);
			for (Id j = 0; j < 3; ++j)
			{
				auto v = f.vertices[j];
				m.area[v] += r->area / 3;
				sums[v] += r->angles[j];
				m.weights[f.boundary[j].id] += .5 * r->cotangent[j];
			}
		}
		for (Id i = 0; i < n; ++i)
		{
			if (m.boundary[i])
				m.turn[i] = std::numbers::pi - sums[i];
			else
			{
				m.defect[i] = 2 * std::numbers::pi - sums[i];
				m.gaussian[i] = m.defect[i] / m.area[i];
			}
		}
		return m;
	}
	sp::Result<sp::Matrix> Metric::stiffness(const Complex& c) const
	{
		if (c.revision() != topology)
			return std::unexpected(sp::Error::stale);
		return weighted_stiffness(c, weights);
	}
	SurfaceResult<Phase> Metric::direction(const Complex& c, Id i, Id e) const
	{
		if (c.revision() != topology)
			return fail(SurfaceError::stale);
		if (i < faces.size())
			for (Id k = 0; k < 3; ++k)
				if (c.cell(2, i).boundary[k].id == e)
					return faces[i].directions[k];
		return fail(SurfaceError::not_adjacent, 1, e);
	}
	SurfaceResult<Phase> Metric::transport(const Complex& c, Id i, Id j) const
	{
		if (c.revision() != topology)
			return fail(SurfaceError::stale);
		if (i >= faces.size() || j >= faces.size() || i == j)
			return fail(SurfaceError::not_adjacent);
		for (auto e : c.cell(2, i).boundary)
			for (auto f : c.cell(2, j).boundary)
				if (e.id == f.id)
					return -direction(c, j, e.id).value() * numbers::conjugate(direction(c, i, e.id).value());
		return fail(SurfaceError::not_adjacent);
	}
	SurfaceResult<Phase> Metric::along(const Complex& c, std::span<const Id> path, sp::Input rotations) const
	{
		if (c.revision() != topology)
			return fail(SurfaceError::stale);
		if (path.empty() || path.front() >= faces.size() || (!rotations.empty() && rotations.size() != faces.size()))
			return fail(SurfaceError::size);
		Phase r{1};
		for (Id k = 1; k < path.size(); ++k)
		{
			auto q = transport(c, path[k - 1], path[k]);
			if (!q)
				return std::unexpected(q.error());
			r = r * (*q);
			if (!rotations.empty())
				r = r * phase(rotations[path[k - 1]] - rotations[path[k]]);
		}
		return r;
	}
	SurfaceResult<std::vector<Id>> vertex_loop(const Complex& c, Id v)
	{
		if (v >= c.count(0) || c.dimension() != 2)
			return fail(SurfaceError::size);
		auto star = c.star(0, v, 2);
		if (star.empty())
			return fail(SurfaceError::topology, 0, v);
		std::vector<Id> path{star.front()};
		do
		{
			auto i = path.back();
			auto face = c.face(i);
			auto local = static_cast<Id>(std::ranges::find(face, v) - face.begin());
			auto e = c.cell(2, i).boundary[(local + 1) % 3].id;
			auto& adj = c.cell(1, e).cofaces;
			if (adj.size() != 2)
				return fail(adj.size() == 1 ? SurfaceError::boundary : SurfaceError::topology, 1, e);
			if (path.size() > star.size())
				return fail(SurfaceError::topology, 0, v);
			path.push_back(adj[0].id == i ? adj[1].id : adj[0].id);
		}
		while (path.back() != path.front());
		if (path.size() != star.size() + 1)
			return fail(SurfaceError::topology, 0, v);
		return path;
	}
} // namespace almond::math::discrete
