#include "almond/math/discrete/spin_structure.hpp"
namespace almond::math::discrete
{
	namespace
	{
		constexpr double eps = 128 * std::numeric_limits<double>::epsilon();
		SpinResult<SpinStructure> roots(const Complex& c, const Metric& m)
		{
			auto report = inspect(c);
			if (!report.valid())
			{
				auto d = report.defects.front();
				return spin_error(SpinError::topology, d.degree, d.id);
			}
			if (m.topology != c.revision())
				return spin_error(SpinError::stale);
			SpinStructure s{c.revision(), m.version, {}};
			s.tau.resize(c.count(1));
			for (Id e = 0; e < c.count(1); ++e)
			{
				auto& f = c.cell(1, e).cofaces;
				if (f.size() == 2)
					s.tau[e] = phase(.5 * angle(m.transport(c, f[0].id, f[1].id).value()));
			}
			return s;
		}
		SpinResult<void> valid_roots(const SpinStructure& s, const Complex& c, const Metric& m)
		{
			if (c.revision() != s.topology || m.topology != s.topology || m.version != s.metric)
				return spin_error(SpinError::stale);
			if (s.tau.size() != c.count(1))
				return spin_error(SpinError::size);
			for (Id e = 0; e < c.count(1); ++e)
			{
				auto& f = c.cell(1, e).cofaces;
				if (f.size() == 2)
				{
					auto q = m.transport(c, f[0].id, f[1].id).value();
					if (!(magnitude(s.tau[e] * s.tau[e] - q) < 1e-10))
						return spin_error(SpinError::not_lifted, 1, e);
				}
			}
			return {};
		}
	} // namespace
	SpinResult<FaceFit> fit_face(const Complex& c, const Metric& m, Id i, Positions x)
	{
		if (c.revision() != m.topology)
			return spin_error(SpinError::stale);
		if (x.size() != c.count(0) || i >= c.count(2))
			return spin_error(SpinError::size);
		auto f = c.face(i);
		Vec a, b;
		for (Id j = 1; j < 3; ++j)
		{
			auto d = x[f[j]] - x[f[0]];
			auto g = m.faces[i].gradients[j];
			a += d * g.real;
			b += d * g.imaginary;
		}
		double scale = std::max(linalg::length(a), linalg::length(b));
		if (!std::isfinite(scale) || !(scale > 0))
			return spin_error(SpinError::rank, 2, i);
		a = a * (1 / scale);
		b = b * (1 / scale);
		auto cross = linalg::cross(a, b);
		double area = linalg::length(cross);
		if (!(area > eps))
			return spin_error(SpinError::rank, 2, i);
		auto n = cross * (1 / area);
		auto u = a + linalg::cross(b, n);
		auto v = linalg::try_normalize(linalg::cross(n, u)).value();
		u = linalg::cross(v, n);
		linalg::LinearMap<VectorSpace<3>, VectorSpace<3>, double> r;
		linalg::set_column(r, 0, n);
		linalg::set_column(r, 1, u);
		linalg::set_column(r, 2, v);
		auto q = linalg::try_rotation(r);
		if (!q)
			return spin_error(SpinError::rank, 2, i);
		auto aa = linalg::dot(a, a), bb = linalg::dot(b, b);
		double largest = std::sqrt(.5 * (aa + bb + std::hypot(aa - bb, 2 * linalg::dot(a, b))));
		return FaceFit{linalg::conjugate(q->raw()), largest * scale, (area / largest) * scale};
	}
	SpinResult<Spinors> fit_frames(const Complex& c, const Metric& m, Positions x, std::span<const Quaternion> previous)
	{
		if (!previous.empty() && previous.size() != c.count(2))
			return spin_error(SpinError::size);
		Spinors frames;
		for (Id i = 0; i < c.count(2); ++i)
		{
			auto fit = fit_face(c, m, i, x);
			if (!fit)
				return std::unexpected(fit.error());
			auto q = fit->frame;
			if (!previous.empty())
			{
				auto alignment = inner(q, previous[i]);
				if (!(std::abs(alignment) > eps))
					return spin_error(SpinError::ambiguous, 2, i);
				if (alignment < 0)
					q = -q;
			}
			frames.push_back(q);
		}
		return frames;
	}
	SpinResult<Id> common_edge(const Complex& c, Id i, Id j)
	{
		if (i == j || i >= c.count(2) || j >= c.count(2))
			return spin_error(SpinError::not_adjacent);
		for (auto a : c.cell(2, i).boundary)
			for (auto b : c.cell(2, j).boundary)
				if (a.id == b.id)
					return a.id;
		return spin_error(SpinError::not_adjacent);
	}
	SpinResult<std::vector<Id>> dual_path(const Complex& c, const topology::Chain& chain)
	{
		if (chain.size() != c.count(1))
			return spin_error(SpinError::size);
		std::map<Id, Id> next;
		for (Id e = 0; e < chain.size(); ++e)
			if (chain[e])
			{
				auto& f = c.cell(1, e).cofaces;
				if (f.size() != 2)
					return spin_error(SpinError::not_cycle, 1, e);
				auto i = f[0].id, j = f[1].id;
				if ((f[0].sign > 0) == (chain[e] > 0))
					std::swap(i, j);
				if (!next.emplace(i, j).second)
					return spin_error(SpinError::not_cycle, 1, e);
			}
		if (next.empty())
			return spin_error(SpinError::not_cycle);
		std::vector<Id> out{next.begin()->first};
		while (!next.empty())
		{
			auto it = next.find(out.back());
			if (it == next.end())
				return spin_error(SpinError::not_cycle);
			out.push_back(it->second);
			next.erase(it);
		}
		if (out.front() != out.back())
			return spin_error(SpinError::not_cycle);
		return out;
	}
	SpinResult<Phase> SpinStructure::lift(const Complex& c, Id i, Id j) const
	{
		if (c.revision() != topology || tau.size() != c.count(1))
			return spin_error(SpinError::stale);
		auto e = common_edge(c, i, j);
		if (!e)
			return std::unexpected(e.error());
		auto& f = c.cell(1, *e).cofaces;
		if (f.size() != 2)
			return spin_error(SpinError::topology, 1, *e);
		return f[0].id == i ? tau[*e] : numbers::conjugate(tau[*e]);
	}
	SpinResult<bool> SpinStructure::quadratic(const Complex& c, const Metric& m, std::span<const Id> path) const
	{
		if (m.version != metric || m.topology != c.revision())
			return spin_error(SpinError::stale);
		if (path.size() < 4 || path.front() != path.back())
			return spin_error(SpinError::not_cycle);
		auto n = path.size() - 1;
		double turn = 0;
		Phase product{1};
		for (Id a = 0; a < n; ++a)
		{
			auto i = path[a], j = path[a + 1];
			auto incoming = common_edge(c, path[(a + n - 1) % n], i), outgoing = common_edge(c, i, j);
			if (!incoming || !outgoing || *incoming == *outgoing)
				return spin_error(SpinError::not_cycle);
			auto z = m.direction(c, i, *incoming).value(), w = m.direction(c, i, *outgoing).value();
			turn += angle(-w * numbers::conjugate(z));
			auto t = lift(c, i, j);
			if (!t)
				return std::unexpected(t.error());
			product = product * (*t);
		}
		auto parity = phase(turn / 2) * product;
		if (!(std::abs(parity.imaginary) < 1e-8 && std::abs(std::abs(parity.real) - 1) < 1e-8))
			return spin_error(SpinError::not_lifted);
		return parity.real > 0;
	}
	SpinResult<void> SpinStructure::check(const Complex& c, const Metric& m) const
	{
		auto ok = valid_roots(*this, c, m);
		if (!ok)
			return ok;
		for (Id i = 0; i < c.count(0); ++i)
			if (!m.boundary[i])
			{
				auto loop = vertex_loop(c, i);
				if (!loop)
					return spin_error(SpinError::topology, 0, i);
				auto q = quadratic(c, m, *loop);
				if (!q)
					return std::unexpected(q.error());
				if (*q)
					return spin_error(SpinError::vertex, 0, i);
			}
		return {};
	}
	SpinResult<void> SpinStructure::repair(const Complex& c, const Metric& m)
	{
		auto ok = valid_roots(*this, c, m);
		if (!ok)
			return ok;
		auto n = c.count(0);
		std::vector<Id> order, parent(n, c.count(1));
		std::vector<bool> visited(n);
		for (Id i = 0; i < n; ++i)
			if (m.boundary[i])
			{
				order.push_back(i);
				visited[i] = true;
			}
		Id cursor = 0;
		for (Id root = 0; root <= n; ++root)
		{
			if (root && !visited[root - 1])
			{
				order.push_back(root - 1);
				visited[root - 1] = true;
			}
			while (cursor < order.size())
			{
				auto i = order[cursor++];
				for (auto edge : c.cell(0, i).cofaces)
				{
					auto [a, b] = c.edge(edge.id);
					auto j = a == i ? b : a;
					if (!visited[j])
					{
						visited[j] = true;
						parent[j] = edge.id;
						order.push_back(j);
					}
				}
			}
		}
		auto candidate = *this;
		for (auto it = order.rbegin(); it != order.rend(); ++it)
			if (!m.boundary[*it])
			{
				auto path = vertex_loop(c, *it);
				if (!path)
					return spin_error(SpinError::topology, 0, *it);
				auto q = candidate.quadratic(c, m, *path);
				if (!q)
					return std::unexpected(q.error());
				if (*q)
				{
					auto e = parent[*it];
					if (e == tau.size())
						return spin_error(SpinError::vertex, 0, *it);
					candidate.tau[e] = -candidate.tau[e];
				}
			}
		ok = candidate.check(c, m);
		if (ok)
			*this = std::move(candidate);
		return ok;
	}
	SpinResult<SpinStructure> SpinStructure::build(const Complex& c, const Metric& m)
	{
		auto s = roots(c, m);
		if (!s)
			return s;
		auto r = s->repair(c, m);
		if (!r)
			return std::unexpected(r.error());
		return s;
	}
	SpinResult<SpinStructure> SpinStructure::extract(const Complex& c, const Metric& m, Positions x)
	{
		auto s = roots(c, m);
		if (!s)
			return s;
		auto q = fit_frames(c, m, x);
		if (!q)
			return std::unexpected(q.error());
		for (Id e = 0; e < c.count(1); ++e)
		{
			auto& f = c.cell(1, e).cofaces;
			if (f.size() != 2)
				continue;
			double d = inner((*q)[f[1].id], complex_quat(s->tau[e]) * (*q)[f[0].id]);
			if (std::abs(d) <= eps)
				return spin_error(SpinError::ambiguous, 1, e);
			if (d < 0)
				s->tau[e] = -s->tau[e];
		}
		auto valid = s->check(c, m);
		if (!valid)
			return std::unexpected(valid.error());
		return s;
	}
	SpinResult<SpinStructure> SpinStructure::gauge(const Complex& c, std::span<const int> signs) const
	{
		if (c.revision() != topology || tau.size() != c.count(1))
			return spin_error(SpinError::stale);
		if (signs.size() != c.count(2) || !std::ranges::all_of(signs,
		                                                       [](int a)
		                                                       {
																   return a == 1 || a == -1;
															   }))
			return spin_error(SpinError::invalid);
		auto s = *this;
		for (Id e = 0; e < tau.size(); ++e)
		{
			auto& f = c.cell(1, e).cofaces;
			if (f.size() == 2 && signs[f[0].id] != signs[f[1].id])
				s.tau[e] = -s.tau[e];
		}
		return s;
	}
	SpinResult<SpinStructure> SpinStructure::select(const Complex& c, const Metric& m, std::span<const int> bits) const
	{
		auto valid = check(c, m);
		if (!valid)
			return std::unexpected(valid.error());
		auto g = topology::tree_cotree(c, true).value();
		if (bits.size() != g.cycles.size())
			return spin_error(SpinError::size);
		auto s = *this;
		for (Id i = 0; i < bits.size(); ++i)
		{
			if (bits[i] != 0 && bits[i] != 1)
				return spin_error(SpinError::invalid);
			if (bits[i])
				for (Id e = 0; e < tau.size(); ++e)
					if (g.cycles[i][e])
						s.tau[e] = -s.tau[e];
		}
		return s;
	}
	SpinResult<std::vector<int>> SpinStructure::compare(const Complex& c, const Metric& m,
	                                                    const SpinStructure& other) const
	{
		auto ok = check(c, m);
		if (!ok)
			return std::unexpected(ok.error());
		ok = other.check(c, m);
		if (!ok)
			return std::unexpected(ok.error());
		auto g = topology::tree_cotree(c, true).value();
		std::vector<int> bits;
		for (auto& dual : g.dual_cycles)
		{
			auto path = dual_path(c, dual);
			if (!path)
				return std::unexpected(path.error());
			auto a = quadratic(c, m, *path), b = other.quadratic(c, m, *path);
			if (!a || !b)
				return spin_error(SpinError::not_cycle);
			bits.push_back(*a != *b);
		}
		return bits;
	}
} // namespace almond::math::discrete
