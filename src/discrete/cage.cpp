#include <atomic>

#include "almond/math/discrete/cage.hpp"
namespace almond::math::discrete
{
	namespace
	{
		using P = geometry::Point<double>;
		template <Id D>
		auto shape(Positions x, std::span<const Id> vertices, const Vec& point) -> DomainResult<sp::Vector>
		{
			using S = geometry::Simplex<D, double>;
			typename S::Vertices v;
			for (Id i = 0; i <= D; ++i)
				v[i] = P{x[vertices[i]]};
			auto s = S::make(v);
			if (!s)
				return std::unexpected(DomainError::invalid_parent);
			auto p = s->project(P{point});
			if (!p || !p->contained)
				return std::unexpected(DomainError::invalid_parent);
			return sp::Vector(p->barycentric.begin(), p->barycentric.end());
		}
		bool finite(Positions x)
		{
			for (auto& v : x)
				if (!linalg::factorization::finite(v))
					return false;
			return true;
		}
	} // namespace
	DomainResult<Locator> Locator::prepare(const Complex& c, Positions x)
	{
		auto d = c.dimension();
		if ((d != 2 && d != 3) || !c.count(d))
			return std::unexpected(DomainError::dimension);
		if (x.size() != c.count(0) || !finite(x))
			return std::unexpected(DomainError::size);
		static std::atomic<Revision> id{};
		Locator l;
		l.revision_ = ++id;
		l.dimension_ = d;
		for (Id i = 0; i < c.count(d); ++i)
		{
			auto v = c.cell(d, i).vertices;
			Piece piece{v, x[v[0]], {}, {}, 0};
			for (Id j = 1; j <= d; ++j)
				piece.scale = std::max(piece.scale, linalg::length(x[v[j]] - piece.origin));
			if (d == 2)
			{
				auto p = element<2>(c, x, i);
				if (!p)
					return std::unexpected(DomainError::invalid_cell);
				std::ranges::copy(p->gradients, piece.gradients.begin());
				piece.normal = linalg::cross(x[v[1]] - piece.origin, x[v[2]] - piece.origin) * (.5 / p->measure);
			}
			else
			{
				auto p = element<3>(c, x, i);
				if (!p)
					return std::unexpected(DomainError::invalid_cell);
				piece.gradients = p->gradients;
			}
			l.pieces_.push_back(piece);
		}
		return l;
	}
	DomainResult<Location> Locator::locate(const Vec& x) const
	{
		if (!linalg::factorization::finite(x))
			return std::unexpected(DomainError::outside);
		constexpr double tol = 256 * std::numeric_limits<double>::epsilon();
		for (Id i = 0; i < pieces_.size(); ++i)
		{
			auto& piece = pieces_[i];
			auto y = x - piece.origin;
			if (dimension_ == 2 && std::abs(linalg::dot(y, piece.normal)) > tol * piece.scale)
				continue;
			Location r{revision_, i, dimension_ + 1, piece.vertices, {}};
			r.weights[0] = 1;
			bool valid = true;
			for (Id j = 1; j < r.size; ++j)
			{
				double w = linalg::dot(piece.gradients[j], y);
				if (!(w >= -tol && w <= 1 + tol))
				{
					valid = false;
					break;
				}
				r.weights[j] = w;
				r.weights[0] -= w;
			}
			if (valid && r.weights[0] >= -tol)
				return r;
		}
		return std::unexpected(DomainError::outside);
	}
	DomainResult<Cage> Cage::prepare(Id d, const Complex& c, Positions x, Positions controls,
	                                 std::span<const Binding> bindings)
	{
		if (c.dimension() != d || (d != 2 && d != 3))
			return std::unexpected(DomainError::dimension);
		auto locator = Locator::prepare(c, x);
		if (!locator)
			return std::unexpected(locator.error());
		if (controls.size() <= d || !finite(controls))
			return std::unexpected(DomainError::size);
		if (d == 2)
			for (auto& v : x)
				if (v[2] != 0)
					return std::unexpected(DomainError::dimension);
		for (Id i = 0; i < c.count(d - 1); ++i)
			if (c.cell(d - 1, i).cofaces.size() > 2)
				return std::unexpected(DomainError::invalid_cell);
		auto boundary = Relative::boundary(c).value();
		sp::Constraints pins;
		sp::Triplets entries;
		std::vector<bool> used(x.size()), active(controls.size());
		for (auto& binding : bindings)
		{
			Id i = binding.node;
			auto& ids = binding.parent;
			if (i >= x.size() || used[i] || !boundary.excluded(0, i) || ids.empty() || ids.size() > d)
				return std::unexpected(DomainError::invalid_parent);
			for (auto j : ids)
			{
				if (j >= controls.size())
					return std::unexpected(DomainError::invalid_parent);
				active[j] = true;
			}
			DomainResult<sp::Vector> w = sp::Vector{1};
			if (ids.size() == 1)
			{
				if (linalg::length(x[i] - controls[ids[0]]) > 0)
					return std::unexpected(DomainError::invalid_parent);
			}
			else if (ids.size() == 2)
				w = shape<1>(controls, ids, x[i]);
			else
				w = shape<2>(controls, ids, x[i]);
			if (!w)
				return std::unexpected(w.error());
			for (Id j = 0; j < ids.size(); ++j)
				entries.push_back({pins.fixed.size(), ids[j], (*w)[j]});
			pins.fixed.push_back(i);
			used[i] = true;
		}
		for (Id i = 0; i < x.size(); ++i)
			if (boundary.excluded(0, i) && !used[i])
				return std::unexpected(DomainError::missing_boundary);
		if (std::ranges::find(active, false) != active.end())
			return std::unexpected(DomainError::invalid_parent);
		auto stack = pins.fixed;
		while (!stack.empty())
		{
			auto i = stack.back();
			stack.pop_back();
			for (Id j : c.adjacent(0, i))
				if (!used[j])
				{
					used[j] = true;
					stack.push_back(j);
				}
		}
		if (std::ranges::find(used, false) != used.end())
			return std::unexpected(DomainError::unconstrained);
		auto k = p1_stiffness(c, x);
		if (!k)
			return std::unexpected(DomainError::invalid_cell);
		Cage cage;
		cage.locator_ = std::move(*locator);
		cage.dimension_ = d;
		cage.boundary_ = sp::Matrix::assemble(pins.fixed.size(), controls.size(), entries).value();
		if (!cage.plan_.prepare(*k, {}, pins))
			return std::unexpected(DomainError::unconstrained);
		return cage;
	}
	DomainResult<sp::Solution> Cage::extend(sp::Input controls) const
	{
		auto data = boundary_.apply(controls);
		if (!data)
			return std::unexpected(DomainError::size);
		auto s = plan_.solve(sp::Vector(plan_.matrix().rows()), *data);
		if (!s || !s->converged)
			return std::unexpected(DomainError::failed);
		return std::move(*s);
	}
	DomainResult<CageWeights> Cage::weights(Positions queries) const
	{
		std::vector<Location> locations;
		for (auto& x : queries)
		{
			auto r = locator_.locate(x);
			if (!r)
				return std::unexpected(r.error());
			locations.push_back(*r);
		}
		CageWeights result{revision(), {}, std::numeric_limits<double>::infinity(), 0};
		sp::Vector column(boundary_.cols());
		result.rows.resize(queries.size(), column);
		for (Id j = 0; j < column.size(); ++j)
		{
			column[j] = 1;
			auto s = extend(column);
			column[j] = 0;
			if (!s)
				return std::unexpected(s.error());
			result.residual = std::max(result.residual, s->residual);
			for (Id i = 0; i < queries.size(); ++i)
			{
				auto w = locations[i].interpolate(s->x);
				result.rows[i][j] = w;
				result.minimum = std::min(result.minimum, w);
			}
		}
		return result;
	}
	DomainResult<Deformation> Cage::deform(const CageWeights& cache, Positions pose) const
	{
		if (cache.domain != revision())
			return std::unexpected(DomainError::stale);
		if (pose.size() != boundary_.cols() || !finite(pose))
			return std::unexpected(DomainError::size);
		Deformation result;
		result.residual = cache.residual;
		for (auto& row : cache.rows)
		{
			if (row.size() != pose.size())
				return std::unexpected(DomainError::size);
			Vec x;
			for (Id j = 0; j < pose.size(); ++j)
				x += pose[j] * row[j];
			result.positions.push_back(x);
			result.additional_bytes += row.size() * sizeof(double);
		}
		return result;
	}
	DomainResult<Deformation> Cage::deform(Positions queries, Positions pose) const
	{
		if (pose.size() != boundary_.cols() || !finite(pose))
			return std::unexpected(DomainError::size);
		Deformation r;
		std::vector<Location> locations;
		for (auto& x : queries)
		{
			auto p = locator_.locate(x);
			if (!p)
				return std::unexpected(p.error());
			locations.push_back(*p);
		}
		r.positions.resize(queries.size());
		sp::Vector control(pose.size());
		const Id channels = std::ranges::any_of(pose,
		                                        [](const Vec& p)
		                                        {
													return p[2] != 0;
												}) ?
		                        3 :
		                        dimension_;
		for (Id k = 0; k < channels; ++k)
		{
			for (Id i = 0; i < pose.size(); ++i)
				control[i] = pose[i][k];
			auto s = extend(control);
			if (!s)
				return std::unexpected(s.error());
			++r.solves;
			r.residual = std::max(r.residual, s->residual);
			r.additional_bytes = (control.size() + s->x.size()) * sizeof(double) + locations.size() * sizeof(Location);
			for (Id j = 0; j < locations.size(); ++j)
				r.positions[j][k] = locations[j].interpolate(s->x);
		}
		return r;
	}
} // namespace almond::math::discrete
