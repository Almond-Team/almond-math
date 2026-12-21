#include <cmath>
#include <limits>

#include "almond/math/topology/chains.hpp"
namespace almond::math::topology
{
	Result<Relative> Relative::quotient(const Complex& c, const Selection& ids)
	{
		Relative r;
		r.version_ = c.revision();
		for (Id k = 0; k < 4; ++k)
		{
			r.mask_[k].resize(c.count(k));
			for (auto i : ids[k])
			{
				if (i >= c.count(k))
					return std::unexpected(Defect{Issue::index, k, i});
				for (auto b : c.cell(k, i).boundary)
					if (!r.mask_[k - 1][b.id])
						return std::unexpected(Defect{Issue::not_closed, k, i});
				r.mask_[k][i] = true;
			}
		}
		return r;
	}
	Result<Relative> Relative::boundary(const Complex& c)
	{
		Selection ids;
		auto dim = c.dimension();
		if (dim)
		{
			for (Id i = 0; i < c.count(dim - 1); ++i)
				if (c.cell(dim - 1, i).cofaces.size() == 1)
					ids[dim - 1].push_back(i);
			for (Id k = dim - 1; k > 0; --k)
				for (auto i : ids[k])
					for (auto b : c.cell(k, i).boundary)
						ids[k - 1].push_back(b.id);
		}
		return quotient(c, ids);
	}
	namespace
	{
		Result<Chain> accumulate(const Complex& c, Id k, std::span<const std::int64_t> input, const Relative& rel,
		                         bool transpose)
		{
			if (k > c.dimension() || !rel.compatible(c) || input.size() != c.count(k))
				return std::unexpected(Defect{Issue::size, k});
			if ((!transpose && !k) || (transpose && k == c.dimension()))
				return Chain{};
			Id target = transpose ? k + 1 : k - 1;
			Chain out(c.count(target));
			constexpr auto lo = std::numeric_limits<std::int64_t>::min(), hi = std::numeric_limits<std::int64_t>::max();
			for (Id i = 0; i < input.size(); ++i)
				if (!rel.excluded(k, i))
				{
					auto& cell = c.cell(k, i);
					for (auto [j, sign] : transpose ? cell.cofaces : cell.boundary)
						if (!rel.excluded(target, j))
						{
							auto a = input[i];
							auto& sum = out[j];
							if (sign > 0)
							{
								if ((a > 0 && sum > hi - a) || (a < 0 && sum < lo - a))
									return std::unexpected(Defect{Issue::overflow, k, i});
								sum += a;
							}
							else
							{
								if ((a > 0 && sum < lo + a) || (a < 0 && sum > hi + a))
									return std::unexpected(Defect{Issue::overflow, k, i});
								sum -= a;
							}
						}
				}
			return out;
		}
		/// Eliminate a column and apply identical transformations to its chain witness.
		class Span
		{
			struct Pivot
			{
				Cycle value, witness;
			};
			std::map<Id, Pivot> basis_;
			Field field_;
			double tol_;
			void add(Cycle& x, const Cycle& y, double factor) const
			{
				for (Id j = 0; j < x.size(); ++j)
				{
					x[j] -= factor * y[j];
					if (field_ == Field::mod2)
						x[j] = std::abs(std::fmod(x[j], 2.));
				}
			}

		public:
			Span(Field f, double t) : field_(f), tol_(t) {}
			Id rank() const
			{
				return basis_.size();
			}
			bool insert(Cycle x, Cycle& witness)
			{
				if (field_ == Field::mod2)
					for (auto& a : x)
						a = std::abs(std::fmod(a, 2.));
				for (auto& [j, b] : basis_)
					if (std::abs(x[j]) > tol_)
					{
						auto f = x[j];
						add(x, b.value, f);
						add(witness, b.witness, f);
						x[j] = 0;
					}
				Id pivot = 0;
				double best = tol_;
				for (Id j = 0; j < x.size(); ++j)
					if (std::abs(x[j]) > best && !basis_.contains(j))
					{
						pivot = j;
						best = std::abs(x[j]);
					}
				if (best == tol_)
					return false;
				auto factor = x[pivot];
				for (auto& a : x)
					a /= factor;
				for (auto& a : witness)
					a /= factor;
				// The new row is zero at all old pivots. Eliminate it in earlier rows as well.
				for (auto& [j, b] : basis_)
					if (std::abs(b.value[pivot]) > tol_)
					{
						auto f = b.value[pivot];
						add(b.value, x, f);
						add(b.witness, witness, f);
						b.value[pivot] = 0;
					}
				basis_.emplace(pivot, Pivot{std::move(x), witness});
				return true;
			}
		};
	} // namespace
	Result<Chain> boundary(const Complex& c, Id k, std::span<const std::int64_t> x, const Relative& rel)
	{
		return accumulate(c, k, x, rel, false);
	}
	Result<Chain> coboundary(const Complex& c, Id k, std::span<const std::int64_t> x, const Relative& rel)
	{
		return accumulate(c, k, x, rel, true);
	}
	Result<Homology> homology(const Complex& c, Field f, double tol, const Relative& rel)
	{
		if (!rel.compatible(c) || !std::isfinite(tol) || tol < 0 || tol >= 1)
			return std::unexpected(Defect{Issue::invalid});
		if (f == Field::mod2)
			tol = 0;
		Homology h{};
		h.field = f;
		h.tolerance = tol;
		auto column = [&](Id k, Id i)
		{
			Cycle x(k ? c.count(k - 1) : 0);
			for (auto b : c.cell(k, i).boundary)
				if (!rel.excluded(k - 1, b.id))
					x[b.id] = b.sign;
			return x;
		};
		for (Id k = 0; k <= c.dimension(); ++k)
		{
			Span image(f, tol), pivots(f, tol);
			Cycle unused;
			for (Id i = 0; i < c.count(k + 1); ++i)
				if (!rel.excluded(k + 1, i))
					image.insert(column(k + 1, i), unused);
			for (Id i = 0; i < c.count(k); ++i)
				if (!rel.excluded(k, i))
				{
					h.euler += k % 2 ? -1 : 1;
					Cycle witness(c.count(k));
					witness[i] = 1;
					if (!pivots.insert(column(k, i), witness) && image.insert(witness, unused))
						h.representatives[k].push_back(std::move(witness));
				}
			h.ranks[k] = pivots.rank();
			h.betti[k] = h.representatives[k].size();
		}
		return h;
	}
} // namespace almond::math::topology
