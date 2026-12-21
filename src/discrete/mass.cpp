#include "almond/math/discrete/mass.hpp"
namespace almond::math::discrete
{
	bool DiagonalStars::positive(Id k) const
	{
		return k < 3 && !weights[k].empty() &&
		       std::ranges::all_of(
				   weights[k],
				   [](double w)
				   {
					   return w > 0 && std::isfinite(w);
				   });
	}
	sp::Result<DiagonalStars> triangle_stars(const Complex& c, Positions vertices)
	{
		if (c.dimension() != 2 || vertices.size() != c.count(0))
			return std::unexpected(sp::Error::size);
		DiagonalStars r;
		r.revision = c.revision();
		for (Id k = 0; k < 3; ++k)
			r.weights[k].resize(c.count(k));
		for (Id i = 0; i < c.count(2); ++i)
		{
			auto v = c.face(i);
			auto local = element<2>(c, vertices, i);
			if (!local)
				return std::unexpected(local.error());
			double area = local->measure;
			for (Id j = 0; j < 3; ++j)
			{
				r.weights[0][v[j]] += area / 3;
				auto a = vertices[v[(j + 1) % 3]] - vertices[v[j]], b = vertices[v[(j + 2) % 3]] - vertices[v[j]];
				r.weights[1][c.cell(2, i).boundary[j].id] += linalg::dot(a, b) / (4 * area);
			}
			r.weights[2][i] = 1 / area;
		}
		for (auto& w : r.weights)
			for (auto x : w)
				if (!std::isfinite(x))
					return std::unexpected(sp::Error::non_finite);
		return r;
	}
	sp::Result<sp::Matrix> weighted_stiffness(const Complex& c, sp::Input weights)
	{
		if (weights.size() != c.count(1))
			return std::unexpected(sp::Error::size);
		sp::Triplets entries;
		for (Id i = 0; i < weights.size(); ++i)
			for (auto a : c.cell(1, i).boundary)
				for (auto b : c.cell(1, i).boundary)
					entries.push_back({a.id, b.id, weights[i] * a.sign * b.sign});
		return sp::Matrix::assemble(c.count(0), c.count(0), entries, sp::Storage::csr, sp::Zeros::keep);
	}
	sp::Result<sp::Matrix> DiagonalStars::stiffness(const Complex& c) const
	{
		if (revision != c.revision())
			return std::unexpected(sp::Error::stale);
		return weighted_stiffness(c, weights[1]);
	}
	sp::Result<sp::Vector> DiagonalStars::laplacian(const Complex& c, sp::Input x, bool positive_sign) const
	{
		if (!positive(0))
			return std::unexpected(sp::Error::not_spd);
		auto k = stiffness(c);
		if (!k)
			return std::unexpected(k.error());
		auto y = k->apply(x);
		if (!y)
			return y;
		for (Id i = 0; i < y->size(); ++i)
			(*y)[i] /= positive_sign ? weights[0][i] : -weights[0][i];
		return y;
	}
	sp::Result<sp::Matrix> p1_stiffness(const Complex& c, Positions x)
	{
		auto assemble = [&]<Id D>() -> sp::Result<sp::Matrix>
		{
			sp::Triplets entries;
			for (Id i = 0; i < c.count(D); ++i)
			{
				auto p = element<D>(c, x, i);
				if (!p)
					return std::unexpected(p.error());
				auto& v = c.cell(D, i).vertices;
				for (Id a = 0; a <= D; ++a)
					for (Id b = 0; b <= D; ++b)
						entries.push_back({v[a], v[b], p->stiffness[a][b]});
			}
			return sp::Matrix::assemble(c.count(0), c.count(0), entries, sp::Storage::csr, sp::Zeros::keep);
		};
		switch (c.dimension())
		{
			case 1:
				return assemble.operator()<1>();
			case 2:
				return assemble.operator()<2>();
			case 3:
				return assemble.operator()<3>();
			default:
				return std::unexpected(sp::Error::invalid);
		}
	}
} // namespace almond::math::discrete
