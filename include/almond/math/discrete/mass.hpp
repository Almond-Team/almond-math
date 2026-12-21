#pragma once
#include "almond/math/discrete/cochain.hpp"
#include "almond/math/geometry/p1.hpp"
#include "almond/math/linalg/sparse/solve.hpp"

namespace almond::math::discrete
{
	template <Id D>
	auto element(const Complex& c, Positions vertices, Id cell) -> sp::Result<geometry::P1<D>>
	{
		using Cell = geometry::Simplex<D, double>;
		if (vertices.size() != c.count(0) || cell >= c.count(D))
			return std::unexpected(sp::Error::size);
		typename Cell::Vertices v;
		for (Id i = 0; i <= D; ++i)
			v[i] = geometry::Point<double>{vertices[c.cell(D, cell).vertices[i]]};
		auto s = Cell::make(v);
		if (!s)
			return std::unexpected(sp::Error::invalid);
		auto el = geometry::P1<D>::prepare(*s);
		if (!el)
			return std::unexpected(sp::Error::rank);
		return *el;
	}
	struct DiagonalStars
	{
		std::array<sp::Vector, 3> weights;
		Revision revision{};
		bool positive(Id k) const;
		template <Id K, Side S>
		requires(K <= 2)
		auto star(const Complex& c, const Cochain<K, double, S>& input, bool inverse = false) const
			-> sp::Result<Cochain<2 - K, double, S == Side::primal ? Side::dual : Side::primal>>
		{
			if (!input.compatible(c) || revision != c.revision())
				return std::unexpected(sp::Error::stale);
			using Out = Cochain<2 - K, double, S == Side::primal ? Side::dual : Side::primal>;
			auto values = input.values();
			auto& w = weights[input.index_degree(c)];
			if (values.size() != w.size())
				return std::unexpected(sp::Error::size);
			for (Id i = 0; i < w.size(); ++i)
			{
				if constexpr (S == Side::dual)
				{
					if (w[i] == 0)
						return std::unexpected(sp::Error::rank);
					values[i] /= w[i];
				}
				else
					values[i] *= w[i];
				if (K == 1 && ((S == Side::dual) != inverse))
					values[i] = -values[i];
				if (!std::isfinite(values[i]))
					return std::unexpected(sp::Error::non_finite);
			}
			return Out::make(c, std::move(values));
		}
		sp::Result<sp::Matrix> stiffness(const Complex&) const;
		sp::Result<sp::Vector> laplacian(const Complex&, sp::Input, bool positive_sign = true) const;
	};
	sp::Result<DiagonalStars> triangle_stars(const Complex&, Positions);
	sp::Result<sp::Matrix> weighted_stiffness(const Complex&, sp::Input weights);
	sp::Result<sp::Matrix> p1_stiffness(const Complex&, Positions);
} // namespace almond::math::discrete
