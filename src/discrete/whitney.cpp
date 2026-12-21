#include "almond/math/discrete/whitney.hpp"
namespace almond::math::discrete
{
	namespace whitney
	{
		template <Id D, Id K>
		auto assemble(const Complex& c, Positions vertices) -> sp::Result<sp::Matrix>
		{
			sp::Triplets entries;
			for (Id cell = 0; cell < c.count(D); ++cell)
			{
				auto p = element<D>(c, vertices, cell);
				if (!p)
					return std::unexpected(p.error());
				auto local = dofs<D, K>(c, cell);
				std::array<std::array<Form<K>, D + 1>, std::tuple_size_v<decltype(local)>> values{};
				for (Id i = 0; i < local.size(); ++i)
					for (Id a = 0; a <= D; ++a)
					{
						std::array<double, D + 1> u{};
						u[a] = 1;
						values[i][a] = basis(*p, local[i], u);
					}
				for (Id i = 0; i < local.size(); ++i)
					for (Id j = 0; j <= i; ++j)
					{
						double s{};
						for (Id a = 0; a <= D; ++a)
							for (Id b = 0; b <= D; ++b)
								for (Id l = 0; l < exterior::PowerSpace<VectorSpace<3>, K>::size; ++l)
									s += p->mass[a][b] * values[i][a].coefficients().data()[l] *
									     values[j][b].coefficients().data()[l];
						auto x = local[i].orientation.id, y = local[j].orientation.id;
						entries.push_back({x, y, s});
						if (i != j)
							entries.push_back({y, x, s});
					}
			}
			return sp::Matrix::assemble(c.count(K), c.count(K), entries);
		}
		sp::Result<sp::Matrix> mass(const Complex& c, Positions vertices, Id k)
		{
			if (k > c.dimension())
				return std::unexpected(sp::Error::size);
			auto select = [&]<Id D>() -> sp::Result<sp::Matrix>
			{
				if (k == 0)
					return assemble<D, 0>(c, vertices);
				if (k == 1)
					return assemble<D, 1>(c, vertices);
				if constexpr (D >= 2)
					if (k == 2)
						return assemble<D, 2>(c, vertices);
				if constexpr (D == 3)
					return assemble<D, 3>(c, vertices);
				return std::unexpected(sp::Error::size);
			};
			switch (c.dimension())
			{
				case 1:
					return select.operator()<1>();
				case 2:
					return select.operator()<2>();
				case 3:
					return select.operator()<3>();
				default:
					return std::unexpected(sp::Error::invalid);
			}
		}
	} // namespace whitney
	sp::Result<Cochain<1>> flat(const Complex& c, Positions x, std::span<const Vec> v)
	{
		if (x.size() != c.count(0) || v.size() != x.size())
			return std::unexpected(sp::Error::size);
		sp::Vector y(c.count(1));
		for (Id i = 0; i < y.size(); ++i)
		{
			auto [a, b] = c.edge(i);
			y[i] = .5 * linalg::dot(v[a] + v[b], x[b] - x[a]);
			if (!std::isfinite(y[i]))
				return std::unexpected(sp::Error::non_finite);
		}
		return Cochain<1>::make(c, std::move(y));
	}
	sp::Result<Vec> sharp(const Complex& c, Positions x, Id triangle, const std::array<double, 3>& u,
	                      const Cochain<1>& a)
	{
		auto form = whitney::reconstruct<2>(c, x, triangle, u, a);
		if (!form)
			return std::unexpected(form.error());
		Vec v;
		v.coefficients() = form->coefficients();
		return v;
	}
} // namespace almond::math::discrete
