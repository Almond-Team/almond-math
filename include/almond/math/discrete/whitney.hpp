#pragma once
#include <bit>

#include "almond/math/discrete/mass.hpp"
#include "almond/math/exterior/power.hpp"
namespace almond::math::discrete
{
	template <Id K>
	using Form = exterior::Form<VectorSpace<3>, K, double>;
	namespace whitney
	{
		template <Id N>
		auto blade(const std::array<Vec, N>& vectors)
		{
			if constexpr (N == 0)
				return *exterior::basis_element<dual_t<VectorSpace<3>>, 0, double>(0);
			else
			{
				linalg::Covector<VectorSpace<3>, double> v;
				v.coefficients() = vectors[N - 1].coefficients();
				if constexpr (N == 1)
					return exterior::vector(v);
				else
				{
					std::array<Vec, N - 1> first;
					std::copy_n(vectors.begin(), N - 1, first.begin());
					return exterior::wedge(blade(first), exterior::vector(v));
				}
			}
		}
		template <Id K>
		struct Dof
		{
			std::array<Id, K + 1> local;
			topology::Incidence orientation;
		};
		template <Id D, Id K>
		requires(K <= D && D <= 3)
		auto dofs(const Complex& c, Id cell)
		{
			std::array<Dof<K>, *checked_binomial(D + 1, K + 1)> result{};
			Id n{};
			for (unsigned mask = 1; mask < (1u << (D + 1)); ++mask)
				if (std::popcount(mask) == int(K + 1))
				{
					auto& a = result[n++];
					std::array<Id, K + 1> v{};
					Id j{};
					for (Id i = 0; i <= D; ++i)
						if (mask & (1u << i))
						{
							v[j] = c.cell(D, cell).vertices[i];
							a.local[j++] = i;
						}
					a.orientation = c.find(v).value();
				}
			return result;
		}
		template <Id D, Id K>
		requires(K <= D)
		auto basis(const geometry::P1<D>& el, const Dof<K>& dof, const std::array<double, D + 1>& lambda) -> Form<K>
		{
			Form<K> result;
			double factorial = K == 3 ? 6. : K == 2 ? 2. : 1.;
			for (Id i = 0; i <= K; ++i)
			{
				std::array<Vec, K> g{};
				Id k = 0;
				for (Id j = 0; j <= K; ++j)
					if (i != j)
						g[k++] = el.gradients[dof.local[j]];
				result += blade(g) * ((i % 2 ? -1 : 1) * dof.orientation.sign * factorial * lambda[dof.local[i]]);
			}
			return result;
		}
		template <Id D, Id K>
		requires(K < D)
		auto derivative(const geometry::P1<D>& el, const Dof<K>& dof)
		{
			std::array<Vec, K + 1> g;
			for (Id j = 0; j <= K; ++j)
				g[j] = el.gradients[dof.local[j]];
			return blade(g) * (dof.orientation.sign * (K == 2 ? 6. : K == 1 ? 2. : 1.));
		}
		template <Id D, Id K>
		requires(K <= D)
		auto reconstruct(const Complex& c, Positions vertices, Id cell, const std::array<double, D + 1>& lambda,
		                 const Cochain<K>& cochain) -> sp::Result<Form<K>>
		{
			if (!cochain.compatible(c))
				return std::unexpected(sp::Error::stale);
			auto el = element<D>(c, vertices, cell);
			if (!el)
				return std::unexpected(el.error());
			Form<K> out;
			for (auto& dof : dofs<D, K>(c, cell))
				out += basis(*el, dof, lambda) * cochain.values()[dof.orientation.id];
			return out;
		}
		sp::Result<sp::Matrix> mass(const Complex&, Positions, Id degree);
	} // namespace whitney
	sp::Result<Cochain<1>> flat(const Complex&, Positions, std::span<const Vec> field);
	sp::Result<Vec> sharp(const Complex&, Positions, Id triangle, const std::array<double, 3>& barycentric,
	                      const Cochain<1>&);
} // namespace almond::math::discrete
