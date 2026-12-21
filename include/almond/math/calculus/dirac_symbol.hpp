#pragma once
#include "almond/math/calculus/forms.hpp"
#include "almond/math/spin/spin3.hpp"

namespace almond::math::calculus
{
	template <class V, detail::SupportedCoefficient T>
	struct FormSymbol
	{
		linalg::Covector<V, T> xi;
		Element<V, T> raised;
		template <class B>
		auto action(const FormSum<V, B>& input, B factor) const -> FormSum<V, B>
		{
			constexpr std::size_t n = space_traits<V>::dimension;
			FormSum<V, B> out;
			linalg::Covector<V, B> cov;
			Element<V, B> v;
			for (std::size_t i = 0; i < n; ++i)
			{
				cov[i] = factor * xi[i];
				v[i] = factor * raised[i];
			}
			auto grade = [&]<std::size_t K>()
			{
				if constexpr (K > 0)
					std::get<K - 1>(out) -= interior(v, std::get<K>(input));
				if constexpr (K < n)
					std::get<K + 1>(out) += exterior::wedge(exterior::vector(cov), std::get<K>(input));
			};
			[&]<std::size_t... I>(std::index_sequence<I...>)
			{
				(grade.template operator()<I>(), ...);
			}(std::make_index_sequence<n + 1>{});
			return out;
		}
		auto clifford(const FormSum<V, T>& x) const
		{
			return action(x, T{1});
		}
		auto principal(const FormSum<V, numbers::Complex<T>>& x) const
		{
			return action(x, numbers::Complex<T>{0, 1});
		}
	};

	template <class V, class T>
	auto dirac_symbol(const linalg::Metric<V, T>& g, const linalg::Covector<V, T>& xi)
		-> std::expected<FormSymbol<V, T>, NumericError>
	{
		if (!g.positive_definite())
			return std::unexpected(NumericError::degenerate);
		auto v = g.raise(xi);
		if (!v)
			return std::unexpected(v.error());
		return FormSymbol<V, T>{xi, *v};
	}
} // namespace almond::math::calculus
namespace almond::math::spin
{
	template <class T, class Frame>
	struct DiracSymbol
	{
		using Matrix = Representation<Module::pauli, T, Frame, Frame>;
		Matrix clifford, principal;
	};

	/// The orthonormal frame is fixed by the positive-diagonal Cholesky factor.
	template <class T, class Frame>
	auto dirac_symbol(const linalg::Metric<VectorSpace<3, Frame>, T>& g,
	                  const linalg::Covector<VectorSpace<3, Frame>, T>& xi)
		-> std::expected<DiracSymbol<T, Frame>, NumericError>
	{
		if (!g.positive_definite())
			return std::unexpected(NumericError::degenerate);
		linalg::LinearMap<VectorSpace<3, Frame>, VectorSpace<3, Frame>, T> gram;
		gram.coefficients() = g.flat().coefficients();
		auto l = linalg::cholesky(gram);
		if (!l)
			return std::unexpected(l.error());
		auto v = g.raise(xi);
		if (!v)
			return std::unexpected(v.error());
		auto n = linalg::apply(linalg::transpose(l->lower), *v);
		auto c = complex_matrix<Module::pauli, Frame, Frame>(linalg::Quat<T>{0, n[0], n[1], n[2]});
		return DiracSymbol<T, Frame>{c, c * numbers::Complex<T>{0, 1}};
	}
} // namespace almond::math::spin
