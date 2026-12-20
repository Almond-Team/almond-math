#pragma once
#include "almond/math/calculus/linearization.hpp"
#include "almond/math/tensor/contraction.hpp"
namespace almond::math::calculus
{
	/// The empty axis list differentiates the tensor product.
	template <typename... P, typename L, typename R>
	requires requires(const L& a, const R& b) { tensor::contract<P...>(a, b); }
	[[nodiscard]] constexpr auto contract_jvp(const L& a, const R& b, const L& da, const R& db)
	{
		using Plan = tensor::contractions::Plan<tensor::contractions::Reader<L>, tensor::contractions::Reader<R>, P...>;
		typename Plan::Output result;
		Plan::reduce(
			[&](const auto&, const auto& i, const auto& j)
			{
				return da.at(i) * b.at(j) + a.at(i) * db.at(j);
			},
			[&](const auto& i, auto value)
			{
				result.at(i) = value;
			});
		return result;
	}
	template <typename... P, typename L, typename R, typename Y, detail::SupportedCoefficient T>
	requires std::same_as<decltype(tensor::contract<P...>(std::declval<L&>(), std::declval<R&>())), Element<Y, T>>
	[[nodiscard]] constexpr auto contract_vjp(const L& a, const R& b, const TensorCovector<Y, T>& seed)
	{
		using Plan = tensor::contractions::Plan<tensor::contractions::Reader<L>, tensor::contractions::Reader<R>, P...>;
		TensorCovector<typename L::space_type, T> da;
		TensorCovector<typename R::space_type, T> db;
		Plan::reduce(
			[&](const auto& out, const auto& i, const auto& j)
			{
				auto w = seed.coefficients.at(out);
				da.coefficients.at(i) += w * b.at(j);
				db.coefficients.at(j) += w * a.at(i);
				return T{};
			},
			[](const auto&, T) {});
		return std::pair{da, db};
	}
	template <std::size_t... I, typename T, typename... F>
	requires requires(tensor::View<T, F...> v) { v.template permute<I...>(); }
	[[nodiscard]] constexpr auto linearize_permutation(tensor::View<T, F...> v)
	{
		auto permuted = v.template permute<I...>();
		using S = std::remove_const_t<T>;
		using Out = tensor::Value<S, typename tensor::View<T, F...>::template factor<I>...>;
		Out value;
		TensorDifferential<tensor::ProductSpace<F...>, typename Out::space_type, S> jac;
		detail::visit_indices(decltype(v)::shape_type::extents,
		                      [&](const auto& in)
		                      {
								  Index<sizeof...(I)> out{in.at(I)...};
								  value.at(out) = permuted.at(out);
								  Index<2 * sizeof...(I)> key{};
								  std::ranges::copy(out, key.begin());
								  std::ranges::copy(in, key.begin() + sizeof...(I));
								  jac.at(key) = S{1};
								  return true;
							  });
		return Linearization{value, jac};
	}
} // namespace almond::math::calculus
