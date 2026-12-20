#pragma once

#include "almond/math/calculus/nabla.hpp"
#include "almond/math/ga/ega3.hpp"
namespace almond::math::ga::ega3
{
	/// Geometric derivative in the positive orthonormal model.
	template <typename F, typename T, typename Frame>
	auto geometric_derivative(F&& f, const linalg::Vec3<T, Frame>& p)
	{
		calculus::Nabla<VectorSpace<3, Frame>, T> n;
		if constexpr (std::same_as<std::invoke_result_t<F, const linalg::Vec3<T, Frame>&>, T>)
			return from_vector(n.gradient(f, p));
		else
		{
			auto dx = n.column(f, p, 0), dy = n.column(f, p, 1), dz = n.column(f, p, 2);
			return Even<T, Frame>{{dx[0] + dy[1] + dz[2], dx[1] - dy[0], dx[2] - dz[0], dy[2] - dz[1]}};
		}
	}
} // namespace almond::math::ga::ega3

namespace almond::math::ga
{
	/// Dual coordinates are functionals on the listed coefficients.
	template <typename MV>
	struct CoefficientDual
	{
		std::array<typename MV::coefficient_type, MV::support.size()> weights{};
	};
	template <typename A, typename B>
	constexpr auto product_jvp(const A& a, const B& b, const A& da, const B& db)
	{
		return geometric_product(da, b) + geometric_product(a, db);
	}
	template <typename A, typename B>
	constexpr auto product_vjp(const A& a, const B& b, const CoefficientDual<decltype(geometric_product(a, b))>& seed)
	{
		constexpr auto plan = detail::sparse_product_plan<detail::Product::geometric, A, B>();
		CoefficientDual<A> da;
		CoefficientDual<B> db;
		for (const auto& term : std::span{plan.terms}.first(plan.size))
		{
			auto w = seed.weights.at(term.output) * static_cast<typename A::coefficient_type>(term.weight);
			da.weights.at(term.left) += w * b.coefficients().at(term.right);
			db.weights.at(term.right) += w * a.coefficients().at(term.left);
		}
		return std::pair{da, db};
	}
} // namespace almond::math::ga
