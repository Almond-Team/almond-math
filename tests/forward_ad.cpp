
#include "almond/math/calculus.hpp"
#include "almond/math/linalg.hpp"
#include "almond/math/tensor.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace calculus;
		auto selections() -> bool
		{
			auto x = linalg::make_vec(2., 2., 7.);
			auto point = at(x, 2.);
			auto direction = along(x, 0.);
			x[0] = 10.;
			auto indices = selected(point, wrt(argument(1), component(0, 2), block(0, 0, 2)));
			return std::get<0>(point.values)[0] == 2. && std::get<0>(direction.values)[0] == 2. &&
			       indices == std::vector<std::size_t>{3, 2, 0, 1} &&
			       selected(point, wrt(argument(0), component(0, 1))) == std::unexpected(SelectionError::overlap) &&
			       selected(point, wrt(argument(1), argument(1))) == std::unexpected(SelectionError::overlap) &&
			       !selected(point, wrt(component(0, 3))) && !selected(point, wrt(argument(2))) &&
			       !selected(point, wrt(block(0, 0, 0)));
		}
		auto blocks() -> bool
		{
			static_assert(std::same_as<Jet<double, 1>, numbers::Dual<double>>);
			static_assert(std::same_as<decltype(tangent(Jet<double>{})), double>);
			static_assert(std::same_as<decltype(tangent(Jet<double, 2>{})), double>);
			Jet<double, 2> a, b;
			tangent(a, 0) = 1;
			tangent(b, 1) = 1;
			if (a * b != Jet<double, 2>{} || a * a != Jet<double, 2>{})
				return false;
			auto f = [](auto x, auto y, auto z)
			{
				return linalg::make_vec(x * y, x + z);
			};
			const auto p = at(2., 3., 4.);
			auto columns = value_and_jacobian<2>(f, p);
			if (!columns || columns->passes != 2 || columns->columns.size() != 3)
				return false;
			const auto& c = columns->columns;
			if (c[0][0] != 3 || c[1][0] != 2 || c[2][0] != 0 || c[0][1] != 1 || c[1][1] != 0 || c[2][1] != 1)
				return false;
			auto action = jvp(f, p, along(2., -1., 3.));
			auto zero = jvp(f, p, along(0., 0., 0.));
			const auto subset = value_and_jacobian<2>(
				[](auto x, auto y, auto z)
				{
					return x * y + z;
				},
				at(2., 2., 7.), wrt(argument(2), argument(0)));
			auto constant = value_and_jacobian(
				[](auto)
				{
					return 1.;
				},
				at(2.));
			return action.derivative[0] == 4 && action.derivative[1] == 5 && zero.derivative[0] == 0 &&
			       zero.derivative[1] == 0 && subset && subset->value == 11 &&
			       subset->columns == std::vector<double>{1, 2} && constant->columns[0] == 0;
		}
		template <typename X>
		auto chain() -> bool
		{
			X x{};
			detail::visit_indices(X::shape_type::extents,
			                      [&](auto index)
			                      {
									  x.at(index) = {4., 2.};
									  return true;
								  });
			auto y = numeric::log(numeric::exp(x));
			auto z = numeric::sqrt(x);
			bool ok = true;
			detail::visit_indices(X::shape_type::extents,
			                      [&](auto index)
			                      {
									  ok = std::abs(y.at(index).imaginary - 2) < 1e-12 && z.at(index).imaginary == 0.5;
									  return ok;
								  });
			return ok;
		}
		auto smooth() -> bool
		{
			using D = Jet<double>;
			auto x = D{2., 3.};
			const auto f = numeric::divide(numeric::powi(x, 3), x);
			auto unit = calculus::try_normalize(linalg::make_vec(D{2, 2}, D{0, 3}));
			auto zero = calculus::try_normalize(linalg::make_vec(D{}, D{}));
			return chain<Scalar<D>>() && chain<linalg::Vec3<D>>() && chain<linalg::Mat2<D>>() &&
			       chain<Tensor<D, Shape<2, 3, 2>>>() && f == D{4, 12} &&
			       std::abs(numeric::sin(x).imaginary - 3 * std::cos(2.)) < 1e-12 &&
			       std::abs(numeric::cos(x).imaginary + 3 * std::sin(2.)) < 1e-12 &&
			       zero == std::unexpected(NumericError::zero_length) && unit && (*unit)[0].imaginary == 0 &&
			       (*unit)[1].imaginary == 1.5;
		}
		auto boundaries() -> bool
		{
			using D = Jet<double>;
			using enum Primitive;
			auto x = D{0., 1.};
			for (auto op : {absolute, minimum, maximum, clamp, square_root})
			{
				auto result = checked(op, x, x);
				if (result.value != 0.0 || result.derivative || result.error != DerivativeError::nonsmooth)
					return false;
			}
			Tensor<D, Shape<2, 2, 2>> grid;
			detail::visit_indices(Shape<2, 2, 2>::extents,
			                      [&](auto index)
			                      {
									  grid.at(index) = {1., 1.};
									  return true;
								  });
			grid.at({0, 0, 1}) = x;
			grid.at({1, 0, 0}) = x;
			const auto root = checked(square_root, grid);
			const auto invalid = checked(square_root, D{-1, 1});
			const auto inf = checked(log, D{0.25, std::numeric_limits<double>::max()});
			return root.value && !root.derivative && root.index == 1 && !invalid.value &&
			       invalid.error == DerivativeError::invalid_value && inf.value &&
			       inf.error == DerivativeError::non_finite &&
			       checked(select, x, D{0, 2}, 0., 1., false).derivative == 2. &&
			       checked(active_select, x, x).error == DerivativeError::missing_rule &&
			       checked(approximate_rsqrt, Jet<float>{1, 1}).error == DerivativeError::missing_rule;
		}
		auto linearizations() -> bool
		{
			auto p = linalg::make_vec(2., 3., 4.);
			auto f = [](const auto& x)
			{
				return linalg::make_vec(x[0] * x[1], x[0] + x[2]);
			};
			auto d = linearize<2>(f, p);
			auto v = linalg::make_vec(2., -1., 3.);
			auto w = linalg::euclidean_covector(linalg::make_vec(2., -1.));
			auto jv = linalg::apply(d.jacobian, v);
			auto jtw = linalg::pullback(d.jacobian, w);
			if (jv[0] != 4 || jv[1] != 5 || linalg::pair(w, jv) != linalg::pair(jtw, v))
				return false;
			auto loss = [](const auto& x)
			{
				return x[0] * x[1] + x[2];
			};
			if (linalg::pair(differential(loss, p), v) != 7.0 || value_and_gradient(loss, p).gradient[2] != 1.0)
				return false;
			linalg::Mat<2, 3, double> matrix;
			matrix(1, 2) = 7;
			matrix(0, 1) = 3;
			auto tr = linearize(
				[](auto x)
				{
					return linalg::transpose(x);
				},
				matrix);
			static_assert(std::same_as<decltype(tr.jacobian)::shape_type, Shape<3, 2, 2, 3>>);
			auto u = calculus::apply(tr.jacobian, matrix);
			auto back = calculus::pullback(tr.jacobian, TensorCovector<decltype(u)::space_type, double>{u});
			if (u(2, 1) != 7 || u(1, 0) != 3 || back.coefficients(1, 2) != 7)
				return false;
			using C = numbers::Complex<double>;
			using Q = linalg::Quat<double>;
			auto conj = [](auto z)
			{
				return conjugate(z);
			};
			auto c = at(C{2, 3});
			return jvp(conj, c, along(C{1, 0})).derivative == C{1, 0} &&
			       jvp(conj, c, along(C{0, 1})).derivative == C{0, -1} &&
			       jvp(
					   [](auto q)
					   {
						   return q * q;
					   },
					   at(Q{0, 1, 0, 0}), along(Q{0, 0, 1, 0}))
			               .derivative == Q{};
		}
	} // namespace
	auto forward_ad() -> bool
	{
		return linearizations() && boundaries() && smooth() && blocks() && selections();
	}
} // namespace almond::math::tests
