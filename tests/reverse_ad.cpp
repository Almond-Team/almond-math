#include "almond/math/calculus/reverse.hpp"
#include "almond/math/calculus/reverse/element.hpp"
#include "almond/math/calculus/reverse/quaternion.hpp"
#include "almond/math/tensor.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace calculus;
		using reverse::Tape;
		using Values = std::vector<double>;
		auto shared() -> bool
		{
			Tape<double> t;
			auto x = t.input();
			auto u = x;
			for (int i = 0; i < 12; ++i)
				u = u + u;
			auto square = t.freeze({x * x}).linearize(std::array{3.}).value();
			auto doubled = t.freeze({u}).linearize(std::array{2.})->gradient().value();
			return square.gradient()->components == Values{6} && doubled.components == Values{4096} &&
			       doubled.operations == 12;
		}
		auto pairing() -> bool
		{
			Tape<double> t;
			auto x = t.input(), y = t.input();
			auto z = t.input();
			auto s = x * y;
			auto p = t.freeze({s + s, s * s});
			auto r = p.linearize(std::array{2., 3., 1.}).value();
			if (r.jacobian().value() != std::vector<Values>{{6, 4, 0}, {36, 24, 0}} || r.gradient() ||
			    r.pullback(Values{1, 1}, wrt(argument(0), argument(0))))
				return false;
			for (auto w : {Values{1, -1}, Values{3, 5}})
			{
				auto b = r.pullback(w, wrt(argument(1), argument(0))).value();
				for (auto v : {Values{3, 2}, Values{4, -1}})
				{
					auto j = jvp(
						[&](auto a, auto c)
						{
							auto u = a * c;
							return (u + u) * w[0] + u * u * w[1];
						},
						at(2., 3.), along(v[0], v[1]));
					if (j.derivative != b.components[0] * v[1] + b.components[1] * v[0])
						return false;
				}
			}
			auto missing = t.primal_only(
				"unknown",
				[](double v)
				{
					return v + 3;
				},
				z);
			auto bad = t.freeze({missing}).linearize(Values{2, 3, 1})->gradient();
			return !bad && bad.error().operation == "unknown" && bad.error().reason == DerivativeError::missing_rule;
		}
		auto reuse() -> bool
		{
			Tape<double> t;
			auto x = t.input(), y = t.input(), s = x * y;
			auto p = t.freeze({s + s, s * s});
			p.set_budget(4096);
			auto a = p.linearize(Values{2, 3}).value();
			auto old = p.linearize(Values{0, 3}).value();
			auto current = p.linearize(Values{0, 4}).value();
			auto vx = wrt(argument(0));
			if (old.values()[0] != current.values()[0] || old.values()[1] != current.values()[1] ||
			    current.pullback(Values{1, 0}, vx)->components != Values{8} ||
			    old.pullback(Values{1, 0}, vx)->components != Values{6} ||
			    a.pullback(Values{1, -1})->components != Values{-30, -20} ||
			    a.pullback(Values{1, 0})->components != Values{6, 4})
				return false;
			auto q = t.freeze({x * stop_gradient(x)});
			for (double v : {2., 3.})
			{
				auto sn = q.linearize(Values{v, 3}).value();
				if (sn.values()[0] != v * v || sn.gradient()->components != Values{v, 0})
					return false;
			}
			auto l = t.freeze({log(x)});
			l.set_budget(4096);
			return !l.linearize(Values{-1, 1}) && l.linearize(Values{2, 1})->gradient()->components == Values{0.5, 0};
		}
		auto parity() -> bool
		{
			Tape<double> t;
			auto x = t.input();
			auto fn = [](auto a)
			{
				return (sin(a) * cos(a) + exp(a) - log(a)) / sqrt(a);
			};
			auto p = t.freeze({fn(x)});
			for (double v : {0.3, 1., 2.})
			{
				auto d = jvp(fn, at(v), along(1.));
				if (std::abs(d.derivative - p.linearize(Values{v})->gradient()->components[0]) > 1.e-12)
					return false;
			}
			for (auto op : {Primitive::absolute, Primitive::minimum, Primitive::maximum, Primitive::clamp,
			                Primitive::square_root, Primitive::log, Primitive::select, Primitive::active_select})
			{
				auto r = t.freeze({t.primitive("checked", op, x, x)});
				for (double v : {-1., 0., 0.5, 1.})
				{
					auto ref = checked<double>(op, {v, 1}, {v, 1});
					auto snapshot = r.linearize(Values{v});
					if (bool(snapshot) != ref.value.has_value())
						return false;
					if (!snapshot)
					{
						if (snapshot.error().reason != ref.error)
							return false;
						continue;
					}
					auto g = snapshot->gradient();
					if (bool(g) != ref.derivative.has_value() || (!g && g.error().reason != ref.error) ||
					    (g && std::abs(g->components[0] - *ref.derivative) > 1.e-12))
						return false;
				}
			}
			auto y = t.input(), z = t.input(), w = t.input();
			std::array q{x, y, z, w};
			auto rows = t.freeze(reverse::hamilton_product(q, q)).linearize(Values{0, 1, 0, 0})->jacobian().value();
			return rows == std::vector<Values>{{0, -2, 0, 0}, {2, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
		}
		template <typename X>
		auto shape() -> bool
		{
			using T = typename X::coefficient_type;
			using Space = typename X::space_type;
			auto point = ad::map(X{},
			                     [](T, std::size_t)
			                     {
									 return T{4};
								 });
			auto seed = TensorCovector<Space, T>{ad::map(X{},
			                                             [](T, std::size_t i)
			                                             {
															 return static_cast<T>(i + 1);
														 })};
			auto r = reverse::component_pullback(
						 [](auto x)
						 {
							 return log(exp(x)) + sqrt(x) + reverse::powi(x, 2);
						 },
						 point, seed)
			             .value();
			for (std::size_t i = 0; i < space_traits<Space>::dimension; ++i)
			{
				auto expected = T{9.25} * static_cast<T>(i + 1);
				if (std::abs(ad::entry(r.coefficients, i) - expected) >
				    32 * std::numeric_limits<T>::epsilon() * expected)
					return false;
			}
			return true;
		}
		auto ranks() -> bool
		{
			auto p = linalg::make_vec(2., 0.);
			auto w = linalg::euclidean_covector(linalg::make_vec(2., 3.));
			auto g = reverse::normalization_pullback(p, w).value();
			return g[0] == 0 && g[1] == 1.5 && !reverse::normalization_pullback(decltype(p){}, w) &&
			       shape<Scalar<float>>() && shape<linalg::Vec3<double>>() && shape<linalg::Mat2<float>>() &&
			       shape<Tensor<double, Shape<2, 3, 2>>>();
		}
	} // namespace
	auto reverse_ad() -> bool
	{
		return ranks() && parity() && reuse() && pairing() && shared();
	}
} // namespace almond::math::tests
