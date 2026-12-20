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
		auto recording_ports() -> bool
		{
			Tape<double> t, foreign;
			auto x = t.input("first input");
			auto suspect = foreign.input();
			auto rejects = [&](auto v)
			{
				try
				{
					(void)(x + v);
				}
				catch (const std::invalid_argument&)
				{
					return true;
				}
				return false;
			};
			if (!rejects(suspect))
				return false;
			// A forged tape pointer must not bypass owner, generation or bounds checks.
			suspect.tape = &t;
			if (!rejects(suspect))
				return false;
			suspect = x;
			++suspect.port.node.generation;
			if (!rejects(suspect))
				return false;
			suspect = x;
			++suspect.port.node.index;
			if (!rejects(suspect))
				return false;
			auto first = t.freeze({x});
			t.reserve(128);
			if (t.size() != 1)
				return false;
			auto dead = t.apply(
				"unused",
				[](auto v)
				{
					return v * v;
				},
				x);
			auto y = t.input("late input");
			auto sum = y;
			for (int i = 1; i <= 40; ++i)
				sum = sum + static_cast<double>(i);
			auto second = t.freeze({sum, x, sum});
			auto old = first.linearize(Values{3.}).value();
			auto q = second.linearize(Values{2., 4.}).value();
			if (old.values()[0] != 3 || q.values()[0] != 824 || q.values()[1] != 2 || q.values()[2] != 824 ||
			    q.pullback(Values{1, 2, 3})->components != Values{2, 4} || second.optimization_report().recorded != 40)
				return false;
			auto product = dead * y;
			auto bad = t.freeze({product})
			               .linearize(Values{2, 0})
			               .value()
			               .pullback(Values{std::numeric_limits<double>::max()});
			return !bad && bad.error().node == y.port.node && bad.error().operation == "late input";
		}
		auto detached_program() -> bool
		{
			auto program = []()
			{
				Tape<double> t;
				auto x = t.input();
				auto y = t.apply(
					"scale",
					[scale = 3.](auto a)
					{
						return a * scale;
					},
					x);
				return t.freeze({log(y)});
			}();
			auto old = program.linearize(Values{2}).value();
			auto error = program.linearize(Values{-1});
			return !error && error.error().operation == "log" && old.gradient()->components == Values{0.5};
		}
		auto reusable_workspace() -> bool
		{
			Tape<double> t;
			auto x = t.input(), y = t.input(), p = x * y;
			auto q = t.freeze({p, p + x});
			reverse::Workspace<double> workspace;
			auto snapshot = q.linearize(Values{2, 3}).value();
			std::array<double, 2> result{};
			for (auto seed : {Values{1, 1}, Values{0, 0}, Values{-1, 2}})
			{
				auto count = snapshot.pullback_into(seed, result, workspace);
				auto reference = snapshot.pullback(seed).value();
				if (!count || *count != reference.operations || !std::ranges::equal(result, reference.components))
					return false;
			}
			std::array<double, 1> one{42.};
			if (snapshot.pullback_into(Values{1, 1}, one, workspace) || one[0] != 42 ||
			    !snapshot.pullback_into(Values{1, 1}, one, workspace, wrt(argument(1))) || one[0] != 4)
				return false;
			auto s = t.freeze({x * x}).linearize(Values{5, 0}).value();
			if (s.values()[0] != 25 || !s.gradient_into(result, workspace) || result != std::array{10., 0.})
				return false;
			auto bad = t.freeze({x + abs(y)}).linearize(Values{3, 0}).value();
			return !bad.gradient_into(result, workspace) && result == std::array{10., 0.} &&
			       snapshot.pullback_into(Values{0, 1}, result, workspace) && result == std::array{4., 2.};
		}
		auto optimized_graph() -> bool
		{
			using reverse::Optimization;
			Tape<double> t;
			auto x = t.input();
			auto unused = x * x;
			auto y = t.input();
			auto scale = t.constant(2.) * t.constant(3.);
			auto a = (x * 1. + y) / 1.;
			auto b = x + y;
			auto shift = a + 4.;
			auto f = (shift - 2.) * (b * scale);
			std::array out{f, shift, b, a};
			auto raw = t.freeze(out, Optimization::none);
			auto opt = t.freeze(out);
			auto r = opt.optimization_report();
			if (r.folded != 1 || r.shared != 1 || r.identities != 2 || r.bypassed_offsets != 1 ||
			    r.forward + 4 != r.recorded || r.forward >= raw.optimization_report().forward ||
			    r.backward >= raw.optimization_report().backward || opt.cache_bytes() >= raw.cache_bytes())
				return false;
			opt.set_budget(opt.cache_bytes());
			for (auto v : {Values{1, 2}, Values{3, -1}, Values{0, 0}})
			{
				auto p = raw.linearize(v).value();
				auto q = opt.linearize(v).value();
				if (!std::ranges::equal(p.values(), q.values()) || p.jacobian().value() != q.jacobian().value() ||
				    p.pullback(Values{2, -3, 1, 4}, wrt(argument(1)))->components !=
				        q.pullback(Values{2, -3, 1, 4}, wrt(argument(1)))->components)
					return false;
			}
			auto bad = t.constant(1.) / t.constant(0.);
			auto fail = t.freeze({bad}).linearize(Values{2, 3});
			if (fail || fail.error().node != bad.port.node || fail.error().operation != "divide")
				return false;
			// Nodes with equal names and operands may have different user rules.
			auto first = t.apply(
				"custom",
				[](auto v)
				{
					return v * v;
				},
				x);
			auto second = t.apply(
				"custom",
				[](auto v)
				{
					return v + v;
				},
				x);
			auto test = t.freeze({first + second + stop_gradient(unused)});
			auto state = test.linearize(Values{3, 4}).value();
			return state.values()[0] == 24 && state.gradient()->components == Values{8, 0};
		}
		auto signed_zero() -> bool
		{
			Tape<double> t;
			auto x = t.input();
			auto p = t.freeze({x * 1.0, x / 1.0, x * 0.0, x * -0.0});
			p.set_budget(p.cache_bytes());
			auto old = p.linearize(Values{0.0}).value();
			auto now = p.linearize(Values{-0.0}).value();
			auto check = [](const auto& snapshot, bool sign)
			{
				auto values = snapshot.values();
				return std::signbit(values[0]) == sign && std::signbit(values[1]) == sign &&
				       std::signbit(values[2]) == sign && std::signbit(values[3]) != sign &&
				       snapshot.pullback(Values{1, 1, 1, 1})->components == Values{2};
			};
			return check(old, false) && check(now, true);
		}
		auto cache_budget() -> bool
		{
			Tape<double> t;
			auto x = t.input(), y = t.input();
			auto p = t.freeze({log(x) + y * y});
			const auto bytes = p.cache_bytes();
			p.set_budget(bytes - 1);
			for (int i = 0; i < 2; ++i)
				if (!p.linearize(Values{1, 2}) || p.statistics().bytes || p.statistics().hits)
					return false;
			p.set_budget(bytes, reverse::CachePolicy::incremental);
			auto old = p.linearize(Values{1, 2}).value();
			auto next = p.linearize(Values{1, 3}).value();
			if (p.statistics().bytes != bytes || p.statistics().hits != 1 || p.statistics().bypasses ||
			    next.gradient()->components != Values{1, 6} || old.gradient()->components != Values{1, 4})
				return false;
			if (p.linearize(Values{-1, 4}) || p.statistics().bytes || next.values()[0] != 9 ||
			    p.linearize(Values{1, 2})->gradient()->components != Values{1, 4})
				return false;
			p.set_budget(0);
			if (p.statistics().evictions != 1 || p.statistics().bytes)
				return false;
			p.set_budget(bytes);
			if (!p.linearize(Values{1, 2}) || !p.linearize(Values{1, 3}) || p.statistics().bypasses != 1)
				return false;
			p.clear_cache();
			return !p.statistics().bytes && old.values()[0] == 4;
		}
	} // namespace
	auto reverse_ad() -> bool
	{
		return recording_ports() && detached_program() && reusable_workspace() && optimized_graph() && signed_zero() &&
		       cache_budget() && ranks() && parity() && reuse() && pairing() && shared();
	}
} // namespace almond::math::tests
