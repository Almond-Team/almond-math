#include "almond/math/calculus/forward.hpp"
#include "almond/math/calculus/reverse.hpp"
#include "almond/math/lie/differential.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace lie;
		template <Side S, typename T>
		auto local() -> bool
		{
			using F = Motion<3>;
			using X = Tangent<F, T>;
			using Y = Cotangent<F, T>;
			X a, b;
			Y w;
			for (size_t i = 0; i < 6; ++i)
			{
				a[i] = T(i + 1) / 32;
				b[i] = T(3) - T(i);
				w[i] = T(i) - 2;
			}
			auto g = *lie::exp(a);
			auto h = *lie::exp(a * T{-2});
			auto dx = compose_jvp<S>(g, h, b, a);
			auto dw = compose_vjp<S>(g, h, w);
			auto inv = inverse_jvp<S>(g, b);
			auto winv = inverse_vjp<S>(g, w);
			auto j = exp_differential(a, S);
			if (!j || !dx || !dw || !inv || !winv)
				return false;
			T tol = T{512} * std::numeric_limits<T>::epsilon();
			auto jx = j->apply(b);
			auto jt = j->transpose(w);
			auto lj = log_jvp(g, S, jx);
			auto lw = log_vjp(g, S, jt);
			if (!lj || !lw || std::abs(pair(w, *dx) - pair(dw->first, b) - pair(dw->second, a)) > tol ||
			    std::abs(pair(w, *inv) - pair(*winv, b)) > tol || std::abs(pair(w, jx) - pair(jt, b)) > tol)
				return false;
			for (size_t i = 0; i < 6; ++i)
				if (std::abs((*lj)[i] - b[i]) > tol || std::abs((*lw)[i] - w[i]) > tol)
					return false;
			const T step = std::cbrt(std::numeric_limits<T>::epsilon());
			auto sample = [&](T t)
			{
				auto u = *plus<S>(g, b * t);
				auto v = *plus<S>(h, a * t);
				return std::array{*minus<S>(*lie::compose(u, v), *lie::compose(g, h)),
				                  *minus<S>(*lie::inverse(u), *lie::inverse(g)), *minus<S>(*lie::exp(a + b * t), g)};
			};
			auto pos = sample(step), neg = sample(-step);
			std::array exact{*dx, *inv, jx};
			for (size_t k = 0; k < 3; ++k)
				for (size_t i = 0; i < 6; ++i)
					if (std::abs((pos[k][i] - neg[k][i]) / (2 * step) - exact[k][i]) > T{64} * step * step)
						return false;
			return true;
		}
		template <typename T>
		auto rotations() -> bool
		{
			using F = Cover<3>;
			using X = Tangent<F, T>;
			auto id = Spin<3, T>::identity();
			Spin<3, T> neg{id.representative().opposite()};
			auto p = geometry::Point<T, void>{linalg::make_vec(T{2}, T{3}, T{-1})};
			auto j = action_jacobian<Side::left>(id, p);
			auto j2 = action_jacobian<Side::left>(neg, p);
			static_assert(decltype(j)::shape_type::size == 9);
			auto unavailable = log_jvp(neg, Side::right, X{});
			if (unavailable || unavailable.error() != NumericError::branch_cut || linalg::frobenius_norm(j - j2) != 0)
				return false;
			auto rotate = [](auto t)
			{
				using std::cos;
				using std::sin;
				return T{2} * cos(t) - T{3} * sin(t);
			};
			auto forward = calculus::jvp(rotate, calculus::at(T{}), calculus::along(T{1}));
			calculus::reverse::Tape<T> tape;
			auto angle = tape.input();
			auto reverse = tape.freeze({rotate(angle)}).linearize(std::array{T{0}})->gradient();
			T step = std::cbrt(std::numeric_limits<T>::epsilon());
			auto sample = [&](T t)
			{
				return lie::exp(*X::basis(2) * t)->apply(p).coordinates()[0];
			};
			return reverse && reverse->components[0] == j(0, 2) && forward.derivative == j(0, 2) &&
			       std::abs((sample(step) - sample(-step)) / (2 * step) - j(0, 2)) < 8 * step * step &&
			       local<Side::left, T>() && local<Side::right, T>();
		}
	} // namespace
	auto lie_ad() -> bool
	{
		return rotations<float>() && rotations<double>();
	}
} // namespace almond::math::tests
