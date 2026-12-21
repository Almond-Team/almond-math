#include <array>

#include "almond/math/geometry/detail/orientation.hpp"
#include "almond/math/interop/multiprecision.hpp"
#include "almond/math/numbers/expansion/expansion.hpp"
#include "almond/math/numbers/expansion/transforms.hpp"

namespace
{
	using namespace almond::math::numbers::expansion;
	using namespace almond::math::multiprecision;
	template <class T>
	auto transforms() -> bool
	{
		using L = std::numeric_limits<T>;
		const std::array values{T{}, T(-1), T(.1), T(1.25), T(1) + L::epsilon(), L::denorm_min(), L::min(), T(-3.125)};
		for (T a : values)
			for (T b : values)
			{
				const auto x = *from_binary(a), y = *from_binary(b);
				const auto matches = [](const auto& pair, const Rational& exact)
				{
					return pair && *from_binary(pair->high) + *from_binary(pair->low) == exact;
				};
				if (!matches(two_sum(a, b), x + y) || !matches(two_diff(a, b), x - y))
					return false;
				const auto fast = fast_two_sum(a, b);
				if (std::abs(a) < std::abs(b) ? fast || fast.error() != Error::order : !matches(fast, x + y))
					return false;
				for (auto method : {Product::split, Product::fma})
				{
					const auto p = two_product(a, b, method);
					if (p ? !matches(p, x * y) : p.error() != Error::exponent)
						return false;
				}
			}
		const int bottom = L::min_exponent + L::digits - 2;
		for (auto method : {Product::split, Product::fma})
		{
			for (int e : {bottom, L::max_exponent - 4})
			{
				const T a = std::ldexp(T(1) + L::epsilon(), e / 2), b = std::ldexp(T(1) + L::epsilon(), e - e / 2);
				const auto p = two_product(a, b, method);
				if (!p || *from_binary(p->high) + *from_binary(p->low) != *from_binary(a) * *from_binary(b))
					return false;
			}
			if (two_product(std::ldexp(T(1), bottom - 1), T(1), method) || two_product(L::max(), T(2), method))
				return false;
		}
		return !two_sum(L::max(), L::max()) && !two_product(L::infinity(), T{});
	}

	template <class T>
	auto expansions() -> bool
	{
		using E = Expansion<T, 16>;
		constexpr int p = std::numeric_limits<T>::digits;
		const auto unit = std::ldexp(T{1}, -p - 2);
		const auto only = Expansion<T, 1>{}.add(T{1});
		if (!only || only->add(unit).error() != Error::capacity || only->size() != 1)
			return false;
		auto first = E{}.add(T{1})->add(unit);
		if (!first || first->size() != 2 || first->sign() != 1)
			return false;
		auto negative = first->scale(T(-1));
		if (!negative || negative->sign() != -1 || first->add(*negative)->sign() != 0)
			return false;
		const auto matches = [](const E& e, const Rational& wanted)
		{
			Rational sum{};
			for (auto x : e.terms())
				sum += *from_binary(x);
			return sum == wanted && e.sign() == (wanted > 0 ? 1 : wanted < 0 ? -1 : 0);
		};
		E x;
		Rational exact{};
		for (int k = 0; k < 48; ++k)
		{
			const auto v = std::ldexp(T(k % 3 ? -1.625 : 1.75), -k * 2);
			auto next = x.add(v);
			exact += *from_binary(v);
			if (!next || !matches(*next, exact))
				return false;
			x = *next;
		}
		const auto compressed = x.compress();
		if (!compressed || compressed->size() > x.size() || !matches(*compressed, exact))
			return false;
		const auto doubled = x.add(x);
		const auto scaled = x.scale(T(.75));
		return doubled && matches(*doubled, 2 * exact) && scaled && matches(*scaled, exact * 3 / 4);
	}

	auto fallback() -> bool
	{
		using namespace almond::math::geometry::predicate_detail;
		constexpr double n = 0x1p27;
		OrientationInput<2> m{};
		m[0] = {Difference{n, 0}, Difference{n - 1, 0}};
		m[1] = {Difference{n + 1, 0}, Difference{n, 0}};
		const auto full = refine<capacity<2>>(m), small = refine<1>(m);
		if (full.sign != 1 || full.path != SignPath::expansion || small.sign != 1 || small.path != SignPath::integer)
			return false;
		OrientationInput<3> v{};
		for (unsigned i = 0; i < 2; ++i)
			for (unsigned j = 0; j < 2; ++j)
				v[i][j] = m[i][j];
		v[2][2] = {1, 0};
		if (refine<1>(v).path != SignPath::integer || refine<capacity<3>>(v).sign != 1)
			return false;
		for (double scale : {0x1p-600, 0x1p900, std::numeric_limits<double>::denorm_min()})
		{
			m = {};
			m[0][0].a = m[1][1].a = scale;
			v = {};
			v[0][0].a = v[1][1].a = v[2][2].a = scale;
			const auto a = refine<capacity<2>>(m), b = refine<capacity<3>>(v);
			if (a.sign != 1 || b.sign != 1 || a.path != SignPath::integer || b.path != SignPath::integer)
				return false;
		}
		return true;
	}
} // namespace
auto expansion_exact() -> bool
{
	return transforms<float>() && transforms<double>() && expansions<float>() && expansions<double>() && fallback();
}
