#pragma once
#include <numbers>

#include "almond/math/calculus/quadrature/fixed.hpp"

namespace almond::math::calculus::quadrature::engine
{
	template <class T, class F>
	auto kronrod(T a, T b, F& f)
	{
		// Positive abscissae, Kronrod weights and the embedded 7-point Gauss weights.
		constexpr std::array<double, 8> nodes{0.,
		                                      .2077849550078984676,
		                                      .4058451513773971669,
		                                      .5860872354676911303,
		                                      .7415311855993944399,
		                                      .8648644233597690728,
		                                      .9491079123427585245,
		                                      .9914553711208126392};
		constexpr std::array<double, 8> high{.209482141084727828, .204432940075298892, .19035057806478541,
		                                     .169004726639267903, .140653259715525919, .104790010322250184,
		                                     .063092092629978553, .022935322010529225};
		constexpr std::array<double, 4> low{.417959183673469388, .381830050505118945, .279705391489276668,
		                                    .129484966168869693};
		const T center = std::midpoint(a, b), half = b - center;
		const auto sample = f(center);
		auto fine = sample * T(high[0]), coarse = sample * T(low[0]);
		T l = center, r = center;
		for (std::size_t j = 1; j < nodes.size(); ++j)
		{
			T offset = half * T(nodes[j]), left = center - offset, right = center + offset;
			if (!(a < left && left < l && r < right && right < b))
				throw Failure{Status::roundoff};
			l = left;
			r = right;
			auto y = f(left) + f(right);
			fine = fine + y * T(high[j]);
			if (j % 2 == 0)
				coarse = coarse + y * T(low[j / 2]);
		}
		return std::pair{coarse * half, fine * half};
	}

	template <std::size_t N, typename T>
	auto cosine_weights()
	{
		std::array<T, N + 1> w{};
		for (std::size_t i = 0; i <= N; ++i)
		{
			const auto theta = std::numbers::pi_v<T> * T(i) / T(N);
			T sum = 1;
			for (std::size_t j = 1; j <= N / 2; ++j)
				sum -= (j == N / 2 ? 1 : 2) * std::cos(T(2 * j) * theta) / T(4 * j * j - 1);
			w[i] = sum * (i == 0 || i == N ? 1 : 2) / T(N);
		}
		return w;
	}
	template <class T, class F>
	auto clenshaw_curtis(T a, T b, F& f)
	{
		using Y = std::remove_cvref_t<std::invoke_result_t<F&, T>>;
		static const auto high = cosine_weights<16, T>();
		static const auto low = cosine_weights<8, T>();
		Y coarse{}, fine{};
		T previous{};
		for (unsigned i = 0; i <= 16; ++i)
		{
			const T u = (1 - std::cos(std::numbers::pi_v<T> * T(i) / 16)) / 2;
			const T x = i == 16 ? b : std::lerp(a, b, u);
			if (i && x <= previous)
				throw Failure{Status::roundoff};
			previous = x;
			auto y = f(x);
			fine = fine + y * high[i];
			if (i % 2 == 0)
				coarse = coarse + y * low[i / 2];
		}
		return std::pair{coarse * ((b - a) / 2), fine * ((b - a) / 2)};
	}

	template <class T, class F>
	auto tanh_sinh(T a, T b, F& f)
	{
		constexpr T h = T{.125};
		const T span = b - a, pi = std::numbers::pi_v<T>;
		auto fine = f(std::midpoint(a, b)) * (pi / 4);
		auto coarse = fine;
		for (bool reverse : {false, true})
		{
			const T from = reverse ? b : a, to = reverse ? a : b;
			T previous = std::midpoint(a, b);
			for (unsigned i = 1; i <= 36; ++i)
			{
				const T t = h * i, e = std::exp(-pi * std::sinh(t)), r = e / (1 + e);
				const T x = std::lerp(from, to, r), w = pi * std::cosh(t) * r * (1 - r);
				if (!(x > a && x < b) || x == previous || w == 0)
					break;
				previous = x;
				auto y = f(x) * w;
				fine = fine + y;
				if (i % 2 == 0)
					coarse = coarse + y;
			}
		}
		return std::pair{coarse * (2 * h * span), fine * (h * span)};
	}
	template <typename T, class F>
	auto pair(Rule rule, T a, T b, F& f)
	{
		if (std::midpoint(a, b) == a || std::midpoint(a, b) == b)
			throw Failure{Status::roundoff};
		switch (rule)
		{
			case Rule::gauss35:
				return std::pair{gauss(a, b, f, rule3<T>), gauss(a, b, f, rule5<T>)};
			case Rule::kronrod15:
				return kronrod(a, b, f);
			case Rule::clenshaw_curtis:
				return clenshaw_curtis(a, b, f);
			case Rule::tanh_sinh:
				return tanh_sinh(a, b, f);
			default:
				throw Failure{Status::invalid};
		}
	}
} // namespace almond::math::calculus::quadrature::engine
