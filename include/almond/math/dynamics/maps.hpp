#pragma once

#include <array>
#include <cmath>

#include "almond/math/dynamics/step.hpp"
#include "almond/math/linalg/vector.hpp"

namespace almond::math::dynamics
{
	struct Logistic
	{
		template <class T>
		constexpr auto operator()(T x, T r, StepIndex = 0) const -> T
		{
			return r * x * (1 - x);
		}
	};
	struct Henon
	{
		template <class T>
		auto operator()(const linalg::Vec2<T>& v, std::array<T, 2> p, StepIndex = 0) const -> linalg::Vec2<T>
		{
			return linalg::make_vec(1 - p[0] * v[0] * v[0] + v[1], p[1] * v[0]);
		}
	};
	struct CliffordMap
	{
		template <class T>
		auto operator()(const linalg::Vec2<T>& v, std::array<T, 4> p, StepIndex = 0) const -> linalg::Vec2<T>
		{
			auto [a, b, c, d] = p;
			return linalg::make_vec(std::sin(a * v[1]) + c * std::cos(a * v[0]),
			                        std::sin(b * v[0]) + d * std::cos(b * v[1]));
		}
	};
	struct DeJong
	{
		template <class T>
		auto operator()(const linalg::Vec2<T>& v, std::array<T, 4> p, StepIndex = 0) const -> linalg::Vec2<T>
		{
			auto [a, b, c, d] = p;
			return linalg::make_vec(std::sin(a * v[1]) - std::cos(b * v[0]), std::sin(c * v[0]) - std::cos(d * v[1]));
		}
	};
	struct Ikeda
	{
		template <class T>
		auto operator()(const linalg::Vec2<T>& v, std::array<T, 3> p, StepIndex = 0) const -> linalg::Vec2<T>
		{
			auto [u, a, b] = p;
			auto t = a - b / (1 + linalg::dot(v, v));
			auto c = u * std::cos(t), s = u * std::sin(t);
			return linalg::make_vec(1 + c * v[0] - s * v[1], s * v[0] + c * v[1]);
		}
	};
	struct Gingerbreadman
	{
		template <class T>
		auto operator()(const linalg::Vec2<T>& v, T a, StepIndex = 0) const -> linalg::Vec2<T>
		{
			return linalg::make_vec(a - v[1] + std::abs(v[0]), v[0]);
		}
	};
} // namespace almond::math::dynamics
