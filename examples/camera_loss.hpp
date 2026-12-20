#pragma once

#include <vector>

#include "almond/math/calculus/reverse.hpp"
#include "almond/math/geometry/differential_camera.hpp"

namespace almond::math::examples::camera_loss
{
	using namespace geometry;
	inline constexpr ClipConvention convention{Handedness::left, DepthRange::zero_to_one, DepthOrder::forward};
	inline constexpr Viewport<double> viewport{10, 20, 4, 4, ScreenY::down};
	inline constexpr CameraIntrinsics<double> camera{2, 4, 1, 2, 4, 4, ScreenY::down, PixelCenters::half_integer};
	inline constexpr std::size_t count = 256, k = 3 * count, size = k + 4;
	using Inputs = std::array<double, size>;
	inline auto inputs()
	{
		Inputs x{};
		for (std::size_t i = 0; i < count; ++i)
		{
			x[3 * i] = static_cast<double>(i % 16) / 4 - 2;
			x[3 * i + 1] = static_cast<double>(i / 16) / 4 - 1;
			x[3 * i + 2] = 4 + static_cast<double>(i % 5) / 8;
		}
		x[k] = 2;
		x[k + 1] = 4;
		x[k + 2] = 1;
		x[k + 3] = 2;
		return x;
	}
	inline auto target(std::size_t i)
	{
		return std::array{10. + static_cast<double>(i % 3) / 8, 24.};
	}
	inline void update(Inputs& x, std::size_t amount, double step)
	{
		if (amount == count + 1)
		{
			for (std::size_t i = k; i < size; ++i)
				x[i] += step;
			return;
		}
		for (std::size_t i = 0; i < amount; ++i)
			for (std::size_t j = 0; j < 3; ++j)
				x[3 * ((73 * i + 17) % count) + j] += step;
	}
	template <typename X>
	auto local(const std::array<X, 3>& p, const std::array<X, 4>& intrinsics, std::size_t i) -> X
	{
		return observation_loss(calibrated_xy<convention>(camera, viewport, p, intrinsics), target(i));
	}
	template <typename Array>
	auto total(const Array& x)
	{
		using X = std::remove_cvref_t<decltype(x[0])>;
		std::array<X, 4> shared{x[k], x[k + 1], x[k + 2], x[k + 3]};
		std::vector<X> terms;
		terms.reserve(count);
		for (std::size_t i = 0; i < count; ++i)
			terms.push_back(local<X>({x[3 * i], x[3 * i + 1], x[3 * i + 2]}, shared, i));
		for (std::size_t stride = 1; stride < count; stride *= 2)
			for (std::size_t i = 0; i < count; i += 2 * stride)
				terms[i] = terms[i] + terms[i + stride];
		return terms.front();
	}
	inline auto record(calculus::reverse::Tape<double>& tape)
	{
		std::array<calculus::reverse::Variable<double>, size> x{};
		for (auto& input : x)
			input = tape.input();
		return total(x);
	}
	inline auto prepare(calculus::reverse::Optimization optimization = calculus::reverse::Optimization::arithmetic)
	{
		calculus::reverse::Tape<double> tape;
		return tape.freeze({record(tape)}, optimization);
	}
	struct Result
	{
		double value{};
		Inputs gradient{};
		std::size_t backward{};
	};
	inline auto analytical(const Inputs& x)
	{
		Result result;
		for (std::size_t i = 0; i < count; ++i)
		{
			auto j = 3 * i;
			double a = x[j] / x[j + 2], b = -x[j + 1] / x[j + 2];
			auto obs = target(i);
			double u = x[k] * a + x[k + 2] + viewport.x - obs[0], v = x[k + 1] * b + x[k + 3] + viewport.y - obs[1];
			result.value += (u * u + v * v) / 2;
			result.gradient[j] = u * x[k] / x[j + 2];
			result.gradient[j + 1] = -v * x[k + 1] / x[j + 2];
			result.gradient[j + 2] = -(u * x[k] * a + v * x[k + 1] * b) / x[j + 2];
			result.gradient[k] += u * a;
			result.gradient[k + 1] += v * b;
			result.gradient[k + 2] += u;
			result.gradient[k + 3] += v;
		}
		return result;
	}
	template <std::size_t Width>
	auto forward(const Inputs& x)
	{
		using J = calculus::Jet<double, Width>;
		Result result;
		for (std::size_t i = 0; i < count; ++i)
		{
			for (std::size_t start = 0; start < 7; start += Width)
			{
				std::array<J, 3> p{J{x[3 * i]}, J{x[3 * i + 1]}, J{x[3 * i + 2]}};
				std::array<J, 4> shared{J{x[k]}, J{x[k + 1]}, J{x[k + 2]}, J{x[k + 3]}};
				for (std::size_t lane = 0; lane < Width && start + lane < 7; ++lane)
				{
					auto j = start + lane;
					calculus::tangent(j < 3 ? p[j] : shared[j - 3], lane) = 1;
				}
				auto term = local(p, shared, i);
				if (!start)
					result.value += term.real;
				for (std::size_t lane = 0; lane < Width && start + lane < 7; ++lane)
				{
					auto j = start + lane;
					result.gradient[j < 3 ? 3 * i + j : k + j - 3] += calculus::tangent(term, lane);
				}
			}
		}
		return result;
	}
	inline auto reverse(calculus::reverse::Program<double>& plan, const Inputs& x,
	                    calculus::reverse::Workspace<double>& workspace)
	{
		auto s = plan.linearize(x).value();
		Result result{s.values()[0]};
		result.backward = s.gradient_into(result.gradient, workspace).value();
		return result;
	}
	inline auto reverse(calculus::reverse::Program<double>& plan, const Inputs& x)
	{
		auto s = plan.linearize(x).value();
		auto g = s.gradient().value();
		Result result{s.values()[0]};
		result.backward = g.operations;
		std::ranges::copy(g.components, result.gradient.begin());
		return result;
	}
	inline auto error(const Result& a, const Result& b)
	{
		auto delta = std::abs(a.value - b.value);
		for (std::size_t i = 0; i < size; ++i)
		{
			auto e = std::abs(a.gradient[i] - b.gradient[i]);
			if (!std::isfinite(e))
				return e;
			delta = std::max(delta, e);
		}
		return delta;
	}
} // namespace almond::math::examples::camera_loss
