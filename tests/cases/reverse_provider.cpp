#include <array>
// The forward and reverse headers both export wrt. Keep their overload sets separate.
#include <autodiff/reverse/var.hpp>

namespace almond::math::tests::providers
{
	auto reverse(double value) -> double
	{
		autodiff::var x = value;
		const autodiff::var y = x * x;
		auto [dx] = autodiff::derivatives(y, autodiff::wrt(x));
		return dx;
	}
	auto shared(double a, double b) -> std::array<double, 2>
	{
		autodiff::var x = a, y = b;
		const autodiff::var s = x * y;
		const autodiff::var loss = (s + s) - s * s;
		auto [dx, dy] = autodiff::derivatives(loss, autodiff::wrt(x, y));
		return {dx, dy};
	}
} // namespace almond::math::tests::providers


#include "loss_provider.hpp"
namespace almond::math::tests::providers
{
	namespace
	{
		namespace loss = examples::camera_loss;
		// The pinned autodiff Eigen adapter requires Eigen 3's SingleRange.
		// Use the scalar binding protocol for one full reverse sweep.
		auto sweep(std::vector<autodiff::var>& active, const autodiff::var& y) -> loss::Result
		{
			loss::Result result{autodiff::val(y)};
			for (std::size_t i = 0; i < active.size(); ++i)
				active[i].expr->bind_value(&result.gradient[i]);
			y.expr->propagate(1.);
			for (auto& input : active)
				input.expr->bind_value(nullptr);
			return result;
		}
	} // namespace
	auto camera_gradient(const examples::camera_loss::Inputs& inputs) -> examples::camera_loss::Result
	{
		std::vector<autodiff::var> active(inputs.begin(), inputs.end());
		return sweep(active, loss::total(active));
	}
	auto record_camera(const loss::Inputs& inputs) -> CameraReplay
	{
		std::vector<autodiff::var> active(inputs.begin(), inputs.end());
		autodiff::var y = loss::total(active);
		return [x = std::move(active), y = std::move(y)](const loss::Inputs& next) mutable
		{
			for (std::size_t i = 0; i < x.size(); ++i)
				if (autodiff::val(x[i]) != next[i] || std::signbit(autodiff::val(x[i])) != std::signbit(next[i]))
					x[i].update(next[i]);
			y.update();
			return sweep(x, y);
		};
	}
} // namespace almond::math::tests::providers
