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
	auto camera_gradient(const examples::camera_loss::Inputs& inputs) -> examples::camera_loss::Result
	{
		// The pinned autodiff Eigen adapter requires Eigen 3's SingleRange.
		// Use the same variable binding protocol directly on the scalar graph.
		std::vector<autodiff::var> active(inputs.begin(), inputs.end());
		const autodiff::var y = examples::camera_loss::total(active);
		examples::camera_loss::Result result{autodiff::val(y)};
		for (std::size_t i = 0; i < active.size(); ++i)
			active[i].expr->bind_value(&result.gradient[i]);
		y.expr->propagate(1.);
		for (auto& input : active)
			input.expr->bind_value(nullptr);
		return result;
	}
} // namespace almond::math::tests::providers
