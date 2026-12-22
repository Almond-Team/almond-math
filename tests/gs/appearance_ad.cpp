#include "almond/math/gs/appearance_derivatives.hpp"

namespace
{
	using namespace almond::math;
	using namespace almond::math::gs;
	using RGB = std::array<double, 3>;
	using F = geometry::frame::World;
	using D = geometry::Direction<double, F>;
	using AD = AppearanceAD<double, F>;
	using A = CompositionAD<double>;
	constexpr double h = 1e-5;
	auto close(double x, double y) -> bool
	{
		return std::abs(x - y) < 1e-8 * (1 + std::abs(y));
	}
	auto dot3(RGB a, RGB b) -> double
	{
		return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
	}
	auto colors() -> bool
	{
		SHCoefficients<double> coefficients{};
		coefficients[0] = {-.25, 1.4, 2.1};
		AD::Input delta;
		delta.direction = linalg::make_vec<double, F>(.125, .25, -.375);
		for (unsigned j = 0; j < 16; ++j)
		{
			if (j)
				coefficients[j] = {.01 * j, .02, -.015};
			delta.coefficients[j] = {-.15, .05 * j, .25};
		}
		constexpr RGB seed{.25, -.75, .6};
		const auto v = linalg::make_vec<double, F>(.5, -1., 2.);
		for (bool solid : {false, true})
		{
			AppearanceFrame<double, F> frame;
			frame.solid_harmonics = solid;
			if (solid)
				frame.axes(0, 1) = .35;
			for (auto transfer : {Transfer::linear, Transfer::graphdeco, Transfer::lichtfeld, Transfer::sigmoid_6dgs,
			                      Transfer::saturate})
			{
				auto encoding = transfer == Transfer::sigmoid_6dgs ? graphics::ColorEncoding::srgb :
				                                                     graphics::ColorEncoding::linear_rgb;
				constexpr auto sign = ViewSign::anchor_to_camera;
				auto op = AD::prepare(coefficients, 3, D{v}, transfer, frame, sign, encoding).value();
				auto forward = op.jvp(delta).value();
				auto reverse = op.vjp(seed).value();
				double paired = linalg::dot(delta.direction, reverse.direction);
				for (unsigned j = 0; j < 16; ++j)
					paired += dot3(delta.coefficients[j], reverse.coefficients[j]);
				if (!close(paired, dot3(seed, forward)) || !close(linalg::dot(v, reverse.direction), 0))
					return false;
				auto evaluate = [&](double dt)
				{
					auto c = coefficients;
					for (unsigned j = 0; j < 16; ++j)
						for (unsigned k = 0; k < 3; ++k)
							c[j][k] += dt * delta.coefficients[j][k];
					return evaluate_sh(c, 3, D{v + scale(delta.direction, dt)}, transfer, frame, sign, encoding)
					    .value();
				};
				auto a = evaluate(-h), b = evaluate(h);
				for (unsigned j = 0; j < 3; ++j)
					if (!close((b[j] - a[j]) / (2 * h), forward[j]))
						return false;
			}
		}
		coefficients = {};
		auto branch = AD::prepare(coefficients, 0, D{v}, Transfer::saturate);
		if (branch || branch.error() != NumericError::branch_cut || AD::prepare(coefficients, 0, D{}))
			return false;
		delta.coefficients[15][0] = NAN;
		return AD::prepare(coefficients, 0, D{v}).value().jvp(delta).has_value();
	}
	auto pairing(const A::Output& a, const A::Output& b) -> double
	{
		return dot3(a.color, b.color) + a.transmittance * b.transmittance + a.accumulated_depth * b.accumulated_depth +
		       a.accumulated_weight * b.accumulated_weight;
	}
	auto composition() -> bool
	{
		RGB red{1, 0, 0}, blue{0, 0, 1};
		const auto first = A::prepare({}, red, .25, 2.).value();
		const auto second = A::prepare(first.value(), blue, .75, 5.).value();
		A::Input x{{}, {-.25, .25, .5}, .125, -.7};
		A::Input y{first.jvp(x).value(), {.25, -.375, .5}, .25, .8};
		const auto result = second.jvp(y).value();
		const A::Output seed{{1., .5, .1}, .75, .125, -.5};
		const auto sy = second.vjp(seed).value(), sx = first.vjp(sy.previous).value();
		const auto pair = [](const A::Input& x, const A::Input& y)
		{
			return dot3(x.rgb, y.rgb) + x.alpha * y.alpha + x.camera_z * y.camera_z;
		};
		if (!close(pair(x, sx) + pair(y, sy), pairing(result, seed)))
			return false;
		auto evaluate = [&](double dt)
		{
			Composition<double> c;
			auto a = red, b = blue;
			for (unsigned k = 0; k < 3; ++k)
			{
				a[k] += dt * x.rgb[k];
				b[k] += dt * y.rgb[k];
			}
			(void)accumulate(c, a, .25 + dt * x.alpha, 2 + dt * x.camera_z).value();
			(void)accumulate(c, b, .75 + dt * y.alpha, 5 + dt * y.camera_z).value();
			return c;
		};
		auto a = evaluate(-h), b = evaluate(h);
		if (!close(result.expected_depth(second.value()).value(),
		           (*b.expected_depth() - *a.expected_depth()) / (2 * h)))
			return false;
		for (unsigned j = 0; j < 3; ++j)
			if (!close(result.color[j], (b.color[j] - a.color[j]) / (2 * h)))
				return false;
		constexpr CompositionPolicy<double> policy{.1, .8, .125};
		auto cut = A::prepare({}, red, .1, 2., policy);
		if (cut || cut.error() != NumericError::branch_cut)
			return false;
		auto dropped = A::prepare(first.value(), red, .05, 2., policy).value();
		auto clipped = A::prepare(first.value(), red, .9, 2., policy).value();
		return dropped.vjp(seed)->alpha == 0 && clipped.vjp(seed)->alpha == 0 &&
		       close(pairing(dropped.jvp(y).value(), seed), pairing(y.previous, seed));
	}
} // namespace
auto gs_appearance_ad_tests() -> bool
{
	return colors() && composition();
}
