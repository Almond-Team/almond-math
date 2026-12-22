#include "almond/math/fields/slice.hpp"
#include "cases.hpp"

namespace almond::math::tests
{
	auto fractal_slice() -> bool
	{
		using namespace fields;
		using P = geometry::Point<double, void, 4>;
		using D = geometry::Displacement<double, void, 4>;
		using Q = geometry::Point<double, void, 2>;
		using Frame = geometry::RectangularFrame<double, 4, 2>;
		const auto ex = linalg::make_vec(1., 0., 0., 0.), ey = linalg::make_vec(0., 1., 0., 0.),
				   w = linalg::make_vec(0., 0., 0., 1.);
		const Q q{linalg::make_vec(3., 4.)};
		const auto analytic = [](P p) -> std::expected<interpolation::GridSample<double, 4>, NumericError>
		{
			return interpolation::GridSample<double, 4>{p.coordinates()[0] + 2 * p.coordinates()[3], {1, 0, 0, 2}};
		};
		for (double h : {1., 2.})
		{
			const auto f = Frame::make(P{w * h}, {ex, ey}).value();
			const auto x = slice(f, analytic, 42, q);
			if (x.id != 42 || !x.sample || x.sample->value != 3 + 2 * h || x.sample->gradient != std::array{1., 0.})
				return false;
		}
		const std::array knots{0., 8.};
		std::array<double, 16> values{};
		for (unsigned i = 0; i < 16; ++i)
			values[i] = 8. * (i & 1) + 16. * (i >> 3);
		const interpolation::Axis<double> axis{knots};
		const GridField<double, 4> grid{
			{axis, axis, axis, axis},
			TensorView<const double, 4>::make(std::span{std::as_const(values)}, {2, 2, 2, 2}, {1, 2, 4, 8}).value()};
		auto frame = Frame::make(P{w}, {ex, ey}).value();
		auto sample = slice(frame, grid, 123, q);
		auto outside = slice(frame, grid, 51, Q{linalg::make_vec(-1., 2.)});
		if (!sample.sample || sample.sample->value != 5 || outside.sample || outside.id != 51)
			return false;
		using Node = LayerNode<double, 4>;
		const auto field = [](P p)
		{
			return 1. + p.coordinates()[3];
		};
		const auto occupied = [](double v)
		{
			return v > 2;
		};
		const std::array nodes{Node{D{}, 1.}, Node{D{w * 2.}, 1.}};
		auto r = layer(P{}, nodes, field, occupied);
		if (!r || field(P{}) != 1 || r->mean != 2 || r->integral != 4 || r->occupancy != .5 || r->maximum != 3)
			return false;
		const std::array weights{Node{D{-w}, 3.}, Node{D{w * 3.}, 1.}};
		auto s = layer(P{}, weights, field, occupied);
		const std::array zero{Node{D{}, 0.}};
		const auto clipped = [](P p) -> std::expected<double, NumericError>
		{
			if (p.coordinates()[3] < 0)
				return std::unexpected(NumericError::out_of_range);
			return 1.;
		};
		auto skip = layer(P{}, weights, clipped, occupied, InvalidSamples::skip);
		return s && s->mean == 1 && !layer(P{}, zero, field, occupied)->mean &&
		       !layer(P{}, {}, field, occupied)->occupancy && !layer(P{}, weights, clipped, occupied) && skip &&
		       skip->invalid == 1 && skip->mass == 1;
	}
} // namespace almond::math::tests
