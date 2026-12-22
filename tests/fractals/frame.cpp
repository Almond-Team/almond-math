#include "almond/math/geometry/rectangular_frame.hpp"
#include "cases.hpp"

namespace almond::math::tests
{
	auto fractal_frame() -> bool
	{
		using namespace geometry;
		struct Local {};
		using Frame = RectangularFrame<double, 3, 2, void, Local>;
		auto x = linalg::make_vec(1., 0., 0.), u = linalg::make_vec(1., 1., 0.);
		auto f = Frame::make(Point<double>{}, {x, u});
		if (!f || Frame::make(Point<double>{}, {x, x}))
			return false;
		Point<double> p{linalg::make_vec(3., 2., 4.)};
		const auto result = f->project(p);
		if (!result || result->contained || f->coordinates(p))
			return false;
		const auto y = result->coordinates.coordinates();
		auto reconstructed = f->embed(result->coordinates);
		if (!reconstructed || std::abs(y[0] - 1) > 1e-12 || std::abs(y[1] - 2) > 1e-12 ||
		    result->residual.coordinates()[2] != 4 ||
		    linalg::length(reconstructed->coordinates() - linalg::make_vec(3., 2., 0.)) > 1e-12 ||
		    !f->coordinates(*reconstructed))
			return false;
		auto shifted = Frame::make(Point<double>{x}, {x, u});
		if (!shifted || std::abs(shifted->project(p)->coordinates.coordinates()[0]) > 1e-12 ||
		    std::abs(shifted->project(Displacement<double>{p.coordinates()})->coordinates.coordinates()[0] - 1) > 1e-12)
			return false;
		using Dynamic = RectangularFrame<double, 8, 4>;
		const std::array origin{0., 0., 0.};
		const std::array data{1., 1., 0., 1., 0., 0.};
		auto m = MatrixView<const double>::make(std::span{data}, 3, 2, 2, 1).value();
		auto d = Dynamic::make(origin, m);
		return d && d->ambient() == 3 && d->local() == 2 && std::abs(d->projection()(0, 1) + 1.) < 1e-12 &&
		       d->embedding()(0, 1) == 1 && !Dynamic::make(std::span{origin}.first(2), m);
	}
} // namespace almond::math::tests
