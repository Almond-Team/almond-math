#include <cstring>

#include "almond/math/gs.hpp"

namespace
{
	using namespace almond::math;
	using namespace almond::math::gs;
	struct World {};
	using G = Geometry<double, World>;
	using P = geometry::Point<double, World>;
	auto vec(double x, double y, double z)
	{
		return linalg::make_vec<double, World>(x, y, z);
	}
	bool attributes()
	{
		std::array<double, 6> xyz{1, 2, 3, 4, 5, 6};
		auto axis = [&](size_t i)
		{
			return *StridedSpan<double>::make(std::span{xyz}.subspan(i), 2, 3);
		};
		auto points = geometry::PointSetView<double, World>::from_soa({axis(0), axis(1), axis(2)});
		if (!points)
			return false;
		Order version{2, 7};
		SplatView<double, World> view{*points, version};
		if (view.read(0, version) || !view.read(1, version, Defaults::points) ||
		    view.read(1, version, Defaults::points)->geometry.center.coordinates()[1] != 5)
			return false;
		std::array<G::Factor, 2> factors{G{}.factor, G{}.factor};
		std::array<std::array<double, 3>, 2> color{};
		std::array<double, 4> alpha{.1, -1, .3, -1};
		view.factors = Channel<G::Factor>{*StridedSpan<G::Factor>::make(std::span{factors}, 2), version};
		view.colors =
			Channel<std::array<double, 3>>{*StridedSpan<std::array<double, 3>>::make(std::span{color}, 2), version};
		view.opacity = Channel<double>{*StridedSpan<double>::make(std::span{alpha}, 2, 2), version};
		auto s = view.read(1, version);
		if (!s || s->alpha != .3)
			return false;
		s->alpha = .6;
		if (!view.write(1, version, *s) || alpha[2] != .6 || alpha[3] != -1)
			return false;
		view.colors->order.version++;
		if (view.read(0, version))
			return false;
		view.colors->order = version;
		view.opacity->data = axis(0);
		if (view.valid(version))
			return false;
		std::array<P, 2> rows{P{vec(1, 2, 3)}, P{vec(4, 5, 6)}};
		SplatView<const double, World> aos{geometry::PointSetView<const double, World>::from_aos(
											   *StridedSpan<const P>::make(std::span<const P>{rows}, 2)),
		                                   version};
		return aos.read(1, version, Defaults::points)->geometry.center.coordinates()[1] == 5;
	}
	bool harmonics()
	{
		std::array<float, 48> channels{};
		for (size_t i = 0; i < 48; i++)
			channels[i] = float(i);
		auto values = *StridedSpan<const float>::make(std::span<const float>{channels}, 48);
		HarmonicRow<const float> input{values, 3, 3, HarmonicOrder::channel_modes};
		std::array<numbers::F16, 45> rest{};
		std::array<numbers::F16, 3> dc{};
		for (size_t m = 0; m < 16; ++m)
		{
			auto rgb = input.read(m);
			if (!rgb)
				return false;
			for (size_t i = 0; i < 3; ++i)
				(m ? rest[3 * (m - 1) + i] : dc[i]) = numbers::narrow<numbers::F16>((*rgb)[i]);
		}
		HarmonicRow<numbers::F16> split{*StridedSpan<numbers::F16>::make(std::span{rest}, 45), 3, 3,
		                                HarmonicOrder::mode_rgb, *StridedSpan<numbers::F16>::make(std::span{dc}, 3)};
		for (size_t m = 0; m < 16; ++m)
			for (size_t i = 0; i < 3; ++i)
				if ((*split.read(m))[i] != channels[i * 16 + m])
					return false;
		input.active_degree = 1;
		channels[4] = NAN;
		if (!input.read(3) || input.read(4))
			return false;
		input.active_degree = 4;
		if (input.valid())
			return false;
		input.active_degree = 1;
		input.order = static_cast<HarmonicOrder>(55);
		return !input.valid();
	}
	bool editing()
	{
		using S = Splat<double, World>;
		std::array<S, 3> rows{S{71}, S{12}, S{93}};
		auto before = rows;
		auto data = std::span<S>{rows};
		Order order{3, 5};
		Selection picked{order, {2, 0}};
		auto map = compact(picked, order);
		if (!map || map->to_target[1] != Remap::removed || map->to_source[0] != 2)
			return false;
		auto gathered = map->gather<S>({*StridedSpan<const S>::make(std::span<const S>{data}, 3), order});
		if (!gathered || (*gathered)[0].id != 93 || (*gathered)[1].id != 71)
			return false;
		if (compact(picked, map->target) || compact({order, {2, 2}}, order) || compact({order, {1, 3}}, order))
			return false;
		auto part = compact(picked, order, true);
		if (!part || part->to_source[2] != 1 || scatter(data, order, picked, std::span<const S>{data.first(2)}))
			return false;
		std::array<uint8_t, 3> live{1, 1, 1};
		if (!soft_delete(picked, {*StridedSpan<uint8_t>::make(std::span{live}, 3), order}))
			return false;
		auto remaining =
			select_mask({*StridedSpan<const uint8_t>::make(std::span<const uint8_t>{live}, 3), order}, order);
		if (!remaining || remaining->rows != std::vector<size_t>{1})
			return false;
		if (edit(data, order, picked,
		         [](S& v) -> std::expected<void, NumericError>
		         {
					 v.alpha = v.id == 71 ? -1 : .5;
					 return {};
				 }) ||
		    rows[2].alpha != 1)
			return false;
		if (!edit(data, order, picked,
		          [](S& v) -> std::expected<void, NumericError>
		          {
					  v.rgb[0] = 0;
					  v.alpha = .25;
					  return {};
				  }) ||
		    rows[0].rgb[0] != 0 || rows[2].alpha != .25 || std::memcmp(&before[1], &rows[1], sizeof(S)))
			return false;
		G g{P{vec(.5, 0, 0)}};
		geometry::Normal<double, World> n{vec(1, 0, 0)};
		if (*in_halfspace(g, n, 0., 1., Crop::center) || !*in_halfspace(g, n, 0., 1., Crop::intersects) ||
		    *in_halfspace(g, n, 0., 1., Crop::contained))
			return false;
		g.factor(2, 2) = .0001;
		auto a = G{}.factor;
		a(0, 0) = -2;
		a(0, 1) = 1;
		auto out = transform_about(g, a, P{vec(1, 0, 0)});
		if (!out || out->center.coordinates()[0] != 2)
			return false;
		auto axes = linalg::principal_axes(out->factor);
		if (!axes)
			return false;
		double log_volume = 0;
		for (size_t i = 0; i < 3; ++i)
		{
			log_volume += std::log(axes->lengths[i]);
			for (size_t j = 0; j < 3; ++j)
			{
				double c = 0;
				for (size_t k = 0; k < 3; ++k)
					c += axes->orientation(i, k) * axes->orientation(j, k) * axes->lengths[k] * axes->lengths[k];
				const double expected[3][3] = {{5, 1, 0}, {1, 1, 0}, {0, 0, 1e-8}};
				if (std::abs(c - expected[i][j]) > 1e-12)
					return false;
			}
		}
		auto rotation = linalg::UnitQuat<double, World>::from_axis_angle(vec(0, 0, 1), std::numbers::pi / 2);
		auto turned =
			transform_about(g, linalg::to_matrix(*rotation), P{}, geometry::Displacement<double, World>{vec(1, 0, 0)});
		return turned && std::abs(turned->center.coordinates()[1] - .5) < 1e-12 &&
		       std::abs(log_volume - std::log(.0002)) < 1e-12;
	}
} // namespace
bool gs_editing_tests()
{
	return attributes() && harmonics() && editing();
}
