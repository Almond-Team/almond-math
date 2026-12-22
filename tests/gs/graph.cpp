#include <cstdio>
#include <source_location>

#include "almond/math/gs/graph.hpp"

namespace
{
	using namespace almond::math;
	constexpr geometry::ClipConvention clip{geometry::Handedness::left, geometry::DepthRange::zero_to_one,
	                                        geometry::DepthOrder::forward};
	using Graph = gs::SplatGraph<double, clip>;
	using Model = gs::Gaussian7D<double>;
	auto check(bool ok, std::source_location location = std::source_location::current()) -> bool
	{
		if (!ok)
			std::fprintf(stderr, "Splat graph test failed at line %u\n", location.line());
		return ok;
	}
	auto block(std::size_t n) -> std::shared_ptr<Graph::Block>
	{
		auto rows = std::make_shared<Graph::Block>();
		for (std::size_t i = 0; i < n; ++i)
		{
			Graph::Shape row;
			row.id = 1000 + i;
			row.geometry.center = geometry::Point<double>{linalg::make_vec(.05 * double(i), .2, 6.)};
			row.joint.mean_x = row.geometry.center.coordinates();
			row.joint.xx = linalg::identity<Model::X, double>();
			row.joint.uu = linalg::identity<Model::U, double>();
			row.joint.xu(0, 0) = .5;
			row.joint.xu(0, 1) = .3;
			row.joint.uu(0, 1) = row.joint.uu(1, 0) = .25;
			rows->shapes.push_back(row);
			Graph::Appearance color;
			color.id = row.id;
			color.coefficients[0] = {1., .2, .3};
			color.coefficients[2] = {.5, 0., 0.};
			rows->appearance.push_back(color);
		}
		return rows;
	}
} // namespace

auto gs_graph_tests() -> bool
{
	std::array modes{Graph::Mode::stationary, Graph::Mode::conditional};
	auto plan = Graph::record(modes);
	if (!check(bool(plan)))
		return false;
	const auto projection = geometry::perspective_fov<clip>(1., 1., .1, 100.);
	Graph::Lens lens{};
	for (std::size_t i = 0; i < 3; ++i)
		lens.world_to_camera(i, i) = 1;
	lens.projection = *projection;
	lens.viewport = {0., 0., 256., 256., geometry::ScreenY::down};
	std::array blocks{block(5), block(7)};
	Graph::Context cache{*plan, 1 << 20}, cold{*plan};
	std::array style{Graph::Style{}, Graph::Style{}};
	double seconds = .12;
	geometry::Point<double> eye{};
	gs::OpacityPolicy<double> profile{};
	auto setup = [&](Graph::Context& context)
	{
		return context.bind(0, blocks[0]) && context.bind(1, blocks[1]) && context.set_time(seconds) &&
		       context.set_lens(lens) && context.set_eye(eye) && context.set_style(0, style[0]) &&
		       context.set_style(1, style[1]) && context.set_profile(profile);
	};
	auto compare = [&](Graph::Context& context)
	{
		if (!check(context.run().has_value()))
			return false;
		for (std::size_t i = 0; i < 2; ++i)
		{
			auto result = context.read(i);
			auto direct = Graph::direct(*blocks[i], modes[i], seconds, eye, lens, style[i], profile);
			if (!result || !direct || result->screen.size() != direct->screen.size() ||
			    result->colors.size() != direct->colors.size())
				return false;
			for (std::size_t j = 0; j < result->screen.size(); ++j)
			{
				const auto& a = result->screen[j];
				const auto& b = direct->screen[j];
				if (a.id != b.id || a.alpha != b.alpha || a.x != b.x || a.y != b.y ||
				    a.covariance.xx != b.covariance.xx || a.covariance.xy != b.covariance.xy ||
				    a.covariance.yy != b.covariance.yy || a.support.radius_x != b.support.radius_x ||
				    result->colors[j].id != direct->colors[j].id || result->colors[j].rgb != direct->colors[j].rgb)
					return false;
			}
		}
		return true;
	};
	if (!check(setup(cache) && setup(cold) && compare(cache) && compare(cold)))
		return false;
	auto stationary = cache.work(0), dynamic = cache.work(1);
	if (!check(compare(cache) && stationary == cache.work(0) && dynamic == cache.work(1) &&
	           cache.statistics().hits >= 4 && cold.statistics().bytes == 0))
		return false;
	auto snapshot = cache.snapshot(0);
	auto edited = blocks[0];
	edited->appearance[1].coefficients[0][0] = .6;
	++edited->versions.appearance;
	if (!check(!cache.run() && !cache.read(0) && cache.bind(0, edited) && compare(cache) && dynamic == cache.work(1) &&
	           cache.work(0).color == stationary.color + 1 && cache.work(0).projection == stationary.projection &&
	           cache.read(0)->colors[1].rgb != snapshot->colors[1].rgb))
		return false;
	style[0].degree = 1;
	if (!check(cache.set_style(0, style[0]) && compare(cache) && cache.work(0).color == stationary.color + 2 &&
	           cache.work(0).prepare == stationary.prepare))
		return false;
	stationary = cache.work(0);
	seconds = 1.;
	if (!check(cache.set_time(seconds) && compare(cache) && cache.work(0) == stationary &&
	           cache.work(1).time == dynamic.time + 1 && cache.work(1).prepare == dynamic.prepare))
		return false;
	dynamic = cache.work(1);
	profile.profile = gs::OpacityProfile::separate;
	if (!check(cache.set_profile(profile) && compare(cache) && cache.work(1).time == dynamic.time &&
	           cache.work(1).condition == dynamic.condition + 1 && cache.work(1).color == dynamic.color))
		return false;
	dynamic = cache.work(1);
	auto r = linalg::Givens<VectorSpace<3>, double>::make(0, 1, .25)->matrix();
	lens.world_to_camera.coefficients() = r.coefficients();
	if (!check(cache.set_lens(lens) && compare(cache) && cache.work(1).view == dynamic.view &&
	           cache.work(1).color == dynamic.color && cache.work(1).projection == dynamic.projection + 1))
		return false;
	eye = geometry::Point<double>{linalg::make_vec(.25, 0., 0.)};
	if (!check(cache.set_eye(eye) && compare(cache) && cache.work(1).view == dynamic.view + 1 &&
	           cache.work(1).time == dynamic.time))
		return false;
	dynamic = cache.work(1);
	stationary = cache.work(0);
	auto& dyn = *blocks[1];
	auto before = cache.snapshot(1);
	dyn.shapes[1].refinement.emplace().lower_delta[0] = std::log(2.);
	++dyn.versions.refinement;
	if (!check(cache.bind(1, blocks[1]) && compare(cache) && cache.work(0) == stationary &&
	           cache.work(1).prepare == dynamic.prepare + 1 &&
	           cache.read(1)->screen[1].support.radius_x != before->screen[1].support.radius_x &&
	           cache.read(1)->screen[2].support.radius_x == before->screen[2].support.radius_x))
		return false;
	std::swap(dyn.shapes[1], dyn.shapes[2]);
	++dyn.versions.shape_order;
	if (!check(!cache.bind(1, blocks[1]) && !cache.run()))
		return false;
	std::swap(dyn.appearance[1], dyn.appearance[2]);
	++dyn.versions.appearance_order;
	if (!check(cache.bind(1, blocks[1]) && compare(cache) && cache.read(1)->screen[1].id == 1002))
		return false;
	auto peak = cache.statistics().bytes;
	cache.set_budget(peak / 4);
	if (!check(cache.statistics().evictions > 0 && compare(cache) && cache.statistics().bytes <= peak / 4))
		return false;
	cache.set_budget(0);
	if (!check(compare(cache) && cache.statistics().bytes == 0 && setup(cold) && compare(cold)))
		return false;
	cache.set_budget(1 << 20);
	if (!check(compare(cache)))
		return false;
	blocks[1].reset();
	auto expired = cache.run();
	return check(!expired && expired.error().reason == graph::Error::stale && !cache.read(1) &&
	             before->screen[1].id == 1001);
}
