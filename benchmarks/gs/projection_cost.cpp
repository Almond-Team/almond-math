// Standalone FP32 projection comparison. The reference checks logical rows, not padding or capacity.
#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "almond/math/batch/splat_pass.hpp"
#include "cost.hpp"

namespace
{
	using namespace almond::math;
	namespace bg = batch::gs;
	using Shade = bg::Shading<float>;
	using Pixel = bg::Projected<float>;
	using State = bg::Result<gs::Splat<float>>;
	using Foot = bg::Result<std::optional<gs::Ellipse<float>>>;
	constexpr geometry::ClipConvention clip{geometry::Handedness::left, geometry::DepthRange::zero_to_one,
	                                        geometry::DepthOrder::forward};
	using View = bg::View<float, clip>;
	using linalg::make_vec;
	using Point = geometry::Point<float>;
	constexpr int repeats = 11;

	struct Row
	{
		gs::SourceId id;
		gs::Parameters<float> raw;
	};
	enum class Path
	{
		eager,
		deferred,
		fused
	};

	auto make_view() -> View
	{
		return {
			geometry::perspective_intrinsics<clip, void, float>(
				{100, 100, 64, 64, 128, 128, geometry::ScreenY::down, geometry::PixelCenters::half_integer}, .1f, 40.f)
				.value(),
			{linalg::identity<VectorSpace<3>, float>(), {}},
			{0, 0, 128, 128, geometry::ScreenY::down},
			{},
			.1f,
			.01f};
	}

	auto sample(const Row& row, const View&) -> State
	{
		auto a = gs::activate(row.raw);
		if (!a)
			return std::unexpected(a.error());
		return gs::Splat<float>{row.id, a->geometry_value(), a->alpha};
	}

	void apply_sh(gs::Splat<float>& s, const Shade& sh, const View& view)
	{
		auto dir = geometry::Direction<float>{(s.geometry.center - view.eye).coordinates()};
		s.rgb = gs::evaluate_sh<float, void>(sh.sh, sh.degree, dir).value();
	}

	auto matches(const Pixel& pixel, const gs::Splat<float>& s, gs::Ellipse<float> e) -> bool
	{
		const auto& a = pixel.ellipse;
		const auto& b = pixel.source;
		if (b.id != s.id || b.rgb != s.rgb || b.alpha != s.alpha)
			return false;
		for (std::size_t i = 0; i < 3; i++)
		{
			if (b.geometry.center.coordinates()[i] != s.geometry.center.coordinates()[i])
				return false;
			for (std::size_t j = 0; j < 3; j++)
				if (b.geometry.factor(i, j) != s.geometry.factor(i, j))
					return false;
		}
		return a.x == e.x && a.y == e.y && a.radius_x == e.radius_x && a.radius_y == e.radius_y &&
		       a.radius_squared == e.radius_squared && a.conic.xx == e.conic.xx && a.conic.xy == e.conic.xy &&
		       a.conic.yy == e.conic.yy;
	}

	auto run(std::size_t n, unsigned cuts, Path path, const char* name) -> bool
	{
		const auto view = make_view();
		const bool fused = path == Path::fused;
		gs_bench::Meter memory;
		std::pmr::vector<Row> input(n, &memory);
		std::pmr::vector<Shade> colors(n, &memory);
		std::pmr::vector<Pixel> output(n, &memory);
		std::pmr::vector<bg::Lane> lanes(n, &memory);
		std::pmr::vector<State> states(fused ? 0 : n, &memory);
		std::pmr::vector<Foot> feet(fused ? 0 : n, &memory);
		std::pmr::vector<std::size_t> indices(fused ? n : 0, &memory);
		auto scratch = std::as_writable_bytes(std::span{indices});
		const auto workspace = scratch.size() + states.size() * sizeof(State) + feet.size() * sizeof(Foot);
		const auto setup = memory.calls;
		auto culled = [&](std::size_t i)
		{
			return i % 4 < cuts;
		};
		std::size_t rejected{}, projections{};
		for (std::size_t i = 0; i < n; ++i)
		{
			auto& row = input[i];
			row.id = 100000 + 13 * (n - i);
			auto& p = row.raw;
			p.center =
				Point{make_vec(.05f * float(i % 23) - .5f, .03f * float(i % 31) - .4f, 3.f + .01f * float(i % 83))};
			p.log_scale = make_vec(-3.f, -2.5f, -2.f);
			p.quaternion = {1.f, .04f * float(i % 13), .35f, -.21f};
			p.logit = .01f * float(i % 37);
			if (i == n - 1)
				p.quaternion = {};
			else if (culled(i))
			{
				++rejected;
				if (i % 3 == 0)
					p.logit = -15.f;
				else if (i % 3 == 1)
					p.center = Point{make_vec(.2f, .1f, .025f)};
				else
				{
					p.center = Point{make_vec(21.f, .25f, 3.f)};
					++projections;
				}
			}
			else
				++projections;
			colors[i].degree = 3;
			for (std::size_t j = 0; j < 16; ++j)
				for (std::size_t k = 0; k < 3; ++k)
					colors[i].sh[j][k] = .002f * float(1 + (23 * i + 17 * j + 11 * k) % 47);
		}
		auto operation = [&]() -> std::size_t
		{
			if (fused)
				return bg::project(std::span<const Row>(input), view, sample, std::span{output}, lanes, scratch, colors)
				    .value();
			for (std::size_t i = 0; i < n; ++i)
				states[i] = sample(input[i], view);
			if (path == Path::eager)
				for (std::size_t i = 0; i < n; ++i)
					if (states[i])
						apply_sh(*states[i], colors[i], view);
			for (std::size_t i = 0; i < n; ++i)
				if (states[i])
					feet[i] = bg::footprint(*states[i], view);
			std::size_t count{};
			for (std::size_t i = 0; i < n; ++i)
			{
				auto& lane = lanes[i];
				lane = {input[i].id, bg::Status::failed};
				if (!states[i] || !feet[i])
				{
					lane.error = !states[i] ? states[i].error() : feet[i].error();
					continue;
				}
				if (!*feet[i])
				{
					lane.status = bg::Status::culled;
					continue;
				}
				lane.status = bg::Status::visible;
				output[count++] = {i, *states[i], **feet[i]};
			}
			if (path == Path::deferred)
				for (std::size_t k = 0; k < count; ++k)
					apply_sh(output[k].source, colors[output[k].row], view);
			return count;
		};
		const auto visible = n - 1 - rejected;
		auto verify = [&]() -> double
		{
			std::size_t k{};
			double checksum{};
			for (std::size_t i = 0; i < n; ++i)
			{
				auto state = sample(input[i], view);
				const auto& lane = lanes[i];
				if (lane.id != input[i].id)
					throw std::runtime_error("ID mismatch");
				if (!state)
				{
					if (i != n - 1 || lane.status != bg::Status::failed || lane.error != state.error())
						throw std::runtime_error("invalid lane");
					continue;
				}
				if (lane.error)
					throw std::runtime_error("unexpected lane error");
				if (culled(i))
				{
					if (lane.status != bg::Status::culled)
						throw std::runtime_error("unexpected visible row");
					continue;
				}
				auto e = gs::ewa(view.projection, view.transform, state->geometry, view.viewport).value();
				auto ellipse =
					gs::support_ellipse(e.covariance.value(), e.x, e.y, state->alpha, view.threshold).value();
				apply_sh(*state, colors[i], view);
				if (lane.status != bg::Status::visible || k >= visible || output[k].row != i ||
				    !matches(output[k], *state, ellipse))
					throw std::runtime_error("compact data mismatch");
				const auto& p = output[k++];
				checksum +=
					double(1 + i % 19) * (p.ellipse.x + p.ellipse.y + p.ellipse.radius_squared +
					                      double(p.source.rgb[0]) + 2. * p.source.rgb[1] + 3. * p.source.rgb[2]);
			}
			if (k != visible)
				throw std::runtime_error("row count mismatch");
			return checksum;
		};
		std::size_t count{};
		const auto first = gs_bench::elapsed_ns(
			[&]
			{
				count = operation();
			});
		if (count != visible)
			return false;
		const auto before = verify();
		// Reject eager SH evaluation by making every invisible row invalid, outside timed operations.
		if (path != Path::eager)
		{
			for (std::size_t i = 0; i < n; ++i)
				if (culled(i) || i == n - 1)
					colors[i].degree = 99;
			if (operation() != visible || verify() != before)
				return false;
			for (auto& c : colors)
				c.degree = 3;
		}
		const unsigned calls = n < 100 ? 128 : 2;
		std::array<long long, repeats> times{};
		for (int rep = -2; rep < repeats; rep++)
		{
			const auto elapsed = gs_bench::elapsed_ns(
				[&]
				{
					for (unsigned call = 0; call < calls; ++call)
						if (operation() != visible)
							throw std::runtime_error("timed visibility mismatch");
				});
			if (rep >= 0)
				times[rep] = elapsed;
		}
		if (verify() != before || memory.calls != setup)
			return false;
		const auto sh_rows = path == Path::eager ? n - 1 : visible;
		const auto read = n * sizeof(Row) + sh_rows * sizeof(Shade);
		const auto written = n * sizeof(bg::Lane) + visible * sizeof(Pixel);
		for (int rep = 0; rep < repeats; ++rep)
			std::printf("%zu,%u,%s,%d,%u,%lld,%lld,%zu,%zu,1,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%.17g\n", n, cuts, name,
			            rep, calls, times[rep], static_cast<long long>(first), visible, rejected, projections, sh_rows,
			            read, written, setup, memory.calls - setup, memory.peak, workspace, before);
		std::fflush(stdout);
		return true;
	}
} // namespace
int main()
{
	std::puts("rows,cut_quarters,path,repeat,calls,total_ns,first_ns,visible,culled,failed,ewa_rows,sh_rows,input_"
	          "bytes,output_bytes,setup_pmr_calls,hot_pmr_calls,pmr_peak_bytes,workspace_bytes,checksum");
	for (std::size_t n : {33u, 4096u})
		for (unsigned cuts : {0u, 2u, 3u})
			if (!run(n, cuts, Path::eager, "separate_eager") || !run(n, cuts, Path::deferred, "separate_deferred") ||
			    !run(n, cuts, Path::fused, "fused_deferred"))
				return 2;
	return 0;
}
