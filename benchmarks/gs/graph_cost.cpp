// Standalone benchmark. The allocation probe must not replace new in the clients.
#include <cstdio>
#include <cstdlib>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

#include "almond/math/gs/graph.hpp"
#include "cost.hpp"

namespace
{
	struct Requests
	{
		std::size_t count{}, bytes{};
	};
	thread_local Requests* probe{};
	auto allocated(void* p, std::size_t n) -> void*
	{
		if (!p)
			throw std::bad_alloc{};
		if (probe)
		{
			++probe->count;
			probe->bytes += n;
		}
		return p;
	}
} // namespace
void* operator new(std::size_t n)
{
	return allocated(std::malloc(n ? n : 1), n);
}
void* operator new[](std::size_t n)
{
	return ::operator new(n);
}
void* operator new(std::size_t n, std::align_val_t align)
{
	const auto a = static_cast<std::size_t>(align);
#ifdef _WIN32
	return allocated(_aligned_malloc(n ? n : 1, a), n);
#else
	if (n > std::numeric_limits<std::size_t>::max() - (a - 1))
		throw std::bad_alloc{};
	return allocated(std::aligned_alloc(a, n ? ((n + a - 1) / a) * a : a), n);
#endif
}
void* operator new[](std::size_t n, std::align_val_t a)
{
	return ::operator new(n, a);
}
void operator delete(void* p) noexcept
{
	std::free(p);
}
void operator delete[](void* p) noexcept
{
	std::free(p);
}
void operator delete(void* p, std::size_t) noexcept
{
	std::free(p);
}
void operator delete[](void* p, std::size_t) noexcept
{
	std::free(p);
}
void operator delete(void* p, std::align_val_t) noexcept
{
#ifdef _WIN32
	_aligned_free(p);
#else
	std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept
{
	::operator delete(p, a);
}
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept
{
	::operator delete(p, a);
}
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept
{
	::operator delete(p, a);
}

namespace
{
	using namespace almond::math;
	constexpr geometry::ClipConvention clip{geometry::Handedness::left, geometry::DepthRange::zero_to_one,
	                                        geometry::DepthOrder::forward};
	using Graph = gs::SplatGraph<float, clip>;
	using Model = gs::Gaussian7D<float>;
	using Context = Graph::Context;
	using Block = Graph::Block;
	struct Measurement
	{
		Requests memory;
		long long elapsed;
	};
	auto measure(auto operation) -> Measurement
	{
		Requests memory{};
		probe = &memory;
		const auto elapsed = gs_bench::elapsed_ns(operation);
		probe = nullptr;
		return {memory, elapsed};
	}
	auto measure_work(const Context& context, auto operation, graph::Statistics& delta)
	{
		const auto before = context.statistics();
		const auto sample = measure(operation);
		delta = context.statistics();
		delta.evaluations -= before.evaluations;
		delta.hits -= before.hits;
		delta.evictions -= before.evictions;
		return sample;
	}
	auto run(std::size_t count, std::size_t rows) -> bool
	{
		Graph::Lens lens{};
		for (std::size_t i = 0; i < 3; ++i)
			lens.world_to_camera(i, i) = 1;
		lens.projection = *geometry::perspective_fov<clip>(1.f, 1.f, .1f, 100.f);
		lens.viewport = {0, 0, 512, 512, geometry::ScreenY::down};
		constexpr float seconds = .125f;
		std::vector<std::shared_ptr<Block>> blocks;
		std::vector<Graph::Mode> modes(count, Graph::Mode::conditional);
		for (std::size_t i = 0; i < count; ++i)
		{
			auto b = std::make_shared<Block>();
			if (i % 2 == 1)
				modes[i] = Graph::Mode::stationary;
			for (std::size_t j = 0; j < rows; ++j)
			{
				Graph::Shape shape;
				shape.id = i * rows + j;
				shape.joint.mean_x = linalg::make_vec(float(j % 47) * .03f, float(j % 11) * .03f, 5.f);
				shape.geometry.center = geometry::Point<float>{shape.joint.mean_x};
				shape.joint.xx = linalg::identity<Model::X, float>();
				shape.joint.xu(0, 0) = .7f;
				shape.joint.xu(0, 1) = .3f;
				shape.joint.uu = linalg::identity<Model::U, float>();
				shape.joint.uu(0, 1) = shape.joint.uu(1, 0) = .25f;
				b->shapes.push_back(shape);
				Graph::Appearance color;
				color.id = shape.id;
				color.coefficients[0] = {1, .3f, .6f};
				color.coefficients[2] = {.2f, .7f, -.2f};
				b->appearance.push_back(color);
			}
			blocks.push_back(std::move(b));
		}
		constexpr Graph::Style style{3};
		auto bind = [&](Context& ctx)
		{
			if (!ctx.set_time(seconds) || !ctx.set_eye({}) || !ctx.set_lens(lens) || !ctx.set_profile({}))
				return false;
			for (std::size_t i = 0; i < count; ++i)
				if (!ctx.bind(i, blocks[i]) || !ctx.set_style(i, style))
					return false;
			return true;
		};
		std::vector<Graph::Output> reference(count);
		auto direct = [&]
		{
			for (std::size_t i = 0; i < count; ++i)
			{
				auto result = Graph::direct(*blocks[i], modes[i], seconds, {}, lens, style);
				if (!result)
					std::abort();
				reference[i] = std::move(*result);
			}
		};
		auto verify = [&](const Context& ctx)
		{
			for (std::size_t i = 0; i < count; ++i)
			{
				const auto r = ctx.read(i);
				if (!r || r->screen.size() != rows || r->colors.size() != rows)
					return false;
				for (std::size_t j = 0; j < rows; ++j)
				{
					const auto& a = r->screen[j];
					const auto& b = reference[i].screen[j];
					if (a.id != b.id || a.x != b.x || a.y != b.y || a.alpha != b.alpha ||
					    a.covariance.xx != b.covariance.xx || a.covariance.xy != b.covariance.xy ||
					    a.covariance.yy != b.covariance.yy || a.support.radius_x != b.support.radius_x ||
					    a.support.radius_y != b.support.radius_y || r->colors[j].rgb != reference[i].colors[j].rgb ||
					    r->colors[j].id != reference[i].colors[j].id)
						return false;
				}
			}
			return true;
		};
		for (int repeat = -3; repeat < 31; ++repeat)
		{
			auto report = [&](const char* phase, Measurement m, graph::Statistics s = {})
			{
				if (repeat >= 0)
					std::printf("%zu,%zu,%d,%s,%lld,%zu,%zu,%zu,%zu,%zu,%zu,%zu\n", count, rows, repeat, phase,
					            m.elapsed, m.memory.count, m.memory.bytes, s.evaluations, s.hits, s.bytes, s.peak_bytes,
					            s.evictions);
			};
			report("direct", measure(direct));
			Graph::Plan plan;
			report("record", measure(
								 [&]
								 {
									 plan = Graph::record(modes).value();
								 }));
			std::optional<Context> context;
			report("context", measure(
								  [&]
								  {
									  context.emplace(plan, 64 * 1024 * 1024);
								  }));
			auto& ctx = *context;
			report("bind", measure(
							   [&]
							   {
								   if (!bind(ctx))
									   std::abort();
							   }));
			auto phase = [&](const char* name, Context& c, auto operation)
			{
				graph::Statistics delta{};
				auto result = measure_work(c, operation, delta);
				report(name, result, delta);
			};
			auto execute = [&](const char* name, Context& c)
			{
				phase(name, c,
				      [&]
				      {
						  if (!c.run())
							  std::abort();
					  });
				if (!verify(c))
					std::abort();
			};
			execute("fill", ctx);
			phase("hit_128", ctx,
			      [&]
			      {
					  for (int i = 0; i < 128; ++i)
						  if (!ctx.run())
							  std::abort();
				  });
			if (ctx.statistics().hits != count * 2 * 128 || !verify(ctx))
				return false;
			auto& edited = *blocks.front();
			edited.shapes[0].joint.mean_x[0] += .001f;
			++edited.versions.shapes;
			phase("edit_invalidate", ctx,
			      [&]
			      {
					  if (!ctx.bind(0, blocks.front()))
						  std::abort();
				  });
			direct();
			execute("edit_run", ctx);
			phase("clear_full", ctx,
			      [&]
			      {
					  ctx.clear_cache();
				  });
			if (ctx.statistics().bytes != 0)
				return false;
			execute("refill", ctx);
			ctx.set_budget(0);
			execute("off", ctx);
		}
		return true;
	}
} // namespace
int main()
{
	std::puts(
		"blocks,rows_per_block,repeat,phase,ns,new_calls,new_bytes,node_calls,hits,cache_bytes,cache_peak,evictions");
	return run(1, 1) && run(4, 16) && run(8, 256) ? 0 : 1;
}
