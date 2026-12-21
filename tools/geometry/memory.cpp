// Isolate allocation instrumentation from the library and timed benchmarks.
#include <cstdio>
#include <cstdlib>
#include <new>

#include "../../benchmarks/discrete_cases.hpp"
#include "../../benchmarks/metric_cases.hpp"
#include "../../benchmarks/surface_spin_cases.hpp"
namespace
{
	struct alignas(std::max_align_t) Block
	{
		std::size_t epoch, bytes;
		void* base;
	};
	std::size_t epoch, calls, live, peak;
	bool tracing;
	void* allocate(std::size_t n, std::size_t alignment)
	{
		auto max = std::numeric_limits<std::size_t>::max();
		if (alignment > max - sizeof(Block) || n > max - alignment - sizeof(Block))
			throw std::bad_alloc{};
		auto* ptr = std::malloc(n + alignment + sizeof(Block));
		if (!ptr)
			throw std::bad_alloc{};
		auto address = (reinterpret_cast<std::uintptr_t>(ptr) + sizeof(Block) + alignment - 1) & ~(alignment - 1);
		auto* header = reinterpret_cast<Block*>(address - sizeof(Block));
		*header = {tracing ? epoch : 0, n, ptr};
		if (tracing)
		{
			++calls;
			live += n;
			peak = std::max(live, peak);
		}
		return reinterpret_cast<void*>(address);
	}
	void release(void* ptr) noexcept
	{
		if (!ptr)
			return;
		auto* header = reinterpret_cast<Block*>(reinterpret_cast<std::uintptr_t>(ptr) - sizeof(Block));
		if (tracing && header->epoch == epoch)
			live -= header->bytes;
		std::free(header->base);
	}
	template <class F>
	void measure(const char* label, F f)
	{
		++epoch;
		calls = live = peak = 0;
		tracing = true;
		f();
		tracing = false;
		std::printf("%s calls=%zu peak=%zu retained=%zu\n", label, calls, peak, live);
	}
} // namespace
void* operator new(std::size_t n)
{
	return allocate(n, alignof(std::max_align_t));
}
void* operator new[](std::size_t n)
{
	return ::operator new(n);
}
void* operator new(std::size_t n, std::align_val_t a)
{
	return allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a)
{
	return ::operator new(n, a);
}
void operator delete(void* p) noexcept
{
	release(p);
}
void operator delete[](void* p) noexcept
{
	release(p);
}
void operator delete(void* p, std::size_t) noexcept
{
	release(p);
}
void operator delete[](void* p, std::size_t) noexcept
{
	release(p);
}
void operator delete(void* p, std::align_val_t) noexcept
{
	release(p);
}
void operator delete[](void* p, std::align_val_t) noexcept
{
	release(p);
}
void operator delete(void* p, std::size_t, std::align_val_t) noexcept
{
	release(p);
}
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept
{
	release(p);
}
int main()
{
	using namespace almond::math::benchmarks;
	EditCase edit;
	if (!edit.valid())
		return 1;
	measure("pencil",
	        [&]
	        {
				(void)edit.assemble();
			});
	measure("minimum",
	        [&]
	        {
				(void)minimize(edit.pencil).value();
			});
	measure("signed",
	        [&]
	        {
				(void)signed_spectrum(edit.pencil).value();
			});
	measure("integrate",
	        [&]
	        {
				(void)edit.integrate();
			});
	measure("project",
	        [&]
	        {
				(void)edit.plan.project(edit.c, edit.edges.edges).value();
			});
	for (bool feedback : {false, true})
	{
		MetricCase shape(feedback);
		auto check = shape.run();
		if (!shape.valid(check))
			return 1;
		auto& a = check.optimization;
		auto& stats = check.quality.components[0];
		std::printf("valid=%d steps=%zu projections=%zu nnz=%zu max=%g rms=%g grad=%g\n", int(shape.valid(check)),
		            a.factorizations, a.projections, shape.energy().frozen.nnz(), stats.maximum, stats.rms,
		            a.stages.back().history.back().stationarity);
		if (!feedback)
		{
			measure("metric-prepare",
			        [&]
			        {
						(void)shape.prepare();
					});
			measure("metric-energy",
			        [&]
			        {
						(void)shape.energy();
					});
		}
		measure(feedback ? "feedback" : "metric-solve",
		        [&]
		        {
					(void)shape.run();
				});
	}
	HeatCase heat;
	if (!heat.valid())
		return 1;
	measure("heat-first",
	        [&]
	        {
				(void)heat.cold(false, 0);
			});
	measure("heat-changed",
	        [&]
	        {
				(void)heat.cold(true, 0);
			});
	measure("heat-query",
	        [&]
	        {
				if (!heat.query(84).available[84])
					std::abort();
			});
	measure("spectrum",
	        [&]
	        {
				if (heat.spectrum().modes.size() != 4)
					std::abort();
			});
	DecCase dec;
	if (!dec.valid())
		return 1;
	measure("dec-topology",
	        [&]
	        {
				if (!dec.snapshot().count(1))
					std::abort();
			});
	measure("dec-assemble",
	        [&]
	        {
				if (!dec.assemble().nnz())
					std::abort();
			});
	measure("dec-apply",
	        [&]
	        {
				if (!dec.stiffness.apply(dec.x))
					std::abort();
			});
	SparseCase c;
	if (!c.valid())
		return 1;
	sp::Plan p;
	measure("assembly",
	        [&]
	        {
				auto a = c.assemble();
				if (a != c.matrix)
					std::abort();
			});
	measure("analysis",
	        [&]
	        {
				p.analyze(c.matrix).value();
			});
	measure("factor",
	        [&]
	        {
				p.factor(c.updated).value();
			});
	measure("apply",
	        [&]
	        {
				if (!c.matrix.apply(c.rhs))
					std::abort();
			});
	measure("solve",
	        [&]
	        {
				if (!c.plan.solve(c.rhs, c.work)->converged)
					std::abort();
			});
	std::printf("nnz=%zu entries=%zu applications=%zu residual=%.4g\n", c.matrix.nnz(), p.counters().factor_entries,
	            c.work.counters.applications, c.plan.solve(c.rhs)->relative);
}
