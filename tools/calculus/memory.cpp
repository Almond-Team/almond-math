// Standalone single-threaded probe. Never link the replacement allocator into the library.
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <new>

#include "../../examples/camera_loss.hpp"

#ifdef ALMOND_MEASURE_AUTODIFF
#include "../../tests/cases/forward_provider.hpp"
#endif

namespace
{
	struct alignas(std::max_align_t) Block
	{
		std::size_t size;
	};
	std::size_t live{}, peak{}, calls{};
	const char* mode = "direct";
	std::size_t budget = 0;
	void sample(const char* label, std::size_t changed = 0, std::size_t forward = 0, std::size_t backward = 0,
	            std::size_t hits = 0, std::size_t bypasses = 0)
	{
		std::printf("%s,%zu,%s,%zu,%zu,%zu,%zu,", mode, budget, label, changed, calls, live, peak);
		if (forward || backward)
			std::printf("%zu,%zu,%zu,%zu\n", forward, backward, hits, bypasses);
		else
			std::puts(",,,");
		calls = 0;
		peak = live;
	}
} // namespace
auto operator new(std::size_t size) -> void*
{
	if (size > std::numeric_limits<std::size_t>::max() - sizeof(Block))
		throw std::bad_alloc{};
	auto block = static_cast<Block*>(std::malloc(sizeof(Block) + size));
	if (!block)
		throw std::bad_alloc{};
	block->size = size;
	++calls;
	live += size;
	peak = std::max(live, peak);
	return block + 1;
}
void operator delete(void* p) noexcept
{
	if (!p)
		return;
	auto block = static_cast<Block*>(p) - 1;
	live -= block->size;
	std::free(block);
}
void operator delete(void* p, std::size_t) noexcept
{
	::operator delete(p);
}
auto operator new[](std::size_t size) -> void*
{
	return ::operator new(size);
}
void operator delete[](void* p) noexcept
{
	::operator delete(p);
}
void operator delete[](void* p, std::size_t) noexcept
{
	::operator delete(p);
}
int main()
{
	namespace loss = almond::math::examples::camera_loss;
	namespace ad = almond::math::calculus;
	std::puts("mode,budget,stage,changes,allocations,live,peak,forward,backward,hits,bypasses");
	auto x = loss::inputs();
	sample("initial");
	auto ref = loss::analytical(x);
	sample("analytical");
	if (!(loss::error(ref, loss::forward<1>(x)) < 1.e-10))
		return 1;
	sample("jet1");
	if (!(loss::error(ref, loss::forward<4>(x)) < 1.e-10))
		return 1;
	sample("jet4");
	using ad::reverse::Optimization;
	std::size_t node_count{};
	for (auto opt : {Optimization::none, Optimization::arithmetic})
	{
		// The preceding plan and its workspace have been destroyed.
		peak = live;
		mode = opt == Optimization::none ? "none" : "arithmetic";
		budget = 0;
		auto plan = [opt, &node_count]()
		{
			ad::reverse::Tape<double> tape;
			auto y = loss::record(tape);
			node_count = tape.size();
			sample("record");
			auto p = tape.freeze({y}, opt);
			sample("finalize");
			return p;
		}();
		sample("release_recording");
		ad::reverse::Workspace<double> workspace;
		bool reuse = false;
		auto measure = [&](const char* stage, const loss::Inputs& point, std::size_t n)
		{
			auto before = plan.statistics();
			auto result = reuse ? loss::reverse(plan, point, workspace) : loss::reverse(plan, point);
			auto after = plan.statistics();
			const auto allocations = calls;
			const auto executed = after.evaluations - before.evaluations;
			const auto hits = after.hits - before.hits;
			sample(stage, n, executed, result.backward, hits, after.bypasses - before.bypasses);
			if (reuse && before.bytes && allocations)
			{
				std::fputs("Warm workspace allocated memory\n", stderr);
				return false;
			}
			return loss::error(loss::analytical(point), result) < 1.e-10 &&
			       executed + hits == plan.optimization_report().forward &&
			       result.backward == plan.optimization_report().backward;
		};
		for (auto pass : {0, 1, 2})
		{
			reuse = pass == 2;
			if (reuse)
			{
				if (opt == Optimization::none)
					continue;
				mode = "workspace";
				plan.clear_cache();
			}
			budget = pass ? plan.cache_bytes() : 0;
			plan.set_budget(budget);
			if (!measure("run", x, 0))
				return 2;
			for (std::size_t n : {0, 3, 26, 256, 257})
			{
				auto changed = x;
				loss::update(changed, n, 0.125);
				if (!measure("update", changed, n) || !measure("restore", x, n))
					return 3;
			}
		}
	}
	{
		mode = "reserved";
		peak = live;
		budget = 0;
		auto plan = [node_count]()
		{
			ad::reverse::Tape<double> tape;
			tape.reserve(node_count);
			auto output = loss::record(tape);
			sample("record");
			if (tape.size() != node_count)
				throw std::logic_error("Reservation changed the recording");
			auto program = tape.freeze({output});
			sample("finalize");
			return program;
		}();
		sample("release_recording");
		auto result = loss::reverse(plan, x);
		if (!(loss::error(ref, result) < 1.e-10))
			return 9;
		sample("run", 0, plan.statistics().evaluations, result.backward);
	}
#ifdef ALMOND_MEASURE_AUTODIFF
	namespace providers = almond::math::tests::providers;
	budget = 0;
	mode = "autodiff";
	// Start a new peak after releasing the last almond program.
	peak = live;
	sample("initial");
	if (!(loss::error(ref, providers::camera_forward<autodiff::dual>(x)) < 1.e-10))
		return 4;
	sample("dual");
	if (!(loss::error(ref, providers::camera_forward<autodiff::real>(x)) < 1.e-10))
		return 5;
	sample("real");
	if (!(loss::error(ref, providers::camera_gradient(x)) < 1.e-10))
		return 6;
	sample("var_cold");
	auto replay = providers::record_camera(x);
	sample("var_record");
	for (std::size_t n : {0, 3, 26, 256, 257})
	{
		auto changed = x;
		loss::update(changed, n, 0.125);
		if (!(loss::error(loss::analytical(changed), replay(changed)) < 1.e-10))
			return 7;
		sample("var_replay", n);
		if (!(loss::error(ref, replay(x)) < 1.e-10))
			return 8;
		sample("var_restore", n);
	}
#endif
}
