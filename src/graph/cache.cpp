#include <algorithm>

#include "almond/math/graph/execution.hpp"

namespace almond::math::graph
{
	void Execution::drop(std::size_t i)
	{
		auto& slot = cache_[i];
		stats_.bytes -= slot.bytes;
		slot.value.reset();
		slot.bytes = 0;
	}
	void Execution::invalidate(std::size_t root)
	{
		if (!stats_.bytes)
			return;
		std::vector<bool> visited(cache_.size());
		std::vector<std::size_t> pending{root};
		while (!pending.empty())
		{
			auto index = pending.back();
			pending.pop_back();
			if (visited[index])
				continue;
			visited[index] = true;
			drop(index);
			for (auto child : plan_.steps()[index].consumers)
				pending.push_back(child);
		}
	}
	void Execution::clear_cache()
	{
		for (std::size_t i = 0; i < cache_.size(); ++i)
			drop(i);
	}
	void Execution::trim(std::size_t bytes)
	{
		while (stats_.bytes > bytes)
		{
			std::size_t oldest = cache_.size();
			for (std::size_t i = 0; i < cache_.size(); ++i)
				if (cache_[i].bytes && (oldest == cache_.size() || cache_[i].stamp < cache_[oldest].stamp))
					oldest = i;
			drop(oldest);
			++stats_.evictions;
		}
	}
	void Execution::set_budget(std::size_t bytes)
	{
		budget_ = bytes;
		trim(bytes);
	}
	void Execution::save(std::size_t index, const std::any& value)
	{
		const auto bytes = plan_.steps()[index].node.measure(value);
		if (!bytes || bytes > budget_)
			return;
		trim(budget_ - bytes);
		auto& slot = cache_[index];
		slot.value = value;
		slot.stamp = ++clock_;
		slot.bytes = bytes;
		stats_.bytes += bytes;
		stats_.peak_bytes = std::max(stats_.bytes, stats_.peak_bytes);
	}
} // namespace almond::math::graph
