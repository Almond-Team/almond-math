#include <algorithm>

#include "almond/math/graph/execution.hpp"

namespace almond::math::graph
{

	// A slot can be pinned by this run, a published output, or the LRU.
	void Execution::discard(std::size_t i)
	{
		while (true)
		{
			const auto& entry = cache_[i];
			if (entry.bytes || entry.uses || entry.published || entry.pins || !values_[i].address())
				return;
			const auto& step = plan_.steps()[i];
			if (step.node.kind == Kind::input || step.node.kind == Kind::constant)
				return;
			values_[i].reset();
			if (step.owner == internal::none)
				return;
			i = step.owner;
			--cache_[i].pins;
		}
	}
	void Execution::unlink(std::size_t i)
	{
		auto& slot = cache_[i];
		if (slot.older == internal::none)
			oldest_ = slot.newer;
		else
			cache_[slot.older].newer = slot.newer;
		if (slot.newer == internal::none)
			newest_ = slot.older;
		else
			cache_[slot.newer].older = slot.older;
	}
	void Execution::touch(std::size_t i)
	{
		if (newest_ == i)
			return;
		auto& slot = cache_[i];
		if (slot.bytes)
			unlink(i);
		slot.older = newest_;
		slot.newer = internal::none;
		if (newest_ != internal::none)
			cache_[newest_].newer = i;
		else
			oldest_ = i;
		newest_ = i;
	}
	void Execution::drop(std::size_t i)
	{
		auto& slot = cache_[i];
		if (!slot.bytes)
			return;
		unlink(i);
		stats_.bytes -= slot.bytes;
		release_cached(i);
	}
	void Execution::release_cached(std::size_t i)
	{
		auto& slot = cache_[i];
		slot.bytes = 0;
		// Only owning operations enter the LRU, so there is no owner chain to unpin.
		if (!slot.uses && !slot.published && !slot.pins)
			values_[i].reset();
	}
	void Execution::invalidate(std::size_t root)
	{
		if (!stats_.bytes || cache_[root].invalidated)
			return;
		if (plan_.data_->single_input_root)
		{
			clear_cache();
			return;
		}
		// Keep marks until the next run. Several changed inputs can share descendants.
		auto start = invalidated_.size();
		invalidated_.push_back(root);
		cache_[root].invalidated = true;
		for (auto k = start; k < invalidated_.size(); ++k)
		{
			auto i = invalidated_[k];
			drop(i);
			if (!stats_.bytes)
				break;
			for (auto child : plan_.steps()[i].consumers)
			{
				if (cache_[child].invalidated)
					continue;
				invalidated_.push_back(child);
				cache_[child].invalidated = true;
			}
		}
	}
	void Execution::clear_cache()
	{
		// Release in reverse order so a repeated traversal reuses cells in allocation order.
		for (auto i = newest_; i != internal::none; i = cache_[i].older)
			release_cached(i);
		oldest_ = newest_ = internal::none;
		stats_.bytes = 0;
	}
	void Execution::trim(std::size_t bytes)
	{
		while (stats_.bytes > bytes)
		{
			drop(oldest_);
			++stats_.evictions;
		}
	}
	void Execution::set_budget(std::size_t bytes)
	{
		if (bytes && !plan_.data_->single_input_root)
			invalidated_.reserve(cache_.size());
		budget_ = bytes;
		trim(bytes);
	}
	void Execution::save(std::size_t i)
	{
		auto bytes = plan_.steps()[i].node.type->measure(values_[i].address());
		if (!bytes || bytes > budget_)
		{
			++stats_.bypasses;
			return;
		}
		trim(budget_ - bytes);
		touch(i);
		cache_[i].bytes = bytes;
		stats_.bytes += bytes;
		stats_.peak_bytes = std::max(stats_.bytes, stats_.peak_bytes);
	}
} // namespace almond::math::graph
