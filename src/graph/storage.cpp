#include "almond/math/graph/storage.hpp"

namespace almond::math::graph::internal
{
	Pool::~Pool()
	{
		while (pages_)
		{
			auto* page = pages_;
			pages_ = page->previous;
			::operator delete(page, std::align_val_t{alignment_});
		}
	}

	void Pool::configure(const TypeOps& ops)
	{
		alignment_ = std::max({ops.alignment, alignof(Free), alignof(Page)});
		const auto size = std::max(ops.size, sizeof(Free));
		if (!std::has_single_bit(alignment_) || size > none - (alignment_ - 1))
			throw std::bad_array_new_length{};
		stride_ = (size + alignment_ - 1) & ~(alignment_ - 1);
		// Keep the first block small for graphs with many distinct types.
		next_count_ = std::clamp(std::size_t{128} / stride_, std::size_t{1}, std::size_t{8});
		ops_ = &ops;
	}

	void Pool::grow()
	{
		// One aligned prefix holds the page link. Further pages never move live objects.
		if (next_count_ > (none - alignment_) / stride_)
			throw std::bad_array_new_length{};
		const auto bytes = alignment_ + stride_ * next_count_;
		auto* raw = static_cast<std::byte*>(::operator new(bytes, std::align_val_t{alignment_}));
		pages_ = ::new (raw) Page{pages_};
		for (auto i = next_count_; i > 0; --i)
			recycle(raw + alignment_ + (i - 1) * stride_);
		if (next_count_ * stride_ < 8192)
			next_count_ *= 2;
	}
} // namespace almond::math::graph::internal
