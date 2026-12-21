#include "almond/math/batch/philox.hpp"

namespace almond::math::batch
{
	auto philox_words(PhiloxChannel stream, StridedSpan<const sampling::Word> ids, StridedSpan<sampling::Word> output,
	                  std::optional<StridedSpan<const sampling::Word>> active) noexcept
		-> std::expected<void, BatchError>
	{
		using storage::detail::address_region;
		using storage::detail::intersects;
		if (ids.size() != output.size() || (active && active->size() != ids.size()))
			return std::unexpected(BatchError{BatchErrorKind::size_mismatch});
		const auto dst = address_region(output);
		if (intersects(dst, address_region(ids)) || (active && intersects(dst, address_region(*active))))
			return std::unexpected(BatchError{BatchErrorKind::overlap});
		if (active)
		{
			for (std::size_t i = 0; i < ids.size(); ++i)
				if ((*active)[i])
					output[i] = stream(ids[i]);
		}
		else
		{
			for (std::size_t i = 0; i < ids.size(); ++i)
				output[i] = stream(ids[i]);
		}
		return {};
	}
} // namespace almond::math::batch
