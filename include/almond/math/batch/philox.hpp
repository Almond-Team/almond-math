#pragma once

#include "almond/math/batch/detail/kernel.hpp"
#include "almond/math/sampling/philox.hpp"
#include "almond/math/storage/strided_span.hpp"

namespace almond::math::batch
{
	struct PhiloxChannel
	{
		sampling::Stream key;
		sampling::Word step{}, dimension{}, retry{};
		[[nodiscard]] constexpr auto operator()(sampling::Word id) const noexcept -> sampling::Word
		{
			return sampling::philox_word(key, {id, step, dimension, retry});
		}
	};

	/// IDs, output and optional flags use strides in words. Inactive outputs are never written.
	[[nodiscard]] auto philox_words(PhiloxChannel stream, StridedSpan<const sampling::Word> ids,
	                                StridedSpan<sampling::Word> output,
	                                std::optional<StridedSpan<const sampling::Word>> active = {}) noexcept
		-> std::expected<void, BatchError>;
} // namespace almond::math::batch
