#pragma once
#include "almond/math/batch/philox.hpp"

namespace stream_lab
{
	using almond::math::batch::PhiloxChannel;
	using almond::math::sampling::Word;
	void scalar(PhiloxChannel channel, const Word* ids, const Word* mask, Word* dst, std::size_t count,
	            std::size_t stride);
	void dense(PhiloxChannel channel, const Word* ids, Word* dst, std::size_t count);
} // namespace stream_lab
