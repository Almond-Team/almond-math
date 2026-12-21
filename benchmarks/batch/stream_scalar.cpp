#include "stream_lab.hpp"

namespace stream_lab
{
	void scalar(PhiloxChannel channel, const Word* ids, const Word* mask, Word* dst, std::size_t count,
	            std::size_t stride)
	{
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
		for (std::size_t i = 0; i < count; ++i)
			if (mask[i * stride])
				dst[i * stride] = channel(ids[i * stride]);
	}
} // namespace stream_lab
