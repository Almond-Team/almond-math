#include "almond/math/batch/philox.hpp"
namespace almond::math::tests
{
	auto stream_ids() -> bool
	{
		using sampling::Word;
		const batch::PhiloxChannel stream{{19, 7}, ~0u, 37, 2};
		std::array<Word, 3uz * 257> data{};
		for (auto n : {0u, 1u, 31u, 32u, 33u, 65u, 257u})
		{
			for (Word i = 0; i < n; ++i)
			{
				data[i * 3uz] = (n - i) * 4567u;
				data[i * 3 + 1] = i % 3;
				data[i * 3 + 2] = ~0u;
			}
			const auto view = std::span{std::as_const(data)};
			const auto ids = *StridedSpan<const Word>::make(view, n, 3);
			const auto mask = *StridedSpan<const Word>::make(view.subspan(1), n, 3);
			const auto out = *StridedSpan<Word>::make(std::span{data}.subspan(2), n, 3);
			const auto alias = *StridedSpan<Word>::make(std::span{data}, n, 3);
			if (!batch::philox_words(stream, ids, out, mask))
				return false;
			for (Word i = 0; i < n; ++i)
				if (out[i] != (mask[i] ? stream(ids[i]) : ~0u))
					return false;
			if (n && (batch::philox_words(stream, ids, alias) ||
			          batch::philox_words(stream, ids, out, *StridedSpan<const Word>::make(view, n - 1))))
				return false;
			if (!batch::philox_words(stream, ids, out))
				return false;
			for (Word i = 0; i < n; ++i)
				if (out[i] != stream(ids[i]))
					return false;
		}
		return true;
	}
} // namespace almond::math::tests
