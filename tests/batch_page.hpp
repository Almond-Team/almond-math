#pragma once

#include <array>
#include <memory>
#include <span>
#if defined(_WIN32)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace almond::math::tests
{
	template <class T>
	class EndGuard
	{
#if defined(_WIN32)
		void* memory_{};
#else
		std::array<T, 258> fallback_{};
#endif
	public:
		EndGuard()
		{
#if defined(_WIN32)
			constexpr std::size_t page = 4096;
			memory_ = VirtualAlloc(nullptr, page * 2, MEM_RESERVE, PAGE_NOACCESS);
			if (!memory_ || !VirtualAlloc(memory_, page, MEM_COMMIT, PAGE_READWRITE))
			{
				if (memory_)
					VirtualFree(memory_, 0, MEM_RELEASE);
				throw std::bad_alloc{};
			}
#endif
		}
		EndGuard(const EndGuard&) = delete;
		auto operator=(const EndGuard&) -> EndGuard& = delete;
		~EndGuard()
		{
#if defined(_WIN32)
			VirtualFree(memory_, 0, MEM_RELEASE);
#endif
		}
		auto tail(std::size_t n) -> std::span<T>
		{
#if defined(_WIN32)
			if (n > 4096 / sizeof(T))
				throw std::bad_array_new_length{};
			auto* end = static_cast<std::byte*>(memory_) + 4096;
			auto* ptr = reinterpret_cast<T*>(end - n * sizeof(T));
			std::uninitialized_default_construct_n(ptr, n);
			return {ptr, n};
#else
			return std::span{fallback_}.last(n);
#endif
		}
	};
} // namespace almond::math::tests
