#pragma once

#include <any>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <vector>

namespace almond::math::graph
{
	struct Version
	{
		std::uint64_t owner, revision;
		auto operator==(const Version&) const -> bool = default;
	};
	struct Statistics
	{
		std::size_t hits{}, evaluations{}, evictions{}, bytes{}, peak_bytes{}, bypasses{};
	};
	/// Unknown heap-owning payloads bypass the cache unless explicitly measured.
	template <typename T>
	struct CacheBytes
	{
		static auto measure(const T&) noexcept -> std::size_t
		{
			if constexpr (std::is_trivially_copyable_v<T>)
				return sizeof(T);
			else
				return 0;
		}
	};
	template <typename T>
	requires std::is_trivially_copyable_v<T>
	struct CacheBytes<std::vector<T>>
	{
		static auto measure(const std::vector<T>& value) noexcept -> std::size_t
		{
			return sizeof(value) + value.capacity() * sizeof(T);
		}
	};
	namespace internal
	{
		struct Binding
		{
			std::optional<Version> version;
			bool borrowed{};
		};
		inline constexpr std::size_t none = std::numeric_limits<std::size_t>::max();
		struct Entry
		{
			std::size_t bytes{}, evaluations{}, uses{};
			std::size_t older = none, newer = none;
			bool published{}, invalidated{};
		};
	} // namespace internal
} // namespace almond::math::graph
