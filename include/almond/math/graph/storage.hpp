#pragma once

#include <algorithm>
#include <bit>
#include <memory>
#include <new>
#include <utility>

#include "almond/math/graph/cache.hpp"

namespace almond::math::graph::internal
{
	struct TypeOps
	{
		std::size_t size, alignment;
		void (*destroy)(void*) noexcept;
		std::size_t (*measure)(const void*);
	};

	template <class T>
	inline constexpr TypeOps type_ops{sizeof(T), alignof(T),
	                                  [](void* p) noexcept
	                                  {
										  std::destroy_at(static_cast<T*>(p));
									  },
	                                  [](const void* p)
	                                  {
										  return CacheBytes<T>::measure(*static_cast<const T*>(p));
									  }};

	// Each execution has one pool per result type. Only vacant cells store a link.
	class Pool
	{
		struct Free
		{
			Free* next;
		};
		struct Page
		{
			Page* previous;
		};

	public:
		Pool() = default;
		Pool(const Pool&) = delete;
		auto operator=(const Pool&) -> Pool& = delete;
		~Pool();

		void configure(const TypeOps& ops);
		[[nodiscard]] auto acquire() -> void*
		{
			if (!free_)
				grow();
			auto* p = free_;
			free_ = p->next;
			return p;
		}
		void recycle(void* address) noexcept
		{
			free_ = ::new (address) Free{free_};
		}
		void destroy(void* address) noexcept
		{
			ops_->destroy(address);
			recycle(address);
		}

	private:
		void grow();
		const TypeOps* ops_{};
		Free* free_{};
		Page* pages_{};
		std::size_t stride_{}, alignment_{}, next_count_{};
	};

	class Slot
	{
	public:
		Slot() = default;
		Slot(const Slot&) = delete;
		auto operator=(const Slot&) -> Slot& = delete;
		~Slot()
		{
			reset();
		}

		void bind(Pool& pool) noexcept
		{
			pool_ = &pool;
		}
		void swap(Slot& other) noexcept
		{
			std::swap(pool_, other.pool_);
			std::swap(data_, other.data_);
		}
		[[nodiscard]] auto address() const noexcept -> const void*
		{
			return data_;
		}
		template <class T>
		[[nodiscard]] auto get() const noexcept -> const T&
		{
			return *static_cast<const T*>(data_);
		}
		// Non-owning slots are backed by a plan constant or a pinned operand.
		void refer(const void* ptr) noexcept
		{
			data_ = ptr;
		}

		void reset() noexcept
		{
			if (data_ && pool_)
				pool_->destroy(const_cast<void*>(data_));
			data_ = nullptr;
		}

		// Construct before replacing the old value. A throwing constructor never
		// publishes an uninitialized cell or consumes a slot permanently.
		template <class T, class Factory>
		void construct(Factory&& create)
		{
			void* ptr = pool_->acquire();
			try
			{
				::new (ptr) T(std::forward<Factory>(create)());
			}
			catch (...)
			{
				pool_->recycle(ptr);
				throw;
			}
			reset();
			data_ = ptr;
		}

	private:
		Pool* pool_{};
		const void* data_{};
	};
} // namespace almond::math::graph::internal
