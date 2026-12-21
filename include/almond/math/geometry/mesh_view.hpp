#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <type_traits>
#include <utility>

#include "almond/math/geometry/point_set_view.hpp"

namespace almond::math::geometry
{
	/// Borrows positions and triples of indices. Indices must stay in range for the view's lifetime.
	template <detail::SupportedCoefficient T, typename Frame = void, std::unsigned_integral Index = std::uint32_t>
	class MeshView
	{
	public:
		static constexpr std::size_t vertices_per_face = 3;

		template <typename I, std::size_t Extent>
		requires std::same_as<std::remove_const_t<I>, Index>
		[[nodiscard]] static constexpr auto make(PointSetView<const T, Frame> positions,
		                                         std::span<I, Extent> indices) noexcept
			-> std::expected<MeshView, ViewError>
		{
			if ((indices.size() % vertices_per_face) != 0 ||
			    !std::ranges::all_of(indices,
			                         [positions](Index index)
			                         {
										 return std::cmp_less(index, positions.size());
									 }))
			{
				return std::unexpected(ViewError::invalid_index);
			}
			return MeshView{positions, indices};
		}

		[[nodiscard]] constexpr auto vertex_count() const noexcept -> std::size_t
		{
			return positions_.size();
		}
		[[nodiscard]] constexpr auto position(std::size_t id) const noexcept
			-> std::expected<Point<T, Frame>, ViewError>
		{
			if (id >= vertex_count())
				return std::unexpected(ViewError::invalid_index);
			return positions_.read(id);
		}
		[[nodiscard]] constexpr auto face_indices(std::size_t id) const noexcept
			-> std::expected<std::array<std::size_t, 3>, ViewError>
		{
			if (id >= face_count())
				return std::unexpected(ViewError::invalid_index);
			std::array<std::size_t, 3> result{};
			for (std::size_t i = 0; i < 3; ++i)
			{
				auto v = indices_[id * 3 + i];
				if (!std::cmp_less(v, vertex_count()))
					return std::unexpected(ViewError::invalid_index);
				result[i] = static_cast<std::size_t>(v);
			}
			return result;
		}
		[[nodiscard]] constexpr auto face_count() const noexcept -> std::size_t
		{
			return indices_.size() / vertices_per_face;
		}

		[[nodiscard]] constexpr auto vertices(std::size_t face) const noexcept -> std::array<Point<T, Frame>, 3>
		{
			assert(face < face_count());
			const auto indices = indices_.subspan(face * vertices_per_face, vertices_per_face);
			// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			return {positions_.read(indices.front()), positions_.read(indices[1]), positions_.read(indices.back())};
		}

	private:
		constexpr MeshView(PointSetView<const T, Frame> positions, std::span<const Index> indices) noexcept
			: positions_{positions}, indices_{indices}
		{}

		PointSetView<const T, Frame> positions_;
		std::span<const Index> indices_;
	};
} // namespace almond::math::geometry
