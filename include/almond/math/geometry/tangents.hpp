#pragma once

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory_resource>
#include <span>
#include <type_traits>
#include <vector>

#include "almond/math/geometry/attribute_view.hpp"
#include "almond/math/geometry/mesh_view.hpp"

namespace almond::math::geometry
{
	enum class TangentError
	{
		invalid_count,
		invalid_index,
		invalid_attribute,
		non_finite,
		zero_normal,
		degenerate_position,
		degenerate_uv,
		invalid_frame,
		generation_failed,
		insufficient_output
	};

	namespace tangents
	{
		struct Corner
		{
			std::size_t vertex;
			std::array<float, 3> position, normal;
			std::array<float, 2> uv;
		};

		// MikkTSpace packs a face and its local vertex into a non-negative signed int.
		[[nodiscard]] constexpr auto corner_count(std::size_t faces) noexcept
			-> std::expected<std::size_t, TangentError>
		{
			if (faces == 0 || faces > static_cast<std::size_t>(std::numeric_limits<int>::max()) / 4)
				return std::unexpected(TangentError::invalid_count);
			return 3 * faces;
		}

		template <fields::Site S>
		concept MeshSite = S == fields::Site::vertex || S == fields::Site::corner;
	} // namespace tangents

	/// A snapshot freezes the vertex indices and the two independent attribute bindings.
	template <class Frame = void>
	class TangentInput
	{
	public:
		template <std::unsigned_integral I, fields::Site N, fields::Site U>
		requires(tangents::MeshSite<N> && tangents::MeshSite<U>)
		[[nodiscard]] static auto make(MeshView<float, Frame, I> mesh,
		                               AttributeView<N, const Normal<float, Frame>> normals,
		                               AttributeView<U, const linalg::Vec2<float>> uv, std::uint64_t version,
		                               std::pmr::memory_resource& memory = *std::pmr::get_default_resource())
			-> std::expected<TangentInput, TangentError>
		{
			const auto count = tangents::corner_count(mesh.face_count());
			if (!count)
				return std::unexpected(count.error());
			TangentInput result{memory};
			result.corners_.reserve(*count);
			const auto attribute = [&](const auto& channel, auto site, std::size_t vertex)
			{
				constexpr bool by_vertex = decltype(site)::value == fields::Site::vertex;
				return channel.read({by_vertex ? vertex : result.corners_.size()},
				                    {by_vertex ? mesh.vertex_count() : *count, version});
			};
			for (std::size_t face = 0; face < mesh.face_count(); ++face)
			{
				const auto ids = mesh.face_indices(face);
				if (!ids)
					return std::unexpected(TangentError::invalid_index);
				for (const auto vertex : *ids)
				{
					const auto p = mesh.position(vertex);
					if (!p)
						return std::unexpected(TangentError::invalid_index);
					const auto n = attribute(normals, std::integral_constant<fields::Site, N>{}, vertex);
					const auto t = attribute(uv, std::integral_constant<fields::Site, U>{}, vertex);
					if (!n || !t)
						return std::unexpected(TangentError::invalid_attribute);
					const auto& a = p->coordinates();
					const auto& b = n->coordinates();
					for (std::size_t k = 0; k < 3; ++k)
						if (!std::isfinite(a[k]) || !std::isfinite(b[k]))
							return std::unexpected(TangentError::non_finite);
					if (!std::isfinite((*t)[0]) || !std::isfinite((*t)[1]))
						return std::unexpected(TangentError::non_finite);
					const double length = std::hypot(double(b[0]), double(b[1]), double(b[2]));
					if (length == 0)
						return std::unexpected(TangentError::zero_normal);
					const auto unit = [length](float value)
					{
						return static_cast<float>(value / length);
					};
					result.corners_.push_back(
						{vertex, {a[0], a[1], a[2]}, {unit(b[0]), unit(b[1]), unit(b[2])}, {(*t)[0], (*t)[1]}});
				}
			}
			return result;
		}

		[[nodiscard]] auto corners() const& noexcept -> std::span<const tangents::Corner>
		{
			return corners_;
		}
		auto corners() const&& -> std::span<const tangents::Corner> = delete;

	private:
		explicit TangentInput(std::pmr::memory_resource& memory) : corners_(&memory) {}
		std::pmr::vector<tangents::Corner> corners_;
	};

	enum class DegenerateTangent
	{
		reject,
		report
	};
	enum class TangentSource
	{
		undefined,
		generated,
		inherited
	};

	template <class Frame = void>
	struct CompactTangent
	{
		Direction<float, Frame> tangent{};
		float sign{};
	};

	template <class Frame = void>
	struct FullTangent
	{
		CompactTangent<Frame> compact;
		Direction<float, Frame> bitangent{};
		float scale_s{}, scale_t{};
		TangentSource source{};
		bool collapsed_position{}, collapsed_uv{};
	};

	namespace tangents
	{
		struct Result
		{
			std::array<float, 3> tangent{}, bitangent{};
			float sign{}, scale_s{}, scale_t{};
			TangentSource source{};
			bool collapsed_position{}, collapsed_uv{};
			bool operator==(const Result&) const = default;
		};
		[[nodiscard]] auto generate(std::span<const Corner> input, DegenerateTangent policy,
		                            std::pmr::memory_resource& memory)
			-> std::expected<std::pmr::vector<Result>, TangentError>;
	} // namespace tangents

	template <class Frame, class Output, std::size_t Extent>
	requires(std::same_as<Output, CompactTangent<Frame>> || std::same_as<Output, FullTangent<Frame>>)
	[[nodiscard]] auto generate_tangents(const TangentInput<Frame>& input, std::span<Output, Extent> output,
	                                     DegenerateTangent policy = DegenerateTangent::reject,
	                                     std::pmr::memory_resource& memory = *std::pmr::get_default_resource())
		-> std::expected<void, TangentError>
	{
		if (output.size() < input.corners().size())
			return std::unexpected(TangentError::insufficient_output);
		auto staged = tangents::generate(input.corners(), policy, memory);
		if (!staged)
			return std::unexpected(staged.error());
		const auto axis = [](const std::array<float, 3>& v)
		{
			return Direction<float, Frame>{linalg::make_vec<float, Frame>(v[0], v[1], v[2])};
		};
		if constexpr (std::same_as<Output, CompactTangent<Frame>>)
			for (const auto& item : *staged)
				if (item.source == TangentSource::undefined)
					return std::unexpected(TangentError::invalid_frame);
		std::size_t i = 0;
		for (const auto& item : *staged)
		{
			const CompactTangent<Frame> compact{axis(item.tangent), item.sign};
			if constexpr (std::same_as<Output, CompactTangent<Frame>>)
				output[i++] = compact;
			else
				output[i++] = {compact,     axis(item.bitangent),    item.scale_s,     item.scale_t,
				               item.source, item.collapsed_position, item.collapsed_uv};
		}
		return {};
	}
} // namespace almond::math::geometry
