#pragma once
#include <bit>

#include "almond/math/sampling/surface.hpp"

namespace almond::math::gpu
{
	/// Packed surfaceSample input. No C++ spatial types are reinterpreted as shader data.
	inline constexpr std::size_t surface_record_words = 12;
	template <class Frame, class T, class I>
	[[nodiscard]] auto surface_records(const sampling::SurfaceTable<Frame>& table,
	                                   const geometry::MeshView<T, Frame, I>& source, discrete::Revisions revision,
	                                   std::pmr::memory_resource& memory = *std::pmr::get_default_resource())
		-> std::expected<std::pmr::vector<std::uint32_t>, NumericError>
	{
		using U = std::uint32_t;
		const auto ids = table.source_faces();
		if (ids.size() > std::numeric_limits<U>::max() / surface_record_words)
			return std::unexpected(NumericError::out_of_range);
		const auto first = table.sample(source, revision, 0, 0, 0);
		if (!first)
			return std::unexpected(first.error());
		const auto pdf = static_cast<float>(first->weight.value());
		if (!(pdf > 0 && std::isfinite(pdf)))
			return std::unexpected(NumericError::out_of_range);
		std::pmr::vector<U> result{&memory};
		result.reserve(ids.size() * surface_record_words);
		float previous = 0;
		for (std::size_t i = 0; i < ids.size(); ++i)
		{
			const auto id = ids[i];
			if (!std::in_range<U>(id) || !source.face_indices(id))
				return std::unexpected(NumericError::out_of_range);
			// Round upwards so strict upper_bound agrees for every representable FP32 choice.
			const double end = table.thresholds()[i];
			float cutoff = static_cast<float>(end);
			if (cutoff < end)
				cutoff = std::nextafter(cutoff, 1.f);
			if (cutoff <= previous)
				return std::unexpected(NumericError::ill_conditioned);
			previous = cutoff;
			result.push_back(std::bit_cast<U>(cutoff));
			result.push_back(static_cast<U>(id));
			result.push_back(std::bit_cast<U>(pdf));
			std::array<linalg::Vec3<float>, 3> positions;
			const auto points = source.vertices(id);
			for (std::size_t j = 0; j < 3; ++j)
				for (std::size_t k = 0; k < 3; ++k)
				{
					const auto x = points[j].coordinates()[k];
					if (!std::isfinite(x) || std::abs(x) > std::numeric_limits<float>::max())
						return std::unexpected(NumericError::out_of_range);
					positions[j][k] = static_cast<float>(x);
					result.push_back(std::bit_cast<U>(positions[j][k]));
				}
			const auto normal = linalg::cross(positions[1] - positions[0], positions[2] - positions[0]);
			const auto squared = linalg::dot(normal, normal);
			if (!std::isnormal(squared))
				return std::unexpected(NumericError::ill_conditioned);
		}
		return result;
	}
} // namespace almond::math::gpu
