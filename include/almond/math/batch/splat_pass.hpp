#pragma once
#include <cstring>

#include "almond/math/batch/gaussian_splatting.hpp"
#include "almond/math/fields/gaussian_field.hpp"
#include "almond/math/gs/appearance.hpp"
#include "almond/math/gs/conditional.hpp"
#include "almond/math/gs/projection.hpp"
#include "almond/math/gs/surfel.hpp"

namespace almond::math::batch::gs
{
	namespace splat = almond::math::gs;
	enum class Status
	{
		visible,
		culled,
		failed
	};
	struct Lane
	{
		splat::SourceId id;
		Status status;
		std::optional<NumericError> error{};
	};
	template <class T>
	using Result = std::expected<T, NumericError>;

	/// Materialize checked scalar operations on borrowed rows, preserving per-row failures.
	template <class In, class Out, class Op>
	auto map_rows(StridedSpan<const In> source, std::span<Result<Out>> output, Op&& op,
	              std::optional<std::span<const size_t>> indices = {}) -> std::expected<void, Error>
	{
		auto n = indices ? indices->size() : source.size();
		if (n != output.size())
			return std::unexpected(Error::size_mismatch);
		auto dst = buffers::region(output);
		if (intersects(dst, storage::detail::address_region(source)) ||
		    (indices && intersects(dst, buffers::region(*indices))))
			return std::unexpected(Error::overlap);
		if (indices)
			for (auto i : *indices)
				if (i >= source.size())
					return std::unexpected(Error::size_mismatch);
		for (size_t i = 0; i < n; ++i)
		{
			size_t row = indices ? (*indices)[i] : i;
			output[i] = op(source[row], row);
		}
		return {};
	}

	/// Axis-major or blocked records. The last block can have inactive lanes.
	template <size_t Width, class T = float>
	struct ParameterBlock
	{
		static_assert(Width > 0);
		std::array<std::array<T, Width>, 11> columns{}; // xyz, log scale, wxyz, logit
	};
	template <class T>
	using Channels = std::array<StridedSpan<const T>, 11>;
	template <class T>
	auto decode(const std::array<T, 11>& x)
	{
		return splat::Parameters<T>{geometry::Point<T>{linalg::make_vec(x[0], x[1], x[2])},
		                            linalg::make_vec(x[3], x[4], x[5]),
		                            {x[6], x[7], x[8], x[9]},
		                            x[10]};
	}
	template <class T>
	auto activate(const Channels<T>& channels, std::span<Result<splat::Physical<T>>> output)
		-> std::expected<void, Error>
	{
		for (auto col : channels)
		{
			if (col.size() != output.size())
				return std::unexpected(Error::size_mismatch);
			if (intersects(buffers::region(output), storage::detail::address_region(col)))
				return std::unexpected(Error::overlap);
		}
		for (size_t i = 0; i < output.size(); i++)
		{
			std::array<T, 11> x;
			for (size_t j = 0; j < x.size(); j++)
				x[j] = channels[j][i];
			output[i] = splat::activate(decode(x));
		}
		return {};
	}
	template <size_t N, class T>
	auto activate(std::span<const ParameterBlock<N, T>> blocks, std::span<Result<splat::Physical<T>>> output)
		-> std::expected<void, Error>
	{
		if (output.size() / N + size_t(output.size() % N != 0) != blocks.size())
			return std::unexpected(Error::size_mismatch);
		if (intersects(buffers::region(output), buffers::region(blocks)))
			return std::unexpected(Error::overlap);
		for (size_t i = 0; i < output.size(); i++)
		{
			std::array<T, 11> x;
			for (size_t j = 0; j < x.size(); j++)
				x[j] = blocks[i / N].columns[j][i % N];
			output[i] = splat::activate(decode(x));
		}
		return {};
	}

	template <class T, class F = void>
	struct Projected
	{
		size_t row;
		splat::Splat<T, F> source;
		splat::Ellipse<T> ellipse;
	};
	template <class T, class F = void>
	struct Shading
	{
		std::array<std::array<T, 3>, 16> sh;
		unsigned degree;
	};
	template <class T, geometry::ClipConvention C, class F = void, class Camera = F>
	struct View
	{
		geometry::Projective<T, C, Camera> projection;
		geometry::Affine<T, F, Camera> transform;
		geometry::Viewport<T> viewport;
		geometry::Point<T, F> eye;
		T near_plane, threshold;
	};
	inline auto projection_workspace(size_t rows)
	{
		return storage::Workspace::for_elements<size_t>(rows);
	}

	template <class T, geometry::ClipConvention C, class F, class Camera>
	auto footprint(const splat::Splat<T, F>& s, const View<T, C, F, Camera>& v)
		-> Result<std::optional<splat::Ellipse<T>>>
	{
		using E = std::optional<splat::Ellipse<T>>;
		if (!(s.alpha >= 0 && s.alpha <= 1))
			return std::unexpected(NumericError::invalid_argument);
		auto p = geometry::transform_point(v.transform, s.geometry.center);
		T z = p.coordinates()[2] * (C.handedness == geometry::Handedness::left ? 1 : -1);
		if (!std::isfinite(z))
			return std::unexpected(NumericError::non_finite);
		if (z < v.near_plane || s.alpha <= v.threshold)
			return E{};
		auto e = splat::ewa(v.projection, v.transform, s.geometry, v.viewport);
		if (!e || !e->covariance)
			return std::unexpected(!e ? e.error() : e->covariance.error());
		auto ellipse = splat::support_ellipse(*e->covariance, e->x, e->y, s.alpha, v.threshold);
		if (!ellipse)
			return std::unexpected(ellipse.error());
		auto a = v.viewport;
		if (e->x + ellipse->radius_x < a.x || e->y + ellipse->radius_y < a.y ||
		    e->x - ellipse->radius_x >= a.x + a.width || e->y - ellipse->radius_y >= a.y + a.height)
			return E{};
		return E{*ellipse};
	}

	/// Sample may return a slice or a static row. The callable must only access the supplied row and immutable camera
	/// state. Supported rows carry a stable .id. SH is fetched only for surviving rows.
	template <class Row, class T, geometry::ClipConvention C, class F, class Camera, class Sample>
	auto project(std::span<const Row> input, const View<T, C, F, Camera>& view, Sample&& sample,
	             std::span<Projected<T, F>> output, std::span<Lane> lanes, std::span<std::byte> scratch,
	             std::type_identity_t<std::span<const Shading<T, F>>> appearance = {}) -> std::expected<size_t, Error>
	{
		auto n = input.size();
		if (!n)
			return 0;
		auto spec = projection_workspace(n);
		if (!spec)
			return std::unexpected(spec.error());
		if (output.size() < n || lanes.size() != n || (!appearance.empty() && appearance.size() != n) ||
		    !(view.threshold > 0 && view.near_plane > 0))
			return std::unexpected(Error::size_mismatch);
		if (scratch.size() < spec->bytes)
			return std::unexpected(Error::insufficient_workspace);
		if (storage::detail::address(scratch.data()) % spec->alignment)
			return std::unexpected(Error::invalid_alignment);
		auto writes = std::array{buffers::region(output), buffers::region(lanes), buffers::region(scratch)};
		for (size_t i = 0; i < writes.size(); i++)
		{
			if (intersects(writes[i], buffers::region(input)) || intersects(writes[i], buffers::region(appearance)) ||
			    intersects(writes[i], buffers::region(std::span(&view, 1))))
				return std::unexpected(Error::overlap);
			for (size_t j = 0; j < i; j++)
				if (intersects(writes[i], writes[j]))
					return std::unexpected(Error::overlap);
		}
		size_t count{};
		for (size_t i = 0; i < n; i++)
		{
			lanes[i] = {input[i].id, Status::failed};
			Result<splat::Splat<T, F>> state = sample(input[i], view);
			if (!state)
			{
				lanes[i].error = state.error();
				continue;
			}
			auto ellipse = footprint(*state, view);
			if (!ellipse)
			{
				lanes[i].error = ellipse.error();
				continue;
			}
			if (!*ellipse)
			{
				lanes[i].status = Status::culled;
				continue;
			}
			state->id = input[i].id;
			output[count] = {0, *state, **ellipse};
			std::memcpy(scratch.data() + count * sizeof(size_t), &i, sizeof i);
			++count;
		}
		size_t valid = 0;
		for (size_t k = 0; k < count; k++)
		{
			size_t i;
			std::memcpy(&i, scratch.data() + k * sizeof(size_t), sizeof i);
			auto& row = output[k];
			row.row = i;
			if (!appearance.empty())
			{
				auto d = geometry::Direction<T, F>{(row.source.geometry.center - view.eye).coordinates()};
				auto color = splat::evaluate_sh<T, F>(appearance[i].sh, appearance[i].degree, d);
				if (!color)
				{
					lanes[i].error = color.error();
					continue;
				}
				row.source.rgb = *color;
			}
			lanes[i].status = Status::visible;
			if (valid != k)
				output[valid] = row;
			valid++;
		}
		return valid;
	}
} // namespace almond::math::batch::gs
