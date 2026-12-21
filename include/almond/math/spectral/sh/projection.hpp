#pragma once
#include <memory_resource>
#include <vector>

#include "almond/math/spectral/sh/basis.hpp"
#include "almond/math/storage/matrix_view.hpp"

namespace almond::math::sh
{
	template <class Frame = void>
	struct Node
	{
		geometry::Direction<double, Frame> direction;
		double solid_angle;
	};

	/// North first. Azimuth runs from +X towards +Y.
	[[nodiscard]] inline auto latlong(std::size_t width, std::size_t height, std::size_t x, std::size_t y) noexcept
		-> std::expected<Node<>, NumericError>
	{
		if (x >= width || y >= height)
			return std::unexpected(NumericError::out_of_range);
		constexpr double pi = std::numbers::pi;
		const double step = 2 * pi / double(width), half = .5 * pi / double(height);
		const double phi = (double(x) + .5) * step, theta = (2 * double(y) + 1) * half;
		const double r = std::sin(theta);
		return Node<>{
			geometry::Direction<double>{linalg::make_vec(r * std::cos(phi), r * std::sin(phi), std::cos(theta))},
			step * 2 * r * std::sin(half)};
	}

	enum class Face
	{
		positive_x,
		negative_x,
		positive_y,
		negative_y,
		positive_z,
		negative_z
	};
	/// In face coordinates u grows rightwards, v downwards. See the table in docs/spherical-harmonics.md.
	[[nodiscard]] inline auto cube(Face face, std::size_t edge, std::size_t x, std::size_t y) noexcept
		-> std::expected<Node<>, NumericError>
	{
		if (x >= edge || y >= edge)
			return std::unexpected(NumericError::out_of_range);
		const double inv = 1. / double(edge);
		const double u = (2 * double(x) + 1) * inv - 1, v = (2 * double(y) + 1) * inv - 1;
		linalg::Vec3<double> d;
		switch (face)
		{
			case Face::positive_x:
				d = linalg::make_vec(1., -v, -u);
				break;
			case Face::negative_x:
				d = linalg::make_vec(-1., -v, u);
				break;
			case Face::positive_y:
				d = linalg::make_vec(u, 1., v);
				break;
			case Face::negative_y:
				d = linalg::make_vec(u, -1., -v);
				break;
			case Face::positive_z:
				d = linalg::make_vec(u, -v, 1.);
				break;
			case Face::negative_z:
				d = linalg::make_vec(-u, -v, -1.);
				break;
			default:
				return std::unexpected(NumericError::invalid_argument);
		}
		auto primitive = [](double a, double b)
		{
			return std::atan2(a * b, std::sqrt(1 + a * a + b * b));
		};
		const auto area = (primitive(u + inv, v + inv) - primitive(u - inv, v + inv)) -
		                  (primitive(u + inv, v - inv) - primitive(u - inv, v - inv));
		if (!(area > 0))
			return std::unexpected(NumericError::ill_conditioned);
		return Node<>{geometry::Direction<double>{*linalg::try_normalize(d)}, area};
	}

	/// Accumulate quadrature nodes and reuse the scratch buffer for reconstruction.
	template <class Frame = void>
	class Projection
	{
	public:
		[[nodiscard]] static auto make(std::size_t degree, std::size_t channels,
		                               std::pmr::memory_resource& memory = *std::pmr::get_default_resource())
			-> std::expected<Projection, NumericError>
		{
			const auto n = sh::size(degree);
			if (!channels || !n || *n > std::numeric_limits<std::ptrdiff_t>::max() / sizeof(double) / channels)
				return std::unexpected(NumericError::out_of_range);
			return Projection{degree, channels, *n, memory};
		}
		void clear() noexcept
		{
			std::ranges::fill(coefficients_, 0.);
		}
		[[nodiscard]] auto coefficients() & noexcept -> MatrixView<double>
		{
			return *MatrixView<double>::make(std::span{coefficients_}, scratch_.size(), channels_, channels_, 1);
		}
		[[nodiscard]] auto coefficients() const& noexcept -> MatrixView<const double>
		{
			return *MatrixView<const double>::make(std::span{coefficients_}, scratch_.size(), channels_, channels_, 1);
		}
		auto coefficients() const&& -> MatrixView<const double> = delete;
		[[nodiscard]] auto add(const Node<Frame>& node, std::span<const double> value) noexcept
			-> std::expected<void, NumericError>
		{
			if (value.size() != channels_ || !(node.solid_angle >= 0 && std::isfinite(node.solid_angle)))
				return std::unexpected(NumericError::invalid_argument);
			for (double a : value)
			{
				if (!std::isfinite(a))
					return std::unexpected(NumericError::non_finite);
			}
			if (auto ok = prepare(node.direction); !ok)
				return ok;
			// A source channel can alias a coefficient row. Publish only after all channels succeed.
			for (std::size_t i = 0; i < scratch_.size(); ++i)
			{
				const auto weight = scratch_[i] * node.solid_angle;
				for (std::size_t c = 0; c < channels_; ++c)
				{
					const auto j = i * channels_ + c;
					staged_[j] = coefficients_[j] + weight * value[c];
					if (!std::isfinite(staged_[j]))
						return std::unexpected(NumericError::out_of_range);
				}
			}
			std::ranges::copy(staged_, coefficients_.begin());
			return {};
		}
		template <std::size_t N>
		[[nodiscard]] auto evaluate(geometry::Direction<double, Frame> direction) noexcept
			-> std::expected<std::array<double, N>, NumericError>
		{
			if (N != channels_)
				return std::unexpected(NumericError::invalid_argument);
			if (auto ok = prepare(direction); !ok)
				return std::unexpected(ok.error());
			std::array<double, N> result{};
			for (std::size_t i = 0; i < scratch_.size(); ++i)
				for (std::size_t c = 0; c < N; ++c)
					result[c] += scratch_[i] * coefficients_[i * N + c];
			for (double x : result)
				if (!std::isfinite(x))
					return std::unexpected(NumericError::out_of_range);
			return result;
		}

	private:
		Projection(std::size_t degree, std::size_t channels, std::size_t n, std::pmr::memory_resource& resource)
			: degree_(degree), channels_(channels), scratch_(n, &resource), coefficients_(n * channels, &resource),
			  staged_(n * channels, &resource)
		{}
		auto prepare(geometry::Direction<double, Frame> direction) noexcept -> std::expected<void, NumericError>
		{
			if (degree_ > 3)
				return basis(degree_, direction, scratch_);
			auto values = low_basis(direction);
			if (!values)
				return std::unexpected(values.error());
			std::copy_n(values->begin(), scratch_.size(), scratch_.begin());
			return {};
		}
		std::size_t degree_, channels_;
		std::pmr::vector<double> scratch_, coefficients_, staged_;
	};
} // namespace almond::math::sh
