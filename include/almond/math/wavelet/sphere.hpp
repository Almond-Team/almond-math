#pragma once
#include <array>
#include <cmath>
#include <vector>

#include "almond/math/spectral/sh/basis.hpp"
namespace almond::math::wavelet
{
	class Sphere
	{
		using V = linalg::Vec3<double>;
		using Quad = std::array<double, 4>;
		struct Node
		{
			V a, b, c;
			geometry::Direction<double> center;
			double area;
		};
		std::vector<Node> nodes_;
		std::size_t offset_{};
		Sphere() = default;
		static auto sum(const V& a, const V& b)
		{
			return linalg::make_vec(a[0] + b[0], a[1] + b[1], a[2] + b[2]);
		}
		static auto unit(V a, V b) -> V
		{
			return linalg::try_normalize(sum(a, b)).value();
		}
		void append(V a, V b, V c)
		{
			auto center = linalg::try_normalize(sum(sum(a, b), c)).value();
			auto determinant = std::abs(linalg::dot(a, linalg::cross(b, c)));
			double area = 2 * std::atan2(determinant, 1 + linalg::dot(a, b) + linalg::dot(b, c) + linalg::dot(c, a));
			nodes_.push_back({a, b, c, geometry::Direction<double>{center}, area});
		}
		auto encode(std::size_t i, std::span<const double> samples, std::span<double> coeff,
		            std::span<const double> base) const -> double
		{
			if (i >= offset_)
			{
				auto j = i - offset_;
				return samples[j] - (base.empty() ? 0 : base[j]);
			}
			Quad x{};
			double integral = 0;
			for (unsigned k = 0; k < 4; k++)
			{
				auto c = 8 + 4 * i + k;
				x[k] = encode(c, samples, coeff, base);
				integral += nodes_[c].area * x[k];
			}
			for (unsigned k = 0; k < 3; k++)
				coeff[8 + 3 * i + k] = x[k] - x[3];
			return integral / nodes_[i].area;
		}
		void decode(std::size_t i, double mean, std::span<const double> coeff, std::span<double> samples,
		            std::span<const double> base) const
		{
			if (i >= offset_)
			{
				auto j = i - offset_;
				samples[j] = mean + (base.empty() ? 0 : base[j]);
				return;
			}
			double last = mean;
			for (unsigned k = 0; k < 3; k++)
				last -= coeff[8 + 3 * i + k] * nodes_[8 + 4 * i + k].area / nodes_[i].area;
			for (unsigned k = 0; k < 4; k++)
				decode(8 + 4 * i + k, last + (k < 3 ? coeff[8 + 3 * i + k] : 0.), coeff, samples, base);
		}

	public:
		static auto make(unsigned depth, std::size_t budget = SIZE_MAX) -> std::expected<Sphere, NumericError>
		{
			Sphere p;
			std::size_t n = 8;
			for (unsigned i = 0; i < depth; i++)
			{
				if (n > (p.nodes_.max_size() - 8) / 4)
					return std::unexpected(NumericError::out_of_range);
				n = 8 + 4 * n;
			}
			if (n > budget / sizeof(Node))
				return std::unexpected(NumericError::out_of_range);
			p.nodes_.reserve(n);
			for (double x : {1., -1.})
				for (double y : {1., -1.})
					for (double z : {1., -1.})
					{
						auto a = linalg::make_vec(x, 0., 0.), b = linalg::make_vec(0., y, 0.),
							 c = linalg::make_vec(0., 0., z);
						if (x * y * z < 0)
							std::swap(a, b);
						p.append(a, b, c);
					}
			for (std::size_t i = 0; p.nodes_.size() < n; ++i)
			{
				auto& f = p.nodes_[i];
				auto ab = unit(f.a, f.b), bc = unit(f.b, f.c), ca = unit(f.c, f.a);
				p.append(f.a, ab, ca);
				p.append(ab, f.b, bc);
				p.append(ca, bc, f.c);
				p.append(ab, bc, ca);
			}
			p.offset_ = (n - 8) / 4;
			return p;
		}
		auto size() const noexcept
		{
			return nodes_.size() - offset_;
		}
		auto area(std::size_t i) const
		{
			return nodes_.at(offset_ + std::min(i, size())).area;
		}
		auto direction(std::size_t i) const
		{
			return nodes_.at(offset_ + std::min(i, size())).center;
		}
		auto transform(std::span<const double> in, std::span<double> out, bool inverse = false,
		               std::span<const double> base = {}) const -> std::expected<void, NumericError>
		{
			if (in.size() != size() || out.size() != size() || (!base.empty() && base.size() != size()))
				return std::unexpected(NumericError::invalid_argument);
			for (auto data : {in, base})
			{
				if (data.empty())
					continue;
				if (std::less<>{}(data.data(), out.data() + size()) && std::less<>{}(out.data(), data.data() + size()))
					return std::unexpected(NumericError::invalid_argument);
				for (double v : data)
					if (!std::isfinite(v))
						return std::unexpected(NumericError::non_finite);
			}
			for (std::size_t i = 0; i < 8; i++)
			{
				if (inverse)
					decode(i, in[i], in, out, base);
				else
					out[i] = encode(i, in, out, base);
			}
			for (double v : out)
				if (!std::isfinite(v))
					return std::unexpected(NumericError::out_of_range);
			return {};
		}
	};
} // namespace almond::math::wavelet
