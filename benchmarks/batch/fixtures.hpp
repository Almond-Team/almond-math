#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "../../tests/batch_reference.hpp"
#include "almond/math/batch.hpp"
#include "almond/math/geometry/spatial_queries.hpp"
#include "almond/math/gpu/packing.hpp"
#include "lab.hpp"

namespace batch_lab
{
	namespace am = almond::math;
	namespace ref = am::tests::reference;
	namespace g = am::geometry;
	template <class T>
	struct Fixture
	{
		std::array<std::vector<T>, 4> input;
		std::array<std::vector<T>, 3> output;
		std::vector<std::uint32_t> words;
		std::unique_ptr<bool[]> bits;
		Work<T> w{};
		g::FrustumPlanes<T, void> planes{};
		explicit Fixture(std::size_t n) : words(n, ~0U), bits(std::make_unique<bool[]>(n))
		{
			w.count = n;
			w.words = words.data();
			w.mask = bits.get();
			for (std::size_t k = 0; k < 4; ++k)
			{
				input[k].resize(n);
				w.input[k] = input[k].data();
				if (k < 3)
				{
					output[k].resize(n, std::numeric_limits<T>::quiet_NaN());
					w.output[k] = output[k].data();
					for (std::size_t j = 0; j < 4; ++j)
						w.rows[k][j] = static_cast<T>(ref::matrix[k][j]);
				}
			}
			for (std::size_t k = 0; k < 6; ++k)
			{
				const auto scale = static_cast<T>(k + 1);
				w.planes[k][k / 2] = k % 2 == 0 ? scale : -scale;
				w.planes[k][3] = scale * T{2};
				for (std::size_t j = 0; j < 4; ++j)
					planes.planes[k][j] = w.planes[k][j];
			}
			for (std::size_t i = 0; i < n; ++i)
			{
				const auto p = ref::point(i);
				for (std::size_t j = 0; j < 3; ++j)
					input[j][i] = static_cast<T>(p[j]);
				input[3][i] = static_cast<T>(i % 7) / T{8};
				bits[i] = (i % 3) == 1;
			}
		}
		auto map() const -> g::Affine<T>
		{
			g::Affine<T> a;
			for (std::size_t r = 0; r < 3; ++r)
				for (std::size_t c = 0; c < 3; ++c)
					a.linear(r, c) = w.rows[r][c];
			a.translation = g::Displacement<T>{am::linalg::make_vec(w.rows[0][3], w.rows[1][3], w.rows[2][3])};
			return a;
		}
		auto source() const
		{
			using S = am::StridedSpan<const T>;
			const auto channel = [&](std::size_t k)
			{
				return *S::make(std::span<const T>{input[k]}, w.count);
			};
			return *g::PointSetView<const T>::from_soa({channel(0), channel(1), channel(2)});
		}
		auto destination()
		{
			using S = am::StridedSpan<T>;
			const auto channel = [&](std::size_t k)
			{
				return *S::make(std::span<T>{output[k]}, w.count);
			};
			return *g::PointSetView<T>::from_soa({channel(0), channel(1), channel(2)});
		}
		void prepare(Job job, bool edges = false)
		{
			for (std::size_t i = 0; i < w.count; ++i)
			{
				if (job == Job::root || job == Job::native || job == Job::portable)
					input[0][i] = T{0.125} + static_cast<T>(i % 997) / T{4};
				if (edges)
				{
					const auto inf = std::numeric_limits<T>::infinity(), nan = std::numeric_limits<T>::quiet_NaN();
					const std::array values{T{},
					                        -T{},
					                        inf,
					                        -inf,
					                        nan,
					                        T{-1},
					                        std::numeric_limits<T>::denorm_min(),
					                        std::numeric_limits<T>::max(),
					                        T{0.5},
					                        std::nextafter(T{0.5}, T{1}),
					                        std::nextafter(T{0.5}, T{}),
					                        T{1}};
					input[0][i] = values[i % values.size()];
					if (job == Job::normalize || job == Job::length)
						input[1][i] = input[2][i] = T{};
					if (job == Job::sphere)
					{
						if (i % 7 == 0)
							input[3][i] = T{-1};
						if (i % 7 == 1)
						{
							input[0][i] = T{2.5};
							input[1][i] = input[2][i] = T{};
							input[3][i] = T{0.5};
						}
					}
				}
			}
		}
		auto check(Job job, std::size_t i) const -> bool
		{
			const auto x = input[0][i], y = input[1][i], z = input[2][i], r = input[3][i];
			const auto actual = output[0][i];
			const auto vec = am::linalg::make_vec(x, y, z);
			const auto close = [](T a, T b)
			{
				if (!std::isfinite(b))
					return std::isnan(b) ? std::isnan(a) : a == b;
				return std::isfinite(a) &&
				       std::abs(a - b) <= T{64} * std::numeric_limits<T>::epsilon() * (1 + std::abs(b));
			};
			switch (job)
			{
				case Job::xyz:
					{
						ref::Rows rows{};
						for (std::size_t k = 0; k < 3; ++k)
							std::copy(w.rows[k].begin(), w.rows[k].end(), rows[k].begin());
						return ref::matches<T>(ref::affine(rows, {x, y, z}),
						                       std::array{actual, output[1][i], output[2][i]});
					}
				case Job::root:
				case Job::native:
				case Job::portable:
					{
						if (job != Job::root && std::isnormal(x) && x > 0)
							return std::abs(static_cast<double>(actual) * std::sqrt(static_cast<double>(x)) - 1) <=
							       0.002;
						const auto target = T{1} / std::sqrt(x);
						return std::isnan(target) ? std::isnan(actual) :
						                            actual == target && std::signbit(actual) == std::signbit(target);
					}
				case Job::select:
				case Job::compare:
					{
						using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
						return std::bit_cast<Bits>(actual) ==
						       std::bit_cast<Bits>((job == Job::select ? bits[i] : x < y) ? x : y);
					}
				case Job::length:
					return close(actual, am::linalg::length(vec));
				case Job::normalize:
					{
						const auto result = am::linalg::try_normalize(vec);
						if (!result)
							return words[i] == (result.error() == am::NumericError::zero_length ? 1u : 2u);
						return words[i] == 0 && close(actual, (*result)[0]) && close(output[1][i], (*result)[1]) &&
						       close(output[2][i], (*result)[2]);
					}
				case Job::sphere:
					{
						const auto result = g::classify(planes, g::Point<T>{vec}, r);
						return actual == (result                                         ? static_cast<T>(*result) :
						                  result.error() == am::NumericError::non_finite ? T{-2} :
						                                                                   T{-1});
					}
				default:
					if constexpr (std::same_as<T, float>)
					{
						namespace gpu = am::gpu;
						const auto sign = job == Job::snorm8 || job == Job::snorm16 ? gpu::Normalization::snorm :
						                                                              gpu::Normalization::unorm;
						const auto expected = job == Job::unorm8 || job == Job::snorm8 ?
						                          gpu::pack_normalized(std::array{x, y, z, r}, sign) :
						                          gpu::pack_normalized(std::array{x, y}, sign);
						return expected ? (actual == T{1} && words[i] == *expected) : actual == T{};
					}
					return false;
			}
		}
	};

	template <class T>
	auto kernel(Path variant)
	{
		if constexpr (std::same_as<T, float>)
			return variant.f32;
		else
			return variant.f64;
	}
} // namespace batch_lab
