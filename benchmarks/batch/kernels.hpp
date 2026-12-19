#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>

#include "lab.hpp"

namespace batch_lab
{
	// All variants operate on exactly the same channels and use this scalar tail.
	template <class T>
	struct Scalar
	{
		using V = T;
		static constexpr std::size_t width = 1;
		static auto load(const T* p)
		{
			return *p;
		}
		static void store(T* p, T x)
		{
			*p = x;
		}
		static auto splat(T x)
		{
			return x;
		}
		static auto sqrt(T x)
		{
			return std::sqrt(x);
		}
		static auto abs(T x)
		{
			return std::abs(x);
		}
		static auto max(T a, T b)
		{
			return std::max(a, b);
		}
		static auto pick(bool m, T x, T y)
		{
			return m ? x : y;
		}
		static auto inverse(T x)
		{
			return T{1} / std::sqrt(x);
		}
	};

	template <class T>
	auto seed(T x) -> T
	{
		if constexpr (sizeof(T) == 4)
			return std::bit_cast<float>(0x5F375A86U - (std::bit_cast<std::uint32_t>(x) >> 1U));
		else
			return T{};
	}
	template <class T>
	auto normal(T x) -> bool
	{
		return x >= std::numeric_limits<T>::min() && x <= std::numeric_limits<T>::max();
	}

	template <Job job, class Ops, class T>
	inline void block(const Work<T>& w, std::size_t i)
	{
		constexpr auto width = Ops::width;
		const auto x = Ops::load(w.input[0] + i);
		const auto store = [&](auto v)
		{
			Ops::store(w.output[0] + i, v);
		};
		if constexpr (job == Job::root)
			store(Ops::splat(T{1}) / Ops::sqrt(x));
		else if constexpr (job == Job::portable || job == Job::native)
		{
			std::array<T, width> valid{}, guess{}, result{};
			for (std::size_t j = 0; j < width; ++j)
			{
				const auto u = w.input[0][i + j];
				valid[j] = normal(u) ? u : T{1};
				if constexpr (job == Job::portable)
					guess[j] = seed(valid[j]);
			}
			const auto safe = Ops::load(valid.data());
			if constexpr (job == Job::native)
				Ops::store(result.data(), Ops::inverse(safe));
			else
			{
				const auto e = Ops::load(guess.data());
				Ops::store(result.data(), e * (Ops::splat(T{1.5}) - Ops::splat(T{0.5}) * ((safe * e) * e)));
			}
			for (std::size_t j = 0; j < width; ++j)
			{
				const auto u = w.input[0][i + j];
				w.output[0][i + j] = normal(u) ? result[j] : T{1} / std::sqrt(u);
			}
		}
		else if constexpr (job == Job::compare || job == Job::select)
		{
			const auto y = Ops::load(w.input[1] + i);
			if constexpr (job == Job::compare)
				store(Ops::pick(x < y, x, y));
			else
			{
				std::array<T, width> flags{};
				for (std::size_t j = 0; j < width; ++j)
					flags[j] = w.mask[i + j] ? T{1} : T{};
				store(Ops::pick(Ops::splat(T{}) < Ops::load(flags.data()), x, y));
			}
		}
		else
		{
			const auto y = Ops::load(w.input[1] + i), z = Ops::load(w.input[2] + i);
			if constexpr (job == Job::xyz)
			{
				for (std::size_t r = 0; r < 3; ++r)
				{
					const auto& a = w.rows[r];
					Ops::store(w.output[r] + i,
					           Ops::splat(a[0]) * x + Ops::splat(a[1]) * y + Ops::splat(a[2]) * z + Ops::splat(a[3]));
				}
			}
			else if constexpr (job == Job::length || job == Job::normalize)
			{
				const auto m = Ops::max(Ops::abs(x), Ops::max(Ops::abs(y), Ops::abs(z)));
				const auto divisor = Ops::pick(Ops::splat(T{}) < m, m, Ops::splat(T{1}));
				const auto a = x / divisor, b = y / divisor, c = z / divisor;
				const auto norm = Ops::sqrt(a * a + b * b + c * c);
				if constexpr (job == Job::length)
					store(m * norm);
				else
				{
					const auto scale = Ops::splat(T{1}) / Ops::pick(Ops::splat(T{}) < norm, norm, Ops::splat(T{1}));
					store(a * scale);
					Ops::store(w.output[1] + i, b * scale);
					Ops::store(w.output[2] + i, c * scale);
				}
				for (std::size_t j = i; j < i + width; ++j)
				{
					const auto u = w.input[0][j], v = w.input[1][j], q = w.input[2][j];
					if (!std::isfinite(u) || !std::isfinite(v) || !std::isfinite(q))
					{
						if constexpr (job == Job::length)
							w.output[0][j] = std::hypot(std::hypot(u, v), q);
						else
							w.words[j] = 2;
					}
					else if constexpr (job == Job::normalize)
						w.words[j] = u == 0 && v == 0 && q == 0 ? 1 : 0;
				}
			}
			else if constexpr (job == Job::sphere)
			{
				const auto radius = Ops::load(w.input[3] + i);
				auto status = Ops::splat(T{2});
				for (std::size_t k = 0; k < w.planes.size(); ++k)
				{
					const auto& plane = w.planes[k];
					const auto ax = x * Ops::splat(plane[0]), by = y * Ops::splat(plane[1]),
							   cz = z * Ops::splat(plane[2]);
					const auto d = Ops::splat(plane[3]) + ax + by + cz;
					const auto reach = radius * Ops::splat(w.norms[k]);
					const auto eps = Ops::splat(static_cast<T>(1e-6)) * (Ops::splat(std::abs(plane[3])) + Ops::abs(ax) +
					                                                     Ops::abs(by) + Ops::abs(cz) + reach);
					const auto inside = Ops::pick(reach + eps < d, status,
					                              Ops::pick(status < Ops::splat(T{1}), status, Ops::splat(T{1})));
					status = Ops::pick(d < Ops::splat(T{}) - reach - eps, Ops::splat(T{}), inside);
				}
				store(status);
				for (std::size_t j = i; j < i + width; ++j)
				{
					const T r = w.input[3][j];
					if (!std::isfinite(w.input[0][j]) || !std::isfinite(w.input[1][j]) ||
					    !std::isfinite(w.input[2][j]) || !std::isfinite(r))
						w.output[0][j] = T{-2};
					else if (r < T{})
						w.output[0][j] = T{-1};
				}
			}
		}
	}

	// FP32 values widened before multiplication so 16-bit ties are preserved.
	template <class Ops>
	void pack(const Work<float>& w, std::size_t i, unsigned bits, bool sign)
	{
		constexpr auto width = Ops::width;
		const auto mask = (1U << bits) - 1;
		const auto limit = sign ? mask / 2 : mask;
		std::array<std::uint32_t, width> words{};
		std::array<bool, width> valid{};
		valid.fill(true);
		for (unsigned k = 0; k < 32 / bits; ++k)
		{
			std::array<double, width> lane{};
			for (std::size_t j = 0; j < width; ++j)
			{
				const auto value = w.input[k][i + j];
				valid[j] = valid[j] && std::isfinite(value);
				lane[j] = std::isfinite(value) ? value : 0;
			}
			const auto lower = Ops::splat(sign ? -1. : 0.);
			const auto v = Ops::max(Ops::load(lane.data()), lower);
			const auto clipped = Ops::pick(Ops::splat(1.) < v, Ops::splat(1.), v);
			Ops::store(lane.data(), clipped * Ops::splat(static_cast<double>(limit)));
			for (std::size_t j = 0; j < width; ++j)
			{
				const auto q = static_cast<int>(std::nearbyint(lane[j]));
				words[j] |= (static_cast<unsigned>(q) & mask) << (k * bits);
			}
		}
		for (std::size_t j = 0; j < width; ++j)
		{
			w.words[i + j] = words[j];
			w.output[0][i + j] = valid[j] ? 1.f : 0.f;
		}
	}

	template <Job job, class Ops, class T>
	void run(const Work<T>& w)
	{
		std::size_t i = 0;
		for (; w.count - i >= Ops::width; i += Ops::width)
			block<job, Ops>(w, i);
		if constexpr (Ops::width > 1)
			for (; i < w.count; ++i)
				block<job, Scalar<T>>(w, i);
	}
	template <class Ops, class Wide, class T>
	void dispatch(Job job, const Work<T>& w)
	{
		switch (job)
		{
			case Job::xyz:
				return run<Job::xyz, Ops>(w);
			case Job::root:
				return run<Job::root, Ops>(w);
			case Job::portable:
				return run<Job::portable, Ops>(w);
			case Job::native:
				return run<Job::native, Ops>(w);
			case Job::compare:
				return run<Job::compare, Ops>(w);
			case Job::select:
				return run<Job::select, Ops>(w);
			case Job::length:
				return run<Job::length, Ops>(w);
			case Job::normalize:
				return run<Job::normalize, Ops>(w);
			case Job::sphere:
				{
					auto prepared = w;
					for (std::size_t k = 0; k < w.planes.size(); ++k)
					{
						const auto& p = w.planes[k];
						prepared.norms[k] = std::hypot(std::hypot(p[0], p[1]), p[2]);
					}
					return run<Job::sphere, Ops>(prepared);
				}
			default:
				if constexpr (std::is_same_v<T, float>)
				{
					const auto bits = job == Job::unorm8 || job == Job::snorm8 ? 8U : 16U;
					const bool sign = job == Job::snorm8 || job == Job::snorm16;
					std::size_t i = 0;
					for (; w.count - i >= Wide::width; i += Wide::width)
						pack<Wide>(w, i, bits, sign);
					if constexpr (Wide::width > 1)
						for (; i < w.count; ++i)
							pack<Scalar<double>>(w, i, bits, sign);
				}
		}
	}
} // namespace batch_lab
