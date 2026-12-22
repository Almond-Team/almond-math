#pragma once

#include <typeindex>

#include "almond/math/fractals/selection.hpp"

namespace almond::math::fractals
{
	enum class CompositionMode
	{
		leaf,
		sequence,
		sum,
		periodic,
		choose,
		product
	};
	struct Clause
	{
		CompositionMode kind;
		std::vector<size_t> inputs;
		std::vector<double> weights;
		size_t function{};
		std::type_index state = typeid(void);
	};
	enum class BuildError
	{
		invalid,
		cycle,
		domain,
		excess,
		missing_gpu,
		missing_derivative
	};
	struct Requirements
	{
		bool gpu{}, derivative{};
	};
	template <class S, class P, class Fn>
	requires requires(const Fn& fn, size_t id, const S& s, const P& p, std::uint64_t t) {
		{
			fn(id, s, p, t)
		} -> std::same_as<S>;
	}
	class Composition
	{
		std::vector<Clause> nodes_;
		std::vector<std::optional<MapSelection>> tables_;
		Fn fn_;
		bool random_{};
		Composition(std::vector<Clause> nodes, Fn fn)
			: nodes_(std::move(nodes)), tables_(nodes_.size()), fn_(std::move(fn))
		{}

	public:
		static auto prepare(std::vector<Clause> nodes, Fn fn, size_t functions, Requirements req = {},
		                    size_t limit = 4096) -> std::expected<Composition, BuildError>
		{
			if (req.gpu)
				return std::unexpected(BuildError::missing_gpu);
			if (req.derivative)
				return std::unexpected(BuildError::missing_derivative);
			if (nodes.empty() || !functions)
				return std::unexpected(BuildError::invalid);
			if (nodes.size() > limit)
				return std::unexpected(BuildError::excess);
			Composition c(std::move(nodes), std::move(fn));
			std::vector<size_t> span(c.nodes_.size(), 1), depth(span);
			for (size_t i = 0; i < c.nodes_.size(); ++i)
			{
				auto& node = c.nodes_[i];
				auto k = node.kind;
				if (node.state != typeid(void) && node.state != typeid(S))
					return std::unexpected(BuildError::domain);
				if (k > CompositionMode::product || (k == CompositionMode::leaf) != node.inputs.empty() ||
				    (k == CompositionMode::leaf && node.function >= functions) ||
				    (k == CompositionMode::product && node.inputs.size() != 2))
					return std::unexpected(BuildError::invalid);
				if constexpr (!requires(S x) {
								  {
									  x * x
								  } -> std::same_as<S>;
							  })
					if (k == CompositionMode::product)
						return std::unexpected(BuildError::domain);
				if constexpr (!requires(S x) {
								  {
									  x + x * 1.
								  } -> std::same_as<S>;
							  })
					if (k == CompositionMode::sum)
						return std::unexpected(BuildError::domain);
				if (k == CompositionMode::choose || k == CompositionMode::sum)
				{
					if (node.weights.size() != node.inputs.size() || !std::ranges::all_of(node.weights,
					                                                                      [](double w)
					                                                                      {
																							  return std::isfinite(w);
																						  }))
						return std::unexpected(BuildError::invalid);
					if (k == CompositionMode::choose)
					{
						auto weights = MapWeights::make(node.weights);
						if (!weights)
							return std::unexpected(BuildError::invalid);
						auto table = MapSelection::make(*weights);
						if (!table)
							return std::unexpected(BuildError::invalid);
						c.tables_[i] = std::move(*table);
						c.random_ = true;
					}
				}
				for (auto id : node.inputs)
				{
					if (id >= i)
						return std::unexpected(id >= c.nodes_.size() ? BuildError::invalid : BuildError::cycle);
					if (span[id] > limit - span[i] || depth[id] >= 128)
						return std::unexpected(BuildError::excess);
					span[i] += span[id];
					depth[i] = std::max(depth[i], depth[id] + 1);
				}
			}
			return c;
		}
		[[nodiscard]] auto apply(const S& initial, const P& p, std::uint64_t step, sampling::Stream stream = {},
		                         std::uint32_t lane = 0) const -> std::expected<S, NumericError>
		{
			if (random_ && step > UINT32_MAX)
				return std::unexpected(NumericError::out_of_range);
			unsigned slot = 0;
			auto visit = [&](auto&& self, size_t i, S x) -> S
			{
				const auto& n = nodes_[i];
				auto& a = n.inputs;
				switch (n.kind)
				{
					case CompositionMode::leaf:
						return fn_(n.function, x, p, step);
					case CompositionMode::sequence:
						for (auto j : a)
							x = self(self, j, x);
						return x;
					case CompositionMode::periodic:
						return self(self, a[step % a.size()], x);
					case CompositionMode::choose:
						{
							auto word = sampling::philox_word(stream, {lane, std::uint32_t(step), slot++, 0});
							return self(self, a[tables_[i]->choose({}, word).value()], x);
						}
					case CompositionMode::sum:
						if constexpr (requires(S y) {
										  {
											  y + y * 1.
										  } -> std::same_as<S>;
									  })
						{
							auto total = self(self, a.front(), x) * n.weights.front();
							for (size_t j = 1; j < a.size(); ++j)
								total = total + self(self, a[j], x) * n.weights[j];
							return total;
						}
						break;
					case CompositionMode::product:
						if constexpr (requires(S y) {
										  {
											  y * y
										  } -> std::same_as<S>;
									  })
						{
							auto left = self(self, a[0], x);
							auto right = self(self, a[1], x);
							return left * right;
						}
						break;
				}
				std::unreachable();
			};
			return visit(visit, nodes_.size() - 1, initial);
		}
	};
	template <class S, class P, class Fn>
	auto compose_steps(std::vector<Clause> steps, Fn fn, size_t functions, Requirements request = {})
	{
		return Composition<S, P, Fn>::prepare(std::move(steps), std::move(fn), functions, request);
	}
} // namespace almond::math::fractals
