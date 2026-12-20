#pragma once
#include <functional>

#include "../../examples/camera_loss.hpp"
namespace almond::math::tests::providers
{
	using CameraReplay = std::function<examples::camera_loss::Result(const examples::camera_loss::Inputs&)>;
	auto record_camera(const examples::camera_loss::Inputs& inputs) -> CameraReplay;
	auto camera_gradient(const examples::camera_loss::Inputs& inputs) -> examples::camera_loss::Result;
} // namespace almond::math::tests::providers
