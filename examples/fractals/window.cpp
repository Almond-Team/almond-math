#include "window.hpp"

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#define VK_USE_PLATFORM_WIN32_KHR
#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <vulkan/vulkan.h>
#include <windows.h>
#include <windowsx.h>

namespace demo
{
	namespace
	{
		void check(VkResult result)
		{
			if (result != VK_SUCCESS)
				throw std::runtime_error("Vulkan error " + std::to_string(result));
		}
		struct Buffer
		{
			VkBuffer handle{};
			VkDeviceMemory memory{};
			void* ptr{};
			size_t capacity{};
			void reset(VkDevice device)
			{
				if (ptr)
					vkUnmapMemory(device, memory);
				vkDestroyBuffer(device, handle, nullptr);
				vkFreeMemory(device, memory, nullptr);
				*this = {};
			}
			void reserve(VkDevice device, VkPhysicalDevice gpu, size_t bytes)
			{
				if (bytes <= capacity)
					return;
				reset(device);
				VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
				info.size = bytes;
				info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
				check(vkCreateBuffer(device, &info, nullptr, &handle));
				VkMemoryRequirements req;
				vkGetBufferMemoryRequirements(device, handle, &req);
				VkPhysicalDeviceMemoryProperties props;
				vkGetPhysicalDeviceMemoryProperties(gpu, &props);
				constexpr unsigned flags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
				for (unsigned i = 0; i < props.memoryTypeCount; ++i)
					if ((req.memoryTypeBits & (1u << i)) && (props.memoryTypes[i].propertyFlags & flags) == flags)
					{
						VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, i};
						check(vkAllocateMemory(device, &alloc, nullptr, &memory));
						check(vkBindBufferMemory(device, handle, memory, 0));
						check(vkMapMemory(device, memory, 0, bytes, 0, &ptr));
						capacity = bytes;
						return;
					}
				throw std::runtime_error("No coherent staging memory");
			}
		};
	} // namespace

	struct Window::Host
	{
		HINSTANCE app = GetModuleHandleW(nullptr);
		HWND hwnd{};
		std::deque<Event> events;
		VkInstance instance{};
		VkSurfaceKHR surface{};
		VkPhysicalDevice gpu{};
		VkDevice device{};
		VkQueue queue{};
		VkCommandPool pool{};
		VkCommandBuffer cmd{};
		VkSemaphore acquired{};
		std::vector<VkSemaphore> shown;
		VkSwapchainKHR swap{};
		std::vector<VkImage> images;
		VkExtent2D extent{};
		unsigned width{}, height{};
		bool dirty = true, closed = false;
		Buffer pixels, source, target;
		VkDescriptorSetLayout bindings{};
		VkDescriptorPool descriptors{};
		VkDescriptorSet set{};
		VkPipelineLayout layout{};
		VkPipeline pipeline{};
		std::filesystem::path loaded;

		static auto CALLBACK procedure(HWND wnd, UINT msg, WPARAM wp, LPARAM lp) -> LRESULT
		{
			if (msg == WM_NCCREATE)
				SetWindowLongPtrW(wnd, GWLP_USERDATA,
				                  reinterpret_cast<LONG_PTR>(reinterpret_cast<CREATESTRUCTW*>(lp)->lpCreateParams));
			auto self = reinterpret_cast<Host*>(GetWindowLongPtrW(wnd, GWLP_USERDATA));
			if (!self)
				return DefWindowProcW(wnd, msg, wp, lp);
			int x = GET_X_LPARAM(lp), y = GET_Y_LPARAM(lp);
			auto& e = self->events;
			switch (msg)
			{
				case WM_CLOSE:
					self->closed = true;
					return 0;
				case WM_ERASEBKGND:
					return 1;
				case WM_PAINT:
					{
						PAINTSTRUCT ps;
						BeginPaint(wnd, &ps);
						EndPaint(wnd, &ps);
						return 0;
					}
				case WM_SIZE:
					self->width = wp == SIZE_MINIMIZED ? 0 : LOWORD(lp);
					self->height = wp == SIZE_MINIMIZED ? 0 : HIWORD(lp);
					self->dirty = true;
					e.push_back({Event::resize});
					return 0;
				case WM_KEYDOWN:
					if (wp == VK_ESCAPE)
						self->closed = true;
					else
						e.push_back({Event::key, int(wp)});
					return 0;
				case WM_CHAR:
					e.push_back({Event::character, int(wp)});
					return 0;
				case WM_LBUTTONDOWN:
					SetCapture(wnd);
					e.push_back({Event::click, x, y});
					return 0;
				case WM_LBUTTONUP:
					ReleaseCapture();
					return 0;
				case WM_MOUSEWHEEL:
					e.push_back({Event::scroll, GET_WHEEL_DELTA_WPARAM(wp)});
					return 0;
				case WM_MOUSEMOVE:
					if (!e.empty() && (e.back().type == Event::hover || e.back().type == Event::drag))
						e.pop_back();
					e.push_back({wp & MK_LBUTTON ? Event::drag : Event::hover, x, y});
					return 0;
			}
			return DefWindowProcW(wnd, msg, wp, lp);
		}
		void open()
		{
			WNDCLASSW cls{};
			cls.hInstance = app;
			cls.lpszClassName = L"AlmondFractalWindow";
			cls.lpfnWndProc = procedure;
			cls.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
			if (!RegisterClassW(&cls))
				throw std::runtime_error("Window class");
			hwnd = CreateWindowExW(0, cls.lpszClassName, L"Almond Math", WS_OVERLAPPEDWINDOW, CW_USEDEFAULT,
			                       CW_USEDEFAULT, 1000, 620, nullptr, nullptr, app, this);
			if (!hwnd)
				throw std::runtime_error("CreateWindow");
			VkApplicationInfo application{VK_STRUCTURE_TYPE_APPLICATION_INFO};
			application.apiVersion = VK_API_VERSION_1_2;
			application.pApplicationName = "Almond fractals";
			application.pEngineName = "almond-math examples";
			const char* extensions[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_WIN32_SURFACE_EXTENSION_NAME};
			VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
			ci.pApplicationInfo = &application;
			ci.enabledExtensionCount = 2;
			ci.ppEnabledExtensionNames = extensions;
			check(vkCreateInstance(&ci, nullptr, &instance));
			VkWin32SurfaceCreateInfoKHR win{VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
			win.hinstance = app;
			win.hwnd = hwnd;
			check(vkCreateWin32SurfaceKHR(instance, &win, nullptr, &surface));
			unsigned count = 0;
			check(vkEnumeratePhysicalDevices(instance, &count, nullptr));
			std::vector<VkPhysicalDevice> devices(count);
			check(vkEnumeratePhysicalDevices(instance, &count, devices.data()));
			unsigned family = 0;
			for (auto candidate : devices)
			{
				VkPhysicalDeviceProperties props;
				vkGetPhysicalDeviceProperties(candidate, &props);
				if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU || props.apiVersion < VK_API_VERSION_1_2)
					continue;
				check(vkEnumerateDeviceExtensionProperties(candidate, nullptr, &count, nullptr));
				std::vector<VkExtensionProperties> exts(count);
				check(vkEnumerateDeviceExtensionProperties(candidate, nullptr, &count, exts.data()));
				if (std::ranges::none_of(exts,
				                         [](auto& ext)
				                         {
											 return std::strcmp(ext.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) ==
											        0;
										 }))
					continue;
				vkGetPhysicalDeviceQueueFamilyProperties(candidate, &count, nullptr);
				std::vector<VkQueueFamilyProperties> families(count);
				vkGetPhysicalDeviceQueueFamilyProperties(candidate, &count, families.data());
				for (unsigned i = 0; i < count; ++i)
				{
					VkBool32 present{};
					check(vkGetPhysicalDeviceSurfaceSupportKHR(candidate, i, surface, &present));
					if (present && (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT))
					{
						family = i;
						gpu = candidate;
						std::cout << "present+compute " << props.deviceName << " queue=" << family << '\n';
						break;
					}
				}
				if (gpu)
					break;
			}
			if (!gpu)
				throw std::runtime_error("Vulkan 1.2 compute/present queue unavailable");
			const float priority = 1;
			VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
			q.queueFamilyIndex = family;
			q.queueCount = 1;
			q.pQueuePriorities = &priority;
			const char* ext = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
			VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
			dc.queueCreateInfoCount = 1;
			dc.pQueueCreateInfos = &q;
			dc.enabledExtensionCount = 1;
			dc.ppEnabledExtensionNames = &ext;
			check(vkCreateDevice(gpu, &dc, nullptr, &device));
			vkGetDeviceQueue(device, family, 0, &queue);
			VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
			pc.queueFamilyIndex = family;
			pc.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
			check(vkCreateCommandPool(device, &pc, nullptr, &pool));
			VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool,
			                               VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
			check(vkAllocateCommandBuffers(device, &ca, &cmd));
			VkSemaphoreCreateInfo fence{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
			check(vkCreateSemaphore(device, &fence, nullptr, &acquired));
			ShowWindow(hwnd, SW_SHOWNOACTIVATE);
		}
		~Host()
		{
			if (device)
			{
				vkDeviceWaitIdle(device);
				vkDestroyPipeline(device, pipeline, nullptr);
				vkDestroyPipelineLayout(device, layout, nullptr);
				vkDestroyDescriptorPool(device, descriptors, nullptr);
				vkDestroyDescriptorSetLayout(device, bindings, nullptr);
				pixels.reset(device);
				source.reset(device);
				target.reset(device);
				vkDestroySemaphore(device, acquired, nullptr);
				for (auto s : shown)
					vkDestroySemaphore(device, s, nullptr);
				vkDestroyCommandPool(device, pool, nullptr);
				if (swap)
					vkDestroySwapchainKHR(device, swap, nullptr);
				vkDestroyDevice(device, nullptr);
			}
			if (surface)
				vkDestroySurfaceKHR(instance, surface, nullptr);
			if (instance)
				vkDestroyInstance(instance, nullptr);
			if (hwnd)
				DestroyWindow(hwnd);
			UnregisterClassW(L"AlmondFractalWindow", app);
		}
		void begin()
		{
			check(vkResetCommandBuffer(cmd, 0));
			VkCommandBufferBeginInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
			info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
			check(vkBeginCommandBuffer(cmd, &info));
		}
		void submit(VkSemaphore ready = VK_NULL_HANDLE)
		{
			check(vkEndCommandBuffer(cmd));
			VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
			info.commandBufferCount = 1;
			info.pCommandBuffers = &cmd;
			VkPipelineStageFlags stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
			if (ready)
			{
				info.waitSemaphoreCount = info.signalSemaphoreCount = 1;
				info.pWaitSemaphores = &acquired;
				info.pWaitDstStageMask = &stage;
				info.pSignalSemaphores = &ready;
			}
			check(vkQueueSubmit(queue, 1, &info, VK_NULL_HANDLE));
			check(vkQueueWaitIdle(queue));
		}
		void rebuild()
		{
			check(vkDeviceWaitIdle(device));
			VkSurfaceCapabilitiesKHR caps;
			check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(gpu, surface, &caps));
			unsigned count = 0;
			check(vkGetPhysicalDeviceSurfaceFormatsKHR(gpu, surface, &count, nullptr));
			std::vector<VkSurfaceFormatKHR> formats(count);
			check(vkGetPhysicalDeviceSurfaceFormatsKHR(gpu, surface, &count, formats.data()));
			auto format = std::ranges::find_if(formats,
			                                   [](auto f)
			                                   {
												   return (f.format == VK_FORMAT_B8G8R8A8_UNORM ||
												           f.format == VK_FORMAT_B8G8R8A8_SRGB) &&
												          f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
											   });
			if (format == formats.end() || !(caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT) ||
			    !(caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR))
				throw std::runtime_error("No opaque BGRA transfer surface");
			extent = caps.currentExtent.width == UINT32_MAX ? VkExtent2D{width, height} : caps.currentExtent;
			if (!extent.width || !extent.height)
				return;
			VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
			ci.surface = surface;
			ci.minImageCount = caps.minImageCount;
			if (!caps.maxImageCount || caps.minImageCount < caps.maxImageCount)
				++ci.minImageCount;
			ci.imageFormat = format->format;
			ci.imageColorSpace = format->colorSpace;
			ci.imageExtent = extent;
			ci.imageArrayLayers = 1;
			ci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
			ci.preTransform = caps.currentTransform;
			ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
			ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
			ci.clipped = VK_TRUE;
			ci.oldSwapchain = swap;
			VkSwapchainKHR next{};
			check(vkCreateSwapchainKHR(device, &ci, nullptr, &next));
			if (swap)
				vkDestroySwapchainKHR(device, swap, nullptr);
			swap = next;
			check(vkGetSwapchainImagesKHR(device, swap, &count, nullptr));
			images.resize(count);
			for (auto s : shown)
				vkDestroySemaphore(device, s, nullptr);
			shown.assign(count, VK_NULL_HANDLE);
			VkSemaphoreCreateInfo sc{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
			for (auto& s : shown)
				check(vkCreateSemaphore(device, &sc, nullptr, &s));
			check(vkGetSwapchainImagesKHR(device, swap, &count, images.data()));
			dirty = false;
		}
		auto display(std::span<const Pixel> image) -> bool
		{
			if (!width || !height || image.size() != size_t(width) * height)
				return false;
			if (dirty)
				rebuild();
			if (extent.width != width || extent.height != height)
			{
				dirty = true;
				return false;
			}
			pixels.reserve(device, gpu, image.size_bytes());
			std::memcpy(pixels.ptr, image.data(), image.size_bytes());
			unsigned i = 0;
			auto status = vkAcquireNextImageKHR(device, swap, UINT64_MAX, acquired, VK_NULL_HANDLE, &i);
			if (status == VK_ERROR_OUT_OF_DATE_KHR)
			{
				dirty = true;
				return false;
			}
			if (status == VK_SUBOPTIMAL_KHR)
				dirty = true;
			else
				check(status);


			begin();
			VkImageMemoryBarrier transition{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
			transition.srcQueueFamilyIndex = transition.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			transition.image = images[i];
			transition.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
			transition.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
			transition.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
			vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr,
			                     0, nullptr, 1, &transition);
			VkBufferImageCopy copy{};
			copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
			copy.imageExtent = {width, height, 1};
			vkCmdCopyBufferToImage(cmd, pixels.handle, images[i], transition.newLayout, 1, &copy);
			transition.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
			transition.dstAccessMask = 0;
			transition.oldLayout = transition.newLayout;
			transition.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
			vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0,
			                     nullptr, 0, nullptr, 1, &transition);
			submit(shown[i]);
			VkPresentInfoKHR p{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
			p.waitSemaphoreCount = 1;
			p.pWaitSemaphores = &shown[i];
			p.swapchainCount = 1;
			p.pSwapchains = &swap;
			p.pImageIndices = &i;
			status = vkQueuePresentKHR(queue, &p);
			if (status == VK_SUBOPTIMAL_KHR || status == VK_ERROR_OUT_OF_DATE_KHR)
				dirty = true;
			else
				check(status);
			return status != VK_ERROR_OUT_OF_DATE_KHR;
		}
	};
	Window::Window() : host(std::make_unique<Host>())
	{
		host->open();
	}
	Window::~Window() = default;
	auto Window::poll() -> bool
	{
		MSG msg;
		while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE))
		{
			TranslateMessage(&msg);
			DispatchMessageW(&msg);
		}
		return !host->closed;
	}
	auto Window::width() const -> unsigned
	{
		return host->width;
	}
	auto Window::height() const -> unsigned
	{
		return host->height;
	}
	auto Window::event() -> std::optional<Event>
	{
		if (host->events.empty())
			return {};
		auto e = host->events.front();
		host->events.pop_front();
		return e;
	}
	void Window::title(const std::string& value)
	{
		SetWindowTextA(host->hwnd, value.c_str());
	}
	auto Window::present(std::span<const Pixel> image) -> bool
	{
		return host->display(image);
	}
	void Window::exercise()
	{
		const auto frame = [&]
		{
			if (!poll() || !present(std::vector<Pixel>(size_t(width()) * height(), 0xff192838)))
				throw std::runtime_error("No frame");
			std::cout << "present " << width() << 'x' << height() << '\n';
		};
		frame();
		const auto before = width();
		SetWindowPos(host->hwnd, nullptr, 0, 0, 560, 400, SWP_NOMOVE | SWP_NOACTIVATE | SWP_NOZORDER);
		frame();
		if (before == width())
			throw std::runtime_error("No resize");
		ShowWindow(host->hwnd, SW_SHOWMINNOACTIVE);
		if (!poll() || width() || height() || present({}))
			throw std::runtime_error("Minimized presentation");
		ShowWindow(host->hwnd, SW_SHOWNOACTIVATE);
		frame();
		PostMessageW(host->hwnd, WM_KEYDOWN, 'P', 0);
		PostMessageW(host->hwnd, WM_CLOSE, 0, 0);
		if (poll())
			throw std::runtime_error("No close");
		while (auto e = event())
			if (e->type == Event::key && e->x == 'P')
			{
				std::cout << "resize minimize restore input close OK\n";
				return;
			}
		throw std::runtime_error("No key");
	}
} // namespace demo

void demo::Window::resize(unsigned w, unsigned h)
{
	RECT rect{0, 0, LONG(w), LONG(h)};
	if (!AdjustWindowRectEx(&rect, WS_OVERLAPPEDWINDOW, FALSE, 0) ||
	    !SetWindowPos(host->hwnd, nullptr, 0, 0, rect.right - rect.left, rect.bottom - rect.top,
	                  SWP_NOMOVE | SWP_NOACTIVATE | SWP_NOZORDER) ||
	    !poll() || width() != w || height() != h)
		throw std::runtime_error("Unable to reproduce window dimensions");
}

namespace demo
{
	void Window::annotate(std::span<Pixel> image, std::initializer_list<Label> lines) const
	{
		if (!width() || !height() || image.size() != size_t(width()) * height())
			return;
		BITMAPINFO info{};
		auto& h = info.bmiHeader;
		h.biSize = sizeof(h);
		h.biWidth = LONG(width());
		h.biHeight = -LONG(height());
		h.biPlanes = 1;
		h.biBitCount = 32;
		h.biCompression = BI_RGB;
		HDC dc = CreateCompatibleDC(nullptr);
		void* buffer{};
		auto surface = CreateDIBSection(dc, &info, DIB_RGB_COLORS, &buffer, nullptr, 0);
		if (!surface || !dc)
		{
			if (dc)
				DeleteDC(dc);
			if (surface)
				DeleteObject(surface);
			throw std::runtime_error("Text surface");
		}
		auto old = SelectObject(dc, surface);
		auto font = CreateFontW(-16, 0, 0, 0, FW_MEDIUM, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS,
		                        CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY, DEFAULT_PITCH, L"Segoe UI");
		const auto previous = SelectObject(dc, font);
		SetBkMode(dc, TRANSPARENT);
		std::memcpy(buffer, image.data(), image.size_bytes());
		for (const auto& l : lines)
		{
			SetTextColor(dc, RGB((l.color >> 16) & 255, (l.color >> 8) & 255, l.color & 255));
			TextOutA(dc, l.x, l.y, l.text.data(), int(l.text.size()));
		}
		GdiFlush();
		std::memcpy(image.data(), buffer, image.size_bytes());
		SelectObject(dc, previous);
		SelectObject(dc, old);
		DeleteObject(font);
		DeleteObject(surface);
		DeleteDC(dc);
	}
} // namespace demo

namespace demo
{
	void Window::compute(const std::filesystem::path& shader, std::span<const std::byte> input,
	                     std::span<std::byte> output, unsigned groups, unsigned push)
	{
		auto& h = *host;
		const auto device = h.device;
		if (!groups || input.empty() || output.empty())
			throw std::runtime_error("Empty compute workload");
		VkPhysicalDeviceProperties props;
		vkGetPhysicalDeviceProperties(h.gpu, &props);
		if (groups > props.limits.maxComputeWorkGroupCount[0] || input.size() > props.limits.maxStorageBufferRange ||
		    output.size() > props.limits.maxStorageBufferRange)
			throw std::runtime_error("Tile exceeds device limits");
		if (!h.layout)
		{
			std::array<VkDescriptorSetLayoutBinding, 2> bindings{};
			for (unsigned i = 0; i < 2; ++i)
				bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
			VkDescriptorSetLayoutCreateInfo bc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
			bc.bindingCount = 2;
			bc.pBindings = bindings.data();
			check(vkCreateDescriptorSetLayout(device, &bc, nullptr, &h.bindings));
			VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
			VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
			pool.maxSets = 1;
			pool.poolSizeCount = 1;
			pool.pPoolSizes = &size;
			check(vkCreateDescriptorPool(device, &pool, nullptr, &h.descriptors));
			VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, h.descriptors, 1,
			                                  &h.bindings};
			check(vkAllocateDescriptorSets(device, &alloc, &h.set));
			VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 4};
			VkPipelineLayoutCreateInfo lc{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
			lc.setLayoutCount = 1;
			lc.pSetLayouts = &h.bindings;
			lc.pushConstantRangeCount = 1;
			lc.pPushConstantRanges = &range;
			check(vkCreatePipelineLayout(device, &lc, nullptr, &h.layout));
		}
		if (!h.pipeline || h.loaded != shader)
		{
			std::ifstream file(shader, std::ios::binary | std::ios::ate);
			const auto n = std::streamoff(file.tellg());
			if (n <= 0 || n % 4)
				throw std::runtime_error("Missing or invalid SPIR-V " + shader.string());
			std::vector<unsigned> words(size_t(n) / 4);
			file.seekg(0);
			if (!file.read(reinterpret_cast<char*>(words.data()), n))
				throw std::runtime_error("Truncated SPIR-V");
			VkShaderModuleCreateInfo mc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
			mc.codeSize = size_t(n);
			mc.pCode = words.data();
			VkShaderModule module{};
			check(vkCreateShaderModule(device, &mc, nullptr, &module));
			VkComputePipelineCreateInfo pc{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
			pc.layout = h.layout;
			pc.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			            nullptr,
			            0,
			            VK_SHADER_STAGE_COMPUTE_BIT,
			            module,
			            "main",
			            nullptr};
			VkPipeline next{};
			const auto result = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pc, nullptr, &next);
			vkDestroyShaderModule(device, module, nullptr);
			check(result);
			if (h.pipeline)
				vkDestroyPipeline(device, h.pipeline, nullptr);
			h.pipeline = next;
			h.loaded = shader;
		}
		h.source.reserve(device, h.gpu, input.size());
		h.target.reserve(device, h.gpu, output.size());
		std::memcpy(h.source.ptr, input.data(), input.size());
		VkDescriptorBufferInfo buffers[] = {{h.source.handle, 0, input.size()}, {h.target.handle, 0, output.size()}};
		VkWriteDescriptorSet writes[2]{};
		for (unsigned i = 0; i < 2; ++i)
			writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, h.set,       i,      0, 1,
			             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, buffers + i, nullptr};
		vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);
		h.begin();
		vkCmdBindPipeline(h.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, h.pipeline);
		vkCmdBindDescriptorSets(h.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, h.layout, 0, 1, &h.set, 0, nullptr);
		vkCmdPushConstants(h.cmd, h.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &push);
		vkCmdDispatch(h.cmd, groups, 1, 1);
		VkMemoryBarrier read{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
		                     VK_ACCESS_HOST_READ_BIT};
		vkCmdPipelineBarrier(h.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &read, 0,
		                     nullptr, 0, nullptr);
		h.submit();
		std::memcpy(output.data(), h.target.ptr, output.size());
	}
} // namespace demo
