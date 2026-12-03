#include "cinemaj2k_encoder.h"
#include "cinemaj2k_api.h"
#include "dcpomatic_log.h"
#include <dcp/openjpeg_image.h>
#include <boost/filesystem/operations.hpp>
#include <dlfcn.h>
#include <algorithm>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

namespace {

class Encoder
{
public:
	explicit Encoder(char const* library)
	{
		Dl_info location{};
		if (!dladdr(reinterpret_cast<void const*>(&encode_cinemaj2k), &location)) {
			error = "could not locate DCP-o-matic's library directory";
			return;
		}
		auto path = boost::filesystem::absolute(location.dli_fname).parent_path() / library;
		_handle = dlopen(path.string().c_str(), RTLD_NOW | RTLD_LOCAL);
		if (!_handle) {
			error = dlerror();
			return;
		}

		_create = reinterpret_cast<decltype(_create)>(dlsym(_handle, "cinemaj2k_create"));
		_destroy = reinterpret_cast<decltype(_destroy)>(dlsym(_handle, "cinemaj2k_destroy"));
		encode = reinterpret_cast<decltype(encode)>(dlsym(_handle, "cinemaj2k_encode_ctx"));
		release = reinterpret_cast<decltype(release)>(dlsym(_handle, "cinemaj2k_free"));
		if (!_create || !_destroy || !encode || !release) {
			error = "incompatible encoder library";
		}
	}

	~Encoder()
	{
		release_context();
		if (_handle) {
			dlclose(_handle);
		}
	}

	cinemaj2k_ctx_t* context(cinemaj2k_config_t const& config)
	{
		if (config.width == _width && config.height == _height && config.num_resolutions == _resolutions) {
			return _context;
		}
		release_context();
		_width = config.width;
		_height = config.height;
		_resolutions = config.num_resolutions;
		_context = _create(_width, _height, _resolutions);
		return _context;
	}

	void release_context()
	{
		if (_context) {
			_destroy(_context);
			_context = nullptr;
		}
	}

	decltype(&cinemaj2k_encode_ctx) encode = nullptr;
	decltype(&cinemaj2k_free) release = nullptr;
	std::string error;
	bool warned = false;
	bool reported = false;

private:
	void* _handle = nullptr;
	decltype(&cinemaj2k_create) _create = nullptr;
	decltype(&cinemaj2k_destroy) _destroy = nullptr;
	cinemaj2k_ctx_t* _context = nullptr;
	uint32_t _width = 0;
	uint32_t _height = 0;
	uint32_t _resolutions = 0;
};

Encoder& encoder_for(std::string const& backend)
{
	if (backend == "cuda") {
		static Encoder cuda("libcinemaj2k-cuda.so");
		return cuda;
	}
	static Encoder musa("libcinemaj2k-musa.so");
	return musa;
}

/* The upstream codestream has one tile, with three 2K tile-parts or
 * six 4K tile-parts (components 0/1/2, then the same three at full resolution).
 * Walk marker lengths so marker-like bytes in the main header are ignored. */
size_t first_tile_part(uint8_t const* data, size_t size, bool fourk, size_t component_limit)
{
	if (size < 4 || data[0] != 0xff || data[1] != 0x4f) {
		return 0;
	}
	size_t offset = 2;
	while (size - offset >= 4 && data[offset] == 0xff && data[offset + 1] != 0x90) {
		size_t length = (data[offset + 2] << 8) | data[offset + 3];
		if (length < 2 || length > size - offset - 2) {
			return 0;
		}
		offset += 2 + length;
	}

	auto const start = offset;
	auto const parts = fourk ? 6 : 3;
	size_t component_bytes[3]{};
	for (int part = 0; part < parts; ++part) {
		if (size - offset < 14 || data[offset] != 0xff || data[offset + 1] != 0x90 ||
		    data[offset + 2] != 0 || data[offset + 3] != 10 ||
		    data[offset + 4] != 0 || data[offset + 5] != 0 ||
		    data[offset + 10] != part || data[offset + 11] != parts) {
			return 0;
		}
		size_t length = 0;
		for (int byte = 6; byte < 10; ++byte) {
			length = (length << 8) | data[offset + byte];
		}
		if (length < 14 || length > size - offset) {
			return 0;
		}
		component_bytes[part % 3] += length;
		offset += length;
	}
	if (size - offset != 2 || data[offset] != 0xff || data[offset + 1] != 0xd9 ||
	    *std::max_element(component_bytes, component_bytes + 3) > component_limit) {
		return 0;
	}
	return start;
}

}

boost::optional<dcp::ArrayData>
encode_cinemaj2k(std::string const& backend, dcp::OpenJPEGImage const& xyz, int64_t bandwidth,
                 int fps, bool stereo, bool fourk, std::string const& comment, size_t minimum_size)
{
	if (backend != "cuda" && backend != "musa") {
		return boost::none;
	}

	auto const size = xyz.size();
	auto const is_fourk_geometry = size.width > 2048 || size.height > 1080;
	if ((fps != 24 && fps != 48) || (fourk && fps != 24) || is_fourk_geometry != fourk ||
	    size.width <= 0 || size.height <= 0 || size.width > 4096 || size.height > 2160 ||
	    comment.size() > std::numeric_limits<uint16_t>::max() - 4) {
		return boost::none;
	}

	auto const frame_limit = std::min<int64_t>(bandwidth / 8 / fps / (stereo ? 2 : 1),
	                                           fps == 48 ? 651041 : 1302083);
	auto const comment_bytes = comment.size() + 6;
	if (frame_limit <= static_cast<int64_t>(comment_bytes)) {
		return boost::none;
	}
	auto const budget = static_cast<size_t>(frame_limit) - comment_bytes;

	static std::mutex mutex;
	std::lock_guard<std::mutex> lock(mutex);
	auto& encoder = encoder_for(backend);
	auto fallback = [&](std::string const& reason) {
		if (!encoder.warned) {
			LOG_WARNING("cinemaj2k {}: {}; falling back to OpenJPEG", backend, reason);
			encoder.warned = true;
		}
		return boost::none;
	};
	if (!encoder.error.empty()) {
		return fallback(encoder.error);
	}

	cinemaj2k_config_t config{};
	config.width = size.width;
	config.height = size.height;
	config.num_resolutions = fourk ? 7 : 6;
	config.irreversible = 1;
	config.mct = 1;
	config.precision = 12;
	config.guards = fourk ? 2 : 1;
	config.rsiz = fourk ? 4 : 3;
	config.quality_mode = 0;
	config.quality_value = budget;
	config.fps = fps;
	config.dci_rate_limit = 1;

	auto context = encoder.context(config);
	if (!context) {
		return fallback("GPU context creation failed");
	}

	auto const pixels = static_cast<size_t>(size.width) * size.height;
	std::vector<uint16_t> samples(3 * pixels);
	uint16_t const* planes[3];
	for (int component = 0; component < 3; ++component) {
		auto destination = samples.data() + component * pixels;
		std::copy_n(xyz.data(component), pixels, destination);
		planes[component] = destination;
	}

	uint8_t* raw = nullptr;
	size_t bytes = 0;
	auto const status = encoder.encode(context, &config, planes, &raw, &bytes);
	std::unique_ptr<uint8_t, decltype(encoder.release)> data(raw, encoder.release);
	if (status == -2) {
		encoder.release_context();
		encoder.error = "GPU runtime failed";
		return fallback(encoder.error);
	}
	if (status || !raw || bytes > budget) {
		return fallback("GPU encoding failed or exceeded the frame budget");
	}
	auto const tile_start = first_tile_part(raw, bytes, fourk, frame_limit * 4 / 5);
	if (!tile_start) {
		return fallback("GPU codestream has invalid tile-parts or exceeds the component budget");
	}

	if (bytes + comment_bytes < minimum_size) {
		return boost::none;
	}
	if (!encoder.reported) {
		LOG_GENERAL("JPEG 2000 encoding with cinemaj2k {}", backend);
		encoder.reported = true;
	}

	auto const length = comment.size() + 4;
	std::vector<uint8_t> codestream;
	codestream.reserve(bytes + comment_bytes);
	codestream.insert(codestream.end(), raw, raw + tile_start);
	codestream.insert(codestream.end(), {0xff, 0x64, static_cast<uint8_t>(length >> 8),
	                                     static_cast<uint8_t>(length), 0, 1});
	codestream.insert(codestream.end(), comment.begin(), comment.end());
	codestream.insert(codestream.end(), raw + tile_start, raw + bytes);
	return dcp::ArrayData(codestream.data(), static_cast<int>(codestream.size()));
}
