#pragma once

#include <dcp/array_data.h>
#include <boost/optional.hpp>
#include <cstdint>
#include <cstddef>
#include <string>

namespace dcp {
class OpenJPEGImage;
}

boost::optional<dcp::ArrayData> encode_cinemaj2k(
	std::string const& backend, dcp::OpenJPEGImage const& xyz, int64_t bandwidth,
	int fps, bool stereo, bool fourk, std::string const& comment, size_t minimum_size);
