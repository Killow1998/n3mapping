#pragma once

#include <cstddef>
#include <functional>

namespace n3mapping {
using MapSaveProgress = std::function<void(const char* stage, std::size_t done, std::size_t total)>;
}
