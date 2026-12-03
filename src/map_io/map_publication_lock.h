#pragma once

#include <filesystem>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

namespace n3mapping {

class MapPublicationLock {
public:
    explicit MapPublicationLock(const std::filesystem::path& map, int mode) {
        const auto parent = map.parent_path();
        fd_ = ::open(parent.empty() ? "." : parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (fd_ >= 0 && ::flock(fd_, mode) != 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }
    ~MapPublicationLock() {
        if (fd_ >= 0) ::close(fd_);
    }
    MapPublicationLock(const MapPublicationLock&) = delete;
    MapPublicationLock& operator=(const MapPublicationLock&) = delete;

    explicit operator bool() const { return fd_ >= 0; }

private:
    int fd_ = -1;
};

}
