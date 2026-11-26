#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <cstdio>

// staging buffer size for direct I/O reads, 64MB works well for NVMe drives
#define OSMIUM_DIRECT_IO_BUFFER_SIZE (64 * 1024 * 1024)

struct osmium_file;
struct osmium_mmap;
struct osmium_mlock;

using osmium_files  = std::vector<std::unique_ptr<osmium_file>>;
using osmium_mmaps  = std::vector<std::unique_ptr<osmium_mmap>>;
using osmium_mlocks = std::vector<std::unique_ptr<osmium_mlock>>;

struct osmium_file {
    osmium_file(const char * fname, const char * mode, bool use_direct_io = false);
    osmium_file(FILE * file);
    ~osmium_file();

    size_t tell() const;
    size_t size() const;

    int file_id() const; // fileno overload

    void seek(size_t offset, int whence) const;

    void read_raw(void * ptr, size_t len);
    void read_raw_unsafe(void * ptr, size_t len);
    void read_aligned_chunk(void * dest, size_t size);
    uint32_t read_u32();

    void write_raw(const void * ptr, size_t len) const;
    void write_u32(uint32_t val) const;

    size_t read_alignment() const;
    bool has_direct_io() const;
private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct osmium_mmap {
    // list of [first, last) byte ranges within a file
    using ranges = std::vector<std::pair<size_t, size_t>>;

    osmium_mmap(const osmium_mmap &) = delete;
    osmium_mmap(struct osmium_file * file, size_t prefetch = (size_t) -1, bool numa = false,
               const ranges & lazy_ranges = {});
    ~osmium_mmap();

    size_t size() const;
    void * addr() const;

    void unmap_fragment(size_t first, size_t last);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct osmium_mlock {
    osmium_mlock();
    ~osmium_mlock();

    void init(void * ptr);
    void grow_to(size_t target_size);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct osmium_memory_range {
    const void * addr;
    size_t size;
};

using osmium_memory_ranges = std::vector<osmium_memory_range>;

// Prefetch the host pages covering these memory ranges.
void osmium_prefetch(osmium_memory_ranges mr);
