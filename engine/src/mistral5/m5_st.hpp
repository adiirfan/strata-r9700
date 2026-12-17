// src/mistral5/m5_st.hpp - the consolidated-*.safetensors files of a Mistral release, mapped read-only: each file is an
// 8-byte header length, a JSON header {"name": {"dtype": "BF16", "shape": [..], "data_offsets": [a, b]}, ...}, then the
// data. Only what the header needs is parsed.
#pragma once
#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace m5st {

struct Tensor {
    std::string dtype;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t bytes = 0;
    int file = -1;
    size_t offset = 0;   // in its file
    int64_t elements() const { int64_t n = 1; for (auto s : shape) n *= s; return n; }
};

class Files {
public:
    explicit Files(const std::string& dir) : dir_(dir) {
        DIR* d = opendir(dir.c_str());
        if (!d) { std::fprintf(stderr, "strata-mistral5: cannot open %s\n", dir.c_str()); std::exit(1); }
        std::vector<std::string> names;
        while (dirent* e = readdir(d)) {
            const std::string n = e->d_name;
            if (n.rfind("consolidated", 0) == 0 && n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0) names.push_back(n);
        }
        closedir(d);
        if (names.empty()) { std::fprintf(stderr, "strata-mistral5: no consolidated*.safetensors in %s\n", dir.c_str()); std::exit(1); }
        for (const auto& n : names) open_one(dir + "/" + n);
    }
    ~Files() { for (auto& m : maps_) munmap((void*) m.first, m.second); for (int fd : fds_) close(fd); }
    const Tensor* find(const std::string& name) const { auto it = t_.find(name); return it == t_.end() ? nullptr : &it->second; }
    const Tensor& need(const std::string& name) const {
        const Tensor* t = find(name);
        if (!t) { std::fprintf(stderr, "strata-mistral5: %s is missing\n", name.c_str()); std::exit(1); }
        return *t;
    }
    int fd(int file) const { return fds_[file]; }
    // drop a tensor's pages from our mapping and the page cache (after it was copied)
    void forget(const Tensor& t) const {
        const size_t pg = 4096;
        const uintptr_t a0 = (uintptr_t(t.data) + pg - 1) & ~uintptr_t(pg - 1), a1 = (uintptr_t(t.data) + t.bytes) & ~uintptr_t(pg - 1);
        if (a1 > a0) madvise((void*) a0, a1 - a0, MADV_DONTNEED);
        posix_fadvise(fds_[t.file], off_t(t.offset), off_t(t.bytes), POSIX_FADV_DONTNEED);
    }

private:
    void open_one(const std::string& path) {
        const int fd = ::open(path.c_str(), O_RDONLY);
        struct stat st {};
        if (fd < 0 || fstat(fd, &st) != 0) { std::fprintf(stderr, "strata-mistral5: cannot open %s\n", path.c_str()); std::exit(1); }
        void* m = mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) { std::fprintf(stderr, "strata-mistral5: cannot map %s\n", path.c_str()); std::exit(1); }
        const uint8_t* b = (const uint8_t*) m;
        uint64_t hl;
        std::memcpy(&hl, b, 8);
        const int file = int(fds_.size());
        fds_.push_back(fd);
        maps_.push_back({b, size_t(st.st_size)});
        p_ = (const char*) b + 8;
        end_ = p_ + hl;
        const uint8_t* data = b + 8 + hl;
        ws();
        expect('{');
        while (true) {
            ws();
            if (*p_ == '}') break;
            const std::string key = str();
            ws(); expect(':'); ws();
            if (key == "__metadata__") skip();
            else {
                Tensor t;
                expect('{');
                while (true) {
                    ws();
                    if (*p_ == '}') { ++p_; break; }
                    const std::string f = str();
                    ws(); expect(':'); ws();
                    if (f == "dtype") t.dtype = str();
                    else if (f == "shape" || f == "data_offsets") {
                        std::vector<int64_t> v;
                        expect('[');
                        while (true) {
                            ws();
                            if (*p_ == ']') { ++p_; break; }
                            v.push_back(std::strtoll(p_, (char**) &p_, 10));
                            ws();
                            if (*p_ == ',') ++p_;
                        }
                        if (f == "shape") t.shape = v;
                        else { t.data = data + v[0]; t.bytes = size_t(v[1] - v[0]); t.offset = size_t(8 + hl + v[0]); }
                    } else skip();
                    ws();
                    if (*p_ == ',') ++p_;
                }
                t.file = file;
                t_[key] = t;
            }
            ws();
            if (*p_ == ',') ++p_;
        }
    }
    void ws() { while (p_ < end_ && (*p_ == ' ' || *p_ == '\n' || *p_ == '\r' || *p_ == '\t')) ++p_; }
    void expect(char c) {
        if (p_ >= end_ || *p_ != c) { std::fprintf(stderr, "strata-mistral5: bad safetensors header (wanted '%c')\n", c); std::exit(1); }
        ++p_;
    }
    std::string str() {
        expect('"');
        std::string s;
        while (p_ < end_ && *p_ != '"') { if (*p_ == '\\') ++p_; s += *p_++; }
        expect('"');
        return s;
    }
    void skip() {   // any JSON value
        ws();
        if (*p_ == '"') { str(); return; }
        if (*p_ == '{' || *p_ == '[') {
            const char open = *p_, close = open == '{' ? '}' : ']';
            ++p_;
            while (true) {
                ws();
                if (*p_ == close) { ++p_; return; }
                skip();
                ws();
                if (*p_ == ':' || *p_ == ',') ++p_;
            }
        }
        while (p_ < end_ && *p_ != ',' && *p_ != '}' && *p_ != ']') ++p_;
    }
    std::string dir_;
    std::vector<int> fds_;
    std::vector<std::pair<const uint8_t*, size_t>> maps_;
    std::map<std::string, Tensor> t_;
    const char *p_ = nullptr, *end_ = nullptr;
};

}  // namespace m5st
