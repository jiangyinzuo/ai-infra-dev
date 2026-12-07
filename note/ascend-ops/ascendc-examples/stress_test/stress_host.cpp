#include "stress_cube.h"
#include "acl/acl.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#include <unistd.h>

namespace {
using namespace stress;

constexpr size_t MiB = 1024 * 1024;
constexpr size_t allocationChunk = 1024 * MiB;
constexpr size_t memoryTolerance = 2 * MiB;
constexpr unsigned kernelsPerBatch = 16;
constexpr uint16_t inputValue = 0x2800;  // FP16 2^-5
constexpr uint16_t outputValue = 0x4000; // FP16 2^1 = 2048 * (2^-5)^2
static_assert(repeats == 2048);

std::atomic<int> stopSignal{0};
static_assert(std::atomic<int>::is_always_lock_free);
std::atomic<bool> failed{false};

void HandleSignal(int signal)
{
    stopSignal.store(signal, std::memory_order_relaxed);
}

bool Stopping()
{
    return failed.load(std::memory_order_relaxed) || stopSignal.load(std::memory_order_relaxed) != 0;
}

using Clock = std::chrono::steady_clock;
constexpr auto stopPollInterval = std::chrono::milliseconds(50);

struct Cycle {
    std::chrono::seconds run{0};
    std::chrono::seconds rest{0};

    Clock::time_point Start(uint32_t devices)
    {
        std::unique_lock<std::mutex> lock(mutex);
        if (++ready == devices) {
            start = Clock::now();
            condition.notify_all();
        }
        while (ready < devices && !Stopping()) {
            condition.wait_for(lock, stopPollInterval);
        }
        return start;
    }

private:
    std::mutex mutex;
    std::condition_variable condition;
    uint32_t ready = 0;
    Clock::time_point start;
};

bool ParseSeconds(std::string_view text, std::chrono::seconds& duration)
{
    uint32_t value = 0;
    const char* end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value == 0) {
        return false;
    }
    duration = std::chrono::seconds(value);
    return true;
}

void PrintUsage(const char* program)
{
    std::fprintf(stderr, "Usage: %s [--cycle RUN_SECONDS REST_SECONDS]\n"
                         "Both durations must be positive integers. Without --cycle, run continuously.\n", program);
}

void Check(aclError result, const char* operation)
{
    if (result != ACL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed (ACL " + std::to_string(result) + ")");
    }
}

void ReportCleanup(aclError result, const char* operation, uint32_t id)
{
    if (result != ACL_SUCCESS) {
        std::fprintf(stderr, "NPU %u: %s failed during cleanup (ACL %d)\n", id, operation, result);
        failed.store(true, std::memory_order_relaxed);
    }
}

struct Device {
    explicit Device(uint32_t deviceId) : id(deviceId) {}

    uint32_t id;
    bool selected = false;
    aclrtStream stream = nullptr;
    void* tensors = nullptr;
    std::vector<void*> reservation;

    ~Device()
    {
        if (stream != nullptr) {
            ReportCleanup(aclrtDestroyStream(stream), "aclrtDestroyStream", id);
        }
        for (void* buffer : reservation) {
            if (buffer != nullptr) {
                ReportCleanup(aclrtFree(buffer), "aclrtFree (HBM reservation)", id);
            }
        }
        if (tensors != nullptr) {
            ReportCleanup(aclrtFree(tensors), "aclrtFree (Cube tensors)", id);
        }
        if (selected) {
            ReportCleanup(aclrtResetDevice(id), "aclrtResetDevice", id);
        }
    }
};

struct HbmUsage {
    size_t used;
    size_t total;
};

HbmUsage QueryHbm()
{
    size_t freeBytes = 0;
    size_t totalBytes = 0;
    Check(aclrtGetMemInfo(ACL_HBM_MEM, &freeBytes, &totalBytes), "aclrtGetMemInfo");
    if (totalBytes == 0 || freeBytes > totalBytes) {
        throw std::runtime_error("invalid HBM capacity reported by ACL");
    }
    return {totalBytes - freeBytes, totalBytes};
}

HbmUsage ReserveHbm(Device& device)
{
    auto usage = QueryHbm();
    const size_t target = usage.total - usage.total / 5;
    while (!Stopping() && usage.used < target && target - usage.used > memoryTolerance) {
        const size_t bytes = std::min(allocationChunk, target - usage.used);
        device.reservation.push_back(nullptr);
        Check(aclrtMalloc(&device.reservation.back(), bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc (HBM reservation)");
        Check(aclrtMemsetAsync(device.reservation.back(), bytes, 0, bytes, device.stream), "aclrtMemsetAsync (HBM reservation)");
        Check(aclrtSynchronizeStream(device.stream), "aclrtSynchronizeStream (HBM reservation)");
        const auto updated = QueryHbm();
        if (updated.used <= usage.used) {
            throw std::runtime_error("HBM usage did not increase after allocation");
        }
        usage = updated;
    }
    if (usage.used > target && usage.used - target > memoryTolerance) {
        throw std::runtime_error("HBM usage exceeds 80% after accounting for existing allocations");
    }
    return usage;
}

void Submit(const Device& device, uint32_t cores)
{
    LaunchCube(cores, device.stream, device.tensors);
    Check(aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL), "StressCube launch");
}

void Warmup(Device& device, uint32_t cores)
{
    std::vector<uint16_t> operands(elementsA + elementsB);
    for (uint32_t row = 0; row < M; ++row) {
        operands[row * K + row % K] = inputValue;
    }
    for (uint32_t col = 0; col < N; ++col) {
        operands[elementsA + col % K * N + col] = inputValue;
    }
    const size_t inputBytes = operands.size() * sizeof(uint16_t);
    std::vector<uint16_t> output(static_cast<size_t>(cores) * elementsC);
    const size_t outputBytes = output.size() * sizeof(uint16_t);
    Check(aclrtMalloc(&device.tensors, inputBytes + outputBytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc (Cube tensors)");
    Check(aclrtMemcpy(device.tensors, inputBytes + outputBytes, operands.data(), inputBytes, ACL_MEMCPY_HOST_TO_DEVICE),
          "aclrtMemcpy (Cube inputs)");
    Submit(device, cores);
    Check(aclrtSynchronizeStream(device.stream), "aclrtSynchronizeStream (warmup)");
    auto* deviceOutput = static_cast<uint8_t*>(device.tensors) + inputBytes;
    Check(aclrtMemcpy(output.data(), outputBytes, deviceOutput, outputBytes, ACL_MEMCPY_DEVICE_TO_HOST),
          "aclrtMemcpy (Cube output)");
    for (size_t i = 0; i < output.size(); ++i) {
        const size_t row = i / N % M;
        const size_t col = i % N;
        if (output[i] != (row % K == col % K ? outputValue : 0)) {
            throw std::runtime_error("Cube warmup output mismatch at element " + std::to_string(i));
        }
    }
}

void RunDevice(uint32_t id, uint32_t devices, Cycle& cycle)
{
    Device device{id};
    try {
        if (Stopping()) {
            return;
        }
        Check(aclrtSetDevice(id), "aclrtSetDevice");
        device.selected = true;
        int64_t arch = 0;
        Check(aclrtGetDeviceInfo(id, ACL_DEV_ATTR_NPU_ARCH, &arch), "aclrtGetDeviceInfo (NPU architecture)");
        if (arch != STRESS_NPU_ARCH) {
            throw std::runtime_error("device is dav-" + std::to_string(arch) + ", binary is dav-" +
                                     std::to_string(STRESS_NPU_ARCH));
        }
        int64_t cores = 0;
        Check(aclrtGetDeviceInfo(id, ACL_DEV_ATTR_CUBE_CORE_NUM, &cores), "aclrtGetDeviceInfo (Cube cores)");
        if (cores <= 0 || cores > UINT32_MAX) {
            throw std::runtime_error("invalid Cube core count");
        }
        Check(aclrtCreateStream(&device.stream), "aclrtCreateStream");
        Warmup(device, cores);
        const auto usage = ReserveHbm(device);
        if (Stopping()) {
            return;
        }
        std::fprintf(stderr, "NPU %u: %lld Cube cores, HBM %zu/%zu MiB (%.2f%%), running\n", id,
                     static_cast<long long>(cores), usage.used / MiB, usage.total / MiB, 100.0 * usage.used / usage.total);
        const auto runBatch = [&] {
            for (unsigned i = 0; i < kernelsPerBatch && !Stopping(); ++i) {
                Submit(device, cores);
            }
            Check(aclrtSynchronizeStream(device.stream), "aclrtSynchronizeStream (stress)");
        };
        if (cycle.run.count() == 0) {
            while (!Stopping()) {
                runBatch();
            }
            return;
        }

        auto runStart = cycle.Start(devices);
        while (!Stopping()) {
            const auto runEnd = runStart + cycle.run;
            const auto restEnd = runEnd + cycle.rest;
            if (id == 0) {
                std::fprintf(stderr, "Cycle: running for %lld seconds\n", static_cast<long long>(cycle.run.count()));
            }
            while (!Stopping() && Clock::now() < runEnd) {
                runBatch();
            }
            if (id == 0 && !Stopping()) {
                std::fprintf(stderr, "Cycle: resting for %lld seconds\n", static_cast<long long>(cycle.rest.count()));
            }
            auto now = Clock::now();
            while (!Stopping() && now < restEnd) {
                std::this_thread::sleep_until(std::min(restEnd, now + stopPollInterval));
                now = Clock::now();
            }
            runStart = restEnd;
        }
    } catch (const std::exception& error) {
        failed.store(true, std::memory_order_relaxed);
        std::fprintf(stderr, "NPU %u: %s\n", id, error.what());
    }
}
}  // namespace

int main(int argc, char* argv[])
{
    Cycle cycle;
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        PrintUsage(argv[0]);
        return 0;
    }
    if (argc != 1 && (argc != 4 || std::string_view(argv[1]) != "--cycle" ||
                      !ParseSeconds(argv[2], cycle.run) || !ParseSeconds(argv[3], cycle.rest))) {
        PrintUsage(argv[0]);
        return 2;
    }

    struct sigaction handler {};
    handler.sa_handler = HandleSignal;
    sigemptyset(&handler.sa_mask);
    if (sigaction(SIGINT, &handler, nullptr) != 0 || sigaction(SIGTERM, &handler, nullptr) != 0) {
        std::perror("sigaction");
        return 1;
    }

    try {
        Check(aclInit(nullptr), "aclInit");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }

    std::vector<std::thread> workers;
    try {
        uint32_t devices = 0;
        Check(aclrtGetDeviceCount(&devices), "aclrtGetDeviceCount");
        if (devices == 0) {
            throw std::runtime_error("no visible NPUs");
        }
        std::fprintf(stderr, "PID %ld: starting stress on %u visible NPU(s)\n", static_cast<long>(getpid()), devices);
        workers.reserve(devices);
        for (uint32_t id = 0; id < devices && !Stopping(); ++id) {
            workers.emplace_back([&, id, devices] { RunDevice(id, devices, cycle); });
        }
    } catch (const std::exception& error) {
        failed.store(true, std::memory_order_relaxed);
        std::fprintf(stderr, "%s\n", error.what());
    }
    for (auto& worker : workers) {
        worker.join();
    }
    const aclError status = aclFinalize();
    if (status != ACL_SUCCESS) {
        std::fprintf(stderr, "aclFinalize failed (ACL %d)\n", status);
        return 1;
    }
    if (failed.load(std::memory_order_relaxed)) {
        return 1;
    }
    const int signal = stopSignal.load(std::memory_order_relaxed);
    std::fprintf(stderr, "Stopped by signal %d. Released all device resources.\n", signal);
    return 128 + signal;
}
