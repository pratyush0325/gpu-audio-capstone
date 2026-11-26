#include <cuda_runtime.h>
#include <cufft.h>

#include <algorithm>
#include <map>

#include "audio.h"

namespace audio {
namespace {

constexpr int kThreads = 256;

__global__ void WindowFrames(const float* input, const float* window,
                             float* output, int samples, int per_clip,
                             int fft_size, int hop, int frames) {
  const size_t index =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= static_cast<size_t>(frames) * fft_size) return;
  const int frame = index / fft_size;
  const int offset = index % fft_size;
  const size_t source = static_cast<size_t>(frame / per_clip) * samples +
                        (frame % per_clip) * hop + offset;
  output[index] = input[source] * window[offset];
}

__global__ void PowerSpectrum(const cufftComplex* input, float* output,
                              size_t elements, float scale) {
  const size_t index =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < elements) {
    const cufftComplex value = input[index];
    output[index] = (value.x * value.x + value.y * value.y) * scale;
  }
}

__global__ void ReduceFeatures(const float* power, Feature* output, int bins,
                               int rate, int fft_size) {
  __shared__ float totals[kThreads], weighted[kThreads], high[kThreads];
  __shared__ float peaks[kThreads];
  __shared__ int peak_bins[kThreads];
  const int thread = threadIdx.x;
  const size_t base = static_cast<size_t>(blockIdx.x) * bins;
  float sum = 0, weight = 0, upper = 0, peak = 0;
  int peak_bin = 0;
  for (int bin = thread + 1; bin < bins; bin += kThreads) {
    const float value = power[base + bin];
    sum += value;
    weight += value * bin;
    if (static_cast<float>(bin) * rate / fft_size >= 4000) upper += value;
    if (value > peak || (value == peak && value > 0 && bin < peak_bin)) {
      peak = value;
      peak_bin = bin;
    }
  }
  totals[thread] = sum;
  weighted[thread] = weight;
  high[thread] = upper;
  peaks[thread] = peak;
  peak_bins[thread] = peak_bin;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride /= 2) {
    if (thread < stride) {
      totals[thread] += totals[thread + stride];
      weighted[thread] += weighted[thread + stride];
      high[thread] += high[thread + stride];
      const float other = peaks[thread + stride];
      const int other_bin = peak_bins[thread + stride];
      if (other > peaks[thread] || (other == peaks[thread] && other > 0 &&
                                    other_bin < peak_bins[thread])) {
        peaks[thread] = other;
        peak_bins[thread] = other_bin;
      }
    }
    __syncthreads();
  }
  if (thread == 0) {
    Feature feature;
    feature.peak_bin = peak_bins[0];
    feature.peak_power = peaks[0];
    feature.total_power = totals[0];
    if (totals[0] > 0) {
      feature.centroid_hz = weighted[0] / totals[0] * rate / fft_size;
      feature.high_fraction = high[0] / totals[0];
    }
    output[blockIdx.x] = feature;
  }
}

bool Cuda(cudaError_t result, const char* operation, std::string* error) {
  if (result == cudaSuccess) return true;
  *error = std::string(operation) + ": " + cudaGetErrorString(result);
  return false;
}
bool Fft(cufftResult result, const char* operation, std::string* error) {
  if (result == CUFFT_SUCCESS) return true;
  *error = std::string(operation) + ": cuFFT error " + std::to_string(result);
  return false;
}

}  // namespace

struct GpuAnalyzer::Impl {
  int samples = 0, rate = 0, fft_size = 0, hop = 0, per_clip = 0, capacity = 0;
  int version = 0;
  std::string name;
  float* input = nullptr;
  float* window = nullptr;
  float* framed = nullptr;
  cufftComplex* spectrum = nullptr;
  float* power = nullptr;
  Feature* features = nullptr;
  float* pinned_input = nullptr;
  float* pinned_power = nullptr;
  Feature* pinned_features = nullptr;
  cudaEvent_t events[7] = {};
  std::map<int, cufftHandle> plans;

  bool Plan(int frames, cufftHandle* plan, std::string* error) {
    const auto found = plans.find(frames);
    if (found != plans.end()) {
      *plan = found->second;
      return true;
    }
    int length[] = {fft_size};
    cufftHandle handle;
    if (!Fft(cufftPlanMany(&handle, 1, length, nullptr, 1, fft_size, nullptr, 1,
                           fft_size / 2 + 1, CUFFT_R2C, frames),
             "Create batched R2C plan", error))
      return false;
    plans[frames] = handle;
    *plan = handle;
    return true;
  }

  ~Impl() {
    for (const auto& item : plans) cufftDestroy(item.second);
    if (input) cudaFree(input);
    if (window) cudaFree(window);
    if (framed) cudaFree(framed);
    if (spectrum) cudaFree(spectrum);
    if (power) cudaFree(power);
    if (features) cudaFree(features);
    if (pinned_input) cudaFreeHost(pinned_input);
    if (pinned_power) cudaFreeHost(pinned_power);
    if (pinned_features) cudaFreeHost(pinned_features);
    for (cudaEvent_t event : events)
      if (event) cudaEventDestroy(event);
  }
};

GpuAnalyzer::GpuAnalyzer() : impl_(new Impl) {}
GpuAnalyzer::~GpuAnalyzer() = default;
std::string GpuAnalyzer::device_name() const { return impl_->name; }
int GpuAnalyzer::cufft_version() const { return impl_->version; }

bool GpuAnalyzer::Initialize(int samples, int rate, int fft_size, int hop,
                             int capacity, std::string* error) {
  if (samples < fft_size || fft_size < 64 || fft_size > 8192 ||
      (fft_size & (fft_size - 1)) || hop < 1 || hop > fft_size ||
      capacity < 1 || capacity > 128 || impl_->samples != 0) {
    *error = "Invalid FFT size, hop, batch capacity or clip length";
    return false;
  }
  const int per_clip = 1 + (samples - fft_size) / hop;
  const size_t frames = static_cast<size_t>(per_clip) * capacity;
  if (frames > 1000000) {
    *error = "Too many frames per batch; increase hop or reduce batch size";
    return false;
  }
  int device;
  cudaDeviceProp properties;
  size_t free_bytes, total_bytes;
  if (!Cuda(cudaGetDevice(&device), "Get CUDA device", error) ||
      !Cuda(cudaGetDeviceProperties(&properties, device), "GPU properties",
            error) ||
      !Cuda(cudaMemGetInfo(&free_bytes, &total_bytes), "GPU memory", error) ||
      !Fft(cufftGetVersion(&impl_->version), "cuFFT version", error))
    return false;
  const double estimate =
      static_cast<double>(samples) * capacity * 4 + frames * fft_size * 14.0;
  if (estimate > free_bytes * 0.7) {
    *error = "Insufficient GPU memory; reduce batch size";
    return false;
  }
  impl_->samples = samples;
  impl_->rate = rate;
  impl_->fft_size = fft_size;
  impl_->hop = hop;
  impl_->capacity = capacity;
  impl_->per_clip = per_clip;
  impl_->name = properties.name;
  cufftHandle plan;
  if (!impl_->Plan(frames, &plan, error)) return false;
  const size_t bins = fft_size / 2 + 1;
  const size_t input_bytes =
      static_cast<size_t>(samples) * capacity * sizeof(float);
  if (!Cuda(cudaMalloc(&impl_->input, input_bytes), "Allocate input", error) ||
      !Cuda(cudaMalloc(&impl_->window, fft_size * sizeof(float)),
            "Allocate window", error) ||
      !Cuda(cudaMalloc(&impl_->framed, frames * fft_size * sizeof(float)),
            "Allocate frames", error) ||
      !Cuda(cudaMalloc(&impl_->spectrum, frames * bins * sizeof(cufftComplex)),
            "Allocate FFT output", error) ||
      !Cuda(cudaMalloc(&impl_->power, frames * bins * sizeof(float)),
            "Allocate powers", error) ||
      !Cuda(cudaMalloc(&impl_->features, frames * sizeof(Feature)),
            "Allocate features", error) ||
      !Cuda(cudaMallocHost(&impl_->pinned_input, input_bytes), "Pinned input",
            error) ||
      !Cuda(cudaMallocHost(&impl_->pinned_power, frames * bins * sizeof(float)),
            "Pinned powers", error) ||
      !Cuda(cudaMallocHost(&impl_->pinned_features, frames * sizeof(Feature)),
            "Pinned features", error))
    return false;
  const auto window = Hann(fft_size);
  if (!Cuda(cudaMemcpy(impl_->window, window.data(), fft_size * sizeof(float),
                       cudaMemcpyHostToDevice),
            "Upload window", error))
    return false;
  for (cudaEvent_t& event : impl_->events)
    if (!Cuda(cudaEventCreate(&event), "Create timing event", error))
      return false;
  return true;
}

bool GpuAnalyzer::Process(const std::vector<float>& input, int count,
                          Result* result, std::string* error) {
  Impl& state = *impl_;
  if (count < 1 || count > state.capacity ||
      input.size() != static_cast<size_t>(count) * state.samples) {
    *error = "Input does not match configured clip dimensions";
    return false;
  }
  const int frames = count * state.per_clip, bins = state.fft_size / 2 + 1;
  cufftHandle plan;
  if (!state.Plan(frames, &plan, error)) return false;
  std::copy(input.begin(), input.end(), state.pinned_input);
  auto record = [&](int index) {
    return Cuda(cudaEventRecord(state.events[index]), "Record CUDA event",
                error);
  };
  if (!record(0) ||
      !Cuda(
          cudaMemcpyAsync(state.input, state.pinned_input,
                          input.size() * sizeof(float), cudaMemcpyHostToDevice),
          "Upload audio", error) ||
      !record(1))
    return false;
  const size_t points = static_cast<size_t>(frames) * state.fft_size;
  WindowFrames<<<(points + 255) / 256, 256>>>(
      state.input, state.window, state.framed, state.samples, state.per_clip,
      state.fft_size, state.hop, frames);
  if (!Cuda(cudaGetLastError(), "Window kernel", error) || !record(2) ||
      !Fft(cufftExecR2C(plan, state.framed, state.spectrum), "Execute cuFFT",
           error) ||
      !record(3))
    return false;
  const size_t elements = static_cast<size_t>(frames) * bins;
  PowerSpectrum<<<(elements + 255) / 256, 256>>>(
      state.spectrum, state.power, elements,
      1.0f / (state.fft_size * state.fft_size));
  if (!Cuda(cudaGetLastError(), "Power kernel", error) || !record(4))
    return false;
  ReduceFeatures<<<frames, 256>>>(state.power, state.features, bins, state.rate,
                                  state.fft_size);
  if (!Cuda(cudaGetLastError(), "Reduction kernel", error) || !record(5) ||
      !Cuda(cudaMemcpyAsync(state.pinned_power, state.power,
                            elements * sizeof(float), cudaMemcpyDeviceToHost),
            "Download powers", error) ||
      !Cuda(cudaMemcpyAsync(state.pinned_features, state.features,
                            frames * sizeof(Feature), cudaMemcpyDeviceToHost),
            "Download features", error) ||
      !record(6) ||
      !Cuda(cudaEventSynchronize(state.events[6]), "Wait for GPU", error))
    return false;
  for (int i = 0; i < 6; ++i)
    if (!Cuda(cudaEventElapsedTime(&result->milliseconds[i], state.events[i],
                                   state.events[i + 1]),
              "Read timing", error))
      return false;
  result->power.assign(state.pinned_power, state.pinned_power + elements);
  result->features.assign(state.pinned_features,
                          state.pinned_features + frames);
  return true;
}

}  // namespace audio
