#ifndef GPU_AUDIO_CAPSTONE_AUDIO_H_
#define GPU_AUDIO_CAPSTONE_AUDIO_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace audio {

struct Wave {
  int sample_rate = 0;
  std::vector<float> samples;
};

struct Feature {
  int peak_bin = 0;
  float peak_power = 0;
  float total_power = 0;
  float centroid_hz = 0;
  float high_fraction = 0;
};

struct Result {
  std::vector<float> power;
  std::vector<Feature> features;
  // Upload, Hann window, cuFFT, power, feature reduction, download.
  float milliseconds[6] = {};
};

bool ReadWave(const std::string& path, Wave* wave, std::string* error);
std::vector<float> Hann(int size);
void Reference(const std::vector<float>& input, int samples_per_clip,
               int sample_rate, int clips, int fft_size, int hop,
               const std::vector<float>& window, Result* output);

class GpuAnalyzer {
 public:
  GpuAnalyzer();
  ~GpuAnalyzer();
  GpuAnalyzer(const GpuAnalyzer&) = delete;
  GpuAnalyzer& operator=(const GpuAnalyzer&) = delete;
  bool Initialize(int samples, int rate, int fft_size, int hop, int capacity,
                  std::string* error);
  bool Process(const std::vector<float>& input, int count, Result* result,
               std::string* error);
  std::string device_name() const;
  int cufft_version() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace audio
#endif  // GPU_AUDIO_CAPSTONE_AUDIO_H_
