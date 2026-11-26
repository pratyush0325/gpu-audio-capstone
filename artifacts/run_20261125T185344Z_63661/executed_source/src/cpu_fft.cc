#include "audio.h"

#include <algorithm>
#include <cmath>
#include <complex>

namespace audio {
namespace {

constexpr double kPi = 3.14159265358979323846;

void Fft(std::vector<std::complex<double>>* values) {
  const int size = values->size();
  for (int i = 1, reverse = 0; i < size; ++i) {
    int bit = size >> 1;
    for (; reverse & bit; bit >>= 1) reverse ^= bit;
    reverse ^= bit;
    if (i < reverse) std::swap((*values)[i], (*values)[reverse]);
  }
  for (int width = 2; width <= size; width *= 2) {
    const std::complex<double> step = std::polar(1.0, -2 * kPi / width);
    for (int start = 0; start < size; start += width) {
      std::complex<double> weight(1, 0);
      for (int offset = 0; offset < width / 2; ++offset) {
        const auto left = (*values)[start + offset];
        const auto right = weight * (*values)[start + offset + width / 2];
        (*values)[start + offset] = left + right;
        (*values)[start + offset + width / 2] = left - right;
        weight *= step;
      }
    }
  }
}

}  // namespace

std::vector<float> Hann(int size) {
  std::vector<float> result(size);
  for (int i = 0; i < size; ++i)
    result[i] = 0.5 - 0.5 * std::cos(2 * kPi * i / (size - 1));
  return result;
}

void Reference(const std::vector<float>& input, int samples_per_clip,
               int sample_rate, int clips, int fft_size, int hop,
               const std::vector<float>& window, Result* output) {
  const int per_clip = 1 + (samples_per_clip - fft_size) / hop;
  const int bins = fft_size / 2 + 1;
  output->power.resize(static_cast<size_t>(clips) * per_clip * bins);
  output->features.resize(clips * per_clip);
  std::vector<std::complex<double>> values(fft_size);
  for (int frame = 0; frame < clips * per_clip; ++frame) {
    const size_t start = static_cast<size_t>(frame / per_clip) * samples_per_clip +
                         (frame % per_clip) * hop;
    for (int i = 0; i < fft_size; ++i)
      values[i] = static_cast<double>(input[start + i]) * window[i];
    Fft(&values);
    Feature feature;
    double total = 0, weighted = 0, high = 0;
    for (int bin = 0; bin < bins; ++bin) {
      const float power = std::norm(values[bin]) / (fft_size * fft_size);
      output->power[static_cast<size_t>(frame) * bins + bin] = power;
      if (bin == 0) continue;  // Exclude DC from spectral features.
      if (power > feature.peak_power) {
        feature.peak_power = power;
        feature.peak_bin = bin;
      }
      total += power;
      weighted += power * bin;
      if (static_cast<double>(bin) * sample_rate / fft_size >= 4000) high += power;
    }
    feature.total_power = total;
    if (total > 0) {
      feature.centroid_hz = weighted / total * sample_rate / fft_size;
      feature.high_fraction = high / total;
    }
    output->features[frame] = feature;
  }
}

}  // namespace audio
