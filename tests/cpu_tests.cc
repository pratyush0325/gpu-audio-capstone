#include <cmath>
#include <complex>
#include <iostream>
#include <random>

#include "audio.h"

int main() {
  constexpr double kPi = 3.14159265358979323846;
  std::mt19937 random(42);
  for (int size : {64, 128, 256}) {
    std::vector<float> input(size);
    for (float& value : input)
      value = (static_cast<int>(random() % 2001) - 1000) / 1000.0f;
    const auto window = audio::Hann(size);
    audio::Result result;
    audio::Reference(input, size, 16000, 1, size, size / 2, window, &result);
    for (int bin = 0; bin <= size / 2; ++bin) {
      std::complex<double> sum(0, 0);
      for (int i = 0; i < size; ++i)
        sum += static_cast<double>(input[i]) * window[i] *
               std::polar(1.0, -2 * kPi * bin * i / size);
      const double expected = std::norm(sum) / (size * size);
      if (std::abs(result.power[bin] - expected) > 1e-7) {
        std::cerr << "CPU FFT differs from independent direct DFT\n";
        return 1;
      }
    }
  }
  std::vector<float> tone(4096);
  for (int i = 0; i < 4096; ++i)
    tone[i] = 0.5 * std::sin(2 * kPi * 1000 * i / 16000);
  audio::Result result;
  audio::Reference(tone, 4096, 16000, 1, 2048, 1024, audio::Hann(2048),
                   &result);
  if (result.features.size() != 3) return 1;
  for (const auto& feature : result.features)
    if (feature.peak_bin != 128 || std::abs(feature.centroid_hz - 1000) > 0.1)
      return 1;
  std::fill(tone.begin(), tone.end(), 0);
  audio::Reference(tone, 4096, 16000, 1, 2048, 1024, audio::Hann(2048),
                   &result);
  for (const auto& feature : result.features)
    if (feature.peak_bin != 0 || feature.centroid_hz != 0) return 1;
  std::cout
      << "PASS: independent DFT, 1-kHz tone, framing and silence fixtures\n";
  return 0;
}
