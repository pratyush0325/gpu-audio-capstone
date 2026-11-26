#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>

#include "audio.h"

namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

struct Options {
  std::string input = "data/audio", output = "artifacts/manual";
  int fft = 2048, hop = 1024, batch = 16, repeats = 3, samples = 8, limit = 0;
};
struct Errors {
  double relative_power = 0, centroid_hz = 0;
  int peak_bins = 0;
};

bool Integer(const std::string& text, int maximum, int* number) {
  if (text.empty() || text.size() > 7 ||
      text.find_first_not_of("0123456789") != std::string::npos)
    return false;
  const long value = std::strtol(text.c_str(), nullptr, 10);
  if (value < 1 || value > maximum) return false;
  *number = value;
  return true;
}
bool Parse(int argc, char** argv, Options* options) {
  for (int i = 1; i < argc; i += 2) {
    if (i + 1 >= argc) return false;
    const std::string key(argv[i]), value(argv[i + 1]);
    if (key == "--input")
      options->input = value;
    else if (key == "--output")
      options->output = value;
    else if (key == "--fft-size") {
      if (!Integer(value, 8192, &options->fft)) return false;
    } else if (key == "--hop") {
      if (!Integer(value, 8192, &options->hop)) return false;
    } else if (key == "--batch") {
      if (!Integer(value, 128, &options->batch)) return false;
    } else if (key == "--repeats") {
      if (!Integer(value, 20, &options->repeats)) return false;
    } else if (key == "--samples") {
      if (!Integer(value, 32, &options->samples)) return false;
    } else if (key == "--limit") {
      if (!Integer(value, 100000, &options->limit)) return false;
    } else
      return false;
  }
  return options->fft >= 64 && !(options->fft & (options->fft - 1)) &&
         options->hop <= options->fft;
}
std::string Quote(const std::string& value) {
  std::string result = "\"";
  for (char character : value) {
    if (character == '"') result += '"';
    result += character;
  }
  return result + '"';
}
double Ms(Clock::time_point begin) {
  return std::chrono::duration<double, std::milli>(Clock::now() - begin)
      .count();
}

bool Validate(const audio::Result& gpu, const audio::Result& cpu, int bins,
              Errors* errors) {
  if (gpu.power.size() != cpu.power.size() ||
      gpu.features.size() != cpu.features.size())
    return false;
  for (size_t frame = 0; frame < cpu.features.size(); ++frame) {
    double maximum = 0, difference = 0;
    for (int bin = 0; bin < bins; ++bin) {
      const size_t index = frame * bins + bin;
      if (!std::isfinite(gpu.power[index])) return false;
      maximum = std::max(maximum, static_cast<double>(cpu.power[index]));
      difference = std::max(
          difference,
          std::abs(static_cast<double>(gpu.power[index]) - cpu.power[index]));
    }
    errors->relative_power =
        std::max(errors->relative_power, difference / std::max(maximum, 1e-20));
    const auto& a = gpu.features[frame];
    const auto& b = cpu.features[frame];
    if (!std::isfinite(a.centroid_hz) || !std::isfinite(a.high_fraction) ||
        std::abs(a.high_fraction - b.high_fraction) > 0.0001)
      return false;
    errors->centroid_hz =
        std::max(errors->centroid_hz,
                 std::abs(static_cast<double>(a.centroid_hz) - b.centroid_hz));
    errors->peak_bins =
        std::max(errors->peak_bins, std::abs(a.peak_bin - b.peak_bin));
  }
  return errors->relative_power <= 0.0005 && errors->centroid_hz <= 0.5 &&
         errors->peak_bins <= 1;
}

bool SaveSample(const fs::path& folder, size_t clip,
                const audio::Result& result, size_t local, int frames,
                int bins) {
  std::ofstream output(folder / (std::to_string(clip) + "_power.f32"),
                       std::ios::binary);
  output.write(reinterpret_cast<const char*>(result.power.data() +
                                             local * frames * bins),
               static_cast<std::streamsize>(frames) * bins * sizeof(float));
  output.close();
  return static_cast<bool>(output);
}

int Run(const Options& options) {
  std::error_code code;
  std::vector<fs::path> files;
  fs::directory_iterator iterator(options.input, code), end;
  if (code) {
    std::cerr << "Cannot open input directory\n";
    return 1;
  }
  for (; iterator != end; iterator.increment(code)) {
    if (code) break;
    if (iterator->is_regular_file(code) &&
        iterator->path().extension() == ".wav")
      files.push_back(iterator->path());
  }
  if (code || files.empty()) {
    std::cerr << "No readable WAV files\n";
    return 1;
  }
  std::sort(files.begin(), files.end());
  if (options.limit && files.size() > static_cast<size_t>(options.limit))
    files.resize(options.limit);
  const fs::path output(options.output);
  fs::create_directories(output / "samples", code);
  if (code || fs::exists(output / "frames.csv") ||
      fs::exists(output / "summary.json")) {
    std::cerr << "Choose a fresh output directory\n";
    return 1;
  }
  audio::Wave first;
  std::string error;
  if (!audio::ReadWave(files[0].string(), &first, &error)) {
    std::cerr << error << '\n';
    return 1;
  }
  const int samples = first.samples.size(), rate = first.sample_rate;
  if (samples < options.fft) {
    std::cerr << "Clip is shorter than the FFT window\n";
    return 1;
  }
  const int per_clip = 1 + (samples - options.fft) / options.hop;
  const int bins = options.fft / 2 + 1;
  audio::GpuAnalyzer gpu;
  if (!gpu.Initialize(samples, rate, options.fft, options.hop, options.batch,
                      &error)) {
    std::cerr << error << "\nCUDA/cuFFT execution is mandatory.\n";
    return 1;
  }
  std::ofstream frames(output / "frames.csv"), clips(output / "clips.csv"),
      batches(output / "batches.csv");
  if (!frames || !clips || !batches) {
    std::cerr << "Cannot create evidence files\n";
    return 1;
  }
  frames << "clip_index,filename,frame,time_seconds,peak_hz,centroid_hz,high_"
            "fraction,total_power\n";
  clips << "clip_index,filename,frames,mean_peak_hz,mean_centroid_hz,sample_"
           "index\n";
  batches << "batch,clips,frames,upload_ms,window_ms,fft_ms,power_ms,reduce_ms,"
             "download_ms,cpu_reference_ms\n";
  frames << std::setprecision(9);
  clips << std::setprecision(9);
  batches << std::setprecision(9);
  double totals[6] = {}, cpu_total = 0;
  Errors errors;
  const auto begin = Clock::now();
  const auto window = audio::Hann(options.fft);
  size_t batch_id = 0;
  std::cout << "Backend: CUDA + cuFFT\nGPU: " << gpu.device_name()
            << "\nClips: " << files.size() << "; FFT size: " << options.fft
            << "; frames/clip: " << per_clip << "; batch: " << options.batch
            << '\n';
  for (size_t start = 0; start < files.size();
       start += options.batch, ++batch_id) {
    const int count =
        std::min(static_cast<size_t>(options.batch), files.size() - start);
    std::vector<float> input;
    input.reserve(static_cast<size_t>(count) * samples);
    for (int local = 0; local < count; ++local) {
      audio::Wave wave;
      if (!audio::ReadWave(files[start + local].string(), &wave, &error) ||
          wave.sample_rate != rate ||
          wave.samples.size() != static_cast<size_t>(samples)) {
        std::cerr << "Input rate/length mismatch: " << files[start + local]
                  << ' ' << error << '\n';
        return 1;
      }
      input.insert(input.end(), wave.samples.begin(), wave.samples.end());
    }
    audio::Result reference, result;
    const auto cpu_begin = Clock::now();
    audio::Reference(input, samples, rate, count, options.fft, options.hop,
                     window, &reference);
    const double cpu_ms = Ms(cpu_begin);
    if (start == 0 && !gpu.Process(input, count, &result, &error)) {
      std::cerr << error << '\n';
      return 1;
    }
    double average[6] = {};
    for (int repeat = 0; repeat < options.repeats; ++repeat) {
      if (!gpu.Process(input, count, &result, &error) ||
          !Validate(result, reference, bins, &errors)) {
        std::cerr << "GPU validation failed: " << error
                  << " power=" << errors.relative_power
                  << " centroid=" << errors.centroid_hz
                  << " peak=" << errors.peak_bins << '\n';
        return 1;
      }
      for (int stage = 0; stage < 6; ++stage)
        average[stage] += result.milliseconds[stage] / options.repeats;
    }
    for (int local = 0; local < count; ++local) {
      const size_t index = start + local;
      double peak_sum = 0, centroid_sum = 0;
      for (int frame = 0; frame < per_clip; ++frame) {
        const auto& feature = result.features[local * per_clip + frame];
        const double hz =
            static_cast<double>(feature.peak_bin) * rate / options.fft;
        peak_sum += hz;
        centroid_sum += feature.centroid_hz;
        frames << index << ',' << Quote(files[index].filename().string()) << ','
               << frame << ','
               << static_cast<double>(frame) * options.hop / rate << ',' << hz
               << ',' << feature.centroid_hz << ',' << feature.high_fraction
               << ',' << feature.total_power << '\n';
      }
      const bool sample = index < static_cast<size_t>(options.samples);
      clips << index << ',' << Quote(files[index].filename().string()) << ','
            << per_clip << ',' << peak_sum / per_clip << ','
            << centroid_sum / per_clip << ','
            << (sample ? static_cast<int>(index) : -1) << '\n';
      if (sample && !SaveSample(output / "samples", index, result, local,
                                per_clip, bins)) {
        std::cerr << "Cannot save sample spectrum\n";
        return 1;
      }
    }
    batches << batch_id << ',' << count << ',' << count * per_clip;
    for (int stage = 0; stage < 6; ++stage) {
      batches << ',' << average[stage];
      totals[stage] += average[stage];
    }
    batches << ',' << cpu_ms << '\n';
    cpu_total += cpu_ms;
    std::cout << "Batch " << batch_id << ": validated " << count * per_clip
              << " frames across " << options.repeats << " timed trials\n";
  }
  const double wall_ms = Ms(begin);
  frames.close();
  clips.close();
  batches.close();
  if (!frames || !clips || !batches) {
    std::cerr << "Evidence write failed\n";
    return 1;
  }
  std::ofstream summary(output / "summary.json");
  summary << std::setprecision(12)
          << "{\n\"status\":\"passed\",\"backend\":\"CUDA+cuFFT\",\n"
          << "\"device\":\"" << gpu.device_name()
          << "\",\"cufft_version\":" << gpu.cufft_version() << ",\n"
          << "\"clips\":" << files.size()
          << ",\"frames\":" << files.size() * per_clip << ','
          << "\"samples_per_clip\":" << samples << ",\"sample_rate\":" << rate
          << ",\n"
          << "\"fft_size\":" << options.fft << ",\"hop\":" << options.hop << ','
          << "\"batch_capacity\":" << options.batch
          << ",\"batches\":" << batch_id << ','
          << "\"repeats\":" << options.repeats << ",\n"
          << "\"max_relative_power_error\":" << errors.relative_power << ','
          << "\"max_centroid_error_hz\":" << errors.centroid_hz << ','
          << "\"max_peak_error_bins\":" << errors.peak_bins << ",\n";
  const char* names[] = {"upload_ms", "window_ms", "fft_ms",
                         "power_ms",  "reduce_ms", "download_ms"};
  for (int i = 0; i < 6; ++i)
    summary << '"' << names[i] << "\":" << totals[i] << ",\n";
  summary << "\"cpu_reference_ms\":" << cpu_total
          << ",\"loop_wall_ms\":" << wall_ms << "\n}\n";
  summary.close();
  if (!summary) return 1;
  std::cout << "PASS: " << files.size() << " clips, " << files.size() * per_clip
            << " unique frames validated. Evidence: " << output << '\n';
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--help") {
    std::cout << "Usage: audio_analyzer [--input DIR] [--output NEW_DIR] "
                 "[--fft-size 64..8192] "
                 "[--hop N] [--batch 1..128] [--repeats 1..20] [--samples "
                 "1..32] [--limit N]\n"
                 "Input: equal-length mono PCM16 WAVs at one sample rate. "
                 "CUDA/cuFFT required.\n";
    return 0;
  }
  Options options;
  if (!Parse(argc, argv, &options)) {
    std::cerr << "Invalid arguments; use --help\n";
    return 1;
  }
  return Run(options);
}
