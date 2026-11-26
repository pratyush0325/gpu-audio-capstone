#include "audio.h"

#include <fstream>
#include <iterator>

namespace audio {
namespace {

uint16_t U16(const uint8_t* data) {
  return data[0] | (static_cast<uint16_t>(data[1]) << 8);
}
uint32_t U32(const uint8_t* data) {
  return U16(data) | (static_cast<uint32_t>(U16(data + 2)) << 16);
}
bool Tag(const uint8_t* data, const char* text) {
  for (int i = 0; i < 4; ++i) if (data[i] != text[i]) return false;
  return true;
}

}  // namespace

bool ReadWave(const std::string& path, Wave* wave, std::string* error) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream || stream.tellg() < 44 || stream.tellg() > 100000000) {
    *error = "Unreadable WAV or unsupported file size: " + path;
    return false;
  }
  const size_t size = static_cast<size_t>(stream.tellg());
  stream.seekg(0);
  std::vector<uint8_t> bytes(size);
  stream.read(reinterpret_cast<char*>(bytes.data()), size);
  if (!stream || !Tag(bytes.data(), "RIFF") ||
      !Tag(bytes.data() + 8, "WAVE") || U32(bytes.data() + 4) != size - 8) {
    *error = "Invalid RIFF/WAVE: " + path;
    return false;
  }
  int format = 0, channels = 0, bits = 0;
  const uint8_t* data = nullptr;
  size_t data_size = 0;
  for (size_t offset = 12; offset + 8 <= size;) {
    const uint8_t* chunk = bytes.data() + offset;
    const size_t length = U32(chunk + 4);
    if (length > size - offset - 8) {
      *error = "Truncated WAV chunk: " + path;
      return false;
    }
    if (Tag(chunk, "fmt ") && length >= 16) {
      format = U16(chunk + 8);
      channels = U16(chunk + 10);
      wave->sample_rate = U32(chunk + 12);
      bits = U16(chunk + 22);
    } else if (Tag(chunk, "data")) {
      data = chunk + 8;
      data_size = length;
    }
    offset += 8 + length + length % 2;
  }
  if (format != 1 || channels != 1 || bits != 16 || !data ||
      data_size == 0 || data_size % 2 || wave->sample_rate < 8000 ||
      wave->sample_rate > 96000) {
    *error = "Expected mono PCM16 WAV, rate 8000..96000: " + path;
    return false;
  }
  wave->samples.resize(data_size / 2);
  for (size_t i = 0; i < wave->samples.size(); ++i) {
    const uint16_t value = U16(data + 2 * i);
    const int signed_value = value >= 32768 ? static_cast<int>(value) - 65536
                                          : value;
    wave->samples[i] = signed_value / 32768.0f;
  }
  return true;
}

}  // namespace audio
