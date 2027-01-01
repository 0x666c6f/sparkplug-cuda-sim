#include <rounding.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) return 2;
  const bool signed_conversion = argc == 3;
  if (signed_conversion && std::string_view(argv[2]) != "--signed-conversion") return 2;
  std::ifstream input(argv[1]);
  if (!input) return 2;

  constexpr std::array modes{"rd", "ru", "rn", "rz"};
  std::array<unsigned, modes.size()> differences{};
  unsigned total = 0;
  for (unsigned row = 0; row < 12; ++row) {
    std::string source;
    std::uint64_t raw;
    std::array<std::uint64_t, modes.size()> unsigned_reference{}, signed_reference{};
    if (!(input >> source >> std::hex >> raw)) return 2;
    for (auto& word : unsigned_reference)
      if (!(input >> word)) return 2;
    for (auto& word : signed_reference)
      if (!(input >> word)) return 2;

    double value;
    static_assert(sizeof(value) == sizeof(raw));
    std::memcpy(&value, &raw, sizeof(value));
    const auto actual = signed_conversion
        ? std::array{static_cast<std::uint64_t>(__double2ll_rd(value)),
                     static_cast<std::uint64_t>(__double2ll_ru(value)),
                     static_cast<std::uint64_t>(__double2ll_rn(value)),
                     static_cast<std::uint64_t>(__double2ll_rz(value))}
        : std::array<std::uint64_t, modes.size()>{__double2ull_rd(value), __double2ull_ru(value),
                                                  __double2ull_rn(value), __double2ull_rz(value)};
    const auto& expected = signed_conversion ? signed_reference : unsigned_reference;
    for (std::size_t mode = 0; mode < modes.size(); ++mode) {
      if (actual[mode] != expected[mode]) {
        std::cerr << source << " input " << std::hex << raw << " mode " << modes[mode]
                  << " got " << actual[mode] << ", expected " << expected[mode] << '\n';
        return 2;
      }
      differences[mode] += actual[mode] != unsigned_reference[mode];
      total += actual[mode] != unsigned_reference[mode];
    }
  }
  input >> std::ws;
  if (!input.eof()) return 2;
  std::cout << "differences rd " << differences[0] << "/12, ru " << differences[1]
            << "/12, rn " << differences[2] << "/12, rz " << differences[3] << "/12\n";
  return total != 0 ? 1 : 0;
}
