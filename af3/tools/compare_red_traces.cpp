// Added by Biomni.
// Standalone numeric trace comparison; no structural/biological validation.
// Build: g++ -std=c++17 -O2 compare_red_traces.cpp -o compare_red_traces
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

namespace {

struct Options {
    fs::path reference;
    fs::path candidate;
    double atol = 2e-5;
    double rtol = 2e-5;
    bool all = false;
};

void usage(std::ostream& out) {
    out << "Numeric trace comparison (not structural/biological validation).\n"
        << "Usage: compare_red_traces --reference=DIR --candidate=DIR"
           " [--atol=2e-5] [--rtol=2e-5] [--all]\n"
        << "Compare flat little-endian .f32 and .u32 files; ignore metadata.\n"
        << "f32: abs(candidate-reference) <= atol + rtol*abs(reference).\n"
        << "u32: exact integer equality, independent of tolerances.\n"
        << "--all reports every divergent file; otherwise stop at the first"
           " divergent filename in lexicographic order.\n"
        << "Exit status: 0 match, 1 invalid/different trace data,"
           " 2 arguments or I/O error.\n";
}

double tolerance(const std::string& text) {
    // Validate decimal syntax explicitly: strtod alone accepts whitespace,
    // hexadecimal values, infinity and NaN.
    std::size_t pos = 0;
    if (pos < text.size() && (text[pos] == '+' || text[pos] == '-')) ++pos;
    auto digits = [&]() {
        const std::size_t start = pos;
        while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') ++pos;
        return pos != start;
    };
    bool has_digits = digits();
    if (pos < text.size() && text[pos] == '.') {
        ++pos;
        has_digits = digits() || has_digits;
    }
    if (!has_digits) throw std::invalid_argument("invalid tolerance: " + text);
    if (pos < text.size() && (text[pos] == 'e' || text[pos] == 'E')) {
        ++pos;
        if (pos < text.size() && (text[pos] == '+' || text[pos] == '-')) ++pos;
        if (!digits()) throw std::invalid_argument("invalid tolerance: " + text);
    }
    if (pos != text.size()) throw std::invalid_argument("invalid tolerance: " + text);
    errno = 0;
    char* end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (end != text.c_str() + text.size() || errno == ERANGE ||
        !std::isfinite(value) || value < 0) {
        throw std::invalid_argument("tolerance must be finite and nonnegative: " + text);
    }
    return value;
}

Options parse_options(int argc, char** argv) {
    Options options;
    std::set<std::string> seen;
    for (int i = 1; i < argc; ++i) {
        const std::string argument(argv[i]);
        const auto separator = argument.find('=');
        const std::string key = argument.substr(0, separator);
        if (key != "--reference" && key != "--candidate" &&
            key != "--atol" && key != "--rtol" && argument != "--all") {
            throw std::invalid_argument("unknown argument: " + argument);
        }
        if (!seen.insert(key).second)
            throw std::invalid_argument("duplicate argument: " + key);
        if (argument == "--all") {
            options.all = true;
            continue;
        }
        if (separator == std::string::npos || separator + 1 == argument.size())
            throw std::invalid_argument("expected nonempty " + key + "=VALUE");
        const std::string value = argument.substr(separator + 1);
        if (key == "--reference") options.reference = value;
        else if (key == "--candidate") options.candidate = value;
        else if (key == "--atol") options.atol = tolerance(value);
        else options.rtol = tolerance(value);
    }
    if (options.reference.empty() || options.candidate.empty())
        throw std::invalid_argument("--reference and --candidate are required");
    return options;
}

std::set<std::string> trace_files(const fs::path& directory) {
    if (!fs::is_directory(directory))
        throw std::runtime_error("not a directory: " + directory.string());
    std::set<std::string> files;
    for (const auto& entry : fs::directory_iterator(directory)) {
        const auto extension = entry.path().extension();
        if (extension != ".f32" && extension != ".u32") continue;
        if (!entry.is_regular_file())
            throw std::runtime_error("trace is not a regular file: " + entry.path().string());
        files.insert(entry.path().filename().string());
    }
    return files;
}

std::uint32_t little_endian_u32(const unsigned char* bytes) {
    return static_cast<std::uint32_t>(bytes[0]) |
           (static_cast<std::uint32_t>(bytes[1]) << 8) |
           (static_cast<std::uint32_t>(bytes[2]) << 16) |
           (static_cast<std::uint32_t>(bytes[3]) << 24);
}

float as_float(std::uint32_t bits) {
    static_assert(sizeof(float) == sizeof(bits) &&
                  std::numeric_limits<float>::is_iec559,
                  "IEEE-754 binary32 float is required");
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

template <typename T>
std::string number(T value) {
    std::ostringstream out;
    out << std::setprecision(std::numeric_limits<long double>::max_digits10) << value;
    return out.str();
}

void read_exact(std::ifstream& input, unsigned char* buffer, std::size_t count,
                const fs::path& path) {
    input.read(reinterpret_cast<char*>(buffer), static_cast<std::streamsize>(count));
    if (input.gcount() != static_cast<std::streamsize>(count) || input.bad())
        throw std::runtime_error("short read or I/O error: " + path.string());
}

bool compare_file(const fs::path& reference, const fs::path& candidate,
                  const std::string& filename, const Options& options) {
    const auto ref_bytes = fs::file_size(reference);
    const auto cand_bytes = fs::file_size(candidate);
    auto size_failure = [&](const char* reason) {
        std::cout << "FAIL file=" << std::quoted(filename) << " reason=" << reason
                  << " reference_bytes=" << ref_bytes << " candidate_bytes=" << cand_bytes
                  << " first_flat_index=n/a maxabs=n/a\n";
        return false;
    };
    if (ref_bytes % 4 != 0 || cand_bytes % 4 != 0)
        return size_failure("malformed_size_not_multiple_of_4");
    if (ref_bytes == 0 || cand_bytes == 0) return size_failure("empty_trace");
    if (ref_bytes != cand_bytes) return size_failure("length_mismatch");
    std::ifstream ref_input(reference, std::ios::binary);
    std::ifstream cand_input(candidate, std::ios::binary);
    if (!ref_input || !cand_input)
        throw std::runtime_error("cannot open trace: " + filename);

    constexpr std::size_t chunk_bytes = 64 * 1024;
    std::array<unsigned char, chunk_bytes> ref_buffer{}, cand_buffer{};
    const bool integer = reference.extension() == ".u32";
    std::uintmax_t first_index = 0, mismatches = 0, nonfinite = 0;
    long double maxabs = 0;
    std::string first_ref, first_cand, first_reason;
    for (std::uintmax_t offset = 0; offset < ref_bytes;) {
        const auto count = static_cast<std::size_t>(
            std::min<std::uintmax_t>(chunk_bytes, ref_bytes - offset));
        read_exact(ref_input, ref_buffer.data(), count, reference);
        read_exact(cand_input, cand_buffer.data(), count, candidate);
        for (std::size_t j = 0; j < count; j += 4) {
            const auto ref_bits = little_endian_u32(ref_buffer.data() + j);
            const auto cand_bits = little_endian_u32(cand_buffer.data() + j);
            long double ref_value, cand_value;
            bool finite = true;
            if (integer) {
                ref_value = ref_bits;
                cand_value = cand_bits;
            } else {
                ref_value = as_float(ref_bits);
                cand_value = as_float(cand_bits);
                finite = std::isfinite(ref_value) && std::isfinite(cand_value);
            }
            bool mismatch;
            if (!finite) {
                ++nonfinite;
                mismatch = true;
            } else {
                const long double absolute = std::fabs(cand_value - ref_value);
                maxabs = std::max(maxabs, absolute);
                mismatch = integer ? ref_bits != cand_bits :
                    absolute > static_cast<long double>(options.atol) +
                                   static_cast<long double>(options.rtol) * std::fabs(ref_value);
            }
            if (mismatch) {
                if (mismatches == 0) {
                    first_index = (offset + j) / 4;
                    first_ref = number(ref_value);
                    first_cand = number(cand_value);
                    first_reason = !finite ? "nonfinite_f32" :
                                   integer ? "integer_mismatch" : "tolerance_mismatch";
                }
                ++mismatches;
            }
        }
        offset += count;
    }
    // Detect growth as well as short reads: never silently truncate a file.
    const auto ref_next = ref_input.peek();
    const auto cand_next = cand_input.peek();
    if (ref_next != std::char_traits<char>::eof() ||
        cand_next != std::char_traits<char>::eof() ||
        ref_input.bad() || cand_input.bad())
        throw std::runtime_error("trace changed size or I/O error: " + filename);
    if (mismatches == 0) return true;
    std::cout << "FAIL file=" << std::quoted(filename) << " reason=" << first_reason
              << " first_flat_index=" << first_index
              << " reference=" << first_ref << " candidate=" << first_cand
              << " maxabs=" << number(maxabs) << " mismatches=" << mismatches
              << " nonfinite_pairs=" << nonfinite << " elements=" << ref_bytes / 4 << '\n';
    return false;
}

int compare(const Options& options) {
    std::cout << "Numeric trace comparison only; not structural/biological validation.\n"
              << "atol=" << number(options.atol) << " rtol=" << number(options.rtol)
              << " relative_to=reference; maxabs uses finite pairs only.\n";
    const auto reference = trace_files(options.reference);
    const auto candidate = trace_files(options.candidate);
    if (reference.empty() || candidate.empty()) {
        std::cout << "FAIL reason=empty_trace_directory reference_files=" << reference.size()
                  << " candidate_files=" << candidate.size() << '\n';
        return 1;
    }
    std::set<std::string> filenames(reference);
    filenames.insert(candidate.begin(), candidate.end());
    std::size_t failures = 0;
    for (const auto& filename : filenames) {
        bool match = false;
        if (!reference.count(filename) || !candidate.count(filename)) {
            std::cout << "FAIL file=" << std::quoted(filename)
                      << " reason=missing_in_"
                      << (reference.count(filename) ? "candidate" : "reference")
                      << " first_flat_index=n/a maxabs=n/a\n";
        } else {
            match = compare_file(options.reference / filename, options.candidate / filename,
                                 filename, options);
        }
        if (!match && ++failures && !options.all) break;
    }
    if (failures) {
        std::cout << "FAIL numeric trace comparison: divergent_files_reported=" << failures << '\n';
        return 1;
    }
    std::cout << "PASS numeric trace comparison: files=" << filenames.size() << '\n';
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        usage(std::cout);
        return 0;
    }
    Options options;
    try {
        options = parse_options(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "Numeric trace comparison argument error: " << error.what() << '\n';
        usage(std::cerr);
        return 2;
    }
    try {
        return compare(options);
    } catch (const std::exception& error) {
        std::cerr << "Numeric trace comparison I/O error: " << error.what() << '\n';
        return 2;
    }
}
