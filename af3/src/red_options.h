// Added by Biomni
#pragma once

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace af3red {

struct Options {
    bool enabled = false;
    double weight = 100, sigma = 2, tmin = 2, cutRmsd = .5, plddtMin = 60;
    int smooth = 10;
    bool restrict = true, fitAll = true;
    std::vector<std::string> fitChains;

    bool active() const { return enabled && weight > 0; }
};

namespace red_options_detail {

inline bool boolean(const std::string& value, bool& result) {
    if (value == "true" || value == "True" || value == "1") {
        result = true;
        return true;
    }
    if (value == "false" || value == "False" || value == "0") {
        result = false;
        return true;
    }
    return false;
}

inline bool number(const std::string& value, double& result) {
    // Decimal syntax only; strtod alone would accept whitespace and hex floats.
    std::size_t i = 0;
    if (i < value.size() && (value[i] == '+' || value[i] == '-')) ++i;
    bool digits = false;
    while (i < value.size() && value[i] >= '0' && value[i] <= '9') {
        digits = true;
        ++i;
    }
    if (i < value.size() && value[i] == '.') {
        ++i;
        while (i < value.size() && value[i] >= '0' && value[i] <= '9') {
            digits = true;
            ++i;
        }
    }
    if (!digits) return false;
    if (i < value.size() && (value[i] == 'e' || value[i] == 'E')) {
        ++i;
        if (i < value.size() && (value[i] == '+' || value[i] == '-')) ++i;
        const std::size_t exponent = i;
        while (i < value.size() && value[i] >= '0' && value[i] <= '9') ++i;
        if (i == exponent) return false;
    }
    if (i != value.size()) return false;
    errno = 0;
    char* end = nullptr;
    const double parsed = std::strtod(value.c_str(), &end);
    // Keep representable nonzero subnormals, but reject underflow to zero and overflow.
    const bool rangeError = errno == ERANGE &&
        (parsed == 0 || std::fabs(parsed) >= std::numeric_limits<double>::min());
    if (rangeError || end != value.c_str() + value.size() ||
        !std::isfinite(parsed)) return false;
    result = parsed;
    return true;
}

inline bool nonnegativeInteger(const std::string& value, int& result) {
    if (value.empty()) return false;
    int parsed = 0;
    for (char c : value) {
        if (c < '0' || c > '9') return false;
        const int digit = c - '0';
        if (parsed > (std::numeric_limits<int>::max() - digit) / 10) return false;
        parsed = parsed * 10 + digit;
    }
    result = parsed;
    return true;
}

inline bool chains(const std::string& value, std::vector<std::string>& result) {
    if (value.empty()) return false;
    std::vector<std::string> parsed;
    std::size_t start = 0;
    for (std::size_t i = 0; i <= value.size(); ++i) {
        if (i < value.size() && value[i] != ',') {
            const unsigned char c = static_cast<unsigned char>(value[i]);
            if (c <= ' ' || c == 127) return false;
            continue;
        }
        if (i == start) return false;
        parsed.push_back(value.substr(start, i - start));
        start = i + 1;
    }
    result = parsed;
    return true;
}

}  // namespace red_options_detail

// 1: recognized and valid; -1: recognized but invalid; 0: not a ReD flag.
// Invalid flags leave options unchanged. Only activation flags change enabled.
inline int parseFlag(const char* argument, Options& options, std::string& error) {
    error.clear();
    if (!argument) return 0;
    const std::string flag(argument);
    if (flag.compare(0, 2, "--") != 0) return 0;
    const std::size_t equal = flag.find('=');
    std::string name = flag.substr(2, equal == std::string::npos ?
                                      std::string::npos : equal - 2);
    for (char& c : name) if (c == '_') c = '-';
    const bool hasValue = equal != std::string::npos;
    const std::string value = hasValue ? flag.substr(equal + 1) : "";
    const bool boolFlag = name == "repulsive-bias" || name == "bias-restrict" ||
                          name == "fit-all";
    const bool numericFlag = name == "bias-weight" || name == "bias-sigma" ||
                             name == "bias-tmin" || name == "cut-rmsd" ||
                             name == "plddt-min";
    if (!boolFlag && !numericFlag && name != "no-repulsive-bias" &&
        name != "n-smooth" && name != "fit-chain") return 0;

    const auto fail = [&](const std::string& reason) {
        error = "--" + name + ": " + reason;
        return -1;
    };
    if (name == "no-repulsive-bias") {
        if (hasValue) return fail("takes no value; use --repulsive-bias=<bool>");
        options.enabled = false;
        return 1;
    }
    if (boolFlag) {
        bool parsed = true;
        if (hasValue && !red_options_detail::boolean(value, parsed))
            return fail("expected true/false/True/False/1/0");
        if (name == "repulsive-bias") options.enabled = parsed;
        else if (name == "bias-restrict") options.restrict = parsed;
        else options.fitAll = parsed;
        return 1;
    }
    if (!hasValue) return fail("requires =value");
    if (name == "n-smooth") {
        int parsed = 0;
        if (!red_options_detail::nonnegativeInteger(value, parsed))
            return fail("expected a nonnegative integer within int range");
        options.smooth = parsed;
        return 1;
    }
    if (name == "fit-chain") {
        std::vector<std::string> parsed;
        if (!red_options_detail::chains(value, parsed))
            return fail("expected nonempty comma-separated chain IDs, e.g. B,C (no whitespace)");
        options.fitChains = parsed;
        return 1;
    }
    double parsed = 0;
    if (!red_options_detail::number(value, parsed))
        return fail("expected a finite decimal number without overflow or trailing junk");
    if (name == "bias-sigma") {
        if (parsed < .1) return fail("must be >= 0.1");
        options.sigma = parsed;
    } else if (name == "plddt-min") {
        if (parsed < 0 || parsed > 100) return fail("must be in [0,100]");
        options.plddtMin = parsed;
    } else {
        if (parsed < 0) return fail("must be >= 0");
        if (name == "bias-weight") {
            options.weight = parsed;
            options.enabled = true;
        } else if (name == "bias-tmin") options.tmin = parsed;
        else options.cutRmsd = parsed;
    }
    return 1;
}

inline std::string validateRun(const Options& options, const std::string& family,
                               std::size_t seeds, int gpuWorld, bool geometric,
                               bool exponential, bool multistep, bool churn,
                               bool split, bool motif, bool customSigma,
                               bool customStep) {
    if (!options.active()) return "";
    if (family != "alphafold3" && family != "af3")
        return "AF3-ReD requires model family alphafold3 (af3)";
    if (seeds < 2) return "AF3-ReD requires at least two seeds; use --seeds=1,2";
    if (gpuWorld != 1) return "AF3-ReD requires exactly one GPU (gpuWorld == 1)";
    if (geometric) return "AF3-ReD does not support a geometric schedule; use --schedule=karras";
    if (exponential) return "AF3-ReD does not support exponential updates; use --update=euler";
    if (multistep) return "AF3-ReD does not support multistep updates; use --update=euler";
    if (!churn) return "AF3-ReD requires churn; remove --no-churn";
    if (split) return "AF3-ReD does not support split diffusion";
    if (motif) return "AF3-ReD does not support motif constraints";
    if (customSigma) return "AF3-ReD does not support custom sigma schedules";
    if (customStep) return "AF3-ReD does not support custom step sizes";
    if (!options.fitAll && options.fitChains.empty())
        return "AF3-ReD with --fit-all=false requires nonempty --fit-chain=B,C";
    return "";
}

}  // namespace af3red
