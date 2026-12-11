// Added by Biomni
#include "../src/red_options.h"

#include <cassert>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using af3red::Options;

static bool same(const Options& a, const Options& b) {
    return a.enabled == b.enabled && a.weight == b.weight && a.sigma == b.sigma &&
           a.tmin == b.tmin && a.cutRmsd == b.cutRmsd && a.plddtMin == b.plddtMin &&
           a.smooth == b.smooth && a.restrict == b.restrict &&
           a.fitAll == b.fitAll && a.fitChains == b.fitChains;
}

static void valid(Options& o, const std::string& flag) {
    std::string error = "stale error";
    assert(af3red::parseFlag(flag.c_str(), o, error) == 1);
    assert(error.empty());
}

static void invalid(Options& o, const std::string& flag) {
    const Options before = o;
    std::string error;
    assert(af3red::parseFlag(flag.c_str(), o, error) == -1);
    assert(!error.empty());
    assert(error.find("--") == 0);
    assert(same(before, o));
}

struct Run {
    std::string family = "alphafold3";
    std::size_t seeds = 2;
    int gpuWorld = 1;
    bool geometric = false, exponential = false, multistep = false, churn = true;
    bool split = false, motif = false, customSigma = false, customStep = false;

    std::string validate(const Options& o) const {
        return af3red::validateRun(o, family, seeds, gpuWorld, geometric, exponential,
                                  multistep, churn, split, motif, customSigma, customStep);
    }
};

static void defaults() {
    const Options o;
    assert(!o.enabled && !o.active());
    assert(o.weight == 100 && o.sigma == 2 && o.tmin == 2 && o.cutRmsd == .5);
    assert(o.plddtMin == 60 && o.smooth == 10 && o.restrict && o.fitAll);
    assert(o.fitChains.empty());
}

static void parsing() {
    Options o;
    valid(o, "--repulsive-bias");
    assert(o.enabled && o.active());
    valid(o, "--no-repulsive-bias");
    assert(!o.enabled && !o.active());
    for (const std::string flag : {"repulsive-bias", "bias-restrict", "fit-all"}) {
        for (const std::string value : {"true", "True", "1", "false", "False", "0"}) {
            valid(o, "--" + flag + "=" + value);
            const bool expected = value == "true" || value == "True" || value == "1";
            assert((flag == "repulsive-bias" ? o.enabled :
                    flag == "bias-restrict" ? o.restrict : o.fitAll) == expected);
        }
    }
    valid(o, "--bias-restrict");
    valid(o, "--fit-all");
    assert(o.restrict && o.fitAll);
    valid(o, "--bias-weight=0");
    assert(o.enabled && o.weight == 0 && !o.active());
    valid(o, "--bias-weight=+1.25e2");
    assert(o.active() && o.weight == 125);
    valid(o, "--repulsive-bias=False");
    valid(o, "--bias-sigma=.1");
    valid(o, "--bias-tmin=0");
    valid(o, "--cut-rmsd=0.");
    valid(o, "--plddt-min=0");
    valid(o, "--plddt-min=100");
    valid(o, "--n-smooth=0");
    valid(o, "--fit-chain=B,C");
    assert(!o.active() && !o.enabled);
    assert(o.sigma == .1 && o.tmin == 0 && o.cutRmsd == 0 && o.plddtMin == 100);
    assert(o.smooth == 0 && o.fitChains == std::vector<std::string>({"B", "C"}));
    valid(o, "--fit-chain=AA");
    assert(o.fitChains == std::vector<std::string>({"AA"}));
    valid(o, "--n-smooth=" + std::to_string(std::numeric_limits<int>::max()));
    assert(o.smooth == std::numeric_limits<int>::max());
    valid(o, "--bias-weight=1.7976931348623157e308");
    assert(o.weight == std::numeric_limits<double>::max());
    valid(o, "--bias-weight=1e-310");
    assert(o.weight > 0 && o.weight < std::numeric_limits<double>::min() && o.active());
    valid(o, "--no-repulsive-bias");
    for (const std::string flag : {"--bias-sigma=3", "--bias-tmin=4", "--cut-rmsd=.7",
                                  "--plddt-min=70", "--n-smooth=1000000",
                                  "--bias-restrict=false", "--fit-all=false",
                                  "--fit-chain=A"}) {
        valid(o, flag);
        assert(!o.enabled && !o.active());
    }
    Options canonical, aliases;
    for (const std::string flag : {"--repulsive-bias=true", "--bias-weight=123",
                                  "--bias-sigma=3", "--bias-tmin=4", "--bias-restrict=0",
                                  "--cut-rmsd=.7", "--plddt-min=75", "--n-smooth=13",
                                  "--fit-all=False", "--fit-chain=B,C",
                                  "--no-repulsive-bias", "--repulsive-bias"}) {
        std::string alias = flag;
        for (std::size_t i = 2; i < alias.size() && alias[i] != '='; ++i)
            if (alias[i] == '-') alias[i] = '_';
        valid(canonical, flag);
        valid(aliases, alias);
        assert(same(canonical, aliases));
    }
    std::string error = "stale error";
    const Options before = o;
    const char* unknownFlags[] = {nullptr, "", "--seed=1", "--bias-weight-extra=3",
                                 "--fit-chains=A", "bias-weight=3", "-bias-weight=3"};
    for (const char* unknown : unknownFlags) {
        assert(af3red::parseFlag(unknown, o, error) == 0);
        assert(error.empty() && same(before, o));
    }
}

static void invalidParsing() {
    Options o;
    for (const std::string flag : {"repulsive-bias", "bias-restrict", "fit-all"}) {
        for (const std::string value : {"", "TRUE", "FALSE", "yes", "no", "2", "-1",
                                        "truejunk", " true", "true ", "true=false"})
            invalid(o, "--" + flag + "=" + value);
    }
    invalid(o, "--no-repulsive-bias=true");
    invalid(o, "--no-repulsive-bias=");
    for (const std::string flag : {"bias-weight", "bias-sigma", "bias-tmin", "cut-rmsd",
                                   "plddt-min", "n-smooth", "fit-chain"}) {
        invalid(o, "--" + flag);
        invalid(o, "--" + flag + "=");
    }
    for (const std::string flag : {"bias-weight", "bias-sigma", "bias-tmin", "cut-rmsd",
                                   "plddt-min"}) {
        for (const std::string value : {"-1", "nan", "NaN", "inf", "-inf", "+inf",
                                        "Infinity", "1e309", "1e-9999", "1junk",
                                        "1 2", " 2", "2 ", "0x1p2", ".", "+", "1e",
                                        "1e+", "1.2.3", "1=2"})
            invalid(o, "--" + flag + "=" + value);
    }
    invalid(o, "--bias-sigma=0");
    invalid(o, "--bias-sigma=0.099999");
    invalid(o, "--plddt-min=100.001");
    for (const std::string value : {"-1", "1.0", "1e2", "1x", "+1", " 1", "1 ",
                                    "999999999999999999999999999999999999999"}) {
        invalid(o, "--n-smooth=" + value);
    }
    invalid(o, "--n-smooth=" +
               std::to_string(static_cast<unsigned long long>(std::numeric_limits<int>::max()) + 1));
    for (const std::string value : {",", ",A", "A,", "A,,B", "A B", "A,\tB", "A\n"})
        invalid(o, "--fit-chain=" + value);
    valid(o, "--repulsive-bias");
    invalid(o, "--bias-weight=-1");
    assert(o.active());
    valid(o, "--no-repulsive-bias");
    invalid(o, "--bias-weight=inf");
    assert(!o.active() && !o.enabled);
    valid(o, "--bias_weight=2");
    invalid(o, "--fit_all=FALSE");
    assert(o.active() && o.fitAll);
}

static void validation() {
    Options active;
    valid(active, "--repulsive-bias");
    Run good;
    assert(good.validate(active).empty());
    good.family = "af3";
    assert(good.validate(active).empty());
    good.family = "alphafold3";
    Run bad = good;
    bad.family = "boltz2";
    assert(bad.validate(active).find("model family") != std::string::npos);
    for (std::size_t seeds : {std::size_t(0), std::size_t(1)}) {
        bad = good;
        bad.seeds = seeds;
        assert(bad.validate(active).find("at least two seeds") != std::string::npos);
    }
    for (int world : {-1, 0, 2, 8}) {
        bad = good;
        bad.gpuWorld = world;
        assert(bad.validate(active).find("exactly one GPU") != std::string::npos);
    }
    const std::vector<std::pair<bool Run::*, std::string>> forbidden = {
        {&Run::geometric, "geometric"}, {&Run::exponential, "exponential"},
        {&Run::multistep, "multistep"}, {&Run::split, "split"},
        {&Run::motif, "motif"}, {&Run::customSigma, "custom sigma"},
        {&Run::customStep, "custom step"}
    };
    for (const auto& entry : forbidden) {
        bad = good;
        bad.*(entry.first) = true;
        assert(bad.validate(active).find(entry.second) != std::string::npos);
    }
    bad = good;
    bad.churn = false;
    assert(bad.validate(active).find("requires churn") != std::string::npos);
    active.fitAll = false;
    assert(good.validate(active).find("--fit-chain") != std::string::npos);
    valid(active, "--fit-chain=B,C");
    assert(good.validate(active).empty());

    // All restrictions, including chain selection and zero/one seeds, are bypassed when inactive.
    Options inactive;
    inactive.fitAll = false;
    for (int mode = 0; mode < 3; ++mode) {
        if (mode == 1) {
            valid(inactive, "--repulsive-bias");
            valid(inactive, "--no-repulsive-bias");
        } else if (mode == 2) {
            valid(inactive, "--bias-weight=0");
            assert(inactive.enabled);
        }
        assert(!inactive.active());
        for (std::size_t seeds : {std::size_t(0), std::size_t(1), std::size_t(2)}) {
            bad = good;
            bad.seeds = seeds;
            assert(bad.validate(inactive).empty());
            bad.family = "boltz2";
            bad.gpuWorld = 8;
            bad.geometric = bad.exponential = bad.multistep = true;
            bad.churn = false;
            bad.split = bad.motif = bad.customSigma = bad.customStep = true;
            assert(bad.validate(inactive).empty());
        }
    }
}

static void copyResetsServerDefaults() {
    Options serverDefaults;
    valid(serverDefaults, "--bias-weight=25");
    valid(serverDefaults, "--bias-sigma=3");
    valid(serverDefaults, "--fit-all=false");
    valid(serverDefaults, "--fit-chain=B,C");
    const Options saved = serverDefaults;
    Options job = serverDefaults;
    valid(job, "--no-repulsive-bias");
    valid(job, "--bias-sigma=5");
    valid(job, "--fit-chain=D");
    assert(same(serverDefaults, saved));
    job = serverDefaults;
    assert(same(job, saved) && job.active());
    valid(job, "--bias-weight=0");
    assert(!job.active() && serverDefaults.active());
    job = serverDefaults;
    assert(same(job, saved));
    job = Options{};
    assert(same(job, Options{}));
    const Options disabledServerDefaults;
    job = disabledServerDefaults;
    valid(job, "--bias-weight=11");
    valid(job, "--fit-chain=X,Y");
    assert(job.active() && !disabledServerDefaults.active());
    job = disabledServerDefaults;
    assert(same(job, Options{}) && job.fitChains.empty() && !job.active());
}

int main() {
    defaults();
    parsing();
    invalidParsing();
    validation();
    copyResetsServerDefaults();
    std::cout << "AF3-ReD option tests passed\n";
}
