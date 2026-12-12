// Added by Biomni
// CPU state-contract tests using synthetic coordinates, never model outputs.
#include "../src/red_state.h"
#include <functional>
#include <iostream>
#include <limits>
#include <string>

namespace {
int checks = 0;
int cases = 0;

void check(bool condition, const std::string& message) {
    ++checks;
    if (!condition) throw std::runtime_error(message);
}

template<class F> void throws(F action, const std::string& contains) {
    ++checks;
    try { action(); }
    catch (const std::runtime_error& e) {
        if (std::string(e.what()).find(contains) != std::string::npos) return;
        throw std::runtime_error("wrong exception: " + std::string(e.what()));
    }
    throw std::runtime_error("missing exception: " + contains);
}

struct Fixture {
    int n, d;
    std::vector<float> live, seq;
    std::vector<int> names, asym, residue, rna, dna, slots;

    explicit Fixture(int tokens=8, int dense=7)
        : n(tokens), d(dense), live(n*d,1), seq(n,1), names(n*d*4,0),
          asym(n,1), residue(n), rna(n,0), dna(n,0), slots(n) {
        for (int t=0;t<n;++t) {
            residue[t]=t;
            for (int a=0;a<d;++a) name(t,a,"N");
            slots[t]=(t*3+d-1)%d;
            name(t,slots[t],"CA");
        }
    }

    void name(int t, int a, const std::string& value) {
        for (int k=0;k<4;++k)
            names[(t*d+a)*4+k]=k<(int)value.size() ? value[k]-32 : 0;
    }

    af3red::Layout layout(const af3red::Options& o={}) const {
        return af3red::makeLayout(n,d,live.data(),names.data(),asym.data(),
                                 residue.data(),rna.data(),dna.data(),seq.data(),o);
    }

    std::vector<float> full(float scale=1, float shift=0) const {
        static const float base[8][3] = {
            {0,0,0},{1,0,0},{0,2,0},{0,0,3},
            {1,2,3},{-1,1,.5},{2,-1,1},{.5,3,-2}};
        std::vector<float> result(n*d*3);
        for (int i=0;i<n*d*3;++i) result[i]=900+i;
        for (int t=0;t<n;++t) for (int k=0;k<3;++k)
            result[(t*d+slots[t])*3+k]=scale*base[t%8][k]+shift;
        return result;
    }

    std::vector<float> confidence(float ca=90) const {
        std::vector<float> result(n*d,0);
        for (int t=0;t<n;++t) result[t*d+slots[t]]=ca;
        return result;
    }
};

std::vector<float> batch(const std::vector<std::vector<float>>& samples) {
    std::vector<float> result;
    for (const auto& sample:samples) result.insert(result.end(),sample.begin(),sample.end());
    return result;
}

void layout_exact_ca_and_runtime_dense() {
    for (int dense:{1,7,24,31}) {
        Fixture f(8,dense);
        if (dense>1) {
            // CA followed by another character is not an exact CA atom.
            f.name(0,0,"CAA");
            f.name(0,dense-1,"CA");
            if (dense>2) f.name(0,1,"CA1");
        }
        const auto layout=f.layout();
        check(layout.dense==dense && layout.tokens==8,"runtime dimensions");
        for (int t=0;t<8;++t) {
            check(layout.caSlot[t]==t*dense+f.slots[t],"exact CA slot");
            check(layout.selected[t]==1,"protein CA selected");
        }
        af3red::History history({},layout);
        const auto full=f.full();
        const auto ca=history.gather(full.data());
        for (int t=0;t<8;++t) for (int k=0;k<3;++k)
            check(ca[t*3+k]==full[(t*dense+f.slots[t])*3+k],"gather runtime stride");
    }
    Fixture f;
    const int alternate=(f.slots[0]+1)%f.d;
    f.name(0,alternate,"CA");
    f.live[alternate]=0;
    check(f.layout().caSlot[0]==f.slots[0],"dead duplicate ignored");
    f.live[alternate]=1;
    throws([&]{f.layout();},"multiple CA");
    f.name(0,alternate,"N");
    f.live[f.slots[0]]=0;
    const auto layout=f.layout();
    check(layout.caSlot[0]==-1 && !layout.selected[0] && !layout.chain[0],"missing live CA excluded");
    af3red::History history({},layout);
    const auto full=f.full();
    const auto ca=history.gather(full.data());
    check(ca[0]==0 && ca[1]==0 && ca[2]==0,"missing CA gathered as zero");
}

void chain_labels_and_exclusions() {
    check(af3red::chainName(1)=="A" && af3red::chainName(2)=="B" &&
          af3red::chainName(26)=="Z" && af3red::chainName(27)=="AA" &&
          af3red::chainName(28)=="AB" && af3red::chainName(53)=="BA","chain-name encoding");
    Fixture f(10);
    for (int t=0;t<10;++t) f.asym[t]=t<4 ? 2 : t<8 ? 27 : 1;
    af3red::Options o; o.fitAll=false; o.fitChains={"B","AA"};
    auto layout=f.layout(o);
    for (int t=0;t<10;++t) {
        check(layout.selected[t]==(t<8),"B/AA selection");
        check(layout.chain[t]==(t<8 ? f.asym[t] : 0),"chain labels preserved");
    }
    f.rna[4]=1; f.dna[5]=1; f.seq[6]=0; f.residue[7]=-1; f.asym[8]=0;
    layout=f.layout();
    for (int t=4;t<9;++t)
        check(layout.caSlot[t]==-1 && !layout.selected[t] && !layout.chain[t],
              "RNA/DNA/padding/invalid token exclusion");
    throws([&]{f.layout(o);},"requested chain AA");
    o.fitChains={"C"};
    throws([&]{f.layout(o);},"requested chain C");
}

void first_seed_mean_threshold_and_atomic_history() {
    Fixture f;
    af3red::Options o; o.plddtMin=60;
    af3red::History history(o,f.layout(o));
    auto first=f.full(), second=f.full(1.1f,5);
    auto p0=f.confidence(90), p1=f.confidence(90);
    p0[f.slots[0]]=20; p1[f.slots[0]]=100; // mean == 60: excluded.
    p0[f.d+f.slots[1]]=30; p1[f.d+f.slots[1]]=92; // mean == 61: included.
    p0[2*f.d+f.slots[2]]=90; p1[2*f.d+f.slots[2]]=0; // mean == 45: excluded.
    const auto firstCa=history.gather(first.data());
    check(history.rounds==0 && history.firstSamples==0 && history.coordinates.empty() &&
          history.accepted.empty(),"initial history empty");
    check(history.admit(firstCa.data()),"first-seed admission starts at masked RMSD zero");
    throws([&]{history.finishSeed(first,{p0,p1});},"incomplete seed");
    check(history.rounds==0 && history.coordinates.empty(),"incomplete seed does not update");
    auto bad=p1; bad.pop_back();
    throws([&]{history.finishSeed(batch({first,second}),{p0,bad});},"confidence atom layout");
    check(history.rounds==0 && history.coordinates.empty() && history.accepted.empty(),
          "failed batch leaves history unchanged");
    history.finishSeed(batch({first,second}),{p0,p1});
    check(history.rounds==1 && history.firstSamples==2,"one update for completed sample batch");
    check(history.coordinates.size()==2*8*3 && history.accepted==std::vector<unsigned char>({1,1}),
          "both first-seed samples stored");
    check(!history.layout.selected[0] && history.layout.selected[1] &&
          !history.layout.selected[2],"sample mean and strict confidence threshold");
    check(!history.layout.chain[0] && history.layout.chain[1] && !history.layout.chain[2],
          "confidence filtering clears smoothing chains");
    for (int k=0;k<24;++k) check(history.coordinates[k]==firstCa[k],"first sample final coordinate");
    const auto secondCa=history.gather(second.data());
    for (int k=0;k<24;++k) check(history.coordinates[24+k]==secondCa[k],"second sample final coordinate");
    const auto frozen=history.layout.selected;
    history.finishSeed(f.full(),{f.confidence(0)});
    check(history.rounds==2 && history.firstSamples==2 && history.accepted.size()==3,
          "later seed appends once and preserves first sample count");
    check(history.layout.selected==frozen,"later confidence must not refilter");
}

void first_seed_float32_rounding_and_cutoff() {
    Fixture f;
    for (int samples:{3,5}) {
        af3red::Options o; o.plddtMin=60;
        af3red::History history(o,f.layout(o));
        std::vector<std::vector<float>> full(samples,f.full());
        std::vector<std::vector<float>> confidence(samples,f.confidence(90));
        for (int s=0;s<samples;++s) confidence[s][f.slots[0]]=60.f;
        confidence.back()[f.slots[0]]=std::nextafter(60.f,std::numeric_limits<float>::infinity());
        history.finishSeed(batch(full),confidence);
        check(!history.layout.selected[0] && !history.layout.chain[0],
              "float32 mean equal to threshold excludes rounded-up double mean");
        check(history.layout.selected[1],"other confident CAs unchanged");
        const auto frozen=history.layout.selected;
        history.finishSeed(f.full(),{f.confidence(100)});
        check(history.layout.selected==frozen,"rounded mask is frozen after first seed");
    }
    af3red::Options o; o.plddtMin=std::nextafter(60.,-std::numeric_limits<double>::infinity());
    af3red::History history(o,f.layout(o));
    auto confidence=f.confidence();
    confidence[f.slots[0]]=60.f;
    history.finishSeed(f.full(),{confidence});
    check(!history.layout.selected[0],"cutoff comparison uses confidence dtype, not double");
}

void admission_uses_first_seed_only_and_final_coordinates() {
    Fixture f;
    af3red::Options o; o.cutRmsd=.5;
    af3red::History history(o,f.layout(o));
    const auto first=f.full();
    history.finishSeed(first,{f.confidence()});
    // Each adjacent scale is close, but scale 1.24 is far from the first seed.
    const auto later=f.full(1.12f), far=f.full(1.24f);
    const auto laterCa=history.gather(later.data()), farCa=history.gather(far.data());
    check(history.admit(laterCa.data()),"later reference admitted near first seed");
    history.finishSeed(later,{f.confidence()});
    const double pair=std::sqrt(af3red::fitCa(
        farCa.data(),laterCa.data(),history.layout.selected.data(),8).msd);
    check(pair<o.cutRmsd,"synthetic later-to-later reference is close");
    check(!history.admit(farCa.data()),"admission ignores close later-seed reference");
    history.finishSeed(far,{f.confidence()});
    check(history.accepted==std::vector<unsigned char>({1,1,0}),"final geometry admission result");
    check(history.coordinates.size()==3*8*3 && history.rounds==3,"rejected final geometry still stored");
    for (int k=0;k<24;++k) check(history.coordinates[48+k]==farCa[k],"stored final rejected coordinates");
    af3red::History fresh(o,f.layout(o));
    check(fresh.rounds==0 && fresh.firstSamples==0 && fresh.coordinates.empty() &&
          fresh.accepted.empty(),"new per-job state resets");
    check(fresh.admit(farCa.data()),"new job has no old seed restrictions");
    // Check all samples from the first seed, not only sample zero.
    af3red::History multi(o,f.layout(o));
    multi.finishSeed(batch({first,f.full(3.f)}),{f.confidence(),f.confidence()});
    const auto nearSecond=multi.gather(f.full(3.01f).data());
    check(multi.admit(nearSecond.data()),"second sample of first seed participates");
}

void cut_zero_and_unrestricted() {
    Fixture f;
    af3red::Options o; o.cutRmsd=0;
    af3red::History history(o,f.layout(o));
    const auto full=f.full(), ca=history.gather(full.data());
    check(!history.admit(ca.data()),"cut=0 strict first-seed refusal");
    history.finishSeed(batch({full,full}),{f.confidence(),f.confidence()});
    check(history.accepted==std::vector<unsigned char>({0,0}),"cut=0 first samples inactive");
    check(!history.admit(ca.data()),"inactive first history RMSD=0 is not less than zero");
    history.finishSeed(full,{f.confidence()});
    check(history.accepted==std::vector<unsigned char>({0,0,0}),"cut=0 remains inactive");
    o.restrict=false;
    af3red::History unrestricted(o,f.layout(o));
    unrestricted.finishSeed(full,{f.confidence()});
    const auto far=unrestricted.gather(f.full(100).data());
    check(unrestricted.admit(far.data()),"unrestricted cut=0 accepts arbitrary geometry");
    unrestricted.finishSeed(f.full(100),{f.confidence()});
    check(unrestricted.accepted==std::vector<unsigned char>({1,1}),"unrestricted stored acceptance");
    // Inactive first references have masked RMSD=0 for a positive cutoff.
    history.options.cutRmsd=.5;
    check(history.admit(ca.data()),"inactive first references preserve positive-cut masked-zero semantics");
}

void refusals_and_finite_checks() {
    Fixture tooFew(2);
    throws([&]{tooFew.layout();},"at least three");
    Fixture empty(0);
    throws([&]{empty.layout();},"empty atom layout");
    Fixture f;
    af3red::Options o;
    af3red::History history(o,f.layout(o));
    auto full=f.full();
    full[f.slots[0]*3]=std::numeric_limits<float>::infinity();
    throws([&]{history.gather(full.data());},"non-finite CA coordinate");
    full=f.full();
    auto confidence=f.confidence();
    confidence[f.slots[0]]=std::numeric_limits<float>::quiet_NaN();
    throws([&]{history.finishSeed(full,{confidence});},"non-finite CA pLDDT");
    check(history.coordinates.empty() && history.rounds==0,"non-finite confidence leaves history empty");
    confidence=f.confidence(60); // Exactly the threshold is not sufficient.
    throws([&]{history.finishSeed(full,{confidence});},"fewer than three");
    check(history.coordinates.empty() && history.rounds==0,"confidence refusal does not update");
    confidence=f.confidence(0);
    for (int t=0;t<2;++t) confidence[t*f.d+f.slots[t]]=90;
    throws([&]{history.finishSeed(full,{confidence});},"fewer than three");
    confidence[2*f.d+f.slots[2]]=90;
    history.finishSeed(full,{confidence});
    check(history.rounds==1,"exactly three passing CAs allowed");
}

void run(const char* name, const std::function<void()>& action) {
    action(); ++cases; std::cout << "PASS " << name << '\n';
}
} // namespace

int main() {
    try {
        run("layout_exact_ca_and_runtime_dense",layout_exact_ca_and_runtime_dense);
        run("chain_labels_and_exclusions",chain_labels_and_exclusions);
        run("first_seed_mean_threshold_and_atomic_history",first_seed_mean_threshold_and_atomic_history);
        run("first_seed_float32_rounding_and_cutoff",first_seed_float32_rounding_and_cutoff);
        run("admission_uses_first_seed_only_and_final_coordinates",admission_uses_first_seed_only_and_final_coordinates);
        run("cut_zero_and_unrestricted",cut_zero_and_unrestricted);
        run("refusals_and_finite_checks",refusals_and_finite_checks);
        std::cout << "PASS state_cases=" << cases << " checks=" << checks << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL after_cases=" << cases << " checks=" << checks << ": " << e.what() << '\n';
        return 1;
    }
}
