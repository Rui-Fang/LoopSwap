#include <cassert>

#include "markov_planner.cpp"

int main() {
    bool warm[EXPERTS]{};
    for (int e = 0; e < TOPK - 1; ++e) warm[e] = true;
    const int32_t native[TOPK] = {0, 1, 2, 3, 4, 5, 6, 7};
    double scores[EXPERTS]{}, prices[EXPERTS];
    std::fill_n(prices, EXPERTS, 1.0);
    for (int e = 0; e < TOPK - 1; ++e) scores[e] = 2.0;
    scores[7] = 1.0;
    scores[8] = 0.9;
    prices[8] = 0.5;
    int32_t selected[TOPK];
    double gap, improved;
    int slack, admissions;
    fl_heterogeneous_with_cert(1, scores, native, warm, prices, selected,
                               false, gap, improved, slack, admissions);
    assert(selected[TOPK - 1] == 8);
    prices[8] = 1.0;
    fl_heterogeneous_with_cert(1, scores, native, warm, prices, selected,
                               false, gap, improved, slack, admissions);
    assert(selected[TOPK - 1] == 7);
}
